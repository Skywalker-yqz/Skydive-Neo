"""Streaming Skydive-Neo-OSS service with JSON and binary duplex transports."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _sub in ("engine", "server", "training", "engine/_prim"):
    _base = str(_ROOT / _sub)
    if _base not in sys.path:
        sys.path.insert(0, _base)

import base64
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from desktop_tools import (
    HistoryStepItem,
    compute_ultrawide_16x9_letterbox,
    decode_pil_image,
    load_wav_16k_mono,
    parse_qwen_tool_call,
)
from duplex import DuplexGUISessionTP2, DuplexHarness
from PIL import Image
from settings import parse_server_args
from tp_qwen4_mtp_engine import (
    SLOT_FOLDED_ANCHOR,
    SLOT_LIVE,
    SLOT_PRE_SCREEN,
    SLOT_SYS,
    SLOT_TURN0_ANCHOR,
)
from visual_inputs import (
    PIXELS_720P_MAX,
    PIXELS_720P_MIN,
    SLOT_NEUTRAL,
    smart_resize_32,
)


class MainThreadGPUExecutor:
    def __init__(self) -> None:
        self._q: "queue.Queue[Tuple[Any, Tuple[Any, ...], Dict[str, Any], Optional[threading.Event], Dict[str, Any]]]" = queue.Queue()
        self._busy: bool = False

    def is_idle(self) -> bool:
        return (not self._busy) and self._q.empty()

    def submit_sync(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        ev = threading.Event()
        box: Dict[str, Any] = {}
        self._q.put((fn, args, kwargs, ev, box))
        ev.wait()
        if "err" in box:
            raise box["err"]
        return box.get("res")

    def submit_fire_and_forget(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        self._q.put((fn, args, kwargs, None, {}))

    def serve_forever_on_main_thread(self) -> None:
        while True:
            fn, args, kwargs, ev, box = self._q.get()
            self._busy = True
            try:
                box["res"] = fn(*args, **kwargs)
            except Exception as exc:
                box["err"] = exc
                if ev is None:
                    import traceback

                    traceback.print_exc()
            finally:
                self._busy = False
                if ev is not None:
                    ev.set()


PIXELS_2K_UW_MAX = (
    80 * 45 * 32 * 32
)  # 3,686,400 (supports native 2560x1080 letterboxed to 2560x1440 16:9 = 3600 visual tokens)


@torch.no_grad()
def pil_to_qwen_vit_embeds_720p_fast(
    vit: Any,
    im: Image.Image,
    device: torch.device,
    *,
    max_pixels: Optional[int] = None,
    min_pixels: int = PIXELS_720P_MIN,
) -> Tuple[torch.Tensor, Tuple[int, int, int]]:

    rgb = im if im.mode == "RGB" else im.convert("RGB")
    w_orig, h_orig = rgb.size
    h_canvas, pad_top, pad_bot = compute_ultrawide_16x9_letterbox(w_orig, h_orig)
    u8_orig = (
        torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        .to(device=device, non_blocking=True)
        .view(h_orig, w_orig, 3)
    )
    if pad_top > 0 or pad_bot > 0:
        u8_pad = torch.zeros((h_canvas, w_orig, 3), dtype=torch.uint8, device=device)
        u8_pad[pad_top : pad_top + h_orig] = u8_orig
        u8_orig = u8_pad
    eff_max_px = (
        max(PIXELS_720P_MAX, min(w_orig * h_canvas + 32 * max(w_orig, h_canvas), PIXELS_2K_UW_MAX))
        if max_pixels is None
        else int(max_pixels)
    )
    r_h, r_w = smart_resize_32(h_canvas, w_orig, factor=32, min_pixels=min_pixels, max_pixels=eff_max_px)
    if (w_orig, h_canvas) != (r_w, r_h):
        f_chw = u8_orig.permute(2, 0, 1).unsqueeze(0).to(torch.float32)
        f_rsz = F.interpolate(f_chw, size=(r_h, r_w), mode="bicubic", align_corners=False, antialias=True)
        u8 = f_rsz.squeeze(0).permute(1, 2, 0).round().clamp(0.0, 255.0).to(torch.uint8).contiguous()
    else:
        u8 = u8_orig
    arr_chw = (
        ((u8.to(torch.float32) / 255.0) * 2.0 - 1.0).to(torch.float16).to(torch.bfloat16).permute(2, 0, 1)
    )
    patches_tchw = torch.stack((arr_chw, arr_chw), dim=0)
    grid_h = r_h // 16
    grid_w = r_w // 16
    pv = (
        patches_tchw.view(1, 2, 3, grid_h // 2, 2, 16, grid_w // 2, 2, 16)
        .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(grid_h * grid_w, 1536)
        .contiguous()
    )
    g_thw = (1, grid_h, grid_w)
    res = vit(pv, grid_thw=torch.tensor([g_thw], dtype=torch.long, device=device))
    emb = (
        res.pooler_output
        if hasattr(res, "pooler_output")
        else (res[0] if isinstance(res, tuple) else res)
    )
    return emb.to(dtype=torch.bfloat16), g_thw


@torch.no_grad()
def pil_to_qwen_vit_embeds_and_u8_720p_fast(
    vit: Any,
    im: Image.Image,
    device: torch.device,
    *,
    max_pixels: Optional[int] = None,
    min_pixels: int = PIXELS_720P_MIN,
) -> Tuple[torch.Tensor, Tuple[int, int, int], torch.Tensor]:
    """Same bit-exact GPU ViT encoder, automatically letterboxing ultrawide (>1.85:1, e.g. 21:9) frames onto a canonical
    16:9 canvas up to `PIXELS_2K_UW_MAX` when `max_pixels is None`, and returning the resized `[r_h, r_w, 3]` `uint8` GPU tensor."""
    rgb = im if im.mode == "RGB" else im.convert("RGB")
    w_orig, h_orig = rgb.size
    h_canvas, pad_top, pad_bot = compute_ultrawide_16x9_letterbox(w_orig, h_orig)
    u8_orig = (
        torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        .to(device=device, non_blocking=True)
        .view(h_orig, w_orig, 3)
    )
    if pad_top > 0 or pad_bot > 0:
        u8_pad = torch.zeros((h_canvas, w_orig, 3), dtype=torch.uint8, device=device)
        u8_pad[pad_top : pad_top + h_orig] = u8_orig
        u8_orig = u8_pad
    eff_max_px = (
        max(PIXELS_720P_MAX, min(w_orig * h_canvas + 32 * max(w_orig, h_canvas), PIXELS_2K_UW_MAX))
        if max_pixels is None
        else int(max_pixels)
    )
    r_h, r_w = smart_resize_32(h_canvas, w_orig, factor=32, min_pixels=min_pixels, max_pixels=eff_max_px)
    if (w_orig, h_canvas) != (r_w, r_h):
        f_chw = u8_orig.permute(2, 0, 1).unsqueeze(0).to(torch.float32)
        f_rsz = F.interpolate(f_chw, size=(r_h, r_w), mode="bicubic", align_corners=False, antialias=True)
        u8 = f_rsz.squeeze(0).permute(1, 2, 0).round().clamp(0.0, 255.0).to(torch.uint8).contiguous()
    else:
        u8 = u8_orig
    arr_chw = (
        ((u8.to(torch.float32) / 255.0) * 2.0 - 1.0).to(torch.float16).to(torch.bfloat16).permute(2, 0, 1)
    )
    patches_tchw = torch.stack((arr_chw, arr_chw), dim=0)
    grid_h = r_h // 16
    grid_w = r_w // 16
    pv = (
        patches_tchw.view(1, 2, 3, grid_h // 2, 2, 16, grid_w // 2, 2, 16)
        .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(grid_h * grid_w, 1536)
        .contiguous()
    )
    g_thw = (1, grid_h, grid_w)
    res = vit(pv, grid_thw=torch.tensor([g_thw], dtype=torch.long, device=device))
    emb = (
        res.pooler_output
        if hasattr(res, "pooler_output")
        else (res[0] if isinstance(res, tuple) else res)
    )
    return emb.to(dtype=torch.bfloat16), g_thw, u8


class LiveHarness(DuplexHarness):
    """Live streaming voice, screenshot and action state for one active session."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._hear_lock = threading.Lock()

        self._cam_graphs_enabled = False

        if self.tp_rank == 0:
            self._init_cam_cuda_graphs()
            print(
                f"[LiveServer] Initialized Qwen3-Omni Streaming Hearing ({self.bridges.spec.get('arch_version')}) + CAM++ CUDAGraphs on {self.hearing_device}.",
                flush=True,
            )
        # Lockstep across all TP ranks: pre-cache maximum BF16 weights into free HBM!
        if hasattr(self.engine, "populate_bf16_prefill_cache"):
            _res_gb = float(os.environ.get("QWEN4_PREFILL_RESERVE_FREE_GB", "12.0"))
            self.engine.populate_bf16_prefill_cache(reserve_free_gb=_res_gb)

    @torch.no_grad()
    def _init_cam_cuda_graphs(self) -> None:

        if self.tp_rank != 0 or self.cam_ext is None:
            return
        try:
            cdev = self.cam_ext.device
            with torch.cuda.device(cdev):
                # Warm _dft512_cos/_sin buffers once before graph capture
                _ = self.cam_ext._extract_win_512(
                    torch.zeros((2, 15360), device=cdev, dtype=torch.float32)
                )
                torch.cuda.synchronize(cdev)

                w_ins = [
                    torch.zeros((1, (s + 1) * 1920), device=cdev, dtype=torch.float32) for s in range(8)
                ]
                w_out = torch.zeros((4, 2, 512), device=cdev, dtype=torch.float32)

                def _run_warmup8() -> None:
                    for s_i in range(8):
                        w_out[s_i // 2, s_i % 2].copy_(self.cam_ext._extract_win_512(w_ins[s_i])[0])

                sc = torch.cuda.Stream(device=cdev)
                sc.wait_stream(torch.cuda.current_stream(cdev))
                with torch.cuda.stream(sc):
                    for _ in range(3):
                        _run_warmup8()
                torch.cuda.current_stream(cdev).wait_stream(sc)
                torch.cuda.synchronize(cdev)
                cg_w8 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_w8, stream=sc):
                    _run_warmup8()
                torch.cuda.synchronize(cdev)
                self._cam_w8_graph = (cg_w8, w_ins, w_out)

                self._cam_tail_graphs: Dict[
                    int, Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]
                ] = {}
                for b_sub in (2, 4, 6, 8, 12, 16):
                    b_in = torch.zeros((b_sub, 15360), device=cdev, dtype=torch.float32)
                    b_out = torch.zeros((b_sub, 512), device=cdev, dtype=torch.float32)

                    def _run_tail(_bi=b_in, _bo=b_out) -> None:
                        _bo.copy_(self.cam_ext._extract_win_512(_bi))

                    with torch.cuda.stream(sc):
                        for _ in range(3):
                            _run_tail()
                    torch.cuda.current_stream(cdev).wait_stream(sc)
                    torch.cuda.synchronize(cdev)
                    cg_b = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg_b, stream=sc):
                        _run_tail()
                    torch.cuda.synchronize(cdev)
                    self._cam_tail_graphs[b_sub] = (cg_b, b_in, b_out)

                # Self-verify parity on a 1.5s waveform (C_i = 7 -> 4 warmup chunks + 3 tail chunks)
                rng_c = np.random.default_rng(7)
                w_test = rng_c.normal(0.0, 0.05, int(1.55 * 16000)).astype(np.float32)
                ref_cam = self.cam_ext.extract_chunk_240ms_512x2([w_test], [7]).to(self.device)
                self._cam_graphs_enabled = True
                t_c0 = time.perf_counter()
                c_p4 = self._extract_cam_incremental(w_test[: 4 * 3840], 4, None)
                got_cam = self._extract_cam_incremental(w_test, 7, c_p4)
                torch.cuda.synchronize(cdev)
                torch.cuda.synchronize(self.device)
                cam_ms = (time.perf_counter() - t_c0) * 1000.0
                cam_cos = float(
                    F.cosine_similarity(got_cam.float(), ref_cam.float(), dim=-1).min().item()
                )
                assert cam_cos > 0.9995, f"CAM++ CUDAGraph parity failed: min_cos={cam_cos}"
                print(
                    f"[LiveServer] Captured CAM++ CUDAGraphs (warmup8 + tail B=2..16) on {cdev}! "
                    f"min_cos={cam_cos:.6f}, 7-chunk_latency={cam_ms:.2f}ms!",
                    flush=True,
                )
        except Exception as exc:
            self._cam_graphs_enabled = False
            print(
                f"[LiveServer] CAM++ CUDAGraph capture skipped ({exc}); using eager fallback.",
                flush=True,
            )

    @torch.no_grad()
    def _extract_cam_incremental(
        self,
        wav16_slice: np.ndarray,
        C_i: int,
        cam_pre: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Incremental bit-exact `CAM++` extraction accelerated via CUDA Graphs on `hear_front_device`."""
        prev_cam_c = int(cam_pre.shape[0]) if (cam_pre is not None and cam_pre.numel() > 0) else 0
        if prev_cam_c >= C_i and cam_pre is not None:
            return cam_pre[:C_i]

        if self._cam_graphs_enabled:
            cdev = self.cam_ext.device
            w = np.ascontiguousarray(np.asarray(wav16_slice, dtype=np.float32).reshape(-1))
            need_len = max(C_i, 4) * 3840
            if w.size < need_len:
                w = np.pad(w, (0, need_len - w.size), mode="constant")
            with torch.cuda.device(cdev):
                cur_pre = cam_pre
                if prev_cam_c < 4:
                    cg_w8, w_ins, w_out = self._cam_w8_graph
                    w_gpu = torch.from_numpy(w[:15360]).to(device=cdev, dtype=torch.float32)
                    for s_i in range(8):
                        end_s = (s_i + 1) * 1920
                        w_ins[s_i][0].copy_(w_gpu[:end_s])
                    cg_w8.replay()
                    c4 = w_out.reshape(4, 1024).to(self.device)
                    if C_i <= 4:
                        return c4[:C_i].clone()
                    cur_pre = c4.clone()
                    prev_cam_c = 4

                assert cur_pre is not None
                # Loop in graphed slices of <=8 chunks (`b_bucket <= 16` subticks) so `rem_c > 8` NEVER falls back to 350ms eager CAM++!
                while prev_cam_c < C_i:
                    step_c = min(8, C_i - prev_cam_c)
                    n_sub = step_c * 2
                    b_bucket = next((b for b in (2, 4, 6, 8, 12, 16) if b >= n_sub), 16)
                    cg_b, b_in, b_out = self._cam_tail_graphs[b_bucket]
                    s_first = (2 * prev_cam_c + 1) * 1920 - 15360
                    s_last = (2 * (prev_cam_c + step_c)) * 1920
                    w_span = torch.from_numpy(w[s_first:s_last]).to(device=cdev, dtype=torch.float32)
                    wins = w_span.unfold(0, 15360, 1920)
                    b_in[:n_sub].copy_(wins[:n_sub])
                    if n_sub < b_bucket:
                        b_in[n_sub:b_bucket].zero_()
                    cg_b.replay()
                    cam_tail = b_out[:n_sub].reshape(step_c, 1024).to(self.device)
                    cur_pre = torch.cat([cur_pre, cam_tail], dim=0)
                    prev_cam_c += step_c
                return cur_pre

        if prev_cam_c >= 4 and cam_pre is not None:
            ctx_start_c = prev_cam_c - 4
            w_tail = wav16_slice[ctx_start_c * 3840 :]
            rem_with_ctx = C_i - ctx_start_c
            cam_tail = self.cam_ext.extract_chunk_240ms_512x2([w_tail], [rem_with_ctx]).to(self.device)[
                4:
            ]
            return torch.cat([cam_pre, cam_tail], dim=0)
        return self.cam_ext.extract_chunk_240ms_512x2([wav16_slice], [C_i]).to(self.device)

    def _new_hear_stream_state(self, stream_id: str, lang: str) -> Dict[str, Any]:
        lg_key = "zh" if str(lang).lower().startswith("zh") else "en"
        return {
            "stream_id": stream_id,
            "lang": lg_key,
            "pcm_buf": bytearray(),
            "aut_stream": None,
            "prompt_len": 4,
            "r_states": [],
            "raw_taps": [],
            "raw_stems": [],
            "raw_aut": [],
            "cam_pre": None,
            "omni_aut_state": None,
            "omni_th_state": None,
            "omni_cached_out": None,
            "processed_frames": 0,
            "committed_chunks": 0,
            "slot_live_initialized": False,
            "is_turn0": False,
            "base_step_count": -1,
            "frame_id": "",
        }

    @torch.no_grad()
    def _rpc_prefill_fast_chunked(
        self,
        slot_id: int,
        chunk_ids: Sequence[int],
        *,
        a_station_feats: Optional[
            List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
        ] = None,
        a_src_1d: Optional[torch.Tensor] = None,
    ) -> None:
        """Slice medium audio `<N>` spans (`T <= 64`) into `<= 5`-token batches so `_fast_m5_prefill_chunk` executes
        all 48 GDN layers in SM90 hardware registers (`~8ms / 5 toks` instead of `~145ms` Python loop)!"""
        T = len(chunk_ids)
        if T == 0:
            return
        if T <= 5 or T > 64:
            self._rpc_prefill(slot_id, chunk_ids, a_station_feats=a_station_feats, a_src_1d=a_src_1d)
            return
        for off in range(0, T, 5):
            sub_ids = chunk_ids[off : off + 5]
            sub_src = a_src_1d[off : off + 5] if a_src_1d is not None else None
            self._rpc_prefill(slot_id, sub_ids, a_station_feats=a_station_feats, a_src_1d=sub_src)

    def _normalize_thinking_config(
        self,
        mode: Optional[str],
        effort: Optional[str],
        budget: Optional[int],
        cur_mode: str = "non-thinking",
        cur_effort: str = "low",
        cur_budget: int = 100,
    ) -> Tuple[str, str, int]:
        eff_m = cur_mode
        eff_e = cur_effort
        eff_b = cur_budget
        if mode is not None:
            m_low = str(mode).strip().lower()
            if m_low in ("non-thinking", "none", "off", "false", "0"):
                eff_m = "non-thinking"
            elif m_low in ("low", "medium", "high", "xhigh"):
                eff_m = "thinking"
                eff_e = "high" if (m_low in ("medium", "xhigh")) else m_low
            elif m_low in ("thinking", "on", "true", "1"):
                eff_m = "thinking"
        if effort is not None:
            e_low = str(effort).strip().lower()
            if e_low in ("non-thinking", "off", "none"):
                eff_m = "non-thinking"
                eff_e = "off"
            elif e_low in ("low", "medium", "high", "xhigh"):
                eff_e = "high" if e_low in ("high", "xhigh") else "low"
        if budget is not None:
            eff_b = max(16, min(2048, int(budget)))
        return eff_m, eff_e, eff_b

    def create_session(
        self,
        *,
        session_id: Optional[str] = None,
        screen_w: int = 1920,
        screen_h: int = 1080,
        image_max: int = 24,
        fold_size: int = 16,
        temperature: float = 0.0,
        thinking_mode: str = "non-thinking",
        thinking_effort: str = "low",
        thinking_budget: int = 100,
        enable_reply_tool: bool = False,
        disable_wait_tool: bool = False,
        enable_audio_cap: bool = False,
        lang: str = "zh",
        compress_threshold_ratio: float = 0.80,
        keep_recent_tool_rounds: int = 20,
        hot_harness_override: Optional[Dict[str, Any]] = None,
    ) -> DuplexGUISessionTP2:
        if hot_harness_override is not None:
            self.reload_hot_prompts_and_policy(runtime_override=hot_harness_override)
        else:
            self.maybe_auto_hot_reload_from_disk()
        norm_m, norm_e, norm_b = self._normalize_thinking_config(
            thinking_mode, thinking_effort, thinking_budget
        )
        sess = super().create_session(
            session_id=session_id,
            screen_w=screen_w,
            screen_h=screen_h,
            image_max=image_max,
            fold_size=fold_size,
            temperature=temperature,
            thinking_mode=norm_m,
            thinking_effort=norm_e,
            thinking_budget=norm_b,
            enable_reply_tool=bool(enable_reply_tool),
            disable_wait_tool=bool(disable_wait_tool),
            enable_audio_cap=bool(enable_audio_cap),
            lang=str(lang or "zh"),
            compress_threshold_ratio=compress_threshold_ratio,
            keep_recent_tool_rounds=keep_recent_tool_rounds,
        )
        setattr(sess, "_pending_commit_seq", None)
        setattr(sess, "_live_snap_for_step", -1)
        setattr(sess, "_slot_live_dirty_for_step", -1)
        setattr(sess, "_pre_turn0_frame_id", "")
        setattr(sess, "_pre_mid_bundle", None)
        setattr(sess, "_last_mid_bundle_backup", None)
        setattr(sess, "_prefolded_slot", None)
        setattr(sess, "_hear_stream", None)
        setattr(sess, "_hear_streams", {})
        setattr(sess, "_turn0_audio", None)
        setattr(sess, "_turn0_vis", None)
        setattr(sess, "_pre_turn0_u8", None)
        setattr(sess, "_last_screen_u8", None)
        setattr(sess, "_last_cu_action_desc", "")
        setattr(sess, "_turn0_img_folded", False)
        setattr(sess, "_has_unfinished_gui_task", False)
        setattr(sess, "_last_tool_was_reply", False)
        setattr(sess, "_last_reply_continue", False)
        setattr(sess, "_last_autonomous_nudge", False)
        setattr(sess, "_auto_selftalk_streak", 0)
        return sess

    @staticmethod
    def _format_concise_cu_call(act_t: str, args: Dict[str, Any]) -> str:
        parts: List[str] = [act_t]
        if "coordinate" in args and args["coordinate"] is not None:
            parts.append(f"coordinate={args['coordinate']}")
        if "start_coordinate" in args and args["start_coordinate"] is not None:
            parts.append(f"start_coordinate={args['start_coordinate']}")
        if "keys" in args and args["keys"] is not None:
            parts.append(f"keys={json.dumps(args['keys'], ensure_ascii=False)}")
        if "text" in args and args["text"] is not None:
            short_t = str(args["text"])
            if len(short_t) > 32:
                short_t = short_t[:29] + "..."
            parts.append(f"text={json.dumps(short_t, ensure_ascii=False)}")
        if "pixels" in args and args["pixels"] is not None:
            parts.append(f"pixels={args['pixels']}")
        return f"computer_use({', '.join(parts)})"

    @torch.no_grad()
    def _build_unchanged_screen_suffix(
        self, d_sess: DuplexGUISessionTP2, curr_u8: Optional[torch.Tensor]
    ) -> Tuple[List[int], str]:
        """If the previous step executed a non-reply `computer_use` GUI action and screen pixels did not change at all,
        return a concise English `<tool_response>` suffix notifying the model."""
        last_schema_err = str(getattr(d_sess, "_last_cu_schema_err", "") or "")
        if last_schema_err:
            setattr(d_sess, "_last_cu_schema_err", "")
            msg_err = f"\nNote: {last_schema_err}"
            return self._tok_dt(msg_err), msg_err.strip()
        last_cu = str(getattr(d_sess, "_last_cu_action_desc", "") or "")
        prev_u8: Optional[torch.Tensor] = getattr(d_sess, "_last_screen_u8", None)
        if not last_cu or prev_u8 is None or curr_u8 is None or prev_u8.shape != curr_u8.shape:
            setattr(d_sess, "_prev_cu_action_for_streak", last_cu)
            setattr(d_sess, "_cu_repeat_streak", 1 if last_cu else 0)
            return [], ""
        prev_cu_streak_act = str(getattr(d_sess, "_prev_cu_action_for_streak", "") or "")
        streak = (
            (int(getattr(d_sess, "_cu_repeat_streak", 0)) + 1) if (last_cu == prev_cu_streak_act) else 1
        )
        setattr(d_sess, "_prev_cu_action_for_streak", last_cu)
        setattr(d_sess, "_cu_repeat_streak", streak)

        total_px = int(curr_u8.shape[0] * curr_u8.shape[1])
        max_ch_diff = (prev_u8.to(torch.int16) - curr_u8.to(torch.int16)).abs().amax(dim=-1)
        changed_px = int((max_ch_diff > 16).sum().item())
        is_type_act = last_cu.startswith("computer_use(type")
        unchanged_thresh = 24 if is_type_act else max(360, int(0.00032 * total_px))
        repeat_loop_thresh = 48 if is_type_act else max(950, int(0.00080 * total_px))

        if streak >= 2 and changed_px <= repeat_loop_thresh:
            msg = (
                f"\nNote: Repeating {last_cu} ({streak}x) produced no visible UI change on screen. "
                "Do NOT repeat this same action again — re-examine the screenshot carefully and try a different button, coordinate, or keyboard shortcut."
            )
            return self._tok_dt(msg), msg.strip()
        if changed_px > unchanged_thresh:
            return [], ""
        if "mouse_move" in last_cu:
            msg = (
                f"\nNote: The screen did not change after {last_cu} (mouse_move only repositions the cursor without "
                "clicking or scrolling; if you need to scroll the view, call action='scroll' with pixels=-500 or 500)."
            )
        else:
            msg = f"\nNote: The screen did not change after {last_cu}."
        return self._tok_dt(msg), msg.strip()

    def _classify_reply_and_track_gui(
        self, d_sess: DuplexGUISessionTP2, parsed: Dict[str, Any], *, has_voice: bool = False
    ) -> Dict[str, Any]:
        """Delegate post-decode tool & direct-text Q&A classification to hot-reloadable `hot_harness_policy`."""
        import hot_harness_policy as _hhp

        return _hhp.classify_step_output_hot(
            d_sess,
            parsed,
            has_voice=bool(has_voice),
            policy_cfg=getattr(self, "_hot_policy_cfg", _hhp.DEFAULT_HOT_HARNESS_CONFIG),
            format_concise_cu_fn=self._format_concise_cu_call,
        )

    def _context_telemetry(
        self, d_sess: DuplexGUISessionTP2, *, rule_compressed_now: bool = False
    ) -> Dict[str, Any]:
        pend: Optional[List[int]] = getattr(d_sess, "_pending_commit_seq", None)
        cur_ctx = int(self.engine.arena_meta[SLOT_LIVE].computed_len) + (len(pend) if pend else 0)
        max_ctx = int(self.engine.max_seq_len)
        _, sys_len = self._get_sys_slot_and_len(d_sess)
        eff_ctx = cur_ctx if d_sess.turn0_ready else int(sys_len)
        return {
            "context_tokens": eff_ctx,
            "max_context_tokens": max_ctx,
            "context_usage_ratio": round(eff_ctx / float(max(1, max_ctx)), 4),
            "active_images": int(d_sess.active_uncollapsed_tool_images)
            + (1 if (d_sess.turn0_ready and not getattr(d_sess, "_turn0_img_folded", False)) else 0),
            "total_folded_images": int(d_sess.total_folded_images),
            "image_max": int(d_sess.image_max),
            "fold_size": int(d_sess.fold_size),
            "temperature": round(float(d_sess.temperature), 4),
            "thinking_mode": str(d_sess.thinking_mode),
            "thinking_effort": str(d_sess.thinking_effort),
            "thinking_budget": int(d_sess.thinking_budget),
            "enable_reply_tool": bool(d_sess.enable_reply_tool),
            "disable_wait_tool": bool(d_sess.disable_wait_tool),
            "enable_audio_cap": bool(getattr(d_sess, "enable_audio_cap", False)),
            "system_prompt_tokens": int(sys_len),
            "ultrawide_letterbox_16x9": True,
            "hot_reload_supported": True,
            "hot_policy_version": str((getattr(self, "_hot_policy_cfg", {}) or {}).get("version") or ""),
            "hot_policy_hash": str(getattr(self, "_hot_policy_hash", "")),
            "hot_policy_source": str(getattr(self, "_hot_policy_source", "")),
            "user_turn_count": int(d_sess.user_turn_count),
            "has_unfinished_gui_task": bool(getattr(d_sess, "_has_unfinished_gui_task", False)),
            "compress_threshold_ratio": round(float(d_sess.compress_threshold_ratio), 4),
            "keep_recent_tool_rounds": int(d_sess.keep_recent_tool_rounds),
            "rule_compressed_this_step": bool(rule_compressed_now),
            "total_rule_compressions": int(d_sess.total_rule_compressions),
        }

    @torch.no_grad()
    def _restore_clean_slot_live_if_prestream_dirty(self, d_sess: DuplexGUISessionTP2) -> None:
        """If an abandoned / superseded `pre_stream_audio` (`try_precommit_hear_stream`) already wrote partial
        `<tool_response>` + `<|im_start|>user\\n<N>` tokens into `SLOT_LIVE` without completing `step_live`,
        restore `SLOT_LIVE` back to the clean end-of-`step_count` snapshot."""
        if not d_sess.turn0_ready:
            return
        dirty_step = int(getattr(d_sess, "_slot_live_dirty_for_step", -1))
        if dirty_step <= 0:
            return
        setattr(d_sess, "_slot_live_dirty_for_step", -1)
        with self._hear_lock:
            hs_map: Dict[str, Dict[str, Any]] = getattr(d_sess, "_hear_streams", {}) or {}
            for hs_v in hs_map.values():
                hs_v["slot_live_initialized"] = False
                hs_v["committed_chunks"] = 0
            hs_single = getattr(d_sess, "_hear_stream", None)
            if isinstance(hs_single, dict):
                hs_single["slot_live_initialized"] = False
                hs_single["committed_chunks"] = 0
        if int(getattr(d_sess, "_live_snap_for_step", -1)) == dirty_step:
            setattr(d_sess, "_live_snap_for_step", -1)
            if self._rpc_restore_live_recurrent():
                torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _rebuild_slots_on_sys_toggle(self, d_sess: DuplexGUISessionTP2) -> None:
        """Hot-swap `SLOT_SYS` <-> `SLOT_SYS_REPLY` (and `wait` <-> `no-wait`) mid-session without losing any turns!"""
        self._ensure_committed(d_sess)
        setattr(d_sess, "_live_snap_for_step", -1)
        setattr(d_sess, "_slot_live_dirty_for_step", -1)
        setattr(d_sess, "_prefolded_slot", None)
        setattr(d_sess, "_folded_anchor_idx", 0)
        setattr(d_sess, "_turn0_folded_slot6_ready", False)
        setattr(d_sess, "_pre_mid_bundle", None)
        setattr(d_sess, "_last_mid_bundle_backup", None)
        setattr(d_sess, "_hear_stream", None)
        setattr(d_sess, "_hear_streams", {})
        if not d_sess.turn0_ready:
            t0_vis_pre: Optional[Tuple[torch.Tensor, Tuple[int, int, int]]] = getattr(
                d_sess, "_turn0_vis", None
            )
            if t0_vis_pre is not None:
                v0_pre, g0_pre = t0_vis_pre
                sys_slot_pre, _ = self._get_sys_slot_and_len(d_sess)
                self._rpc_clone_slot(sys_slot_pre, SLOT_PRE_SCREEN)
                c0_pre_ids = (
                    self.im_start_user
                    + self._vision_span_ids(g0_pre, is_user_turn0=True)
                    + self.u_prompt_head
                )
                self._rpc_prefill(SLOT_PRE_SCREEN, c0_pre_ids, vis_embeds=v0_pre, grids=[g0_pre])
                torch.cuda.synchronize(self.device)
                d_sess.has_pre_screen = True
            else:
                d_sess.has_pre_screen = False
                setattr(d_sess, "_pre_turn0_frame_id", "")
            return
        t0_aud: Optional[Tuple[Any, int]] = getattr(d_sess, "_turn0_audio", None)
        if t0_aud is None:
            return
        af0, c0 = t0_aud
        sys_slot, _ = self._get_sys_slot_and_len(d_sess)
        self._rpc_clone_slot(sys_slot, SLOT_TURN0_ANCHOR)
        t0_vis: Optional[Tuple[torch.Tensor, Tuple[int, int, int]]] = getattr(d_sess, "_turn0_vis", None)
        if t0_vis is not None and not getattr(d_sess, "_turn0_img_folded", False):
            v0_emb, g0_thw = t0_vis
            c0_ids = (
                self.im_start_user
                + self._vision_span_ids(g0_thw, is_user_turn0=True)
                + self.u_prompt_head
            )
            self._rpc_prefill(SLOT_TURN0_ANCHOR, c0_ids, vis_embeds=v0_emb, grids=[g0_thw])
        else:
            t0_col = self._tok_dt("This screenshot has been collapsed.\n")
            self._rpc_prefill(SLOT_TURN0_ANCHOR, self.im_start_user + t0_col + self.u_prompt_head)
        if c0 > 0:
            c0_act = min(int(c0), int(af0[0][0].shape[0]))
            if c0_act > 0:
                a_src0 = torch.arange(0, c0_act, device=self.device, dtype=torch.long)
                self._rpc_prefill_fast_chunked(
                    SLOT_TURN0_ANCHOR, [SLOT_NEUTRAL] * c0_act, a_station_feats=af0, a_src_1d=a_src0
                )
        t0_tail = self._get_turn0_tail(d_sess)
        self._rpc_prefill(SLOT_TURN0_ANCHOR, t0_tail + self.im_end_nl)

        self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_FOLDED_ANCHOR)
        self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_LIVE)
        pending_ids: List[int] = []
        pending_vis_embs: List[torch.Tensor] = []
        pending_grids: List[Tuple[int, int, int]] = []

        def _flush_rb() -> None:
            nonlocal pending_ids, pending_vis_embs, pending_grids
            if not pending_ids:
                return
            v_emb = torch.cat(pending_vis_embs, dim=0) if pending_vis_embs else None
            self._rpc_prefill(SLOT_LIVE, pending_ids, vis_embeds=v_emb, grids=pending_grids)
            pending_ids = []
            pending_vis_embs = []
            pending_grids = []

        for item in d_sess.history_items:
            if item.kind == "asst" and item.asst_full_ids:
                if item.asst_includes_hdr:
                    pending_ids.extend(item.asst_full_ids)
                else:
                    pending_ids.extend(self.asst_empty_think_hdr + item.asst_full_ids)
            elif item.kind == "tool_image":
                if item.image_collapsed:
                    pending_ids.extend(self.tr_collapsed)
                else:
                    assert item.image_grid_thw is not None
                    tr_pref = list(getattr(item, "_tr_prefix_ids", None) or [])
                    tr_suf = list(getattr(item, "_tr_suffix_ids", None) or [])
                    pending_ids.extend(
                        self.tr_open
                        + tr_pref
                        + self._vision_span_ids(item.image_grid_thw, is_user_turn0=False)
                        + tr_suf
                        + self.tr_close
                    )
                    c_emb = getattr(item, "_cached_vis_emb", None)
                    if c_emb is None:
                        assert item.image_patches is not None
                        c_emb, _ = self._encode_patches_vit([item.image_patches], [item.image_grid_thw])
                        setattr(item, "_cached_vis_emb", c_emb)
                    pending_vis_embs.append(c_emb)
                    pending_grids.append(item.image_grid_thw)
            elif item.kind == "tool_text" and item.text_ids:
                pending_ids.extend(item.text_ids)
            elif item.kind == "mid_user_audio" and item.audio_a_feats is not None:
                _flush_rb()
                c_m = min(int(item.audio_n_chunks), int(item.audio_a_feats[0][0].shape[0]))
                u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)
                self._rpc_prefill(SLOT_LIVE, u_hdr)
                if c_m > 0:
                    a_src_m = torch.arange(0, c_m, device=self.device, dtype=torch.long)
                    self._rpc_prefill_fast_chunked(
                        SLOT_LIVE,
                        [SLOT_NEUTRAL] * c_m,
                        a_station_feats=item.audio_a_feats,
                        a_src_1d=a_src_m,
                    )
                self._rpc_prefill(SLOT_LIVE, u_tail)
        _flush_rb()
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _rollback_unexecuted_gui_step(self, d_sess: DuplexGUISessionTP2, target_step: int) -> bool:
        """Roll back an unexecuted in-flight GUI step OR preempted mid-sentence hesitation voice fragment `target_step`
        (`target_step > 1`), restoring `SLOT_LIVE` (KV + GDN + MTP) and `history_items` via a GDN snapshot."""
        if (
            target_step <= 1
            or not d_sess.turn0_ready
            or d_sess.step_count != target_step
            or len(d_sess.history_items) < 2
            or d_sess.history_items[-1].kind != "asst"
        ):
            return False

        setattr(d_sess, "_pending_commit_seq", None)
        setattr(d_sess, "_slot_live_dirty_for_step", -1)
        setattr(d_sess, "_prefolded_slot", None)
        discarded_asst = d_sess.history_items.pop()
        had_voice_turn = bool(getattr(discarded_asst, "_had_voice_turn", False))
        added_tool_img = bool(getattr(discarded_asst, "_added_tool_image", True))
        setattr(d_sess, "_last_cu_action_desc", getattr(discarded_asst, "_prev_cu_action_desc", ""))
        setattr(d_sess, "_last_screen_u8", getattr(discarded_asst, "_prev_screen_u8", None))
        setattr(
            d_sess,
            "_has_unfinished_gui_task",
            bool(getattr(discarded_asst, "_prev_has_unfinished_gui", True)),
        )
        setattr(
            d_sess,
            "_last_tool_was_reply",
            bool(getattr(discarded_asst, "_prev_last_tool_was_reply", False)),
        )
        setattr(
            d_sess,
            "_last_reply_continue",
            bool(getattr(discarded_asst, "_prev_last_reply_continue", False)),
        )

        if had_voice_turn and d_sess.history_items and d_sess.history_items[-1].kind == "mid_user_audio":
            d_sess.history_items.pop()
            d_sess.user_turn_count = int(
                getattr(discarded_asst, "_prev_user_turn_count", max(1, d_sess.user_turn_count - 1))
            )
            restored_thinks: Optional[List[Tuple[HistoryStepItem, List[int]]]] = getattr(
                discarded_asst, "_stripped_prior_thinks", None
            )
            if restored_thinks:
                for prev_it, prev_full_ids in restored_thinks:
                    prev_it.asst_full_ids = list(prev_full_ids)
                    prev_it.asst_includes_hdr = True
                setattr(d_sess, "_folded_anchor_idx", 0)
                setattr(d_sess, "_live_snap_for_step", -1)

        if added_tool_img and d_sess.history_items and d_sess.history_items[-1].kind == "tool_image":
            discarded_img = d_sess.history_items.pop()
            if not discarded_img.image_collapsed:
                d_sess.active_uncollapsed_tool_images = max(0, d_sess.active_uncollapsed_tool_images - 1)

        d_sess.step_count = max(1, d_sess.step_count - 1)
        if int(getattr(d_sess, "_folded_anchor_idx", 0)) > len(d_sess.history_items):
            setattr(d_sess, "_folded_anchor_idx", 0)

        with self._hear_lock:
            hs_map: Dict[str, Dict[str, Any]] = getattr(d_sess, "_hear_streams", {})
            for hs_v in hs_map.values():
                hs_v["slot_live_initialized"] = False
                hs_v["committed_chunks"] = 0
            hs_single = getattr(d_sess, "_hear_stream", None)
            if isinstance(hs_single, dict):
                hs_single["slot_live_initialized"] = False
                hs_single["committed_chunks"] = 0

        if int(getattr(d_sess, "_live_snap_for_step", -1)) == target_step:
            setattr(d_sess, "_live_snap_for_step", -1)
            if self._rpc_restore_live_recurrent():
                torch.cuda.synchronize(self.device)
                return True

        anchor_idx = int(getattr(d_sess, "_folded_anchor_idx", 0))
        if anchor_idx < 0 or anchor_idx > len(d_sess.history_items):
            anchor_idx = 0
            setattr(d_sess, "_folded_anchor_idx", 0)
        base_slot = SLOT_FOLDED_ANCHOR if anchor_idx > 0 else SLOT_TURN0_ANCHOR
        self._rpc_clone_slot(base_slot, SLOT_LIVE)
        pending_ids: List[int] = []
        pending_vis_embs: List[torch.Tensor] = []
        pending_grids: List[Tuple[int, int, int]] = []

        def _flush_rb2() -> None:
            nonlocal pending_ids, pending_vis_embs, pending_grids
            if not pending_ids:
                return
            v_emb = torch.cat(pending_vis_embs, dim=0) if pending_vis_embs else None
            self._rpc_prefill(SLOT_LIVE, pending_ids, vis_embeds=v_emb, grids=pending_grids)
            pending_ids = []
            pending_vis_embs = []
            pending_grids = []

        for item in d_sess.history_items[anchor_idx:]:
            if item.kind == "asst" and item.asst_full_ids:
                if item.asst_includes_hdr:
                    pending_ids.extend(item.asst_full_ids)
                else:
                    pending_ids.extend(self.asst_empty_think_hdr + item.asst_full_ids)
            elif item.kind == "tool_image":
                if item.image_collapsed:
                    pending_ids.extend(self.tr_collapsed)
                else:
                    assert item.image_grid_thw is not None
                    tr_pref = list(getattr(item, "_tr_prefix_ids", None) or [])
                    tr_suf = list(getattr(item, "_tr_suffix_ids", None) or [])
                    pending_ids.extend(
                        self.tr_open
                        + tr_pref
                        + self._vision_span_ids(item.image_grid_thw, is_user_turn0=False)
                        + tr_suf
                        + self.tr_close
                    )
                    c_emb = getattr(item, "_cached_vis_emb", None)
                    if c_emb is None:
                        assert item.image_patches is not None
                        c_emb, _ = self._encode_patches_vit([item.image_patches], [item.image_grid_thw])
                        setattr(item, "_cached_vis_emb", c_emb)
                    pending_vis_embs.append(c_emb)
                    pending_grids.append(item.image_grid_thw)
            elif item.kind == "tool_text" and item.text_ids:
                pending_ids.extend(item.text_ids)
            elif item.kind == "mid_user_audio" and item.audio_a_feats is not None:
                _flush_rb2()
                c_m = min(int(item.audio_n_chunks), int(item.audio_a_feats[0][0].shape[0]))
                u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)
                self._rpc_prefill(SLOT_LIVE, u_hdr)
                if c_m > 0:
                    a_src_m = torch.arange(0, c_m, device=self.device, dtype=torch.long)
                    self._rpc_prefill_fast_chunked(
                        SLOT_LIVE,
                        [SLOT_NEUTRAL] * c_m,
                        a_station_feats=item.audio_a_feats,
                        a_src_1d=a_src_m,
                    )
                self._rpc_prefill(SLOT_LIVE, u_tail)
        _flush_rb2()
        torch.cuda.synchronize(self.device)
        return True

    @torch.no_grad()
    def update_session_config(
        self,
        *,
        session_id: Optional[str] = None,
        temperature: Optional[float] = None,
        thinking_mode: Optional[str] = None,
        thinking_effort: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        enable_reply_tool: Optional[bool] = None,
        disable_wait_tool: Optional[bool] = None,
        enable_audio_cap: Optional[bool] = None,
        lang: Optional[str] = None,
        image_max: Optional[int] = None,
        fold_size: Optional[int] = None,
        compress_threshold_ratio: Optional[float] = None,
        keep_recent_tool_rounds: Optional[int] = None,
        hot_harness_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hot_res: Optional[Dict[str, Any]] = None
        if hot_harness_override is not None:
            hot_res = self.reload_hot_prompts_and_policy(runtime_override=hot_harness_override)
        else:
            hot_res = self.maybe_auto_hot_reload_from_disk()
        d_sess = self.active_session
        if d_sess is None or (session_id and d_sess.session_id != session_id):
            d_sess = self.create_session(
                session_id=session_id,
                enable_reply_tool=bool(enable_reply_tool),
                disable_wait_tool=bool(disable_wait_tool),
            )
        sys_changed = bool(hot_res and hot_res.get("slots_reprefilled"))
        if disable_wait_tool is not None:
            new_dw = bool(disable_wait_tool)
            if new_dw != d_sess.disable_wait_tool:
                d_sess.disable_wait_tool = new_dw
                sys_changed = True
        if enable_reply_tool is not None:
            new_rep = bool(enable_reply_tool)
            if new_rep != d_sess.enable_reply_tool:
                d_sess.enable_reply_tool = new_rep
                sys_changed = True
        if thinking_mode is not None or thinking_effort is not None or thinking_budget is not None:
            nm, ne, nb = self._normalize_thinking_config(
                thinking_mode,
                thinking_effort,
                thinking_budget,
                cur_mode=d_sess.thinking_mode,
                cur_effort=d_sess.thinking_effort,
                cur_budget=d_sess.thinking_budget,
            )
            d_sess.thinking_mode = nm
            d_sess.thinking_effort = ne
            d_sess.thinking_budget = nb
        if enable_audio_cap is not None and bool(enable_audio_cap) != bool(
            getattr(d_sess, "enable_audio_cap", False)
        ):
            d_sess.enable_audio_cap = bool(enable_audio_cap)
            sys_changed = True
        if lang is not None and str(lang):
            d_sess.lang = str(lang)
        if self._ensure_sys_slots_for_wait_mode(
            d_sess.disable_wait_tool,
            thinking_mode=d_sess.thinking_mode,
            thinking_effort=d_sess.thinking_effort,
            enable_audio_cap=bool(getattr(d_sess, "enable_audio_cap", False)),
            lang=str(getattr(d_sess, "lang", "zh")),
        ):
            sys_changed = True
        if sys_changed:
            self._rebuild_slots_on_sys_toggle(d_sess)
        if temperature is not None:
            d_sess.temperature = max(0.0, min(2.0, float(temperature)))
        if image_max is not None:
            new_imax = max(4, min(64, int(image_max)))
            if new_imax != d_sess.image_max:
                d_sess.image_max = new_imax
                setattr(d_sess, "_prefolded_slot", None)
        if fold_size is not None:
            new_fsize = max(1, min(64, int(fold_size)))
            if new_fsize != d_sess.fold_size:
                d_sess.fold_size = new_fsize
                setattr(d_sess, "_prefolded_slot", None)
        if compress_threshold_ratio is not None:
            d_sess.compress_threshold_ratio = max(0.01, min(0.98, float(compress_threshold_ratio)))
        if keep_recent_tool_rounds is not None:
            d_sess.keep_recent_tool_rounds = max(1, min(100, int(keep_recent_tool_rounds)))
        out = {"session_id": d_sess.session_id, "status": "updated"}
        out.update(self._context_telemetry(d_sess))
        return out

    @torch.no_grad()
    def apply_hot_reload_live(
        self,
        *,
        runtime_override: Optional[Dict[str, Any]] = None,
        clear_runtime_override: bool = False,
        force: bool = True,
    ) -> Dict[str, Any]:

        res = self.reload_hot_prompts_and_policy(
            runtime_override=runtime_override,
            clear_runtime_override=clear_runtime_override,
            force=force,
        )
        d_sess = self.active_session
        if d_sess is not None and res.get("slots_reprefilled"):
            self._rebuild_slots_on_sys_toggle(d_sess)
        if d_sess is not None:
            res["active_session_id"] = d_sess.session_id
            res.update(self._context_telemetry(d_sess))
        return res

    @torch.no_grad()
    def _ensure_turn0_folded_cache_slot(self, d_sess: DuplexGUISessionTP2) -> bool:
        """Pre-compute `(System + Turn-0 Collapsed Screenshot + Turn-0 User Audio)` into spare Arena Slot 6
        so `_maybe_rule_compress_over_threshold` swaps Turn-0 in O(1) via a slot clone."""
        if getattr(d_sess, "_turn0_folded_slot6_ready", False):
            return True
        t0_aud: Optional[Tuple[Any, int]] = getattr(d_sess, "_turn0_audio", None)
        if t0_aud is None or len(getattr(self.engine, "arena_meta", [])) <= 6:
            return False
        af0, c0 = t0_aud
        sys_slot, _ = self._get_sys_slot_and_len(d_sess)
        self._rpc_clone_slot(sys_slot, 6)
        t0_collapsed_img = self._tok_dt("This screenshot has been collapsed.\n")
        t0_head = list(self.im_start_user) + list(t0_collapsed_img) + list(self.u_prompt_head)
        t0_tail_blk = list(self._get_turn0_tail(d_sess)) + list(self.im_end_nl)
        if c0 > 0:
            c0_act = min(int(c0), int(af0[0][0].shape[0]))
            t0_all_ids = t0_head + ([SLOT_NEUTRAL] * c0_act) + t0_tail_blk
            a_src0 = torch.tensor(
                ([-1] * len(t0_head)) + list(range(c0_act)) + ([-1] * len(t0_tail_blk)),
                device=self.device,
                dtype=torch.long,
            )
            self._rpc_prefill(6, t0_all_ids, a_station_feats=af0, a_src_1d=a_src0)
        else:
            self._rpc_prefill(6, t0_head + t0_tail_blk)
        setattr(d_sess, "_turn0_folded_slot6_ready", True)
        return True

    @torch.no_grad()
    def _maybe_rule_compress_over_threshold(
        self, d_sess: DuplexGUISessionTP2, *, reserve_tokens: int = 160, force: bool = False
    ) -> bool:
        """Rule-based context compression when `context > 80%` (`compress_threshold_ratio * max_seq_len`):
        1. Visual fold (`直接进行视觉fold`): collapse Turn-0 screenshot + all older tool screenshots (keeping only the latest active screenshot);
        2. Keep ONLY the most recent 20 tool-call rounds (`keep_recent_tool_rounds=20`) + ALL user inputs (`Turn-0` + all `mid_user_audio`) + `System Prompt`!"""
        if not d_sess.turn0_ready:
            return False
        cur_len = int(self.engine.arena_meta[SLOT_LIVE].computed_len)
        thresh_tokens = int(float(d_sess.compress_threshold_ratio) * float(self.engine.max_seq_len))
        if (not force) and (cur_len + reserve_tokens) <= thresh_tokens:
            return False

        setattr(d_sess, "_prefolded_slot", None)
        setattr(d_sess, "_folded_anchor_idx", 0)

        t0_aud: Optional[Tuple[Any, int]] = getattr(d_sess, "_turn0_audio", None)
        if t0_aud is not None and not getattr(d_sess, "_turn0_img_folded", False):
            if self._ensure_turn0_folded_cache_slot(d_sess):
                self._rpc_clone_slot(6, SLOT_TURN0_ANCHOR)
            else:
                af0, c0 = t0_aud
                sys_slot, _ = self._get_sys_slot_and_len(d_sess)
                self._rpc_clone_slot(sys_slot, SLOT_TURN0_ANCHOR)
                t0_collapsed_img = self._tok_dt("This screenshot has been collapsed.\n")
                t0_head = list(self.im_start_user) + list(t0_collapsed_img) + list(self.u_prompt_head)
                t0_tail_blk = list(self._get_turn0_tail(d_sess)) + list(self.im_end_nl)
                if c0 > 0:
                    c0_act = min(int(c0), int(af0[0][0].shape[0]))
                    t0_all_ids = t0_head + ([SLOT_NEUTRAL] * c0_act) + t0_tail_blk
                    a_src0 = torch.tensor(
                        ([-1] * len(t0_head)) + list(range(c0_act)) + ([-1] * len(t0_tail_blk)),
                        device=self.device,
                        dtype=torch.long,
                    )
                    self._rpc_prefill(SLOT_TURN0_ANCHOR, t0_all_ids, a_station_feats=af0, a_src_1d=a_src0)
                else:
                    self._rpc_prefill(SLOT_TURN0_ANCHOR, t0_head + t0_tail_blk)
            setattr(d_sess, "_turn0_img_folded", True)
            d_sess.total_folded_images += 1

        #    - `("tool_round", [asst_item, optional_tool_resp])` -> keep ONLY the last `keep_recent_tool_rounds` (default 20)!
        #    - `("trailing_obs", [tool_image_or_text])` -> current step's live observation before `asst` decode -> ALWAYS kept!
        entries: List[Tuple[str, List[HistoryStepItem]]] = []
        items = d_sess.history_items
        idx = 0
        n_items = len(items)
        while idx < n_items:
            it = items[idx]
            if it.kind == "mid_user_audio":
                entries.append(("user", [it]))
                idx += 1
            elif it.kind == "asst":
                grp = [it]
                if (idx + 1) < n_items and items[idx + 1].kind in ("tool_image", "tool_text"):
                    grp.append(items[idx + 1])
                    idx += 2
                else:
                    idx += 1
                entries.append(("tool_round", grp))
            else:
                entries.append(("trailing_obs", [it]))
                idx += 1

        round_indices = [ei for ei, (ek, _) in enumerate(entries) if ek == "tool_round"]
        keep_k = int(d_sess.keep_recent_tool_rounds)
        drop_round_set = set(round_indices[:-keep_k]) if len(round_indices) > keep_k else set()

        new_history: List[HistoryStepItem] = []
        for ei, (_, grp) in enumerate(entries):
            if ei in drop_round_set:
                for dropped_it in grp:
                    if dropped_it.kind == "tool_image":
                        setattr(dropped_it, "_cached_vis_emb", None)
                        dropped_it.image_patches = None
                continue
            new_history.extend(grp)

        uncollapsed_retained = [
            it for it in new_history if it.kind == "tool_image" and not it.image_collapsed
        ]
        if len(uncollapsed_retained) > 1:
            for fit in uncollapsed_retained[:-1]:
                fit.image_collapsed = True
                fit.image_patches = None
                setattr(fit, "_cached_vis_emb", None)
                d_sess.total_folded_images += 1

        d_sess.history_items = new_history
        d_sess.active_uncollapsed_tool_images = sum(
            1 for it in d_sess.history_items if it.kind == "tool_image" and not it.image_collapsed
        )

        # (`SLOT_FOLDED_ANCHOR` is updated asynchronously after sending the HTTP response via `flush_pending_session_commit`!)
        self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_LIVE)
        self._prefill_history_slice_packed(d_sess, SLOT_LIVE, d_sess.history_items)
        d_sess.total_rule_compressions += 1
        return True

    @torch.no_grad()
    def _strip_prior_asst_thinks_before_new_user_turn(
        self, d_sess: DuplexGUISessionTP2
    ) -> List[Tuple[HistoryStepItem, List[int]]]:
        """Match official `Qwen4ChatEncoder.normalize_messages` (`encoding_qwen4.py:249-251`):
        when a new user turn arrives, strip `<think>...</think>` (`reasoning_content`) from all assistant turns
        prior to `last_user` while keeping active-turn `<think>` blocks intact across image folds."""
        to_strip: List[Tuple[int, HistoryStepItem]] = [
            (idx, it)
            for idx, it in enumerate(d_sess.history_items)
            if it.kind == "asst" and it.asst_includes_hdr and it.asst_body_ids is not None
        ]
        if not to_strip:
            return []

        stripped_records: List[Tuple[HistoryStepItem, List[int]]] = []
        min_idx = to_strip[0][0]
        for _, it in to_strip:
            stripped_records.append((it, list(it.asst_full_ids or [])))
            it.asst_full_ids = list(it.asst_body_ids)  # type: ignore[arg-type]
            it.asst_includes_hdr = False

        setattr(d_sess, "_prefolded_slot", None)
        anchor_idx = int(getattr(d_sess, "_folded_anchor_idx", 0))
        if anchor_idx < 0 or anchor_idx > len(d_sess.history_items) or anchor_idx > min_idx:
            anchor_idx = 0
            setattr(d_sess, "_folded_anchor_idx", 0)
            self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_FOLDED_ANCHOR)

        base_slot = SLOT_FOLDED_ANCHOR if anchor_idx > 0 else SLOT_TURN0_ANCHOR
        self._rpc_clone_slot(base_slot, SLOT_LIVE)
        self._prefill_history_slice_packed(d_sess, SLOT_LIVE, d_sess.history_items[anchor_idx:])
        return stripped_records

    def _ensure_committed(self, d_sess: DuplexGUISessionTP2) -> None:
        pend: Optional[List[int]] = getattr(d_sess, "_pending_commit_seq", None)
        if pend:
            setattr(d_sess, "_pending_commit_seq", None)
            self._rpc_prefill(SLOT_LIVE, pend)
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _advance_folded_anchor_if_possible(self, d_sess: DuplexGUISessionTP2) -> None:
        """Advance `SLOT_FOLDED_ANCHOR` across newly collapsed prefix items in `O(1)` (~11ms for 16 collapsed text steps)
        so visual folding NEVER replays from Turn 0 even at 200+ steps!"""
        if not d_sess.turn0_ready:
            return
        first_uncol = len(d_sess.history_items)
        for idx_i, it_i in enumerate(d_sess.history_items):
            if it_i.kind == "tool_image" and not it_i.image_collapsed:
                first_uncol = idx_i
                break
        anchor_idx = int(getattr(d_sess, "_folded_anchor_idx", 0))
        if anchor_idx < 0 or anchor_idx > first_uncol:
            anchor_idx = 0
            self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_FOLDED_ANCHOR)
            setattr(d_sess, "_folded_anchor_idx", 0)
        if first_uncol <= anchor_idx:
            return
        if anchor_idx == 0:
            self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_FOLDED_ANCHOR)

        pending_ids: List[int] = []
        for item in d_sess.history_items[anchor_idx:first_uncol]:
            if item.kind == "asst" and item.asst_full_ids:
                if item.asst_includes_hdr:
                    pending_ids.extend(item.asst_full_ids)
                else:
                    pending_ids.extend(self.asst_empty_think_hdr + item.asst_full_ids)
            elif item.kind == "tool_image":
                assert item.image_collapsed
                pending_ids.extend(self.tr_collapsed)
            elif item.kind == "tool_text" and item.text_ids:
                pending_ids.extend(item.text_ids)
            elif item.kind == "mid_user_audio" and item.audio_a_feats is not None:
                if pending_ids:
                    self._rpc_prefill(SLOT_FOLDED_ANCHOR, pending_ids)
                    pending_ids = []
                c_m = min(int(item.audio_n_chunks), int(item.audio_a_feats[0][0].shape[0]))
                u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)
                m_ids = u_hdr + ([SLOT_NEUTRAL] * c_m) + u_tail
                a_src = torch.tensor(
                    [-1] * len(u_hdr) + list(range(c_m)) + [-1] * len(u_tail),
                    device=self.device,
                    dtype=torch.long,
                )
                self._rpc_prefill(
                    SLOT_FOLDED_ANCHOR, m_ids, a_station_feats=item.audio_a_feats, a_src_1d=a_src
                )
        if pending_ids:
            self._rpc_prefill(SLOT_FOLDED_ANCHOR, pending_ids)
        setattr(d_sess, "_folded_anchor_idx", first_uncol)

    @torch.no_grad()
    def _prepare_background_prefold_if_needed(self, d_sess: DuplexGUISessionTP2) -> None:
        """When the NEXT screenshot will trigger folding (`1 + active + 1 > image_max`), pre-compute the folded
        prefix into `SLOT_PRE_SCREEN` starting from `SLOT_FOLDED_ANCHOR` in O(1) (~70ms instead of 3.4s)!"""
        if not d_sess.turn0_ready:
            return
        if (1 + d_sess.active_uncollapsed_tool_images + 1) <= d_sess.image_max:
            return
        pf_existing: Optional[Dict[str, Any]] = getattr(d_sess, "_prefolded_slot", None)
        if pf_existing is not None and pf_existing.get("base_step_count") == d_sess.step_count:
            return
        self._advance_folded_anchor_if_possible(d_sess)
        uncollapsed_now = [
            it for it in d_sess.history_items if it.kind == "tool_image" and not it.image_collapsed
        ]
        if len(uncollapsed_now) < 2:
            return
        cands = uncollapsed_now[:-1]
        to_fold = cands[: d_sess.fold_size]
        if not to_fold:
            return
        fold_id_set = {id(it) for it in to_fold}

        anchor_idx = int(getattr(d_sess, "_folded_anchor_idx", 0))
        if anchor_idx < 0 or anchor_idx > len(d_sess.history_items):
            anchor_idx = 0
            setattr(d_sess, "_folded_anchor_idx", 0)
        base_slot = SLOT_FOLDED_ANCHOR if anchor_idx > 0 else SLOT_TURN0_ANCHOR
        self._rpc_clone_slot(base_slot, SLOT_PRE_SCREEN)
        self._prefill_history_slice_packed(
            d_sess, SLOT_PRE_SCREEN, d_sess.history_items[anchor_idx:], fold_id_set=fold_id_set
        )
        torch.cuda.synchronize(self.device)
        setattr(
            d_sess,
            "_prefolded_slot",
            {
                "base_step_count": d_sess.step_count,
                "to_fold": to_fold,
            },
        )

    @torch.no_grad()
    def flush_pending_session_commit(self, session_id: str) -> None:
        d_sess = self.active_session
        if d_sess is not None and d_sess.session_id == session_id:
            self._ensure_committed(d_sess)
            if (
                d_sess.turn0_ready
                and (not getattr(d_sess, "_turn0_img_folded", False))
                and d_sess.step_count >= 6
            ):
                self._ensure_turn0_folded_cache_slot(d_sess)
            self._advance_folded_anchor_if_possible(d_sess)
            self._prepare_background_prefold_if_needed(d_sess)

    @torch.no_grad()
    def pre_encode_screen_while_listening(
        self,
        session_id: str,
        screenshot: Any,
    ) -> float:
        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            d_sess = self.create_session(session_id=session_id)
        im = decode_pil_image(screenshot)
        d_sess.screen_w, d_sess.screen_h = im.size

        t0 = time.perf_counter()
        vis_emb, g_thw, u8_0 = pil_to_qwen_vit_embeds_and_u8_720p_fast(self.vit, im, self.device)
        setattr(d_sess, "_turn0_vis", (vis_emb, g_thw))
        setattr(d_sess, "_pre_turn0_u8", u8_0)
        sys_slot, _ = self._get_sys_slot_and_len(d_sess)
        self._rpc_clone_slot(sys_slot, SLOT_PRE_SCREEN)
        chunk_ids = (
            self.im_start_user + self._vision_span_ids(g_thw, is_user_turn0=True) + self.u_prompt_head
        )
        self._rpc_prefill(SLOT_PRE_SCREEN, chunk_ids, vis_embeds=vis_emb, grids=[g_thw])
        torch.cuda.synchronize(self.device)
        d_sess.has_pre_screen = True
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def pre_encode_screen_any_turn(
        self,
        *,
        session_id: str,
        screenshot: Any,
        frame_id: str = "",
    ) -> Dict[str, Any]:
        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            d_sess = self.create_session(session_id=session_id)
        self._ensure_committed(d_sess)
        if d_sess.turn0_ready:
            self._restore_clean_slot_live_if_prestream_dirty(d_sess)

        t0 = time.perf_counter()
        if not d_sess.turn0_ready:
            setattr(d_sess, "_prefolded_slot", None)
            ms = self.pre_encode_screen_while_listening(session_id, screenshot)
            setattr(d_sess, "_pre_turn0_frame_id", frame_id)
            return {
                "session_id": session_id,
                "turn_mode": "turn0",
                "frame_id": frame_id,
                "pre_encode_ms": round(ms, 1),
            }

        im = decode_pil_image(screenshot)
        d_sess.screen_w, d_sess.screen_h = im.size
        vis_emb, g_thw, u8_mid = pil_to_qwen_vit_embeds_and_u8_720p_fast(self.vit, im, self.device)

        will_fold = (1 + d_sess.active_uncollapsed_tool_images + 1) > d_sess.image_max
        in_slot = False
        prefolded_to_fold: Optional[List[HistoryStepItem]] = None
        tr_pref_mid: List[int] = []
        if getattr(d_sess, "_last_tool_was_reply", False):
            if getattr(d_sess, "_last_autonomous_nudge", False):
                tr_pref_mid = list(self.tr_autonomous_nudge_prefix)
            else:
                tr_pref_mid = (
                    list(self.tr_reply_continue_prefix)
                    if getattr(d_sess, "_last_reply_continue", False)
                    else list(self.tr_reply_done_prefix)
                )
        tr_suf_mid, tr_suf_txt_mid = self._build_unchanged_screen_suffix(d_sess, u8_mid)
        tr_blk = (
            self.tr_open
            + tr_pref_mid
            + self._vision_span_ids(g_thw, is_user_turn0=False)
            + tr_suf_mid
            + self.tr_close
        )
        if not will_fold:
            setattr(d_sess, "_prefolded_slot", None)
            self._rpc_clone_slot(SLOT_LIVE, SLOT_PRE_SCREEN)
            self._rpc_prefill(SLOT_PRE_SCREEN, tr_blk, vis_embeds=vis_emb, grids=[g_thw])
            in_slot = True
        else:
            pf_cur: Optional[Dict[str, Any]] = getattr(d_sess, "_prefolded_slot", None)
            if pf_cur is None or pf_cur.get("base_step_count") != d_sess.step_count:
                setattr(d_sess, "_prefolded_slot", None)
                self._prepare_background_prefold_if_needed(d_sess)
                pf_cur = getattr(d_sess, "_prefolded_slot", None)
            if pf_cur is not None and pf_cur.get("base_step_count") == d_sess.step_count:
                prefolded_to_fold = list(pf_cur["to_fold"])
                setattr(d_sess, "_prefolded_slot", None)
                self._rpc_prefill(SLOT_PRE_SCREEN, tr_blk, vis_embeds=vis_emb, grids=[g_thw])
                in_slot = True
        torch.cuda.synchronize(self.device)
        mid_bundle_obj = {
            "frame_id": frame_id,
            "base_step_count": d_sess.step_count,
            "p_np": None,
            "g_thw": g_thw,
            "vis_emb": vis_emb,
            "u8": u8_mid,
            "tr_prefix_ids": tr_pref_mid,
            "tr_suffix_ids": tr_suf_mid,
            "tr_suffix_text": tr_suf_txt_mid,
            "in_pre_screen_slot": in_slot,
            "prefolded_to_fold": prefolded_to_fold,
        }
        setattr(d_sess, "_pre_mid_bundle", mid_bundle_obj)
        setattr(d_sess, "_last_mid_bundle_backup", mid_bundle_obj)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "session_id": session_id,
            "turn_mode": "mid",
            "frame_id": frame_id,
            "pre_encode_ms": round(ms, 1),
            "vit_grid_wh": [int(g_thw[2]) * 16, int(g_thw[1]) * 16],
        }

    def _get_or_create_hear_stream(
        self, d_sess: DuplexGUISessionTP2, stream_id: str, lang: str
    ) -> Dict[str, Any]:
        hs_map: Dict[str, Dict[str, Any]] = getattr(d_sess, "_hear_streams", None)
        if hs_map is None:
            hs_map = {}
            setattr(d_sess, "_hear_streams", hs_map)
        hs = hs_map.get(stream_id)
        if hs is None:
            hs = self._new_hear_stream_state(stream_id, lang)
            hs_map[stream_id] = hs
            while len(hs_map) > 6:
                oldest_k = next(iter(hs_map))
                if oldest_k == stream_id:
                    break
                hs_map.pop(oldest_k, None)
        setattr(d_sess, "_hear_stream", hs)
        return hs

    def _peek_hear_stream(self, d_sess: DuplexGUISessionTP2, stream_id: str) -> Optional[Dict[str, Any]]:
        if not stream_id:
            return None
        hs_map: Optional[Dict[str, Dict[str, Any]]] = getattr(d_sess, "_hear_streams", None)
        if hs_map and stream_id in hs_map:
            return hs_map[stream_id]
        hs = getattr(d_sess, "_hear_stream", None)
        if hs is not None and hs.get("stream_id") == stream_id:
            return hs
        return None

    def _pop_hear_stream(self, d_sess: DuplexGUISessionTP2, stream_id: str) -> None:
        hs_map: Optional[Dict[str, Dict[str, Any]]] = getattr(d_sess, "_hear_streams", None)
        if hs_map and stream_id:
            hs_map.pop(stream_id, None)
        hs = getattr(d_sess, "_hear_stream", None)
        if hs is not None and (not stream_id or hs.get("stream_id") == stream_id):
            setattr(d_sess, "_hear_stream", None)

    @torch.no_grad()
    def _advance_omni_hearing_hear_stream(
        self,
        w_cur: np.ndarray,
        target_c: int,
        hs: Dict[str, Any],
        *,
        run_bridges: bool = True,
        min_needed_chunk: int = 0,
    ) -> Dict[str, Any]:
        """Incremental KV-cached `Qwen3-Omni 0.65B AuT (+ 24L FP8 Thinker) + CAM++ -> 16-St ElasticXKV` streaming advance.
        Pre-computes completed chunks on `hearing_device` (`dev1`) while the user speaks, leaving ONLY `1..2` tail chunks
        (`<15 ms` total!) at EOT."""
        target_c = max(1, int(target_c))
        cached_omni = hs.get("omni_cached_out")
        if (
            run_bridges
            and cached_omni is not None
            and int(cached_omni.get("n_chunks", -1)) == target_c
            and int(cached_omni.get("slice_offset", 0)) <= max(0, int(min_needed_chunk))
        ):
            return cached_omni

        h_dev = getattr(self, "hearing_device", self.device)
        aut_st = hs.get("omni_aut_state")
        prev_c = (
            int(aut_st["chunks"])
            if (aut_st is not None and int(aut_st.get("chunks", 0)) <= target_c)
            else 0
        )
        if prev_c == 0:
            aut_st = None
            hs["omni_th_state"] = None

        with torch.cuda.device(h_dev):
            aut_out_3f, aut_16_taps, aut_st = self.q3_aut.advance_streaming_causal_kv(
                w_cur, target_c, self.q3_mel_fe, state=aut_st
            )
            hs["omni_aut_state"] = aut_st
            if self.q3_thinker24 is not None:
                th_st = hs.get("omni_th_state")
                prev_th_c = (
                    int(th_st["chunks"])
                    if (th_st is not None and int(th_st.get("chunks", 0)) <= target_c)
                    else 0
                )
                if prev_th_c == 0:
                    th_st = None
                if target_c > prev_th_c:
                    new_aut_slice = aut_out_3f[prev_th_c:target_c].contiguous()
                    th_16_taps, th_st = self.q3_thinker24.advance_streaming_kv(new_aut_slice, state=th_st)
                    hs["omni_th_state"] = th_st
                else:
                    th_16_taps = th_st.get("_cat_taps")
                    if th_16_taps is None:
                        th_16_taps = [torch.cat(tl, dim=0) for tl in th_st["taps_chunks"]]
                        th_st["_cat_taps"] = th_16_taps
                if th_st is not None:
                    th_st["_cat_taps"] = th_16_taps
            else:
                th_16_taps = None

        cam_pre = self._extract_cam_incremental(w_cur, target_c, hs.get("cam_pre"))
        hs["cam_pre"] = cam_pre
        if not run_bridges:
            return {"n_chunks": target_c, "cam_chunks": cam_pre[:target_c]}

        _xkv_adps = getattr(self.bridges, "xkv_adapters", None)
        _xkv_win = (
            int(getattr(_xkv_adps[0], "window_chunks", 34)) if (_xkv_adps and len(_xkv_adps) > 0) else 34
        )
        s_off = (
            0
            if _xkv_win <= 0
            else (max(0, int(min_needed_chunk) - 48) if int(min_needed_chunk) > 48 else 0)
        )
        prev_full = hs.get("omni_full_feats")
        prev_full_len = (
            int(prev_full[0][0].shape[0]) if (prev_full is not None and len(prev_full) > 0) else 0
        )
        if s_off > prev_full_len:
            s_off = prev_full_len
        s_len = target_c - s_off
        cam_chunks = cam_pre[s_off:target_c].to(self.device)
        aut_3f_d0 = aut_out_3f[s_off:target_c].to(self.device, non_blocking=True)
        aut_taps_d0 = [t[s_off:target_c].to(self.device, non_blocking=True) for t in aut_16_taps]
        th_taps_d0 = (
            [t[s_off:target_c].to(self.device, non_blocking=True) for t in th_16_taps]
            if th_16_taps is not None
            else None
        )

        a_station_feats, dup_out = self.bridges.build_station_feats_and_duplex(  # type: ignore[operator]
            aut_out_3f=aut_3f_d0,
            aut_16_taps=aut_taps_d0,
            thinker_16_taps=th_taps_d0,
            cam_chunks=cam_chunks,
            chunk_counts=[s_len],
            grad_ckpt=False,
            start_pos_offset=s_off,
        )
        if s_off == 0 or prev_full is None:
            full_a_feats = a_station_feats
        else:
            from qwen4_model import AudioStationFeatsList

            pref_slice = AudioStationFeatsList(
                [(t0[:s_off], t1[:s_off], t2[:s_off], t3[:s_off]) for (t0, t1, t2, t3) in prev_full]
            )
            prev_bp = getattr(prev_full, "ac_bypass", None)
            if prev_bp is not None and prev_bp.numel() > 0:
                pref_slice.ac_bypass = prev_bp[:s_off]
            full_a_feats = self._concat_audio_station_feats_list([pref_slice, a_station_feats])
        hs["omni_full_feats"] = full_a_feats
        gate_probs = F.softmax(dup_out["gate_a_logits"].float(), dim=-1)[:, 1]
        way4_probs = F.softmax(dup_out["duplex_4way_logits"].float(), dim=-1)[-1]
        out_d = {
            "n_chunks": target_c,
            "slice_offset": s_off,
            "a_station_feats": a_station_feats,
            "full_a_station_feats": full_a_feats,
            "cam_chunks": cam_pre[:target_c].to(self.device),
            "gate_end_prob": round(float(gate_probs[-1].item()), 4),
            "non_speech_prob": round(float(way4_probs[2].item()), 4),
            "barge_in_prob": round(float(way4_probs[3].item()), 4),
        }
        if s_off == 0:
            hs["omni_cached_out"] = out_d
        return out_d

    @torch.no_grad()
    def pre_stream_hear_nonblocking(
        self,
        *,
        session_id: str,
        stream_id: str,
        pcm16_16k_b64: Optional[str] = None,
        pcm16_delta_b64: Optional[str] = None,
        pcm16_raw_delta: Optional[bytes] = None,
        offset_bytes: int = 0,
        lang: str = "zh",
    ) -> Dict[str, Any]:

        with self._hear_lock:
            d_sess = self.active_session
            if d_sess is None or d_sess.session_id != session_id:
                return {
                    "session_id": session_id,
                    "committed_chunks": 0,
                    "acked_bytes": 0,
                    "status": "no_session",
                    "ready_for_commit": False,
                }

            hs = self._get_or_create_hear_stream(d_sess, stream_id, lang)
            if pcm16_raw_delta is not None or pcm16_delta_b64 is not None:
                raw_delta = (
                    pcm16_raw_delta if pcm16_raw_delta is not None else base64.b64decode(pcm16_delta_b64)
                )  # type: ignore[arg-type]
                if offset_bytes == 0:
                    hs["pcm_buf"] = bytearray(raw_delta)
                    hs["aut_stream"] = None
                    hs["processed_frames"] = 0
                    hs["committed_chunks"] = 0
                    hs["slot_live_initialized"] = False
                    hs["cam_pre"] = None
                    hs["omni_aut_state"] = None
                    hs["omni_th_state"] = None
                    hs["omni_cached_out"] = None
                    hs["omni_full_feats"] = None
                    hs["raw_taps"] = [[[], [], [], []] for _ in range(self.n_stations)]
                    hs["raw_stems"] = []
                elif len(hs["pcm_buf"]) == offset_bytes:
                    hs["pcm_buf"].extend(raw_delta)
            elif pcm16_16k_b64 is not None:
                raw_full = base64.b64decode(pcm16_16k_b64)
                if len(raw_full) > len(hs["pcm_buf"]):
                    hs["pcm_buf"] = bytearray(raw_full)

            acked_bytes = len(hs["pcm_buf"])
            n_samples = acked_bytes // 2
            min_samples = 5280
            if n_samples < min_samples:
                return {
                    "session_id": session_id,
                    "committed_chunks": hs["committed_chunks"],
                    "processed_frames": hs["processed_frames"],
                    "acked_bytes": acked_bytes,
                    "status": "buffered",
                    "ready_for_commit": False,
                }

            t0 = time.perf_counter()
            w_cur = np.frombuffer(bytes(hs["pcm_buf"]), dtype="<i2").astype(np.float32) / 32768.0
            # Strict causal lookahead safety: chunk `c` uses mel `[24*c : 24*c+32]` = `(24*c + 33)*160` PCM samples!
            target_c = max(0, (n_samples - 1440) // 3840)
            prev_c_check = int(hs["processed_frames"]) // 3
            if target_c <= prev_c_check:
                return {
                    "session_id": session_id,
                    "committed_chunks": hs["committed_chunks"],
                    "processed_frames": hs["processed_frames"],
                    "acked_bytes": acked_bytes,
                    "status": "buffered",
                    "ready_for_commit": False,
                }
            self._advance_omni_hearing_hear_stream(w_cur, target_c, hs, run_bridges=False)
            hs["processed_frames"] = target_c * 3
            hs["_last_w_cur"] = w_cur
            torch.cuda.synchronize(getattr(self, "hearing_device", self.device))
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "session_id": session_id,
                "committed_chunks": hs["committed_chunks"],
                "processed_frames": hs["processed_frames"],
                "acked_bytes": acked_bytes,
                "pre_stream_ms": round(ms, 1),
                "status": "hear_ready",
                "ready_for_commit": int(target_c) > int(hs["committed_chunks"]),
            }

    @torch.no_grad()
    def try_precommit_hear_stream(self, session_id: str, stream_id: str) -> Dict[str, Any]:

        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            return {"committed_chunks": 0}
        self._ensure_committed(d_sess)
        with self._hear_lock:
            hs = self._peek_hear_stream(d_sess, stream_id)
            if hs is None:
                return {"committed_chunks": 0}
            safe_frames = int(hs["processed_frames"])
            holdback_c = 4 if getattr(self.bridges, "r_post_summary_projs", None) is not None else 0
            target_c = max(0, (safe_frames // 3) - holdback_c)
            prev_c = int(hs["committed_chunks"])
            # Require `target_c >= 4` (`>= 0.96s` real audio) before running `CAM++` + `SLOT_LIVE` precommit so

            if target_c <= prev_c or target_c < 4:
                return {"committed_chunks": prev_c}

            can_commit_language = False
            if not d_sess.turn0_ready and d_sess.has_pre_screen:
                if not hs["slot_live_initialized"]:
                    self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
                    hs["slot_live_initialized"] = True
                    hs["is_turn0"] = True
                    hs["frame_id"] = getattr(d_sess, "_pre_turn0_frame_id", "")
                can_commit_language = hs["is_turn0"]
            elif d_sess.turn0_ready:
                mid_b = getattr(d_sess, "_pre_mid_bundle", None)
                if (
                    mid_b
                    and mid_b.get("in_pre_screen_slot")
                    and not mid_b.get("prefolded_to_fold")
                    and mid_b.get("base_step_count") == d_sess.step_count
                ):
                    if not hs["slot_live_initialized"]:
                        next_step_idx = d_sess.step_count + 1
                        if int(getattr(d_sess, "_slot_live_dirty_for_step", -1)) == next_step_idx:
                            if int(getattr(d_sess, "_live_snap_for_step", -1)) == next_step_idx:
                                self._rpc_restore_live_recurrent()
                        self._rpc_snapshot_live_recurrent()
                        setattr(d_sess, "_live_snap_for_step", next_step_idx)
                        setattr(d_sess, "_slot_live_dirty_for_step", next_step_idx)
                        self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
                        hs["slot_live_initialized"] = True
                        hs["is_turn0"] = False
                        hs["base_step_count"] = d_sess.step_count
                        hs["frame_id"] = str(mid_b.get("frame_id", ""))
                    can_commit_language = (not hs["is_turn0"]) and (
                        hs["base_step_count"] == d_sess.step_count
                    )

            if can_commit_language:
                w_cur = hs.get("_last_w_cur")
                if w_cur is None:
                    w_cur = np.frombuffer(bytes(hs["pcm_buf"]), dtype="<i2").astype(np.float32) / 32768.0
                side_out = self._advance_omni_hearing_hear_stream(
                    w_cur, target_c, hs, run_bridges=True, min_needed_chunk=prev_c
                )
                hs["cam_pre"] = side_out["cam_chunks"]
                a_feats = side_out["a_station_feats"]
                s_off_pre = int(side_out.get("slice_offset", 0))
                new_c = target_c - prev_c
                if (not hs["is_turn0"]) and prev_c == 0:
                    u_hdr, _ = self._get_mid_user_hdr_and_tail(d_sess)
                    self._rpc_prefill(SLOT_LIVE, u_hdr)
                ids_inc = [SLOT_NEUTRAL] * new_c
                src_inc = torch.arange(
                    prev_c - s_off_pre, target_c - s_off_pre, device=self.device, dtype=torch.long
                )
                self._rpc_prefill_fast_chunked(
                    SLOT_LIVE, ids_inc, a_station_feats=a_feats, a_src_1d=src_inc
                )
                torch.cuda.synchronize(self.device)
                hs["committed_chunks"] = target_c
            return {"committed_chunks": hs["committed_chunks"]}

    @torch.no_grad()
    def pre_stream_audio_blocks(
        self,
        *,
        session_id: str,
        stream_id: str,
        pcm16_16k_b64: Optional[str] = None,
        pcm16_delta_b64: Optional[str] = None,
        offset_bytes: int = 0,
        lang: str = "zh",
    ) -> Dict[str, Any]:
        """Direct in-process entrypoint (for warmup/benchmarks): runs non-blocking hearing and language-model pre-commit."""
        out = self.pre_stream_hear_nonblocking(
            session_id=session_id,
            stream_id=stream_id,
            pcm16_16k_b64=pcm16_16k_b64,
            pcm16_delta_b64=pcm16_delta_b64,
            offset_bytes=offset_bytes,
            lang=lang,
        )
        if out.get("ready_for_commit"):
            c_res = self.try_precommit_hear_stream(session_id, stream_id)
            out["committed_chunks"] = c_res.get("committed_chunks", out.get("committed_chunks", 0))
            out["status"] = "committed"
        return out

    def _finalize_voice_waveform_and_hear(
        self,
        d_sess: DuplexGUISessionTP2,
        *,
        stream_id: str,
        pcm16_16k_b64: Optional[str],
        pcm16_delta_b64: Optional[str],
        pcm16_raw_delta: Optional[bytes] = None,
        pcm16_offset_bytes: int,
        audio_wav: Optional[Any],
        lang: str,
    ) -> Tuple[np.ndarray, Dict[str, Any], Optional[Dict[str, Any]]]:
        with self._hear_lock:
            hs: Optional[Dict[str, Any]] = self._peek_hear_stream(d_sess, stream_id)
            use_hs = bool(stream_id and hs is not None and hs.get("stream_id") == stream_id)

            if (pcm16_raw_delta is not None or pcm16_delta_b64 is not None) and (
                (use_hs and hs is not None and len(hs["pcm_buf"]) == pcm16_offset_bytes)
                or (pcm16_offset_bytes == 0 and pcm16_16k_b64 is None)
            ):
                raw_delta = (
                    pcm16_raw_delta if pcm16_raw_delta is not None else base64.b64decode(pcm16_delta_b64)
                )  # type: ignore[arg-type]
                if use_hs and hs is not None and len(hs["pcm_buf"]) == pcm16_offset_bytes:
                    hs["pcm_buf"].extend(raw_delta)
                    raw_pcm = bytes(hs["pcm_buf"])
                else:
                    raw_pcm = raw_delta
                    use_hs = False
                w16 = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0
            elif pcm16_16k_b64 is not None:
                raw_pcm = base64.b64decode(pcm16_16k_b64)
                w16 = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0
                if not (use_hs and hs is not None and len(raw_pcm) >= len(hs["pcm_buf"])):
                    use_hs = False
            elif pcm16_raw_delta is not None or pcm16_delta_b64 is not None:
                raw_pcm = (
                    pcm16_raw_delta if pcm16_raw_delta is not None else base64.b64decode(pcm16_delta_b64)
                )  # type: ignore[arg-type]
                w16 = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0
                use_hs = False
            else:
                assert audio_wav is not None
                w16 = load_wav_16k_mono(audio_wav)
                use_hs = False

            if w16.size < 4800:
                w16 = np.pad(w16, (0, 4800 - w16.size), mode="constant")

            if not use_hs:
                hs = self._new_hear_stream_state(stream_id or "_oneshot", lang)

            assert hs is not None
            try:
                from operations import estimate_au_chunks
            except ImportError:

                def estimate_au_chunks(wav_samples: int) -> int:
                    return (max(1, (int(wav_samples) // 160) // 8) + 2) // 3

            c_tot = max(1, estimate_au_chunks(int(w16.size)))
            prev_omni_c = int((hs.get("omni_aut_state") or {}).get("chunks", 0))
            if c_tot < int(hs["committed_chunks"]) or c_tot < prev_omni_c:
                hs = self._new_hear_stream_state(stream_id or "_reset", lang)
            min_nc = (
                int(hs.get("committed_chunks", 0)) if (use_hs and hs.get("slot_live_initialized")) else 0
            )
            hear_out = self._advance_omni_hearing_hear_stream(w16, c_tot, hs, min_needed_chunk=min_nc)
            hs["processed_frames"] = c_tot * 3
            return w16, hear_out, (hs if use_hs else None)

    @torch.no_grad()
    def _decode_action_with_open_tool_call_continuation(
        self,
        *,
        max_new_tokens: int,
        eff_temp: float,
    ) -> Tuple[List[int], bool, Dict[str, Any], float, bool]:
        """Speculatively decode up to `max_new_tokens`; if `<tool_call>` was already opened (e.g. a 400+ line
        HTML/CSS/JS webpage) and has not yet emitted `</tool_call>`, transparently continue decoding in 2048-token
        slices up to 16,384 tokens so `<tool_call>` NEVER truncates mid-code!
        Returns `(act_ids, stopped_on_tc, stats, pure_dec_ms, unprefilled_tail)`."""
        act_ids, stopped_on_tc, st_act, dec_act_ms = self._rpc_decode_speculative(
            max_new_tokens, temperature=eff_temp, stop_tok_id=self.tool_call_close_id
        )
        unprefilled_tail = bool(
            (not stopped_on_tc) and len(act_ids) >= max_new_tokens and len(act_ids) > 0
        )
        if not unprefilled_tail:
            return act_ids, stopped_on_tc, st_act, dec_act_ms, False

        head_txt = self.tokenizer.decode(act_ids[: min(len(act_ids), 384)], skip_special_tokens=False)
        if "<tool_call>" not in head_txt and "｜DSML｜" not in head_txt:
            head_txt = self.tokenizer.decode(act_ids, skip_special_tokens=False)
        if "<tool_call>" not in head_txt and "｜DSML｜" not in head_txt:
            return act_ids, stopped_on_tc, st_act, dec_act_ms, True

        tot_vs = int(st_act.get("verify_steps", 0))
        tot_dr = int(st_act.get("drafted", 0))
        tot_ac = int(st_act.get("accepted", 0))
        hard_cap = max(int(max_new_tokens), 16384)
        max_arena = int(self.engine.max_seq_len)

        while (
            (not stopped_on_tc)
            and unprefilled_tail
            and len(act_ids) < hard_cap
            and (int(self.engine.arena_meta[SLOT_LIVE].computed_len) + 2150) < max_arena
        ):
            # Commit trailing unprefilled token into SLOT_LIVE before resuming speculative verify loop
            self._rpc_prefill(SLOT_LIVE, [act_ids[-1]])
            unprefilled_tail = False
            step_cap = min(2048, hard_cap - len(act_ids))
            more_ids, stopped_on_tc, st_m, dm_ms = self._rpc_decode_speculative(
                step_cap, temperature=eff_temp, stop_tok_id=self.tool_call_close_id
            )
            dec_act_ms += dm_ms
            tot_vs += int(st_m.get("verify_steps", 0))
            tot_dr += int(st_m.get("drafted", 0))
            tot_ac += int(st_m.get("accepted", 0))
            if not more_ids:
                break
            act_ids.extend(more_ids)
            unprefilled_tail = bool((not stopped_on_tc) and len(more_ids) >= step_cap)

        merged_st = {
            "verify_steps": tot_vs,
            "drafted": tot_dr,
            "accepted": tot_ac,
            "accept_rate": round(float(tot_ac) / float(max(1, tot_dr)), 4),
            "tokens_per_verify": round(float(len(act_ids)) / float(max(1, tot_vs)), 3),
        }
        return act_ids, stopped_on_tc, merged_st, dec_act_ms, unprefilled_tail

    @torch.no_grad()
    def _maybe_redecode_if_wait_disabled(
        self,
        d_sess: DuplexGUISessionTP2,
        *,
        gen_ids: List[int],
        stopped_on_tc: bool,
        spec_stats: Dict[str, Any],
        pure_dec_ms: float,
        think_txt: str,
        think_toks: int,
        unpref_tail: bool,
        max_new_tokens: int,
        eff_temp: float,
    ) -> Tuple[List[int], bool, Dict[str, Any], float, bool]:
        """When `disable_wait_tool=True` (`🚫去掉Wait`), guarantee 0% `action=wait` output even if distilled game priors
        still tried to emit `wait`, by restoring pre-assistant `SLOT_PRE_SCREEN -> SLOT_LIVE` and selecting the top
        legal non-`wait` `computer_use` action at `<parameter=action>\\n`."""
        if not d_sess.disable_wait_tool:
            return gen_ids, stopped_on_tc, spec_stats, pure_dec_ms, unpref_tail
        raw_chk = self._decode_and_normalize_asst_output(gen_ids)
        p_chk = parse_qwen_tool_call(
            raw_chk,
            screen_w=d_sess.screen_w,
            screen_h=d_sess.screen_h,
            coord_space="norm1000",
        )
        if str(p_chk.get("action_type") or "").strip() != "wait":
            return gen_ids, stopped_on_tc, spec_stats, pure_dec_ms, unpref_tail

        t_fix0 = time.perf_counter()
        self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
        if str(d_sess.thinking_mode) != "thinking" or not think_txt:
            asst_think_blk = list(self.asst_empty_think_hdr)
        else:
            asst_think_blk = (
                list(self.asst_think_hdr_medium)
                + self._tok_dt(think_txt)
                + [self.think_close_id]
                + list(self.think_post_ids)
            )
        self._rpc_prefill(SLOT_LIVE, asst_think_blk + list(self.tc_cu_action_prefix_ids))
        first_act_tok = self._rpc_sample_allowed_nowait_action(
            temperature=eff_temp,
            rng_seed=int(time.time_ns() & 0x7FFFFFFF),
        )
        self._rpc_prefill(SLOT_LIVE, [first_act_tok])
        rest_ids, fix_stop_tc, st_fix, dec_fix_ms, fix_unpref = (
            self._decode_action_with_open_tool_call_continuation(
                max_new_tokens=max(128, int(max_new_tokens) - 16),
                eff_temp=eff_temp,
            )
        )
        new_gen_ids = list(self.tc_cu_action_prefix_ids) + [first_act_tok] + rest_ids
        fix_wall_ms = (time.perf_counter() - t_fix0) * 1000.0
        tot_vs = int(spec_stats.get("verify_steps", 0)) + int(st_fix.get("verify_steps", 0))
        tot_dr = int(spec_stats.get("drafted", 0)) + int(st_fix.get("drafted", 0))
        tot_ac = int(spec_stats.get("accepted", 0)) + int(st_fix.get("accepted", 0))
        merged_stats = {
            "verify_steps": tot_vs,
            "drafted": tot_dr,
            "accepted": tot_ac,
            "accept_rate": round(float(tot_ac) / float(max(1, tot_dr)), 4),
            "tokens_per_verify": round(float(len(new_gen_ids) + think_toks) / float(max(1, tot_vs)), 3),
        }
        return new_gen_ids, fix_stop_tc, merged_stats, (pure_dec_ms + fix_wall_ms), fix_unpref

    @torch.no_grad()
    def _prefill_and_decode_assistant_turn(
        self,
        d_sess: DuplexGUISessionTP2,
        *,
        max_new_tokens: int,
        eff_temp: float,
        t_pf0: float,
        use_direct_tool_call: bool = False,
    ) -> Tuple[List[int], bool, Dict[str, Any], float, float, str, int, bool, int]:
        """Execute assistant header prefill + speculative decode:
        - Default `non-thinking`: `<think>\\n\\n</think>\\n\\n` -> 0 thinking tokens.
        - When `use_direct_tool_call=True` (Qwen4 low-latency ReAct optimization): prefills `<tool_call>\\n`
          inside the single `commit_graphs[8]` replay so decode enters `<function=...` (`computer_use` or `reply`)
          directly at ~700+ tok/s without spending 60ms on redundant narration prefix!"""
        setattr(d_sess, "_last_live_think_hdr_and_ids", None)
        if d_sess.disable_wait_tool:
            self._rpc_clone_slot(SLOT_LIVE, SLOT_PRE_SCREEN)
        if str(d_sess.thinking_mode) != "thinking":
            tc_pref = list(self.tc_open_prefix_ids) if use_direct_tool_call else []
            self._rpc_prefill(SLOT_LIVE, list(self.asst_empty_think_hdr) + tc_pref)
            torch.cuda.synchronize(self.device)
            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
            gen_ids, stopped_on_tc, spec_stats, pure_dec_ms, unpref_tail = (
                self._decode_action_with_open_tool_call_continuation(
                    max_new_tokens=max_new_tokens, eff_temp=eff_temp
                )
            )
            if tc_pref:
                gen_ids = tc_pref + gen_ids
            gen_ids, stopped_on_tc, spec_stats, pure_dec_ms, unpref_tail = (
                self._maybe_redecode_if_wait_disabled(
                    d_sess,
                    gen_ids=gen_ids,
                    stopped_on_tc=stopped_on_tc,
                    spec_stats=spec_stats,
                    pure_dec_ms=pure_dec_ms,
                    think_txt="",
                    think_toks=0,
                    unpref_tail=unpref_tail,
                    max_new_tokens=max_new_tokens,
                    eff_temp=eff_temp,
                )
            )
            return (
                gen_ids,
                stopped_on_tc,
                spec_stats,
                prefill_ms,
                pure_dec_ms,
                "",
                0,
                unpref_tail,
                len(tc_pref),
            )

        eff_effort = str(d_sess.thinking_effort).lower()
        raw_budget = max(16, int(d_sess.thinking_budget))
        cap = raw_budget  # Always honor the user's full thinking_budget ceiling (never halve 100 -> 50!)
        if eff_effort == "low":
            hdr = self.asst_think_hdr_medium
            prefix_txt = ""
            # Native Qwen4 (`encoding_qwen4.py`) stops on `</think>` (no premature `\n` stop or `\n` padding before `</think>`!)
            stop_think_id = int(self.think_close_id)
        else:
            hdr = self.asst_think_hdr_medium
            prefix_txt = ""
            stop_think_id = int(self.think_close_id)

        self._rpc_prefill(SLOT_LIVE, hdr)
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
        # Single-pass unified `<think>...</think>\n<tool_call>...</tool_call>` speculative decode (`>600+ TPS`):
        # keeps full MTP speculative momentum across `</think>` without breaking into 2 separate decode calls,
        # while enforcing `think_budget_cap = cap` if `</think>` was not emitted within `cap` tokens!
        step_cap_act = min(max(256, int(max_new_tokens)), 2048)
        u_cap = int(cap) + step_cap_act
        u_ids, stopped_on_tc, st_u, dec_u_ms = self._rpc_decode_speculative(
            u_cap,
            temperature=eff_temp,
            stop_tok_id=self.tool_call_close_id,
            think_close_id=int(self.think_close_id),
            think_budget_cap=int(cap),
        )
        if self.think_close_id in u_ids:
            tc_pos = u_ids.index(self.think_close_id)
            clean_th_ids = u_ids[:tc_pos]
            post_end = tc_pos + 1
            while (
                post_end < len(u_ids)
                and self.nl_ids
                and u_ids[post_end] == self.nl_ids[0]
                and (post_end - (tc_pos + 1)) < 2
            ):
                post_end += 1
            th_committed_live = list(u_ids[:post_end])
            act_ids = list(u_ids[post_end:])
            setattr(d_sess, "_last_live_think_hdr_and_ids", list(hdr) + th_committed_live)
            unpref_tail = bool((not stopped_on_tc) and len(u_ids) >= u_cap)
            if unpref_tail and (not act_ids) and u_ids:
                self._rpc_prefill(SLOT_LIVE, [u_ids[-1]])
                unpref_tail = False
            tot_vs = int(st_u.get("verify_steps", 0))
            tot_dr = int(st_u.get("drafted", 0))
            tot_ac = int(st_u.get("accepted", 0))
            tot_dec_ms = dec_u_ms
            hard_cap_act = max(int(max_new_tokens), 4096)
            max_arena = int(self.engine.max_seq_len)
            while (
                (not stopped_on_tc)
                and unpref_tail
                and (self.tool_call_open_id in act_ids)
                and len(act_ids) < hard_cap_act
                and (int(self.engine.arena_meta[SLOT_LIVE].computed_len) + 2150) < max_arena
            ):
                self._rpc_prefill(SLOT_LIVE, [u_ids[-1] if not act_ids else act_ids[-1]])
                unpref_tail = False
                rem_step = min(2048, hard_cap_act - len(act_ids))
                more_ids, stopped_on_tc, st_m, dm_ms = self._rpc_decode_speculative(
                    rem_step, temperature=eff_temp, stop_tok_id=self.tool_call_close_id
                )
                tot_dec_ms += dm_ms
                tot_vs += int(st_m.get("verify_steps", 0))
                tot_dr += int(st_m.get("drafted", 0))
                tot_ac += int(st_m.get("accepted", 0))
                if not more_ids:
                    break
                act_ids.extend(more_ids)
                unpref_tail = bool((not stopped_on_tc) and len(more_ids) >= rem_step)
            gen_th_count = len(th_committed_live)
            tot_toks = gen_th_count + len(act_ids)
            comb_stats = {
                "verify_steps": tot_vs,
                "drafted": tot_dr,
                "accepted": tot_ac,
                "accept_rate": round(float(tot_ac) / float(max(1, tot_dr)), 4),
                "tokens_per_verify": round(float(tot_toks) / float(max(1, tot_vs)), 3),
            }
            think_txt = (prefix_txt + self._decode_and_normalize_asst_output(clean_th_ids)).strip()
            act_ids, stopped_on_tc, comb_stats, tot_dec_ms, unpref_tail = (
                self._maybe_redecode_if_wait_disabled(
                    d_sess,
                    gen_ids=act_ids,
                    stopped_on_tc=stopped_on_tc,
                    spec_stats=comb_stats,
                    pure_dec_ms=tot_dec_ms,
                    think_txt=think_txt,
                    think_toks=gen_th_count,
                    unpref_tail=unpref_tail,
                    max_new_tokens=max_new_tokens,
                    eff_temp=eff_temp,
                )
            )
            return (
                act_ids,
                stopped_on_tc,
                comb_stats,
                prefill_ms,
                tot_dec_ms,
                think_txt,
                gen_th_count,
                unpref_tail,
                0,
            )

        # Fallback when `think_budget_cap` was reached without `</think>` (`SLOT_LIVE` already committed `u_ids[-1]`):
        clean_th_ids = list(u_ids)
        close_seq = [self.think_close_id] + list(self.think_post_ids)
        th_committed_live = clean_th_ids + close_seq
        setattr(d_sess, "_last_live_think_hdr_and_ids", list(hdr) + th_committed_live)
        self._rpc_prefill(SLOT_LIVE, close_seq)
        act_ids, stopped_on_tc, st_act, dec_act_ms, unpref_tail = (
            self._decode_action_with_open_tool_call_continuation(
                max_new_tokens=max_new_tokens, eff_temp=eff_temp
            )
        )
        tot_vs = int(st_u.get("verify_steps", 0)) + int(st_act.get("verify_steps", 0))
        tot_dr = int(st_u.get("drafted", 0)) + int(st_act.get("drafted", 0))
        tot_ac = int(st_u.get("accepted", 0)) + int(st_act.get("accepted", 0))
        tot_toks = len(u_ids) + len(act_ids)
        comb_stats = {
            "verify_steps": tot_vs,
            "drafted": tot_dr,
            "accepted": tot_ac,
            "accept_rate": round(float(tot_ac) / float(max(1, tot_dr)), 4),
            "tokens_per_verify": round(float(tot_toks) / float(max(1, tot_vs)), 3),
        }
        think_txt = (prefix_txt + self._decode_and_normalize_asst_output(clean_th_ids)).strip()
        tot_dec_ms = dec_u_ms + dec_act_ms
        act_ids, stopped_on_tc, comb_stats, tot_dec_ms, unpref_tail = (
            self._maybe_redecode_if_wait_disabled(
                d_sess,
                gen_ids=act_ids,
                stopped_on_tc=stopped_on_tc,
                spec_stats=comb_stats,
                pure_dec_ms=tot_dec_ms,
                think_txt=think_txt,
                think_toks=len(clean_th_ids),
                unpref_tail=unpref_tail,
                max_new_tokens=max_new_tokens,
                eff_temp=eff_temp,
            )
        )
        return (
            act_ids,
            stopped_on_tc,
            comb_stats,
            prefill_ms,
            tot_dec_ms,
            think_txt,
            len(clean_th_ids),
            unpref_tail,
            0,
        )

    @torch.no_grad()
    def step_live(
        self,
        *,
        session_id: str,
        screenshot: Optional[Any] = None,
        frame_id: str = "",
        pcm16_16k_b64: Optional[str] = None,
        pcm16_delta_b64: Optional[str] = None,
        pcm16_raw_delta: Optional[bytes] = None,
        pcm16_offset_bytes: int = 0,
        audio_wav: Optional[Any] = None,
        stream_id: str = "",
        lang: str = "zh",
        fast_direct_tool_call: Optional[bool] = None,
        max_new_tokens: int = 2048,
        temperature: Optional[float] = None,
        thinking_mode: Optional[str] = None,
        thinking_effort: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        enable_reply_tool: Optional[bool] = None,
        disable_wait_tool: Optional[bool] = None,
        enable_audio_cap: Optional[bool] = None,
        rollback_unexecuted_step: Optional[int] = None,
        reuse_last_screen: bool = False,
        synthesize_voice_reply: bool = False,
    ) -> Dict[str, Any]:
        auto_hr = self.maybe_auto_hot_reload_from_disk()
        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            d_sess = self.create_session(
                session_id=session_id,
                thinking_mode=str(thinking_mode or "non-thinking"),
                thinking_effort=str(thinking_effort or "low"),
                thinking_budget=int(thinking_budget or 100),
                enable_reply_tool=bool(enable_reply_tool),
                disable_wait_tool=bool(disable_wait_tool),
                enable_audio_cap=(False if enable_audio_cap is None else bool(enable_audio_cap)),
                lang=str(lang or "zh"),
            )
        else:
            if thinking_mode is not None or thinking_effort is not None or thinking_budget is not None:
                nm, ne, nb = self._normalize_thinking_config(
                    thinking_mode,
                    thinking_effort,
                    thinking_budget,
                    cur_mode=d_sess.thinking_mode,
                    cur_effort=d_sess.thinking_effort,
                    cur_budget=d_sess.thinking_budget,
                )
                d_sess.thinking_mode = nm
                d_sess.thinking_effort = ne
                d_sess.thinking_budget = nb
            sys_changed = bool(auto_hr and auto_hr.get("slots_reprefilled"))
            if disable_wait_tool is not None and bool(disable_wait_tool) != d_sess.disable_wait_tool:
                d_sess.disable_wait_tool = bool(disable_wait_tool)
                sys_changed = True
            if enable_reply_tool is not None and bool(enable_reply_tool) != d_sess.enable_reply_tool:
                d_sess.enable_reply_tool = bool(enable_reply_tool)
                sys_changed = True
            if enable_audio_cap is not None and bool(enable_audio_cap) != bool(
                getattr(d_sess, "enable_audio_cap", False)
            ):
                d_sess.enable_audio_cap = bool(enable_audio_cap)
                sys_changed = True
            if lang:
                d_sess.lang = str(lang)
            if self._ensure_sys_slots_for_wait_mode(
                d_sess.disable_wait_tool,
                thinking_mode=d_sess.thinking_mode,
                thinking_effort=d_sess.thinking_effort,
                enable_audio_cap=bool(getattr(d_sess, "enable_audio_cap", False)),
                lang=str(getattr(d_sess, "lang", lang or "zh")),
            ):
                sys_changed = True
            if sys_changed:
                self._rebuild_slots_on_sys_toggle(d_sess)
        if d_sess.enable_reply_tool and max_new_tokens < 160:
            max_new_tokens = 160
        if temperature is not None:
            d_sess.temperature = max(0.0, min(2.0, float(temperature)))
        eff_temp = float(d_sess.temperature)
        self._ensure_committed(d_sess)

        t_eot_wall = time.perf_counter()
        has_voice = bool(
            pcm16_raw_delta is not None
            or pcm16_delta_b64 is not None
            or pcm16_16k_b64
            or audio_wav is not None
        )

        # CASE A: Turn 0 Initial Pure-Voice Command

        if not d_sess.turn0_ready:
            assert has_voice, "Turn 0 strictly requires spoken audio waveform input (0% text shortcut)!"
            t_hear0 = time.perf_counter()
            _, hear, hs_used = self._finalize_voice_waveform_and_hear(
                d_sess,
                stream_id=stream_id,
                pcm16_16k_b64=pcm16_16k_b64,
                pcm16_delta_b64=pcm16_delta_b64,
                pcm16_raw_delta=pcm16_raw_delta,
                pcm16_offset_bytes=pcm16_offset_bytes,
                audio_wav=audio_wav,
                lang=lang,
            )
            torch.cuda.synchronize(self.device)
            hear_ms = (time.perf_counter() - t_hear0) * 1000.0
            self._pop_hear_stream(d_sess, stream_id)
            d_sess.user_turn_count += 1

            inline_screen_ms = 0.0
            used_stream_chunks = 0
            if (
                hs_used is not None
                and hs_used.get("slot_live_initialized")
                and hs_used.get("is_turn0")
                and d_sess.has_pre_screen
                and (not frame_id or hs_used.get("frame_id") in ("", frame_id) or screenshot is None)
            ):
                used_stream_chunks = int(hs_used["committed_chunks"])
            else:
                if not d_sess.has_pre_screen or (
                    frame_id
                    and getattr(d_sess, "_pre_turn0_frame_id", "") not in ("", frame_id)
                    and screenshot is not None
                ):
                    if screenshot is not None:
                        inline_screen_ms = self.pre_encode_screen_while_listening(session_id, screenshot)
                    else:
                        t0_vis_cached: Optional[Tuple[torch.Tensor, Tuple[int, int, int]]] = getattr(
                            d_sess, "_turn0_vis", None
                        )
                        assert t0_vis_cached is not None, (
                            "Turn 0 requires screenshot when pre_encode_screen was not called!"
                        )
                        v0_c, g0_c = t0_vis_cached
                        sys_slot_c, _ = self._get_sys_slot_and_len(d_sess)
                        self._rpc_clone_slot(sys_slot_c, SLOT_PRE_SCREEN)
                        c0_c_ids = (
                            self.im_start_user
                            + self._vision_span_ids(g0_c, is_user_turn0=True)
                            + self.u_prompt_head
                        )
                        self._rpc_prefill(SLOT_PRE_SCREEN, c0_c_ids, vis_embeds=v0_c, grids=[g0_c])
                        d_sess.has_pre_screen = True
                self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)

            c_main = int(hear["n_chunks"])
            a_feats = hear["a_station_feats"]
            s_off_t0 = int(hear.get("slice_offset", 0))
            rem_start = min(used_stream_chunks, c_main)
            rem_c = c_main - rem_start

            t_pf0 = time.perf_counter()
            t0_tail = self._get_turn0_tail(d_sess)
            tail_full_t0 = list(t0_tail) + list(self.im_end_nl)
            if rem_c > 0:
                # Single fused 40-layer prefill pass for remaining `<N>` audio tokens + `u_prompt_tail + <|im_end|>\n`!
                fused_ids_t0 = ([SLOT_NEUTRAL] * rem_c) + tail_full_t0
                a_src_rem = torch.cat(
                    [
                        torch.arange(
                            rem_start - s_off_t0, c_main - s_off_t0, device=self.device, dtype=torch.long
                        ),
                        torch.full((len(tail_full_t0),), -1, device=self.device, dtype=torch.long),
                    ]
                )
                self._rpc_prefill(SLOT_LIVE, fused_ids_t0, a_station_feats=a_feats, a_src_1d=a_src_rem)
            else:
                self._rpc_prefill(SLOT_LIVE, tail_full_t0)
            self._rpc_clone_slot(SLOT_LIVE, SLOT_TURN0_ANCHOR)
            self._rpc_clone_slot(SLOT_LIVE, SLOT_FOLDED_ANCHOR)
            setattr(d_sess, "_folded_anchor_idx", 0)
            full_af_t0 = hear.get("full_a_station_feats", a_feats)
            setattr(d_sess, "_turn0_audio", (full_af_t0, int(full_af_t0[0][0].shape[0])))
            setattr(d_sess, "_last_screen_u8", getattr(d_sess, "_pre_turn0_u8", None))
            setattr(d_sess, "_turn0_img_folded", False)
            setattr(d_sess, "_turn0_folded_slot6_ready", False)
            d_sess.turn0_ready = True

            # Preserve native `Action: Reply to the user.` vs `Action: <GUI>` routing on Turn-0 spoken input
            (
                gen_ids,
                stopped_on_tc,
                spec_stats,
                prefill_ms,
                pure_dec_ms,
                think_txt,
                think_toks,
                unpref_tail,
                prefilled_tc0,
            ) = self._prefill_and_decode_assistant_turn(
                d_sess,
                max_new_tokens=max_new_tokens,
                eff_temp=eff_temp,
                t_pf0=t_pf0,
                use_direct_tool_call=False,
            )
            t_tool_ready = time.perf_counter()
            wall_eot_ms = (t_tool_ready - t_eot_wall) * 1000.0

            end_seq = list(self.asst_turn_end_ids)
            if stopped_on_tc and gen_ids:
                commit_seq = ([self.tool_call_close_id]) + end_seq
            elif unpref_tail and len(gen_ids) > 0:
                commit_seq = [gen_ids[-1]] + end_seq
            else:
                commit_seq = end_seq
            setattr(d_sess, "_pending_commit_seq", commit_seq)

            reply_txt = self._decode_and_normalize_asst_output(gen_ids)
            body_only_0 = list(gen_ids) + list(end_seq)
            live_th_prefix = (
                getattr(d_sess, "_last_live_think_hdr_and_ids", None)
                if (d_sess.thinking_mode == "thinking" and think_txt)
                else None
            )
            setattr(d_sess, "_last_live_think_hdr_and_ids", None)
            if live_th_prefix:
                asst_full_ids = list(live_th_prefix) + body_only_0
                it_asst0 = HistoryStepItem(
                    kind="asst",
                    asst_full_ids=asst_full_ids,
                    asst_includes_hdr=True,
                    asst_body_ids=body_only_0,
                )
            else:
                it_asst0 = HistoryStepItem(
                    kind="asst",
                    asst_full_ids=body_only_0,
                    asst_includes_hdr=False,
                    asst_body_ids=body_only_0,
                )
            setattr(it_asst0, "_had_voice_turn", True)
            d_sess.history_items.append(it_asst0)
            d_sess.step_count += 1

            parsed = parse_qwen_tool_call(
                reply_txt,
                screen_w=d_sess.screen_w,
                screen_h=d_sess.screen_h,
                coord_space="norm1000",
            )
            reply_meta = self._classify_reply_and_track_gui(d_sess, parsed, has_voice=True)
            tot_gen_t = max(1, len(gen_ids) - prefilled_tc0) + think_toks
            res0 = {
                "session_id": d_sess.session_id,
                "step": d_sess.step_count,
                "user_turn": d_sess.user_turn_count,
                "rolled_back_unexecuted_step": False,
                "raw_output": reply_txt,
                "thinking_text": think_txt,
                "thinking_tokens": think_toks,
                "parsed": parsed,
                "is_reply_tool": reply_meta["is_reply_tool"],
                "reply_text": reply_meta["reply_text"],
                "should_continue_gui": reply_meta["should_continue_gui"],
                "screen_unchanged": False,
                "screen_unchanged_notice": "",
                "gate_end_prob": hear["gate_end_prob"],
                "audio_chunks": c_main,
                "pre_streamed_audio_chunks": used_stream_chunks,
                "gen_tokens": tot_gen_t,
                "pure_decode_ms": round(pure_dec_ms, 2),
                "pure_decode_tps": round(tot_gen_t / max(1e-6, pure_dec_ms / 1000.0), 2),
                "server_wall_eot_to_tool_ms": round(wall_eot_ms, 1),
                "post_speech_to_tool_call_ms": round(wall_eot_ms, 1),
                "hear_tower_ms": round(hear_ms, 1),
                "prefill_ms": round(prefill_ms, 1),
                "decode_ms": round(pure_dec_ms, 1),
                "inline_screen_ms": round(inline_screen_ms, 1),
                "screen_pre_encoded": (inline_screen_ms == 0.0),
                "folded_this_step": False,
                "total_folded_images": d_sess.total_folded_images,
                "mtp_spec_stats": spec_stats,
                "voice_reply_wav_b64": None,
            }
            res0.update(self._context_telemetry(d_sess, rule_compressed_now=False))
            return res0

        # CASE B & C: Subsequent GUI Step OR Mid-Task Full-Duplex Voice Interrupt!

        rolled_back_step = False
        rollback_ms = 0.0
        if rollback_unexecuted_step is not None and int(rollback_unexecuted_step) > 0:
            t_rb0 = time.perf_counter()
            rolled_back_step = self._rollback_unexecuted_gui_step(d_sess, int(rollback_unexecuted_step))
            rollback_ms = (time.perf_counter() - t_rb0) * 1000.0

        prev_user_turn_before_step = int(d_sess.user_turn_count)
        prev_u8_before_step = getattr(d_sess, "_last_screen_u8", None)
        prev_cu_desc_before_step = str(getattr(d_sess, "_last_cu_action_desc", "") or "")
        prev_has_unfin_before_step = bool(getattr(d_sess, "_has_unfinished_gui_task", False))
        prev_was_rep_before_step = bool(getattr(d_sess, "_last_tool_was_reply", False))
        prev_rep_cont_before_step = bool(getattr(d_sess, "_last_reply_continue", False))

        folded_now = False
        added_tool_img = False
        inline_screen_ms = 0.0
        used_pre_mid = False
        used_stream_chunks = 0
        mid_b: Optional[Dict[str, Any]] = getattr(d_sess, "_pre_mid_bundle", None)
        mid_b_backup: Optional[Dict[str, Any]] = getattr(d_sess, "_last_mid_bundle_backup", None)
        with self._hear_lock:
            hs_peek: Optional[Dict[str, Any]] = self._peek_hear_stream(d_sess, stream_id)
        setattr(d_sess, "_pre_mid_bundle", None)

        mid_live_already_streamed = bool(
            has_voice
            and (not rolled_back_step)
            and stream_id
            and hs_peek is not None
            and hs_peek.get("stream_id") == stream_id
            and hs_peek.get("slot_live_initialized")
            and (not hs_peek.get("is_turn0"))
            and hs_peek.get("base_step_count") == d_sess.step_count
            and int(hs_peek.get("committed_chunks", 0)) > 0
            and mid_b is not None
            and not mid_b.get("prefolded_to_fold")
            and mid_b.get("base_step_count") == d_sess.step_count
            and (not frame_id or hs_peek.get("frame_id") in ("", frame_id))
            and (1 + d_sess.active_uncollapsed_tool_images + 1) <= d_sess.image_max
        )
        if not mid_live_already_streamed:
            self._restore_clean_slot_live_if_prestream_dirty(d_sess)
            self._rpc_snapshot_live_recurrent()
            setattr(d_sess, "_live_snap_for_step", d_sess.step_count + 1)
        elif int(getattr(d_sess, "_live_snap_for_step", -1)) != (d_sess.step_count + 1):
            setattr(d_sess, "_live_snap_for_step", -1)

        tr_pref_step: List[int] = []
        if getattr(d_sess, "_last_tool_was_reply", False):
            if not has_voice and getattr(d_sess, "_last_autonomous_nudge", False):
                tr_pref_step = list(self.tr_autonomous_nudge_prefix)
            else:
                tr_pref_step = (
                    list(self.tr_reply_continue_prefix)
                    if (not has_voice and getattr(d_sess, "_last_reply_continue", False))
                    else list(self.tr_reply_done_prefix)
                )
            setattr(d_sess, "_last_tool_was_reply", False)
            setattr(d_sess, "_last_autonomous_nudge", False)

        eff_mid_b = mid_b if mid_b is not None else (mid_b_backup if screenshot is None else None)
        unchanged_notice_txt = ""
        if mid_live_already_streamed and mid_b is not None:
            setattr(d_sess, "_prefolded_slot", None)
            it_m = HistoryStepItem(
                kind="tool_image",
                image_patches=mid_b["p_np"],
                image_grid_thw=mid_b["g_thw"],
                image_collapsed=False,
            )
            setattr(it_m, "_cached_vis_emb", mid_b["vis_emb"])
            if mid_b.get("tr_prefix_ids"):
                setattr(it_m, "_tr_prefix_ids", list(mid_b["tr_prefix_ids"]))
            if mid_b.get("tr_suffix_ids"):
                setattr(it_m, "_tr_suffix_ids", list(mid_b["tr_suffix_ids"]))
                unchanged_notice_txt = str(mid_b.get("tr_suffix_text") or "")
            if mid_b.get("u8") is not None:
                setattr(d_sess, "_last_screen_u8", mid_b["u8"])
            d_sess.history_items.append(it_m)
            d_sess.active_uncollapsed_tool_images += 1
            added_tool_img = True
            used_pre_mid = True
        elif eff_mid_b is not None and (
            (frame_id and eff_mid_b.get("frame_id") == frame_id and screenshot is None)
            or (
                frame_id
                and eff_mid_b.get("frame_id") == frame_id
                and eff_mid_b.get("base_step_count") == d_sess.step_count
            )
            or (screenshot is None and eff_mid_b.get("frame_id"))
        ):
            # NOTE: Even if an overlapping in-flight ReAct step changed `d_sess.step_count` after `pre_encode_screen` ran,

            # guaranteeing `<tool_call>` NEVER misses its `<tool_response><image>`!
            setattr(d_sess, "_prefolded_slot", None)
            pn_np = eff_mid_b["p_np"]
            gn_thw = eff_mid_b["g_thw"]
            vis_n = eff_mid_b["vis_emb"]
            u8_b = eff_mid_b.get("u8")
            tr_suf_step, tr_suf_txt_step = self._build_unchanged_screen_suffix(d_sess, u8_b)
            b_pref = list(eff_mid_b.get("tr_prefix_ids") or [])
            b_suf = list(eff_mid_b.get("tr_suffix_ids") or [])
            same_base_step = (
                (not rolled_back_step)
                and (eff_mid_b is mid_b)
                and (eff_mid_b.get("base_step_count") == d_sess.step_count)
            )
            can_reuse_slot = bool(
                same_base_step
                and eff_mid_b.get("in_pre_screen_slot")
                and (b_pref == tr_pref_step)
                and (b_suf == tr_suf_step)
            )
            eff_pref = b_pref if can_reuse_slot else tr_pref_step
            eff_suf = b_suf if can_reuse_slot else tr_suf_step
            unchanged_notice_txt = (
                str(eff_mid_b.get("tr_suffix_text") or "") if can_reuse_slot else tr_suf_txt_step
            )
            it_m = HistoryStepItem(
                kind="tool_image", image_patches=pn_np, image_grid_thw=gn_thw, image_collapsed=False
            )
            setattr(it_m, "_cached_vis_emb", vis_n)
            if eff_pref:
                setattr(it_m, "_tr_prefix_ids", eff_pref)
            if eff_suf:
                setattr(it_m, "_tr_suffix_ids", eff_suf)
            if u8_b is not None:
                setattr(d_sess, "_last_screen_u8", u8_b)
            d_sess.history_items.append(it_m)
            d_sess.active_uncollapsed_tool_images += 1
            added_tool_img = True
            used_pre_mid = True
            pf_to_fold: Optional[List[HistoryStepItem]] = eff_mid_b.get("prefolded_to_fold")
            if can_reuse_slot and pf_to_fold:
                for fit in pf_to_fold:
                    if not fit.image_collapsed:
                        fit.image_collapsed = True
                        fit.image_patches = None
                        setattr(fit, "_cached_vis_emb", None)
                        d_sess.active_uncollapsed_tool_images = max(
                            0, d_sess.active_uncollapsed_tool_images - 1
                        )
                        d_sess.total_folded_images += 1
                self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
                folded_now = True
            elif can_reuse_slot and (1 + d_sess.active_uncollapsed_tool_images) <= d_sess.image_max:
                self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
            else:
                folded_now = self._maybe_fold_distant_images(d_sess)
                if not folded_now:
                    tr_blk = (
                        self.tr_open
                        + eff_pref
                        + self._vision_span_ids(gn_thw, is_user_turn0=False)
                        + eff_suf
                        + self.tr_close
                    )
                    self._rpc_prefill(SLOT_LIVE, tr_blk, vis_embeds=vis_n, grids=[gn_thw])
        elif reuse_last_screen and screenshot is None:
            last_vis_it = next(
                (
                    it
                    for it in reversed(d_sess.history_items)
                    if it.kind == "tool_image"
                    and not it.image_collapsed
                    and getattr(it, "_cached_vis_emb", None) is not None
                ),
                None,
            )
            t0_vis_fb: Optional[Tuple[torch.Tensor, Tuple[int, int, int]]] = getattr(
                d_sess, "_turn0_vis", None
            )
            if last_vis_it is not None and last_vis_it.image_grid_thw is not None:
                vis_n = getattr(last_vis_it, "_cached_vis_emb")
                gn_thw = last_vis_it.image_grid_thw
            elif t0_vis_fb is not None:
                vis_n, gn_thw = t0_vis_fb
            else:
                vis_n, gn_thw = None, None
            if vis_n is not None and gn_thw is not None:
                it_r = HistoryStepItem(
                    kind="tool_image", image_patches=None, image_grid_thw=gn_thw, image_collapsed=False
                )
                setattr(it_r, "_cached_vis_emb", vis_n)
                if tr_pref_step:
                    setattr(it_r, "_tr_prefix_ids", tr_pref_step)
                d_sess.history_items.append(it_r)
                d_sess.active_uncollapsed_tool_images += 1
                added_tool_img = True
                used_pre_mid = True
                if (1 + d_sess.active_uncollapsed_tool_images) > d_sess.image_max:
                    folded_now = self._maybe_fold_distant_images(d_sess)
                if not folded_now:
                    tr_blk = (
                        self.tr_open
                        + tr_pref_step
                        + self._vision_span_ids(gn_thw, is_user_turn0=False)
                        + self.tr_close
                    )
                    self._rpc_prefill(SLOT_LIVE, tr_blk, vis_embeds=vis_n, grids=[gn_thw])
            else:
                it_fb = HistoryStepItem(
                    kind="tool_image", image_patches=None, image_grid_thw=None, image_collapsed=True
                )
                d_sess.history_items.append(it_fb)
                added_tool_img = True
                self._rpc_prefill(SLOT_LIVE, self.tr_collapsed)
        elif screenshot is not None:
            t_sp0 = time.perf_counter()
            im_n = decode_pil_image(screenshot)
            d_sess.screen_w, d_sess.screen_h = im_n.size
            vis_n, gn_thw, u8_n = pil_to_qwen_vit_embeds_and_u8_720p_fast(self.vit, im_n, self.device)
            tr_suf_n, unchanged_notice_txt = self._build_unchanged_screen_suffix(d_sess, u8_n)
            setattr(d_sess, "_last_screen_u8", u8_n)
            it_n = HistoryStepItem(
                kind="tool_image", image_patches=None, image_grid_thw=gn_thw, image_collapsed=False
            )
            setattr(it_n, "_cached_vis_emb", vis_n)
            if tr_pref_step:
                setattr(it_n, "_tr_prefix_ids", tr_pref_step)
            if tr_suf_n:
                setattr(it_n, "_tr_suffix_ids", tr_suf_n)
            d_sess.history_items.append(it_n)
            d_sess.active_uncollapsed_tool_images += 1
            added_tool_img = True

            pf_slot: Optional[Dict[str, Any]] = getattr(d_sess, "_prefolded_slot", None)
            setattr(d_sess, "_prefolded_slot", None)
            reserve_rc_pre = (
                max_new_tokens
                + (int(d_sess.thinking_budget) if d_sess.thinking_mode == "thinking" else 0)
                + 64
            )
            thresh_rc_pre = int(float(d_sess.compress_threshold_ratio) * float(self.engine.max_seq_len))
            est_vis_toks = 24 + ((gn_thw[1] // 2) * (gn_thw[2] // 2))
            will_rule_compress_inline = (
                (not has_voice)
                and d_sess.turn0_ready
                and (
                    (int(self.engine.arena_meta[SLOT_LIVE].computed_len) + est_vis_toks + reserve_rc_pre)
                    > thresh_rc_pre
                )
            )
            if will_rule_compress_inline:
                # Skip redundant prefill of `tr_blk` into `SLOT_LIVE`; `_maybe_rule_compress_over_threshold` packs it in 1 pass!
                pass
            elif (1 + d_sess.active_uncollapsed_tool_images) > d_sess.image_max:
                if pf_slot is not None and pf_slot.get("base_step_count") == d_sess.step_count:
                    to_fold_list: List[HistoryStepItem] = pf_slot["to_fold"]
                    for fit in to_fold_list:
                        fit.image_collapsed = True
                        fit.image_patches = None
                        setattr(fit, "_cached_vis_emb", None)
                        d_sess.active_uncollapsed_tool_images -= 1
                        d_sess.total_folded_images += 1
                    self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
                    tr_blk = (
                        self.tr_open
                        + tr_pref_step
                        + self._vision_span_ids(gn_thw, is_user_turn0=False)
                        + tr_suf_n
                        + self.tr_close
                    )
                    self._rpc_prefill(SLOT_LIVE, tr_blk, vis_embeds=vis_n, grids=[gn_thw])
                    folded_now = True
                else:
                    folded_now = self._maybe_fold_distant_images(d_sess)
            if (not folded_now) and (not will_rule_compress_inline):
                tr_blk = (
                    self.tr_open
                    + tr_pref_step
                    + self._vision_span_ids(gn_thw, is_user_turn0=False)
                    + tr_suf_n
                    + self.tr_close
                )
                self._rpc_prefill(SLOT_LIVE, tr_blk, vis_embeds=vis_n, grids=[gn_thw])
            torch.cuda.synchronize(self.device)
            inline_screen_ms = (time.perf_counter() - t_sp0) * 1000.0
        elif (not d_sess.history_items) or (d_sess.history_items[-1].kind == "asst"):
            # Ironclad protocol invariant: NEVER allow an assistant `<tool_call>` to go unpaired without `<tool_response>`!
            it_fb = HistoryStepItem(
                kind="tool_image", image_patches=None, image_grid_thw=None, image_collapsed=True
            )
            d_sess.history_items.append(it_fb)
            added_tool_img = True
            self._rpc_prefill(SLOT_LIVE, self.tr_collapsed)

        gate_prob = None
        c_mid = 0
        hear_ms = 0.0
        stripped_prior_thinks: List[Tuple[HistoryStepItem, List[int]]] = []
        t_pf0 = time.perf_counter()
        if has_voice:
            th0 = time.perf_counter()
            _, hear_mid, hs_mid = self._finalize_voice_waveform_and_hear(
                d_sess,
                stream_id=stream_id,
                pcm16_16k_b64=pcm16_16k_b64,
                pcm16_delta_b64=pcm16_delta_b64,
                pcm16_raw_delta=pcm16_raw_delta,
                pcm16_offset_bytes=pcm16_offset_bytes,
                audio_wav=audio_wav,
                lang=lang,
            )
            torch.cuda.synchronize(self.device)
            hear_ms = (time.perf_counter() - th0) * 1000.0
            with self._hear_lock:
                self._pop_hear_stream(d_sess, stream_id)
            d_sess.user_turn_count += 1

            c_mid = int(hear_mid["n_chunks"])
            af_mid = hear_mid["a_station_feats"]
            full_af_mid = hear_mid.get("full_a_station_feats", af_mid)
            c_full_mid = (
                int(full_af_mid[0][0].shape[0])
                if (full_af_mid is not None and len(full_af_mid) > 0)
                else c_mid
            )
            gate_prob = hear_mid["gate_end_prob"]

            stripped_prior_thinks = self._strip_prior_asst_thinks_before_new_user_turn(d_sess)
            if stripped_prior_thinks:
                mid_live_already_streamed = False
                folded_now = True

            d_sess.history_items.append(
                HistoryStepItem(
                    kind="mid_user_audio",
                    audio_a_feats=full_af_mid,
                    audio_n_chunks=c_full_mid,
                )
            )

            t_pf0 = time.perf_counter()
            u_hdr, u_mid_tail = self._get_mid_user_hdr_and_tail(d_sess)
            s_off_mid = int(hear_mid.get("slice_offset", 0))
            if mid_live_already_streamed and hs_mid is not None:
                used_stream_chunks = min(int(hs_mid["committed_chunks"]), c_mid)
                rem_c = c_mid - used_stream_chunks
                if rem_c > 0:
                    fused_mid_ids = ([SLOT_NEUTRAL] * rem_c) + list(u_mid_tail)
                    a_src_rem = torch.cat(
                        [
                            torch.arange(
                                used_stream_chunks - s_off_mid,
                                c_mid - s_off_mid,
                                device=self.device,
                                dtype=torch.long,
                            ),
                            torch.full((len(u_mid_tail),), -1, device=self.device, dtype=torch.long),
                        ]
                    )
                    self._rpc_prefill(
                        SLOT_LIVE, fused_mid_ids, a_station_feats=af_mid, a_src_1d=a_src_rem
                    )
                else:
                    self._rpc_prefill(SLOT_LIVE, u_mid_tail)
            else:
                if c_full_mid > 0:
                    fused_all_mid = list(u_hdr) + ([SLOT_NEUTRAL] * c_full_mid) + list(u_mid_tail)
                    a_src_all = torch.cat(
                        [
                            torch.full((len(u_hdr),), -1, device=self.device, dtype=torch.long),
                            torch.arange(0, c_full_mid, device=self.device, dtype=torch.long),
                            torch.full((len(u_mid_tail),), -1, device=self.device, dtype=torch.long),
                        ]
                    )
                    self._rpc_prefill(
                        SLOT_LIVE, fused_all_mid, a_station_feats=full_af_mid, a_src_1d=a_src_all
                    )
                else:
                    self._rpc_prefill(SLOT_LIVE, list(u_hdr) + list(u_mid_tail))

        rule_compressed_now = self._maybe_rule_compress_over_threshold(
            d_sess,
            reserve_tokens=max_new_tokens
            + (int(d_sess.thinking_budget) if d_sess.thinking_mode == "thinking" else 0)
            + 64,
            force=bool(locals().get("will_rule_compress_inline", False)),
        )
        if rule_compressed_now:
            folded_now = True
        if folded_now:
            # Folding/compression rewrote prefix KV `0..L_prev`, so invalidate fast GDN-only pointer rewind for this step
            setattr(d_sess, "_live_snap_for_step", -1)

        # Direct `<tool_call>\n` prefill is reserved strictly for non-voice autonomous ReAct GUI steps (`<300ms` RTT),
        # while spoken voice turns generate their natural 5-token `Action: Reply to the user.` / `Action: <GUI>` header!
        use_direct_tc = bool(
            (not has_voice)
            and str(d_sess.thinking_mode) != "thinking"
            and ((fast_direct_tool_call is True) or (fast_direct_tool_call is None))
        )
        (
            gen_ids,
            stopped_on_tc,
            spec_stats,
            prefill_ms,
            pure_dec_ms,
            think_txt,
            think_toks,
            unpref_tail,
            prefilled_tc_n,
        ) = self._prefill_and_decode_assistant_turn(
            d_sess,
            max_new_tokens=max_new_tokens,
            eff_temp=eff_temp,
            t_pf0=t_pf0,
            use_direct_tool_call=use_direct_tc,
        )
        t_tool_ready = time.perf_counter()
        wall_eot_ms = (t_tool_ready - t_eot_wall) * 1000.0

        end_seq = list(self.asst_turn_end_ids)
        if stopped_on_tc and gen_ids:
            commit_seq = ([self.tool_call_close_id]) + end_seq
        elif unpref_tail and len(gen_ids) > 0:
            commit_seq = [gen_ids[-1]] + end_seq
        else:
            commit_seq = end_seq
        setattr(d_sess, "_pending_commit_seq", commit_seq)

        reply_txt = self._decode_and_normalize_asst_output(gen_ids)
        body_only_n = list(gen_ids) + list(end_seq)
        live_th_prefix_n = (
            getattr(d_sess, "_last_live_think_hdr_and_ids", None)
            if (d_sess.thinking_mode == "thinking" and think_txt)
            else None
        )
        setattr(d_sess, "_last_live_think_hdr_and_ids", None)
        if live_th_prefix_n:
            asst_full_ids = list(live_th_prefix_n) + body_only_n
            it_asst_n = HistoryStepItem(
                kind="asst",
                asst_full_ids=asst_full_ids,
                asst_includes_hdr=True,
                asst_body_ids=body_only_n,
            )
        else:
            it_asst_n = HistoryStepItem(
                kind="asst",
                asst_full_ids=body_only_n,
                asst_includes_hdr=False,
                asst_body_ids=body_only_n,
            )
        if stripped_prior_thinks:
            setattr(it_asst_n, "_stripped_prior_thinks", stripped_prior_thinks)
        setattr(it_asst_n, "_had_voice_turn", bool(has_voice))
        setattr(it_asst_n, "_added_tool_image", bool(added_tool_img))
        setattr(it_asst_n, "_prev_user_turn_count", prev_user_turn_before_step)
        setattr(it_asst_n, "_prev_screen_u8", prev_u8_before_step)
        setattr(it_asst_n, "_prev_cu_action_desc", prev_cu_desc_before_step)
        setattr(it_asst_n, "_prev_has_unfinished_gui", prev_has_unfin_before_step)
        setattr(it_asst_n, "_prev_last_tool_was_reply", prev_was_rep_before_step)
        setattr(it_asst_n, "_prev_last_reply_continue", prev_rep_cont_before_step)
        d_sess.history_items.append(it_asst_n)
        d_sess.step_count += 1
        setattr(d_sess, "_slot_live_dirty_for_step", -1)

        parsed = parse_qwen_tool_call(
            reply_txt,
            screen_w=d_sess.screen_w,
            screen_h=d_sess.screen_h,
            coord_space="norm1000",
        )
        reply_meta = self._classify_reply_and_track_gui(d_sess, parsed, has_voice=bool(has_voice))
        tot_gen_n = max(1, len(gen_ids) - prefilled_tc_n) + think_toks
        res_n = {
            "session_id": d_sess.session_id,
            "step": d_sess.step_count,
            "user_turn": d_sess.user_turn_count,
            "rolled_back_unexecuted_step": rolled_back_step,
            "rollback_ms": round(rollback_ms, 3),
            "raw_output": reply_txt,
            "thinking_text": think_txt,
            "thinking_tokens": think_toks,
            "parsed": parsed,
            "is_reply_tool": reply_meta["is_reply_tool"],
            "reply_text": reply_meta["reply_text"],
            "should_continue_gui": reply_meta["should_continue_gui"],
            "silent_auto_continue": bool(reply_meta.get("silent_auto_continue", False)),
            "screen_unchanged": bool(unchanged_notice_txt),
            "screen_unchanged_notice": unchanged_notice_txt,
            "gate_end_prob": gate_prob,
            "audio_chunks": c_mid,
            "pre_streamed_audio_chunks": used_stream_chunks,
            "gen_tokens": tot_gen_n,
            "pure_decode_ms": round(pure_dec_ms, 2),
            "pure_decode_tps": round(tot_gen_n / max(1e-6, pure_dec_ms / 1000.0), 2),
            "server_wall_eot_to_tool_ms": round(wall_eot_ms, 1),
            "post_speech_to_tool_call_ms": round(wall_eot_ms, 1),
            "hear_tower_ms": round(hear_ms, 1),
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(pure_dec_ms, 1),
            "inline_screen_ms": round(inline_screen_ms, 1),
            "screen_pre_encoded": used_pre_mid,
            "folded_this_step": folded_now,
            "total_folded_images": d_sess.total_folded_images,
            "mtp_spec_stats": spec_stats,
            "voice_reply_wav_b64": None,
        }
        res_n.update(self._context_telemetry(d_sess, rule_compressed_now=rule_compressed_now))
        return res_n


def make_keepalive_handler(
    harness: LiveHarness,
    gpu_exec: MainThreadGPUExecutor,
    meta_info: Dict[str, Any],
):
    import socket
    from pathlib import Path
    import sys

    code_root = str(Path(__file__).resolve().parents[2])
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    from shared.duplex_http import dispatch_binary

    class KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            try:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
            super().setup()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            reason = self.responses.get(code, ("OK", ""))[0]
            hdr = (
                f"HTTP/1.1 {code} {reason}\r\n"
                f"Content-Type: application/json; charset=utf-8\r\n"
                f"Content-Length: {len(raw)}\r\n"
                f"Connection: keep-alive\r\n\r\n"
            ).encode("latin-1")
            self.wfile.write(hdr + raw)
            self.wfile.flush()

        def do_GET(self) -> None:
            if self.path == "/health":
                live_meta = dict(meta_info)
                live_meta["ultrawide_letterbox_16x9"] = True
                live_meta["hot_reload_supported"] = True
                live_meta["hot_policy_version"] = str(
                    (getattr(harness, "_hot_policy_cfg", {}) or {}).get("version") or ""
                )
                live_meta["hot_policy_hash"] = str(getattr(harness, "_hot_policy_hash", ""))
                live_meta["hot_policy_source"] = str(getattr(harness, "_hot_policy_source", ""))
                self._send_json(200, live_meta)
            elif self.path == "/v1/duplex/hot_reload":
                self._send_json(
                    200,
                    {
                        "hot_reload_supported": True,
                        "policy_version": str(
                            (getattr(harness, "_hot_policy_cfg", {}) or {}).get("version") or ""
                        ),
                        "policy_hash": str(getattr(harness, "_hot_policy_hash", "")),
                        "policy_source": str(getattr(harness, "_hot_policy_source", "")),
                        "active_policy": getattr(harness, "_hot_policy_cfg", {}),
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            try:
                if dispatch_binary(self, harness, gpu_exec, oss=True):
                    return
                body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
                if self.path == "/v1/duplex/reset":
                    sess = gpu_exec.submit_sync(
                        harness.create_session,
                        session_id=body.get("session_id"),
                        screen_w=int(body.get("screen_w", 1920)),
                        screen_h=int(body.get("screen_h", 1080)),
                        image_max=int(body.get("image_max", 24)),
                        fold_size=int(body.get("fold_size", 16)),
                        temperature=float(body.get("temperature", 0.0)),
                        thinking_mode=str(body.get("thinking_mode", "non-thinking")),
                        thinking_effort=str(body.get("thinking_effort", "low")),
                        thinking_budget=int(body.get("thinking_budget", 100)),
                        enable_reply_tool=bool(body.get("enable_reply_tool", False)),
                        disable_wait_tool=bool(body.get("disable_wait_tool", False)),
                        enable_audio_cap=bool(body.get("enable_audio_cap", False)),
                        lang=str(body.get("lang", "zh")),
                        compress_threshold_ratio=float(body.get("compress_threshold_ratio", 0.80)),
                        keep_recent_tool_rounds=int(body.get("keep_recent_tool_rounds", 20)),
                        hot_harness_override=body.get("hot_harness_override"),
                    )
                    rst_out = {"session_id": sess.session_id, "status": "reset"}
                    rst_out.update(harness._context_telemetry(sess))
                    self._send_json(200, rst_out)
                elif self.path == "/v1/duplex/config":
                    res = gpu_exec.submit_sync(
                        harness.update_session_config,
                        session_id=body.get("session_id"),
                        temperature=body.get("temperature"),
                        thinking_mode=body.get("thinking_mode"),
                        thinking_effort=body.get("thinking_effort"),
                        thinking_budget=body.get("thinking_budget"),
                        enable_reply_tool=body.get("enable_reply_tool"),
                        disable_wait_tool=body.get("disable_wait_tool"),
                        enable_audio_cap=body.get("enable_audio_cap"),
                        lang=body.get("lang"),
                        image_max=body.get("image_max"),
                        fold_size=body.get("fold_size"),
                        compress_threshold_ratio=body.get("compress_threshold_ratio"),
                        keep_recent_tool_rounds=body.get("keep_recent_tool_rounds"),
                        hot_harness_override=body.get("hot_harness_override"),
                    )
                    self._send_json(200, res)
                elif self.path == "/v1/duplex/hot_reload":
                    res = gpu_exec.submit_sync(
                        harness.apply_hot_reload_live,
                        runtime_override=body.get("hot_harness_override")
                        if "hot_harness_override" in body
                        else (body if ("prompts" in body or "harness_rules" in body) else None),
                        clear_runtime_override=bool(body.get("clear_runtime_override", False)),
                        force=bool(body.get("force", True)),
                    )
                    self._send_json(200, res)
                elif self.path == "/v1/duplex/pre_encode_screen":
                    res = gpu_exec.submit_sync(
                        harness.pre_encode_screen_any_turn,
                        session_id=body["session_id"],
                        screenshot=body["screenshot"],
                        frame_id=str(body.get("frame_id", "")),
                    )
                    self._send_json(200, res)
                elif self.path == "/v1/duplex/pre_stream_audio":
                    s_id = str(body["session_id"])
                    st_id = str(body["stream_id"])
                    res = harness.pre_stream_hear_nonblocking(
                        session_id=s_id,
                        stream_id=st_id,
                        pcm16_16k_b64=body.get("pcm16_16k_b64"),
                        pcm16_delta_b64=body.get("pcm16_delta_b64"),
                        offset_bytes=int(body.get("offset_bytes", 0)),
                        lang=str(body.get("lang", "zh")),
                    )
                    if res.get("ready_for_commit"):
                        gpu_exec.submit_fire_and_forget(harness.try_precommit_hear_stream, s_id, st_id)
                        res["status"] = "queued_commit"
                    self._send_json(200, res)
                elif self.path in ("/v1/duplex/step_live", "/v1/duplex/step"):
                    sid = body["session_id"]
                    res = gpu_exec.submit_sync(
                        harness.step_live,
                        session_id=sid,
                        screenshot=body.get("screenshot"),
                        frame_id=str(body.get("frame_id", "")),
                        pcm16_16k_b64=body.get("pcm16_16k_b64"),
                        pcm16_delta_b64=body.get("pcm16_delta_b64"),
                        pcm16_offset_bytes=int(body.get("pcm16_offset_bytes", 0)),
                        audio_wav=body.get("audio_wav"),
                        stream_id=str(body.get("stream_id", "")),
                        lang=str(body.get("lang", "zh")),
                        fast_direct_tool_call=body.get("fast_direct_tool_call"),
                        max_new_tokens=int(body.get("max_new_tokens", 2048)),
                        temperature=body.get("temperature"),
                        thinking_mode=body.get("thinking_mode"),
                        thinking_effort=body.get("thinking_effort"),
                        thinking_budget=body.get("thinking_budget"),
                        enable_reply_tool=body.get("enable_reply_tool"),
                        disable_wait_tool=body.get("disable_wait_tool"),
                        enable_audio_cap=body.get("enable_audio_cap"),
                        rollback_unexecuted_step=body.get("rollback_unexecuted_step"),
                        synthesize_voice_reply=bool(body.get("synthesize_voice_reply", False)),
                    )
                    self._send_json(200, res)
                    gpu_exec.submit_fire_and_forget(harness.flush_pending_session_commit, sid)
                else:
                    self._send_json(404, {"error": f"unknown endpoint {self.path}"})
            except Exception as exc:
                import traceback

                traceback.print_exc()
                self._send_json(500, {"error": type(exc).__name__})

    return KeepAliveHandler


def main() -> None:
    args = parse_server_args()
    if args.check:
        return
    if args.precompile_only:
        from fast_qwen4_kernels import get_qwen4_fast_ext

        if get_qwen4_fast_ext() is None:
            raise RuntimeError("Building the Qwen4 kernels requires CUDA")
        return
    import datetime

    t_boot = time.perf_counter()
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=48))
    tp_rank = dist.get_rank()
    tp_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", tp_rank))
    assert tp_size in (2, 4, 8), f"Live Server requires world_size in {{2,4,8}}, got {tp_size}"
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    harness = LiveHarness(
        ckpt_path=args.ckpt,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=dist.group.WORLD,
        device=device,
        qwen4_dir=args.qwen4_dir,
        thinker_dir=args.thinker_dir,
        streaming_aut=args.streaming_aut,
        cam_weights=args.cam_weights,
        mtp_draft_k=args.mtp_draft_k,
        max_seq_len=args.max_seq_len,
        protocol=args.protocol,
        enable_p2p=(not args.disable_p2p),
    )

    if tp_rank > 0:
        harness.run_worker_daemon_rank1()
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)

    rng = np.random.default_rng(42)
    im_w = Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
    print("[LiveServer] Warming Qwen3-Omni Streaming Hearing + ViT + Qwen4 decoding...", flush=True)
    for _pre_b, _tail_samps in ((26240, 3200), (26240, 11520)):
        tot_samps = (_pre_b // 2) + _tail_samps
        raw_w = (rng.normal(0.0, 0.03, tot_samps) * 32767).astype("<i2").tobytes()
        harness.create_session(session_id="_warmup", screen_w=1280, screen_h=720)
        harness.pre_encode_screen_any_turn(session_id="_warmup", screenshot=im_w, frame_id="w0")
        if _pre_b > 0:
            d0 = base64.b64encode(raw_w[:_pre_b]).decode("ascii")
            harness.pre_stream_audio_blocks(
                session_id="_warmup", stream_id="sw0", pcm16_delta_b64=d0, offset_bytes=0, lang="zh"
            )
        d1 = base64.b64encode(raw_w[_pre_b:]).decode("ascii")
        r_w = harness.step_live(
            session_id="_warmup",
            frame_id="w0",
            stream_id="sw0" if _pre_b > 0 else "",
            pcm16_delta_b64=d1,
            pcm16_offset_bytes=_pre_b,
            max_new_tokens=64,
        )
        harness.flush_pending_session_commit("_warmup")
    # Keep the normal 2,600-token warm-up unless a short custom context has less room.
    harness._rpc_clone_slot(SLOT_SYS, SLOT_LIVE)
    warm = harness.engine.arena_meta[SLOT_LIVE]
    space = harness.engine.max_seq_len - max(warm.computed_len, warm.mrope_pos) - 64
    if space > 0:
        harness._rpc_prefill(SLOT_LIVE, [100] * min(2600, space))
    harness._rpc_reset_slot(SLOT_LIVE)
    harness.active_session = None

    print(
        f"[LiveServer] Warmup complete in {time.perf_counter() - t_boot:.1f}s! "
        f"eot_ms={r_w['server_wall_eot_to_tool_ms']}ms (hear={r_w['hear_tower_ms']}ms, "
        f"pf={r_w['prefill_ms']}ms, dec={r_w['decode_ms']}ms, tps={r_w['pure_decode_tps']} tok/s, toks={r_w['gen_tokens']})",
        flush=True,
    )

    meta_info = {
        "status": "ok",
        "ready": True,
        "architecture": "Skydive-Neo-OSS",
        "supports_hot_reload": True,
        "supports_reuse_last_screen": True,
        "model": "Skydive-Neo-OSS",
        "protocol": harness.protocol,
        "l0_embed": hasattr(harness.bridges, "link_A_L_embed"),
        "p2p_allreduce": bool(getattr(getattr(harness.engine, "p2p", None), "enabled", False)),
        "tp_size": int(harness.tp_size),
        "device": f"cuda:{device.index}",
        "gpu_name": torch.cuda.get_device_name(device),
        "bridges_ckpt": args.ckpt.name,
        "mtp_ckpt": args.qwen4_dir.name,
        "mtp_draft_k": int(args.mtp_draft_k),
        "max_seq_len": int(harness.engine.max_seq_len),
        "default_image_max": 24,
        "default_fold_size": 16,
        "default_temperature": 0.3,
        "default_thinking_mode": "non-thinking",
        "default_thinking_effort": "low",
        "default_thinking_budget": 100,
        "compress_threshold_ratio": 0.80,
        "keep_recent_tool_rounds": 20,
        "is_qwen4": True,
        "is_omni_hearing": True,
        "qwen4_native_protocol": bool(getattr(harness, "qwen4_native_protocol", False)),
        "default_enable_audio_cap": False,
        "tree_mtp_enabled": bool(getattr(harness.engine, "enable_tree_mtp", False)),
        "cuda_graph_mtp_enabled": True,
        "warmup_eot_ms": r_w["server_wall_eot_to_tool_ms"],
        "warmup_decode_tps": r_w["pure_decode_tps"],
    }

    gpu_exec = MainThreadGPUExecutor()
    srv = ThreadingHTTPServer(
        (args.host, args.port), make_keepalive_handler(harness, gpu_exec, meta_info)
    )
    http_thread = threading.Thread(target=srv.serve_forever, name="skydive-neo-tp2-http", daemon=True)
    http_thread.start()
    print(f"Skydive-Neo-OSS listening on {args.host}:{args.port}", flush=True)
    gpu_exec.serve_forever_on_main_thread()


if __name__ == "__main__":
    main()
