"""Binary HTTP requests from the desktop clients. No model imports or network I/O."""

from __future__ import annotations
import base64

BINARY_ROUTES = {
    "/v1/duplex/" + name for name in ("pre_encode_screen_bin", "pre_stream_audio_bin", "step_live_bin")
}


def _flag(h, key):
    raw = h.get(key)
    return str(raw).strip().lower() in ("1", "true", "yes") if raw is not None else None


def _pcm_text(data):
    return None if data is None else base64.b64encode(data).decode("ascii")


def parse_step(headers, raw: bytes, *, oss: bool):
    """No PCM length means a JPEG-only step. A zero length can finish a pre-streamed utterance."""
    h = headers
    pcm = None
    jpeg = raw
    if "X-Pcm16-Length" in h:
        n = int(h.get("X-Jpeg-Length", "0"))
        m = int(h["X-Pcm16-Length"])
        if n < 0 or m < 0 or n + m != len(raw) or m % 2:
            raise ValueError("Check the JPEG and PCM16 byte counts")
        jpeg = raw[:n]
        pcm = raw[n:]
    rollback = int(h.get("X-Rollback-Step", "0"))
    options = dict(
        session_id=str(h.get("X-Session-Id", "")),
        screenshot=jpeg or None,
        frame_id=str(h.get("X-Frame-Id", "")),
        pcm16_offset_bytes=int(h.get("X-Pcm16-Offset-Bytes", "0")),
        stream_id=str(h.get("X-Stream-Id", "")),
        lang=str(h.get("X-Lang", "zh")),
        fast_direct_tool_call=_flag(h, "X-Fast-Direct-Tool-Call"),
        max_new_tokens=int(h.get("X-Max-New-Tokens", "2048" if oss else "96")),
        temperature=float(h["X-Temperature"]) if "X-Temperature" in h else None,
        thinking_mode=h.get("X-Thinking-Mode"),
        thinking_effort=h.get("X-Thinking-Effort"),
        thinking_budget=int(h["X-Thinking-Budget"]) if "X-Thinking-Budget" in h else None,
        enable_reply_tool=_flag(h, "X-Enable-Reply-Tool"),
        disable_wait_tool=_flag(h, "X-Disable-Wait-Tool"),
        rollback_unexecuted_step=rollback if rollback > 0 else None,
    )
    if oss:
        options.update(
            pcm16_raw_delta=pcm,
            enable_audio_cap=_flag(h, "X-Enable-Audio-Cap"),
            reuse_last_screen=bool(_flag(h, "X-Reuse-Last-Screen")),
        )
    else:
        options.update(pcm16_delta_b64=_pcm_text(pcm))
    return options


def dispatch_binary(request, harness, executor, *, oss):
    """Preserve each engine's original submission queue and audio representation."""
    if request.path not in BINARY_ROUTES:
        return False
    h = request.headers
    length = int(h.get("Content-Length", "0"))
    raw = request.rfile.read(length) if length > 0 else b""
    if length != len(raw):
        request._send_json(400, {"error": "Truncated payload"})
        return True
    sid = str(h.get("X-Session-Id", ""))
    stream = str(h.get("X-Stream-Id", ""))
    if request.path.endswith("/pre_encode_screen_bin"):
        result = executor.submit_sync(
            harness.pre_encode_screen_any_turn,
            session_id=sid,
            screenshot=raw,
            frame_id=str(h.get("X-Frame-Id", "")),
        )
    elif request.path.endswith("/pre_stream_audio_bin"):
        kwargs = dict(
            session_id=sid,
            stream_id=stream,
            offset_bytes=int(h.get("X-Offset-Bytes", "0")),
            lang=str(h.get("X-Lang", "zh")),
        )
        if oss:
            result = harness.pre_stream_hear_nonblocking(pcm16_raw_delta=raw, **kwargs)
            if result.get("ready_for_commit"):  # queued only when enough audio has arrived
                executor.submit_fire_and_forget(harness.try_precommit_hear_stream, sid, stream)
                result["status"] = "queued_commit"
        else:
            result = executor.submit_sync(
                harness.pre_stream_audio_blocks, pcm16_delta_b64=_pcm_text(raw), **kwargs
            )
    else:
        try:
            options = parse_step(h, raw, oss=oss)
        except ValueError:
            request._send_json(400, {"error": "Invalid binary step headers or payload lengths"})
            return True
        result = executor.submit_sync(harness.step_live, **options)
        request._send_json(200, result)
        executor.submit_fire_and_forget(harness.flush_pending_session_commit, sid)
        return True
    request._send_json(200, result)
    return True
