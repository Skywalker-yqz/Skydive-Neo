"""Offline duplex contract tests for one backend at a time. No sockets or GPU initialization."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

ROOT = Path(__file__).resolve().parents[1]


def load_backend(arch):
    sys.path.insert(0, str(ROOT / arch / "server"))
    if arch == "oss":
        import live_server as api

        return api, api.LiveHarness
    import skydive_4t_live_server as api

    return api, api.LiveStreamingSkydive4THarnessTP2


class InlineExecutor:
    def submit_sync(self, func, *args, **kwargs):
        return func(*args, **kwargs)

    def submit_fire_and_forget(self, func, *args, **kwargs):
        func(*args, **kwargs)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.mock = create_autospec(Harness, instance=True)
        self.mock.create_session.return_value = SimpleNamespace(session_id="session")
        self.mock._context_telemetry.return_value = {"image_max": 24}
        self.mock.update_session_config.return_value = {"status": "ok"}
        self.mock.pre_encode_screen_any_turn.return_value = {"status": "ok"}
        self.mock.step_live.return_value = {"action_type": "mouse_move"}
        if OSS:
            self.mock.pre_stream_hear_nonblocking.return_value = {"ready_for_commit": True}
            self.mock.apply_hot_reload_live.return_value = {"status": "ok"}
        else:
            self.mock.pre_stream_audio_blocks.return_value = {"status": "ok"}
        cls = API.make_keepalive_handler(self.mock, InlineExecutor(), {"status": "ok", "ready": True})
        self.req = cls.__new__(cls)

    def send(self, route, payload=b"", status=200, headers=None, get=False):
        q = self.req
        q.path = route if route.startswith("/") else "/v1/duplex/" + route
        if not isinstance(payload, bytes):
            payload = json.dumps(payload).encode()
        q.headers = {
            "Content-Length": str(len(payload)),
            "X-Session-Id": "session",
            "X-Stream-Id": "stream",
            "X-Frame-Id": "frame",
            **(headers or {}),
        }
        q.rfile = io.BytesIO(payload)
        q.wfile = io.BytesIO()
        if get:
            q.do_GET()
        else:
            q.do_POST()
        h, body = q.wfile.getvalue().split(b"\r\n\r\n", 1)
        self.assertEqual(int(h.split()[1]), status, body)
        self.assertIn(b"Content-Length: " + str(len(body)).encode(), h)
        return json.loads(body)

    def test_reset_and_config(self):
        self.assertTrue(self.send("/health", get=True)["ready"])
        body = {
            "session_id": "session",
            "thinking_mode": "thinking",
            "disable_wait_tool": True,
            "thinking_budget": 512,
        }
        self.assertEqual(self.send("reset", body)["session_id"], "session")
        self.send("config", body)
        self.assertEqual(self.mock.update_session_config.call_args.kwargs["thinking_budget"], 512)
        self.assertTrue(self.mock.create_session.call_args.kwargs["disable_wait_tool"])
        if OSS:
            self.send("hot_reload", {"hot_harness_override": {"version": "test"}})
            self.mock.apply_hot_reload_live.assert_called_once()
        self.send("unknown", {}, status=404)

    def test_pre_stream(self):
        data = b"\x00\x10\x20\x00"
        self.send("pre_encode_screen_bin", b"JPEG")
        self.mock.pre_encode_screen_any_turn.assert_called_with(
            session_id="session", frame_id="frame", screenshot=b"JPEG"
        )
        result = self.send("pre_stream_audio_bin", data, headers={"X-Offset-Bytes": "8"})
        if OSS:
            self.assertEqual(result["status"], "queued_commit")
            self.mock.try_precommit_hear_stream.assert_called_once_with("session", "stream")
            options = self.mock.pre_stream_hear_nonblocking.call_args.kwargs
            self.assertEqual(options["pcm16_raw_delta"], data)
        else:
            options = self.mock.pre_stream_audio_blocks.call_args.kwargs
            self.assertEqual(base64.b64decode(options["pcm16_delta_b64"]), data)
        self.assertEqual(options["offset_bytes"], 8)
        self.send(
            "pre_stream_audio",
            {"session_id": "session", "stream_id": "stream", "pcm16_delta_b64": "ABAgAA=="},
        )
        self.send("pre_encode_screen", {"session_id": "session", "screenshot": "SlBFRw=="})

    def test_binary_and_json_voice_turn(self):
        pcm = b"\x01\x00" * 8
        h = {
            "X-Jpeg-Length": "4",
            "X-Pcm16-Length": str(len(pcm)),
            "X-Pcm16-Offset-Bytes": "8192",
            "X-Lang": "en",
            "X-Rollback-Step": "3",
            "X-Temperature": "0.3",
            "X-Max-New-Tokens": "64",
            "X-Enable-Reply-Tool": "true",
            "X-Enable-Audio-Cap": "1",
            "X-Fast-Direct-Tool-Call": "0",
        }
        self.send("step_live_bin", b"JPEG" + pcm, headers=h)
        options = self.mock.step_live.call_args.kwargs
        for k, v in {
            "lang": "en",
            "frame_id": "frame",
            "stream_id": "stream",
            "pcm16_offset_bytes": 8192,
            "temperature": 0.3,
            "screenshot": b"JPEG",
            "max_new_tokens": 64,
            "enable_reply_tool": True,
            "rollback_unexecuted_step": 3,
            "fast_direct_tool_call": False,
        }.items():
            self.assertEqual(options[k], v)
        if OSS:
            self.assertTrue(options["enable_audio_cap"])
            self.assertEqual(options["pcm16_raw_delta"], pcm)
        else:
            self.assertEqual(base64.b64decode(options["pcm16_delta_b64"]), pcm)
        self.mock.flush_pending_session_commit.assert_called_once_with("session")
        self.send(
            "step_live",
            {
                "session_id": "session",
                "pcm16_delta_b64": "AQABAA==",
                "pcm16_offset_bytes": 128,
                "stream_id": "stream",
            },
        )
        self.assertEqual(self.mock.step_live.call_args.kwargs["pcm16_offset_bytes"], 128)
        self.send("step", {"session_id": "session", "screenshot": "SlBFRw=="})

    def test_empty_delta_differs_from_gui_only_step(self):
        key = "pcm16_raw_delta" if OSS else "pcm16_delta_b64"
        self.send("step_live_bin", b"JPEG", headers={"X-Jpeg-Length": "4", "X-Pcm16-Length": "0"})
        self.assertEqual(self.mock.step_live.call_args.kwargs[key], b"" if OSS else "")
        self.send("step_live_bin", b"JPEG")
        self.assertIsNone(self.mock.step_live.call_args.kwargs[key])
        if OSS:
            self.send("step_live_bin", b"", headers={"X-Reuse-Last-Screen": "true"})
            self.assertTrue(self.mock.step_live.call_args.kwargs["reuse_last_screen"])

    def test_malformed_delta(self):
        self.send(
            "step_live_bin", b"J", headers={"X-Jpeg-Length": "1", "X-Pcm16-Length": "2"}, status=400
        )
        self.mock.step_live.assert_not_called()


ARCH = "oss"


def setUpModule():
    global API, Harness, OSS
    API, Harness = load_backend(ARCH)
    OSS = ARCH == "oss"


if __name__ == "__main__":
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--arch", choices=("oss", "internal"), default="oss")
    args, rest = p.parse_known_args()
    ARCH = args.arch
    unittest.main(argv=[sys.argv[0], *rest])
