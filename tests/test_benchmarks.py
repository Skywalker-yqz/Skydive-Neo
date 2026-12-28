"""Run the OSS benchmark drivers with synthetic responses, in memory. No GPU or service."""

from __future__ import annotations
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import httpx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "oss" / "benchmarks"))
import parity
import audio_desktop
import live_server
from test_protocol import InlineExecutor


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_autospec(parity.LiveHarness, instance=True)
        self.engine.create_session.side_effect = lambda **kw: SimpleNamespace(
            session_id=kw["session_id"]
        )
        self.engine._context_telemetry.return_value = {}
        self.engine.update_session_config.return_value = {}
        self.engine.pre_encode_screen_any_turn.return_value = {}
        self.engine.pre_stream_hear_nonblocking.return_value = {}
        self.engine.step_live.return_value = dict(
            parsed={"action_type": "mouse_move", "arguments": {"coordinate": [16, 20]}},
            raw_output="test",
            gen_tokens=20,
            pure_decode_tps=100,
            is_reply_tool=False,
            server_wall_eot_to_tool_ms=100.0,
            context_tokens=24000,
            total_rule_compressions=1,
            total_folded_images=6,
            folded_this_step=True,
        )

    def test_parity_suites(self):
        buf = io.BytesIO()
        probe = (torch.ones(4096), torch.arange(256), torch.ones(256))
        with redirect_stdout(io.StringIO()):
            cases = parity.run_all_suites_rank0(self.engine, [probe])
            torch.save(cases, buf)
            buf.seek(0)
            ref = torch.load(buf, map_location="cpu", weights_only=True)
            rep = parity.compare_records(ref, cases, quant_mode="bf16")
        self.assertEqual(
            [len(cases[k]) for k in ("trajectories", "multi_image", "multi_audio")],
            [3, 2, 3],
        )
        self.assertIn("summary", rep)
        self.assertEqual(
            self.engine.flush_pending_session_commit.call_count,
            self.engine.step_live.call_count,
        )

    def test_audio_requests(self):
        health = {
            "ready": True,
            "architecture": "Skydive-Neo-OSS",
            "max_seq_len": 131072,
        }
        handler = live_server.make_keepalive_handler(
            self.engine, InlineExecutor(), health
        )

        def handle(r):
            req = handler.__new__(handler)
            req.path = r.url.path
            req.headers = r.headers
            req.rfile = io.BytesIO(r.content)
            req.wfile = io.BytesIO()
            if r.method == "GET":
                req.do_GET()
            else:
                req.do_POST()
            header, body = req.wfile.getvalue().split(b"\r\n\r\n", 1)
            self.assertEqual(int(header.split()[1]), 200, body)
            return httpx.Response(200, content=body)

        url = "http://127.0.0.1:18710"
        with (
            tempfile.TemporaryDirectory() as tmp,
            httpx.Client(base_url=url, transport=httpx.MockTransport(handle)) as client,
        ):
            args = SimpleNamespace(
                url=url,
                report=Path(tmp) / "report.json",
                decode_target=999,
                react_ms=432,
                fold_ms=540,
                compress_ms=590,
            )
            with (
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as ex,
            ):
                # A mocked step cannot solve the tasks or meet the token rate.
                audio_desktop.run(client, args)
            self.assertEqual(ex.exception.code, 1)
            report = json.loads(args.report.read_text(encoding="utf-8"))[
                "sla_verification"
            ]
            self.assertEqual(report["react_e2e_ms"]["target"], "<= 432 ms")
            self.assertFalse(report["decode_tps"]["passed"])
            self.assertEqual(report["local_audio_tasks"]["total_count"], 3)
            self.assertGreater(self.engine.step_live.call_count, 20)
            self.assertTrue(self.engine.pre_stream_hear_nonblocking.called)


if __name__ == "__main__":
    unittest.main()
