"""CPU-only OSS component checks. Set SKYDIVE_MODEL to include the real tokenizer and bridge."""

from __future__ import annotations

import os
import sys
import time
import random
import tempfile
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import numpy as np
import soundfile as sf
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "oss/server"))
sys.path.insert(0, str(ROOT / "oss/benchmarks"))
import live_server
import duplex
from desktop_tools import parse_qwen_tool_call, compute_ultrawide_16x9_letterbox
import tp_qwen4_mtp_engine as engine
from settings import parse_server_args, launch_command
from skydive_paths import QWEN4_MODEL_DIR_DEFAULT, BRIDGE
from episodes import (
    LocalWavSource,
    PairedTeacherStudentBuilderQwen4,
    pack_paired_docs_cpu,
    LazyJsonlEpisodeList,
    Stage1PackDataset,
    Stage2PackDataset,
)
from losses import (
    compute_paired_teacher_distill_loss,
    compute_student_only_packed_ce_loss,
)


class Args(unittest.TestCase):
    def test_worker_contract(self):
        with patch.dict(os.environ, {}, clear=False):
            launcher = parse_server_args(
                [
                    "--model-dir",
                    "path with spaces",
                    "--print-command",
                    "--quant",
                    "int8",
                    "--port",
                    "19991",
                    "--master-port",
                    "29991",
                    "--mtp-draft-k",
                    "7",
                    "--thinker-split",
                    "12",
                    "--max-seq-len",
                    "32768",
                    "--reserve-gb",
                    "9",
                    "--disable-p2p",
                    "--tp",
                    "4",
                    "--policy",
                    str(ROOT / "oss/Config/hot_harness.json"),
                ],
                launcher=True,
            )
            cmd = launch_command(launcher)
            self.assertIn("--nproc-per-node=4", cmd)
            self.assertIn("--master-port=29991", cmd)
            with patch("settings.check_paths") as validate:
                worker = parse_server_args(
                    cmd[cmd.index(str(ROOT / "oss/server/live_server.py")) + 1 :]
                )
            validate.assert_called_once()
            for k in vars(worker):
                self.assertEqual(getattr(worker, k), getattr(launcher, k), k)
            self.assertIn("path with spaces", str(worker.streaming_aut))

    def test_invalid_flags(self):
        import contextlib, io

        for pair in [
            ("--tp", "3"),
            ("--tp", "8", "--quant", "hybrid"),
            ("--tp", "8", "--quant", "int8"),
            ("--max-seq-len", "1048580"),
            ("--port", "0"),
            ("--port", "29782"),
            ("--mtp-draft-k", "12"),
            ("--reserve-gb", "nan"),
            ("--quant", "invalid"),
            ("--thinker-split", "25"),
            ("--protocol", "invalid"),
            ("--disable-p2p", "--use-p2p-engine"),
            ("--max-seq-len", "53"),
            ("--check", "--precompile-only"),
        ]:
            with (
                self.subTest(args=pair),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_server_args(list(pair), launcher=True)


class Selection(unittest.TestCase):
    def test_masked_and_unmasked(self):
        e = object.__new__(engine.TPShardedQwen4MTPEngine)
        e.device = torch.device("cpu")
        e.tp_rank = 0
        e.tp_size = 2
        e.tp_group = None
        e.vocab_offset = 0
        e.last_hidden_arena = {engine.SLOT_LIVE: torch.tensor([[[4.0, 5.0, 6.0]]])}
        e.lm_head_local = torch.eye(3)
        e._argmax_local_bufs = {1: torch.zeros((1, 1, 2))}
        e._argmax_gather_bufs = {1: torch.zeros((2, 1, 2))}
        e.p2p = engine.Qwen4NVSwitchP2PGroup(
            tp_rank=0,
            tp_size=2,
            tp_group=None,
            device=e.device,
            ext=None,
            enable_p2p=False,
        )

        def gather(t, v, **kw):
            for other in t:
                other.copy_(v)

        def gather_into(t, v, **kw):
            t.copy_(v.expand_as(t))

        with (
            patch.object(engine.dist, "all_gather", gather),
            patch.object(engine.dist, "all_gather_into_tensor", gather_into),
        ):
            self.assertEqual(
                e._tp_argmax_m(e.last_hidden_arena[engine.SLOT_LIVE][0], 1).item(), 2
            )
            for temperature in [0.0, 0.3]:
                self.assertEqual(
                    e.sample_live_next_token_masked(
                        torch.tensor([False, True, False]), temperature=temperature
                    ),
                    1,
                )

    def test_actions(self):
        raw = "<tool_call>\n<function=computer_use>\n<parameter=action>click</parameter>\n<parameter=coordinate>[500,500]</parameter>\n</function>\n</tool_call>"
        a = parse_qwen_tool_call(raw, screen_w=1280, screen_h=720)
        self.assertEqual(a["action_type"], "left_click")
        self.assertEqual(a["pixel_coordinate"], [640, 360])
        self.assertTrue(compute_ultrawide_16x9_letterbox(3440, 1440)[-1] > 0)
        self.assertEqual(
            parse_qwen_tool_call(raw.replace("click", "mouse_move"))["action_type"],
            "mouse_move",
        )


@unittest.skipUnless(
    QWEN4_MODEL_DIR_DEFAULT.is_dir() and BRIDGE.is_file(),
    "Set SKYDIVE_MODEL to a local bundle",
)
class ModelFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        eng = create_autospec(engine.TPShardedQwen4MTPEngine)
        obj = eng.return_value
        obj.max_seq_len = 131072
        obj.vocab_offset = 124160
        obj.vocab_local = 124160
        obj.arena_meta = [
            SimpleNamespace(computed_len=0, has_pending_mtp=False) for _ in range(6)
        ]
        with (
            patch.object(duplex, "TPShardedQwen4MTPEngine", eng),
            patch.object(torch.cuda, "set_device"),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.distributed, "barrier"),
        ):
            cls.h = live_server.LiveHarness(
                ckpt_path=BRIDGE,
                tp_rank=1,
                tp_size=2,
                tp_group=None,
                device=torch.device("cpu"),
            )
        assert obj.prefill_chunk.call_count == 2

    def test_gui_adapter_contract(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        import gui_adapter

        with (
            tempfile.TemporaryDirectory(prefix="simulated gui ") as temp,
            patch.dict(os.environ, {}),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            audio = Path(temp) / "t_1.wav"
            sf.write(audio, np.zeros(8000, dtype=np.float32), 16000)
            mf = Path(temp) / "tasks.jsonl"
            row = json.dumps({"task_id": "t_1", "text": "Open once."})
            mf.write_text(row + "\n", encoding="utf-8")
            opts = [
                "--input-mode",
                "voice",
                "--effort",
                "off",
                "--osworld-manifest",
                str(mf),
                "--osworld-wav-dir",
                temp,
                "--check",
            ]
            with patch.object(
                gui_adapter, "check_pairs", wraps=gui_adapter.check_pairs
            ) as pairs:
                a = gui_adapter.parse_args(opts)
                self.assertEqual(
                    (a.port, a.mtp_draft_k, a.max_seq_len), (18080, 3, 32768)
                )
                pairs.assert_called_once_with(mf, Path(temp))
            a = gui_adapter.parse_args(
                [
                    "--check",
                    "--input-mode",
                    "text",
                    "--effort",
                    "high",
                    "--port",
                    "19876",
                    "--max-seq-len",
                    "65536",
                    "--mtp-draft-k",
                    "5",
                ]
            )
            self.assertEqual((a.port, a.mtp_draft_k, a.max_seq_len), (19876, 5, 65536))
            self.assertEqual(os.environ["OSWORLD_PURE_TEXT"], "1")
            mf.write_text(row + "\n" + row + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                gui_adapter.check_pairs(mf, Path(temp))
            for bad in (
                ["--input-mode", "voice", "--check"],
                opts + ["--effort", "xhigh"],
            ):
                with self.assertRaises(SystemExit) as result:
                    gui_adapter.parse_args(bad)
                self.assertEqual(result.exception.code, 2)

    def test_spoken_instruction_mapping(self):
        h = self.h
        sentence = "Open only the empty example."
        msg = "Instruction: " + sentence + "\n\nPrevious actions: none"
        payload = {"messages": [{"role": "user", "content": msg}]}
        with (
            tempfile.TemporaryDirectory(prefix="voice test ") as temp,
            patch.object(h, "_rpc_prefill") as prefill,
            patch.object(h, "_rpc_clone_slot"),
            patch.object(
                h,
                "_decode_tp2_assistant_turn",
                return_value=("ok", None, None, 1, None, None, None, None),
            ),
            patch.object(h, "_tok_dt", wraps=h._tok_dt) as tokenizer,
            patch.object(
                h, "hear_cache", {"t_1": {"n_chunks": 2, "a_station_feats": []}}
            ),
            patch.dict(
                os.environ,
                {"OSWORLD_PURE_TEXT": "0", "OSWORLD_REASONING_EFFORT": "off"},
            ),
            patch.object(h, "osworld_instr_to_voice", {}),
        ):
            wav = Path(temp) / "t_1.wav"
            sf.write(wav, np.zeros(8000, dtype=np.float32), 16000)
            with self.assertRaisesRegex(RuntimeError, "VOICE-ONLY"):
                h.chat_completions_voice_only(payload)
            h.osworld_instr_to_voice[sentence] = ("t_1", wav, "en")
            result = h.chat_completions_voice_only(payload)
            self.assertEqual(result["object"], "chat.completion")
            self.assertTrue(
                all(sentence not in call.args[0] for call in tokenizer.call_args_list)
            )
            calls = [
                item for item in prefill.call_args_list if "a_src_1d" in item.kwargs
            ]
            self.assertEqual(len(calls), 1)
            idx = calls[0].kwargs["a_src_1d"].tolist()
            self.assertEqual([x for x in idx if x >= 0], [0, 1])
            os.environ["OSWORLD_PURE_TEXT"] = "1"
            tokenizer.reset_mock()
            prefill.reset_mock()
            h.chat_completions_voice_only(payload)
            self.assertTrue(
                any(sentence in call.args[0] for call in tokenizer.call_args_list)
            )
            self.assertFalse(
                any("a_src_1d" in call.kwargs for call in prefill.call_args_list)
            )

    def test_native_header_and_policy(self):
        h = self.h
        self.assertTrue(h.qwen4_native_protocol)
        self.assertEqual((h.tool_call_open_id, h.tool_call_close_id), (248058, 248059))
        self.assertEqual(len(h._qwen4_sys_Maps), 12)
        self.assertTrue(all(len(v) == 4 for v in h._qwen4_sys_Maps.values()))
        self.assertEqual(len(h.bridges.state_dict()), 549)
        self.assertNotIn(str(ROOT), h._hot_policy_source)
        self.assertEqual(len(h.l_layer_to_st), 16)
        with (
            patch.object(h, "_rpc_prefill"),
            patch.object(h, "_rpc_reset_slot"),
            patch.object(torch.cuda, "synchronize"),
        ):
            s = h.create_session(
                session_id="demo",
                enable_audio_cap=True,
                thinking_mode="thinking",
                thinking_effort="high",
                lang="en",
            )
            self.assertTrue(h._context_telemetry(s)["enable_audio_cap"])
            self.assertEqual(
                h.sys_prefix_ids,
                h._qwen4_sys_Maps[("high", True, "en")][(False, False)],
            )
            result = h.reload_hot_prompts_and_policy(
                runtime_override={"version": "test"}
            )
            self.assertTrue(result["reloaded"])
            self.assertEqual(result["policy_version"], "test")
            h.reload_hot_prompts_and_policy(clear_runtime_override=True)

    def test_continued_tool_call(self):
        h = self.h
        with (
            patch.object(h, "_rpc_prefill"),
            patch.object(h, "_rpc_reset_slot"),
            patch.object(torch.cuda, "synchronize"),
        ):
            session = h.create_session(
                session_id="long-action",
                thinking_mode="thinking",
                thinking_effort="high",
                thinking_budget=32,
            )
            prefix = [h.think_close_id, h.tool_call_open_id] + [101] * 286
            with patch.object(
                h,
                "_rpc_decode_speculative",
                side_effect=[(prefix, False, {}, 1.0), ([102], True, {}, 0.5)],
            ) as decode:
                result = h._prefill_and_decode_assistant_turn(
                    session, max_new_tokens=128, eff_temp=0.0, t_pf0=time.perf_counter()
                )
            self.assertEqual(decode.call_count, 2)
            self.assertTrue(result[1])
            self.assertEqual(result[0][-1], 102)

    def test_local_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sf.write(d / "example.wav", np.zeros(7680, dtype=np.float32), 16000)
            Image.new("RGB", (160, 90), "white").save(d / "frame.png")
            sample = {
                "turns": [
                    {
                        "role": "user",
                        "wav": "example.wav",
                        "image": "frame.png",
                        "audio_text": "Say yes.",
                    },
                    {"role": "assistant", "body": "Yes."},
                ]
            }
            f = d / "sample.jsonl"
            f.write_text(json.dumps(sample) + "\n", encoding="utf-8")
            rows = LazyJsonlEpisodeList(f)
            builder = PairedTeacherStudentBuilderQwen4(
                self.h.tokenizer, LocalWavSource(d)
            )
            doc = builder.build_doc(rows[0], rng=random.Random(0), is_eval=True)
            self.assertEqual(doc["n_chunks"], 2)
            pk = pack_paired_docs_cpu([doc])
            self.assertEqual(pk["n_docs"], 1)
            self.assertEqual(int((pk["a_src_idx"] >= 0).sum()), 2)
            self.assertEqual(pk["t_ids"].shape[-1], pk["pos_3d_T_cpu"].shape[-1])
            for ds, mode in ((Stage1PackDataset, "ce"), (Stage2PackDataset, "kl")):
                one = next(
                    iter(
                        ds(
                            rows,
                            builder,
                            rank=0,
                            world=1,
                            target_pack_tokens=8,
                            max_pack_tokens=16384,
                        )
                    )
                )
                self.assertEqual(one["pack_mode"], mode)
            # A compact vocabulary exercises both losses without a language-model forward or update.
            pk["kl_gt"] = pk["kl_gt"] % 13
            student = torch.randn(1, pk["s_ids"].shape[-1], 8)
            teacher = torch.randn(1, pk["t_ids"].shape[-1], 8)
            head = torch.randn(13, 8)
            l_ce, _ = compute_student_only_packed_ce_loss(student, pk, head)
            l_kl, _ = compute_paired_teacher_distill_loss(
                student,
                teacher,
                pk,
                head,
                w_kl=1.0,
                w_asst_hid=0.5,
                w_anchor_hid=1.0,
                w_ce=0.04,
            )
            self.assertTrue(torch.isfinite(l_ce) and torch.isfinite(l_kl))


if __name__ == "__main__":
    unittest.main()
