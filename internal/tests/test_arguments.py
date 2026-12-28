"""Exercise the public entry points without hardware, user data or model downloads."""

import contextlib
import inspect
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.distributed import run as torchrun

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import skydive_4t_live_server as live
import duplex_gui_harness as single
import duplex_gui_harness_tp2 as tp
import run_skydive_bench_12 as bench12
import run_skydive_bench_12_tp2 as bench12tp
import run_skydive_real_20_tp2 as real20
import run_mac_tp8_bench_and_eval as replay
import run_mac_live_voice_e2e as desktop_test
import build_skydive_real_20 as simulator
import train_bridge
import train_mtp
import mac_skydive_4t_voice_agent as client
import skydive_paths as paths


class Captured(Exception):
    """Stop just before constructing hardware-dependent objects."""


class Arguments(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="Skydive 测试 ")
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name).resolve()
        self.model = self.tmp / "My Model"
        self.audio = self.model / "audio"
        self.vlm = self.model / "vlm"
        self.bridge = self.model / paths.BRIDGE.name
        self.head = self.model / paths.DISTILLED_MTP.name
        self.audio.mkdir(parents=True)
        self.vlm.mkdir()
        for folder in (self.audio, self.vlm):
            for name in ("config.json", "model.safetensors.index.json"):
                (folder / name).write_text("{}")
        for file in (
            self.bridge,
            self.head,
            self.audio / "prompts.json",
            self.audio / "campplus.bin",
            self.vlm / "embed_norm_head.safetensors",
        ):
            file.touch()
        self.capture = self.tmp / "Capture argv"
        self.capture.write_text('#!/bin/bash\nprintf \'%s\\0\' "$SKYDIVE_MODEL" "$@"\n')
        self.capture.chmod(0o700)
        self.results = ["--out-dir", self.tmp / "out"]
        self.launcher = torchrun.get_args_parser()

    def shell(self, *args, ok=True, **env):
        options = dict(os.environ, SKYDIVE_MODEL=str(self.model), SKYDIVE_PYTHON=str(self.capture))
        options.update(env)
        result = subprocess.run(
            ["bash", str(ROOT / "server" / "serve.sh"), *map(str, args)],
            cwd=self.tmp,
            capture_output=True,
            env=options,
            text=True,
        )
        if not ok:
            self.assertEqual(result.returncode, 2, result)
            self.assertTrue(result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        model, *command = result.stdout.rstrip("\0").split("\0")
        self.assertEqual(Path(model), self.model)
        if "--precompile-only" in args:
            self.assertEqual(command, [live.__file__, "--precompile-only"])
            return
        self.assertEqual(command[:2], ["-m", "torch.distributed.run"])
        launch = self.launcher.parse_args(command[2:])
        self.assertEqual(launch.master_addr, "127.0.0.1")
        self.assertEqual(Path(launch.training_script), Path(live.__file__))
        return launch

    def invoke(self, module, argv, size=2, rank=0):
        found = {}
        names = {
            live: "LiveStreamingSkydive4THarnessTP2",
            replay: "LiveStreamingSkydive4THarnessTP2",
            single: "FourTowerDuplexGUIHarness",
            bench12: "FourTowerDuplexGUIHarness",
            tp: "FourTowerDuplexGUIHarnessTP2",
            real20: "FourTowerDuplexGUIHarnessTP2",
            bench12tp: "FourTowerDuplexGUIHarnessTP2",
            client: "MacSkydive4TVoiceAgent",
        }
        name = names[module]
        cls = getattr(module, name)
        if issubclass(cls, tp.FourTowerDuplexGUIHarnessTP2):
            cls = tp.FourTowerDuplexGUIHarnessTP2

        def capture(**kwargs):
            # Bind to the actual signature, including the parent of the streaming class.
            bound = inspect.signature(cls).bind(**kwargs)
            bound.apply_defaults()
            found.update(bound.arguments)
            if module is client:
                self.selected_assets = os.environ.get("SKYDIVE_MAC_ASSETS")
            raise Captured

        with (
            patch.object(sys, "argv", [module.__file__, *map(str, argv)]),
            patch.dict(os.environ, LOCAL_RANK=str(rank)),
            patch.object(torch.distributed, "init_process_group"),
            patch.object(torch.distributed, "get_rank", return_value=rank),
            patch.object(torch.distributed, "get_world_size", return_value=size),
            patch.object(torch.cuda, "set_device"),
            patch.object(module, name, capture),
            self.assertRaises(Captured),
        ):
            module.main()
        return found

    def test_launch_matrix(self):
        for size, head, depth, fallback in itertools.product(
            (2, 4, 8), ("native", "distilled"), range(1, 8), (True, False)
        ):
            with self.subTest(tp=size, head=head, k=depth, disable_p2p=fallback):
                opts = ["--disable-p2p"] if fallback else []
                cfg = self.shell("--tp", size, "--mtp", head, "--mtp-draft-k", depth, *opts)
                self.assertEqual(int(cfg.nproc_per_node), size)
                args = self.invoke(live, cfg.training_script_args, size=size, rank=size - 1)
                self.assertEqual(args["tp_size"], size)
                self.assertEqual(args["tp_rank"], size - 1)
                self.assertEqual(args["device"], torch.device(f"cuda:{size-1}"))
                self.assertEqual(args["mtp_draft_k"], depth)
                self.assertEqual(args["protocol"], "v3")
                self.assertEqual(args["enable_p2p"], not fallback)
                self.assertEqual(args["max_seq_len"], 131072)
                self.assertEqual(args["ckpt_path"], self.bridge)
                self.assertEqual(
                    args["native_mtp_path"], self.vlm if head == "native" else self.head
                )

    def test_shell_defaults_and_overrides(self):
        self.shell("--precompile-only")
        for size in (2, 4, 8):
            launch = self.shell(
                "--tp", size, ckpt="unused", port="123", host="unused", master_port="111"
            )
            a = launch.training_script_args
            self.assertEqual(a[a.index("--host") + 1], "127.0.0.1")
            self.assertEqual(a[a.index("--port") + 1], "18086")
            self.assertEqual(self.invoke(live, a, size)["mtp_draft_k"], 3 if size == 2 else 6)

        moved = self.tmp / "独立声学目录"
        self.audio.rename(moved)
        vision = self.tmp / "Vision"
        vision.mkdir()
        for filename in ("config.json", "model.safetensors.index.json"):
            (self.vlm / filename).rename(vision / filename)
        cam = self.tmp / "Speaker weights.bin"
        (moved / "campplus.bin").rename(cam)
        ckpt = self.tmp / "New bridge.safetensors"
        self.bridge.rename(ckpt)
        cfg = self.shell(
            "--model-dir",
            self.model,
            "--mtp-ckpt",
            self.head,
            "--protocol",
            "auto",
            "--vlm-dir",
            self.vlm,
            "--vision-dir",
            vision,
            "--audio-dir",
            moved,
            "--cam-weights",
            cam,
            "--ckpt",
            ckpt,
            "--max-seq-len",
            32768,
            "--master-port",
            29415,
            "--port",
            19005,
            "--host",
            "localhost",
            "--use-p2p-engine",
            SKYDIVE_MODEL="unused",
        )
        self.assertEqual(int(cfg.master_port), 29415)
        a = cfg.training_script_args
        self.assertEqual(a[a.index("--port") + 1], "19005")
        self.assertEqual(a[a.index("--host") + 1], "localhost")
        args = self.invoke(live, a, size=8)
        for field, value in dict(
            m15_dir=moved,
            vlm_dir=self.vlm,
            qwen38_dir=vision,
            ckpt_path=ckpt,
            cam_weights=cam,
            native_mtp_path=self.head,
            max_seq_len=32768,
            protocol="auto",
            use_p2p_engine=True,
        ).items():
            self.assertEqual(args[field], value)

    def test_errors(self):
        for bad in (
            ["--tp", 3],
            ["--mtp", "typo"],
            ["--mtp-draft-k", 8],
            ["--mtp-draft-k", 0],
            ["--port", 0],
            ["--port", 65536],
            ["--host"],
            ["--port", 30300, "--master-port", 30300],
            ["--not-a-flag"],
            ["--protocol", "unknown"],
            ["--max-seq-len", -1],
            ["--model-dir", self.tmp],
            ["--cam-weights", "missing"],
            ["--mtp-path", "missing"],
        ):
            with self.subTest(argv=bad):
                self.shell(*bad, ok=False)

    def test_server_and_evaluation(self):
        for module in (live, single, tp, real20, replay, bench12, bench12tp):
            with self.subTest(entry=module.__name__):
                flags = [] if module in (live, single, tp) else self.results
                argv = ["--model-dir", self.model, "--protocol", "v1", *flags]
                found = self.invoke(module, argv)
                self.assertEqual(found["protocol"], "v1")
                self.assertEqual(found["ckpt_path"], self.bridge)
                self.assertEqual(found["cam_weights"], self.audio / "campplus.bin")
                self.assertEqual(found["qwen38_dir"], self.vlm)
                if module in (single, bench12):
                    self.assertIsNone(found["mtp_ckpt_path"])
                else:
                    self.assertEqual(found["native_mtp_path"], self.vlm)
                for flag in ("--mtp-ckpt", "--native-mtp-path", "--mtp-path"):
                    found = self.invoke(module, [*argv, flag, self.head, "--mtp-draft-k", 3])
                    self.assertIn(self.head, found.values())

    def test_auto_protocol(self):
        from safetensors.torch import save_file

        for folder in ("v2", "v3"):
            d = self.tmp / folder
            d.mkdir()
            f = d / "bridge.safetensors"
            save_file({"weight": torch.zeros(1)}, f)
            self.assertEqual(paths.infer_protocol(f), "v1")
            save_file({"link_A_L_embed.a.weight": torch.zeros(1)}, f)
            self.assertEqual(paths.infer_protocol(f), "v3")

    def test_training(self):
        (self.tmp / "train.jsonl").write_text(json.dumps({"turns": []}) + "\n")
        for module in (train_bridge, train_mtp):
            opts = (
                ["--freeze-adapter", "--adapter-lr-scale", "0.2"] if module is train_bridge else []
            )
            argv = [
                module.__file__,
                "--model-dir",
                self.model,
                "--dataset-dir",
                self.tmp,
                "--m15-dir",
                self.audio,
                "--qwen38-dir",
                self.vlm,
                *self.results,
                *opts,
            ]
            parsed = []

            def capture_paths(parser, mode):
                parsed.append(paths.parse_model_args(parser, mode))
                return parsed[-1]

            with (
                patch.object(sys, "argv", list(map(str, argv))),
                patch.object(module, "parse_model_args", capture_paths),
                patch.object(module, "setup_dist", side_effect=Captured),
                self.assertRaises(Captured),
            ):
                module.main()
            self.assertEqual(len(parsed), 1)
            args = parsed[0]
            self.assertEqual(args.m15_dir, self.audio)
            self.assertEqual(args.qwen38_dir, self.vlm)
            self.assertEqual(args.cam_weights, self.audio / "campplus.bin")
            if module is train_bridge:
                self.assertEqual(args.hotstart_ckpt, self.bridge)
                self.assertEqual(args.ref_adapter_ckpt, self.bridge)
                self.assertFalse(args.unfreeze_adapter)
                self.assertEqual(args.adapter_lr_scale, 0.2)
            else:
                self.assertEqual(args.mtp_hotstart, self.vlm)
                self.assertEqual(args.frozen_bridges_ckpt, self.bridge)

    def test_reject_incomplete_options(self):
        for module, opts in (
            (single, ["--osworld-manifest", "only-one-option"]),
            (tp, ["--max-seq-len", "0"]),
            (live, ["--port", "70000"]),
            (live, ["--mtp-draft-k", "8"]),
            (live, ["--mtp-ckpt", "missing"]),
            (live, ["--proto", "v3"]),
            (live, ["--precompile-only", "--misspelt-flag"]),
            (bench12, [*self.results, "--mtp-draft-k", "7"]),
            (replay, [*self.results, "--limit", "-1"]),
            (replay, [*self.results, "--profile-only", "--max-seq-len", "1024"]),
        ):
            with self.subTest(entry=module.__name__, opts=opts):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as error,
                ):
                    self.invoke(module, ["--model-dir", self.model, *opts])
                self.assertEqual(error.exception.code, 2)

    def test_mac_paths_and_browser_arguments(self):
        local = self.model / "mac_client"
        local.mkdir()
        (local / "silero_vad.onnx").touch()
        for flag, value in (("--model-dir", self.model), ("--mac-assets", local)):
            with patch.dict(os.environ, SKYDIVE_MAC_ASSETS="unused"):
                self.invoke(client, ["--mic", "--dry-run", flag, value])
                self.assertEqual(Path(self.selected_assets), local)
        url = "http://127.0.0.1:19199"
        argv = [
            desktop_test.__file__,
            "--live",
            "--server-url",
            url,
            "--no-fast-direct-tool-call",
            "--ui-port",
            "19198",
            "--out-dir",
            str(self.tmp),
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(desktop_test, "run_all_live_mac_tests") as run,
        ):
            desktop_test.main()
            run.assert_awaited_once_with(url, fast_direct_tc=False, ui_port=19198, out_dir=self.tmp)
        for bad in ([], ["--liv"], ["--live", "--ui-port", "0"]):
            with (
                patch.object(sys, "argv", [desktop_test.__file__, *bad]),
                patch.object(desktop_test, "run_all_live_mac_tests") as run,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                desktop_test.main()
            run.assert_not_called()

    def test_simulated_tab_recovery(self):
        scenarios, _ = simulator.build_skydive_real_20_scenarios()
        task = next(row for row in scenarios if row["scenario_id"].startswith("SR16_"))
        desktop = simulator.RealDesktopEnv20()
        desktop.reset(task["initial_app"], task["init_overrides"])
        for button in ("btn_restore_tab", "btn_copy_token"):
            box = next(b for b in desktop.hitboxes if b.box_id == button)
            x, y, x2, y2 = box.rect
            desktop.step_action(
                {
                    "has_tool_call": True,
                    "action_type": "left_click",
                    "pixel_coordinate": [(x + x2) // 2, (y + y2) // 2],
                }
            )
        passed, checks = simulator.evaluate_real20_goal(desktop, task["goal_spec"], [], [])
        self.assertTrue(passed, checks)

    def test_hud_restart(self):
        app = self.tmp / "SkydiveHUD.app" / "Contents" / "MacOS" / "SkydiveHUD"
        app.parent.mkdir(parents=True)
        app.touch()
        url = "http://localhost:19212"
        agent = client.MacSkydive4TVoiceAgent.__new__(client.MacSkydive4TVoiceAgent)
        agent.server_url = url
        agent.ui_port = 19199
        relative = os.path.relpath(self.tmp / "声音 assets")
        for live_mode in (False, True):
            agent.live = live_mode
            with (
                patch.dict(
                    os.environ,
                    SKYDIVE_SERVER_URL="http://localhost:19210",
                    SKYDIVE_MAC_ASSETS=relative,
                ),
                patch.object(client, "THIS_DIR", self.tmp),
                patch.object(subprocess, "Popen") as launch,
            ):
                agent.launch_hud_app()
                self.assertEqual(launch.call_args.args[0], [str(app), "--port", "19199"])
                env = launch.call_args.kwargs["env"]
                self.assertEqual(env["SKYDIVE_PYTHON"], sys.executable)
                self.assertEqual(os.environ["SKYDIVE_SERVER_URL"], "http://localhost:19210")
            with patch.dict(os.environ, env, clear=True):
                # The Swift application passes these flags and inherits its own environment.
                result = self.invoke(client, ["--mic", "--no-ui", "--ui-port", 19199])
                self.assertEqual(result["server_url"], url)
                self.assertEqual(result["ui_port"], 19199)
                self.assertEqual(result["live"], live_mode)
                self.assertEqual(Path(self.selected_assets), (self.tmp / "声音 assets").resolve())

    def test_mac_preview(self):
        wav = self.tmp / "sample.wav"
        wav.touch()
        args = self.invoke(
            client,
            [
                "--server-url",
                "http://127.0.0.1:19005",
                "--no-ui",
                "--ui-port",
                0,
                "--voice-wav",
                wav,
                "--dry-run",
                "--lang",
                "en",
                "--max-steps",
                2,
                "--thinking-mode",
                "thinking",
                "--thinking-effort",
                "medium",
                "--thinking-budget",
                180,
                "--image-max",
                12,
                "--fold-size",
                10,
                "--exclude-app",
                "example.editor",
                "--exclude-app",
                "example.reader",
            ],
        )
        self.assertEqual(args["server_url"], "http://127.0.0.1:19005")
        self.assertFalse(args["live"])
        self.assertEqual(args["exclude_apps"], ["example.editor", "example.reader"])
        self.assertEqual(args["max_steps_per_goal"], 2)
        self.assertEqual(args["ui_port"], 0)
        self.assertIsNone(args["log_jsonl"])
        for key, expected in dict(
            thinking_budget=180, image_max=12, fold_size=10, lang="en"
        ).items():
            self.assertEqual(args[key], expected)
        for bad in (
            ["--mic", "--voice-wav", wav],
            ["--ui-port", 0],
            ["--server-url", "http://localhost"],
            ["--max-steps", 0],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                self.invoke(client, bad)
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
