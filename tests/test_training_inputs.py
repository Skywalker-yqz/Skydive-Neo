"""Check command-line dispatch and local media with temporary fixtures. No optimization."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

from PIL import Image

CODE = Path(__file__).resolve().parents[1]


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Skydive 本地 ")
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        with wave.open(str(self.d / "example.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(b"\0\0" * 7680)
        Image.new("RGB", (150, 120), "white").save(self.d / "screen.png")
        row = dict(
            system="Reply briefly.",
            turns=[
                dict(
                    role="user",
                    wav="example.wav",
                    audio_text="Describe this screen.",
                    image="screen.png",
                ),
                dict(role="assistant", body="A blank screen."),
            ],
        )
        for name in ("train.jsonl", "val.jsonl"):
            (self.d / name).write_text(json.dumps(row) + "\n", encoding="utf-8")

    def run_check(self, *args, expected=0):
        cmd = [
            sys.executable,
            "-B",
            str(CODE / "train.py"),
            "--arch",
            ARCH,
            "--model-dir",
            str(MODEL),
            "--val-jsonl",
            str(self.d / "val.jsonl"),
            "--check",
            *map(str, args),
        ]
        proc = subprocess.run(
            cmd,
            cwd=self.d,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env={
                k: v
                for k, v in os.environ.items()
                if k not in ("WORLD_SIZE", "LOCAL_RANK", "RANK")
            },
            text=True,
            timeout=180,
        )
        self.assertEqual(proc.returncode, expected, proc.stdout)
        self.assertNotIn("Traceback", proc.stdout)
        self.assertFalse((self.d / "out").exists())
        return proc.stdout

    def test_paths(self):
        if ARCH == "oss":
            args = [
                "--train-jsonl",
                self.d / "train.jsonl",
                "--out-dir",
                self.d / "out",
                "--check-all",
            ]
            self.run_check("--stage", "stage1", *args)
            self.run_check(
                "--stage",
                "stage2",
                *args,
                "--init-ckpt",
                MODEL / "oss/Skydive-Neo-OSS.safetensors",
            )
            self.run_check("--stage", "eval_only", "--check-all")
            self.run_check("--task", "mtp", expected=2)
            self.assertIn(
                "Invalid --cam-weights",
                self.run_check(
                    "--stage",
                    "stage1",
                    *args,
                    "--cam-weights",
                    self.d / "screen.png",
                    expected=2,
                ),
            )
            bad = self.d / "malformed.jsonl"
            bad.write_text("{]\n", encoding="utf-8")
            self.run_check(
                "--stage",
                "stage1",
                "--train-jsonl",
                bad,
                "--out-dir",
                self.d / "out",
                expected=2,
            )
            self.run_check("--stage", "stage1", *args, "--resume", expected=2)
        else:
            args = ["--dataset-dir", self.d, "--out-dir", self.d / "out"]
            if os.environ.get("SKYDIVE_PRIVATE_AUDIO"):
                for task in ("bridge", "mtp"):
                    self.run_check("--task", task, *args)
                self.assertIn(
                    "Invalid --cam-weights",
                    self.run_check(
                        "--task",
                        "bridge",
                        *args,
                        "--cam-weights",
                        self.d / "screen.png",
                        expected=2,
                    ),
                )
            else:
                # Simulate a public-only checkout even on a machine with a legacy model folder.
                message = self.run_check(
                    "--task",
                    "bridge",
                    *args,
                    "--audio-dir",
                    self.d / "missing",
                    expected=2,
                )
                self.assertIn("authorized private audio", message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=["oss", "internal"], default="oss")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("SKYDIVE_MODEL") or CODE.parent / "Model"),
    )
    config = parser.parse_args()
    ARCH, MODEL = config.arch, config.model_dir.expanduser().resolve()
    unittest.main(argv=[sys.argv[0]])
