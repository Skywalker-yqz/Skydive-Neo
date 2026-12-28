"""Verify a Skydive-Neo Python environment and the required local host tools."""

import argparse
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig

from install import HERE, TARGETS, host_check


def command(*args, stdin=None):
    result = subprocess.run(
        args,
        text=True,
        input=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=60,
    )
    if result.returncode:
        raise ValueError(f"{Path(args[0]).name} failed. Check the host toolchain.")
    return result.stdout.strip()


def check_packages(target):
    lock = json.loads((HERE / f"{target}.json").read_text(encoding="utf8"))
    issues = []
    for spec in lock["wheels"]:
        package = spec["package"]
        want = spec.get("metadata_version", spec["version"])
        try:
            found = metadata.version(package)
        except metadata.PackageNotFoundError:
            found = "missing"
        if want.lower() != found.lower():
            issues.append(f"{package} expected {want}, found {found}")
    if issues:
        raise ValueError("\n".join(issues))
    print(f"Versions match all {len(lock['wheels'])} packages in {target}.json")
    print(command(sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "check"))

    modules = ["numpy", "scipy", "PIL.Image", "soundfile", "httpx"]
    if target.startswith("linux"):
        modules += ["torch", "safetensors.torch", "transformers", "tokenizers"]
        if target.startswith("linux-oss"):
            modules += ["tiktoken", "transformers.models.qwen4_moe.modeling_qwen4_moe"]
        if target.endswith("-cuda"):
            modules += ["triton", "flash_attn", "causal_conv1d", "fla"]
    else:
        modules += [
            "AppKit",
            "Quartz",
            "AVFoundation",
            "ScreenCaptureKit",
            "sounddevice",
            "onnxruntime",
            "sherpa_onnx",
            "mss",
        ]
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception as exc:
            raise ValueError(
                f"Could not import {module} ({type(exc).__name__}). Check the target and system libraries."
            ) from exc
    if target.startswith("linux"):
        import torch

        print(f"PyTorch {torch.__version__}, CUDA build {torch.version.cuda}")
        if target.endswith("-cuda") and (
            torch.version.cuda != "12.8" or not torch.compiled_with_cxx11_abi()
        ):
            raise ValueError("Expected the PyTorch CUDA 12.8 build with the C++11 ABI")
    print("Python imports passed")


def check_toolchain():
    nvcc = shutil.which("nvcc")
    home = os.environ.get("CUDA_HOME")
    if not home and not nvcc:
        raise ValueError("Set CUDA_HOME to the full CUDA 12.8 toolkit and add its bin directory to PATH")
    root = Path(home) if home else Path(nvcc).resolve().parents[1]
    # The PyTorch 2.9.1 extension linker emits unquoted library search paths.
    import torch

    torch_lib = Path(torch.__file__).absolute().parent / "lib"
    if any(ch.isspace() for path in (root, torch_lib) for ch in str(path)):
        print(
            "PyTorch may split library paths when linking CUDA extensions. "
            "Use a virtual environment and CUDA_HOME without spaces. See docs/ENVIRONMENT.md.",
            file=sys.stderr,
        )
    for filename in ("bin/nvcc", "include/cuda_runtime.h", "lib64/libcudart.so"):
        if not (root / filename).is_file():
            raise ValueError(f"Missing {filename} in the selected CUDA toolkit")
    if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
        raise ValueError("Install development headers for this CPython interpreter")
    release = command(str(root / "bin/nvcc"), "--version")
    match = re.search(r"release 12\.8,\s+V(12\.8\.\d+)", release)
    if not match:
        raise ValueError("Expected CUDA 12.8 nvcc for the linux-cuda build")
    cxx = os.environ.get("CXX") or "c++"
    command(
        cxx,
        "-std=c++20",
        "-x",
        "c++",
        "-fsyntax-only",
        "-",
        stdin="#include <version>\nstatic_assert(__cplusplus >= 202002L);\n",
    )
    print(f"nvcc {match[1]}, Ninja {command('ninja', '--version')}")
    print(command(cxx, "--version").splitlines()[0])


def check_devices(count):
    import torch

    if not torch.distributed.is_nccl_available():
        raise ValueError("PyTorch does not have NCCL support")
    if not torch.cuda.is_available():
        raise ValueError(
            "CUDA initialization failed. Check the host driver and GPU access from this environment."
        )
    visible = torch.cuda.device_count()
    if visible < count:
        raise ValueError(
            f"Requested TP={count}, found {visible} visible CUDA devices. Check the driver and CUDA_VISIBLE_DEVICES."
        )
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}  SM{props.major}{props.minor}  {props.total_memory / 2**30:.1f} GiB")
        if (props.major, props.minor) != (9, 0):
            raise ValueError("The reference CUDA kernels target SM90")
    if any(
        not torch.cuda.can_device_access_peer(i, j) for i in range(count) for j in range(count) if i != j
    ):
        print(
            "Some peers are unreachable. Inspect nvidia-smi topo -m and use --disable-p2p for the general engine."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument(
        "--packages-only",
        action="store_true",
        help="Check installed Python packages and imports without requiring a GPU or developer tools",
    )
    parser.add_argument(
        "--tp",
        type=int,
        choices=(2, 4, 8),
        help="Required CUDA device count (OSS default 2, Internal default 8)",
    )
    args = parser.parse_args()
    if args.tp is not None and (not args.target.endswith("-cuda") or args.packages_only):
        parser.error("--tp requires a full linux-cuda check")
    host_check(args.target)
    print(f"CPython {platform.python_version()}  {platform.system()}  {platform.machine()}")
    check_packages(args.target)
    if args.packages_only:
        return
    if args.target.endswith("-cuda"):
        check_toolchain()
        check_devices(args.tp or (2 if args.target.startswith("linux-oss") else 8))
    if args.target.startswith("macos-"):
        for program in ("swiftc", "clang"):
            print(command("xcrun", program, "--version").splitlines()[0])
        for program in ("codesign", "say", "afconvert"):
            if not shutil.which(program):
                raise ValueError(f"Missing {program}")
    print(f"Checks passed for {args.target}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
