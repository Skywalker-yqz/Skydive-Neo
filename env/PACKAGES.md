# Package matrix · 软件包版本表

Use the [installer](README.md) with one target at a time. Each linked JSON file records every wheel, source URL, byte length, SHA-256 and package version. A dash means the target omits that distribution. Local build tags for FlashAttention and causal-conv1d identify the compatible PyTorch ABI. The checker compares the version inside each wheel when it differs from the filename.

每次使用[安装器](README.md)安装一个目标环境。表头的 JSON 链接记录全部 wheel、公开来源、字节数、SHA-256 和包版本。横线代表此目标未包含该包。FlashAttention 和 causal-conv1d 的构建后缀标识 PyTorch ABI。文件名与内部版本有差别时，检查器按 wheel 内的版本比较。

| Distribution / 包 | [linux-oss-cuda](linux-oss-cuda.json) | [linux-oss-check](linux-oss-check.json) | [linux-cuda](linux-cuda.json) | [linux-check](linux-check.json) | [macos-arm64](macos-arm64.json) | [macos-x86_64](macos-x86_64.json) |
| --- | --- | --- | --- | --- | --- | --- |
| **Wheels / 数量** | 79 | 56 | 67 | 44 | 31 | 35 |
| **MB / 下载量** | 4625.9 | 300.1 | 4610.2 | 284.3 | 72.2 | 87.9 |
| `annotated-doc` | `0.0.7` | `0.0.7` | `0.0.7` | `0.0.7` | — | — |
| `annotated-types` | `0.8.0` | `0.8.0` | `0.8.0` | `0.8.0` | — | — |
| `anyio` | `4.16.0` | `4.16.0` | `4.16.0` | `4.16.0` | `4.16.0` | `4.16.0` |
| `blobfile` | `4.0.0` | `4.0.0` | — | — | — | — |
| `causal-conv1d` | `1.7.0+cu12torch2.9cxx11abitrue` | — | `1.7.0+cu12torch2.9cxx11abitrue` | — | — | — |
| `certifi` | `2026.11.20` | `2026.11.20` | `2026.11.20` | `2026.11.20` | `2026.11.20` | `2026.11.20` |
| `cffi` | `2.1.1` | `2.1.1` | `2.1.1` | `2.1.1` | `2.1.1` | `2.1.1` |
| `charset-normalizer` | `3.5.3` | `3.5.3` | — | — | — | — |
| `click` | `8.5.1` | `8.5.1` | `8.5.1` | `8.5.1` | — | — |
| `coloredlogs` | — | — | — | — | — | `15.0.1` |
| `einops` | `0.8.2` | `0.8.2` | `0.8.2` | `0.8.2` | — | — |
| `filelock` | `4.7.0` | `4.7.0` | `4.7.0` | `4.7.0` | — | — |
| `fla-core` | `0.6.2` | — | `0.6.2` | — | — | — |
| `flash-attn` | `2.8.3+cu12torch2.9cxx11abitrue` | — | `2.8.3+cu12torch2.9cxx11abitrue` | — | — | — |
| `flash-linear-attention` | `0.6.2` | — | `0.6.2` | — | — | — |
| `flatbuffers` | — | — | — | — | `26.12.11` | `26.12.11` |
| `fsspec` | `2026.9.0` | `2026.9.0` | `2026.9.0` | `2026.9.0` | — | — |
| `h11` | `0.16.0` | `0.16.0` | `0.16.0` | `0.16.0` | `0.16.0` | `0.16.0` |
| `hf-xet` | `1.8.2` | `1.8.2` | `1.8.2` | `1.8.2` | — | — |
| `httpcore` | `1.0.9` | `1.0.9` | `1.0.9` | `1.0.9` | `1.0.9` | `1.0.9` |
| `httpcore2` | `2.18.2` | `2.18.2` | — | — | — | — |
| `httpx` | `0.29.0` | `0.29.0` | `0.29.0` | `0.29.0` | `0.29.0` | `0.29.0` |
| `httpx2` | `2.18.2` | `2.18.2` | — | — | — | — |
| `huggingface-hub` | `2.7.0` | `2.7.0` | `1.33.0` | `1.33.0` | — | — |
| `humanfriendly` | — | — | — | — | — | `10.1` |
| `idna` | `3.22` | `3.22` | `3.22` | `3.22` | `3.22` | `3.22` |
| `jinja2` | `3.1.6` | `3.1.6` | `3.1.6` | `3.1.6` | — | — |
| `kernels` | `0.19.3` | `0.19.3` | — | — | — | — |
| `lxml` | `6.2.1` | `6.2.1` | — | — | — | — |
| `markdown-it-py` | `4.4.0` | `4.4.0` | `4.4.0` | `4.4.0` | — | — |
| `markupsafe` | `3.0.4` | `3.0.4` | `3.0.4` | `3.0.4` | — | — |
| `mdurl` | `0.1.2` | `0.1.2` | `0.1.2` | `0.1.2` | — | — |
| `mpmath` | `1.3.0` | `1.3.0` | `1.3.0` | `1.3.0` | — | `1.3.0` |
| `mss` | — | — | — | — | `10.2.0` | `10.2.0` |
| `networkx` | `3.7` | `3.7` | `3.7` | `3.7` | — | — |
| `ninja` | `1.13.0` | — | `1.13.0` | — | — | — |
| `numpy` | `2.2.6` | `2.2.6` | `2.2.6` | `2.2.6` | `2.5.5` | `2.5.5` |
| `nvidia-cublas-cu12` | `12.8.4.1` | — | `12.8.4.1` | — | — | — |
| `nvidia-cuda-cupti-cu12` | `12.8.90` | — | `12.8.90` | — | — | — |
| `nvidia-cuda-nvrtc-cu12` | `12.8.93` | — | `12.8.93` | — | — | — |
| `nvidia-cuda-runtime-cu12` | `12.8.90` | — | `12.8.90` | — | — | — |
| `nvidia-cudnn-cu12` | `9.10.2.21` | — | `9.10.2.21` | — | — | — |
| `nvidia-cufft-cu12` | `11.3.3.83` | — | `11.3.3.83` | — | — | — |
| `nvidia-cufile-cu12` | `1.13.1.3` | — | `1.13.1.3` | — | — | — |
| `nvidia-curand-cu12` | `10.3.9.90` | — | `10.3.9.90` | — | — | — |
| `nvidia-cusolver-cu12` | `11.7.3.90` | — | `11.7.3.90` | — | — | — |
| `nvidia-cusparse-cu12` | `12.5.8.93` | — | `12.5.8.93` | — | — | — |
| `nvidia-cusparselt-cu12` | `0.7.1` | — | `0.7.1` | — | — | — |
| `nvidia-nccl-cu12` | `2.27.5` | — | `2.27.5` | — | — | — |
| `nvidia-nvjitlink-cu12` | `12.8.93` | — | `12.8.93` | — | — | — |
| `nvidia-nvshmem-cu12` | `3.3.20` | — | `3.3.20` | — | — | — |
| `nvidia-nvtx-cu12` | `12.8.90` | — | `12.8.90` | — | — | — |
| `onnxruntime` | — | — | — | — | `1.32.0` | `1.23.2` |
| `packaging` | `26.4` | `26.4` | `26.4` | `26.4` | `26.4` | `26.4` |
| `pillow` | `12.2.0` | `12.2.0` | `12.2.0` | `12.2.0` | `13.0.0` | `13.0.0` |
| `protobuf` | — | — | — | — | `7.37.1` | `7.37.1` |
| `psutil` | `7.2.2` | — | `7.2.2` | — | — | — |
| `pycparser` | `3.12` | `3.12` | `3.12` | `3.12` | `3.12` | `3.12` |
| `pycryptodomex` | `3.24.2` | `3.24.2` | — | — | — | — |
| `pydantic` | `2.14.4` | `2.14.4` | `2.14.4` | `2.14.4` | — | — |
| `pydantic-core` | `2.50.5` | `2.50.5` | `2.50.5` | `2.50.5` | — | — |
| `pygments` | `2.21.0` | `2.21.0` | `2.21.0` | `2.21.0` | — | — |
| `pyobjc-core` | — | — | — | — | `13.1` | `12.2.2` |
| `pyobjc-framework-applicationservices` | — | — | — | — | `13.1` | `12.2.2` |
| `pyobjc-framework-avfoundation` | — | — | — | — | `13.1` | `12.2.2` |
| `pyobjc-framework-cocoa` | — | — | — | — | `13.1` | `12.2.2` |
| `pyobjc-framework-coreaudio` | — | — | — | — | `13.1` | `12.2.2` |
| `pyobjc-framework-coremedia` | — | — | — | — | `13.1` | `12.2.2` |
| `pyobjc-framework-coretext` | — | — | — | — | `13.1` | `12.2.2` |
| `pyobjc-framework-quartz` | — | — | — | — | `13.1` | `12.2.2` |
| `pyobjc-framework-screencapturekit` | — | — | — | — | `13.1` | `12.2.2` |
| `pyyaml` | `6.0.5` | `6.0.5` | `6.0.5` | `6.0.5` | — | — |
| `regex` | `2026.6.28` | `2026.6.28` | `2026.6.28` | `2026.6.28` | — | — |
| `requests` | `2.34.2` | `2.34.2` | — | — | — | — |
| `rich` | `15.0.0` | `15.0.0` | `15.0.0` | `15.0.0` | — | — |
| `safetensors` | `0.8.0` | `0.8.0` | `0.8.0` | `0.8.0` | — | — |
| `scipy` | `1.15.3` | `1.15.3` | `1.15.3` | `1.15.3` | `1.18.1` | `1.18.1` |
| `setuptools` | `84.2.1` | `84.2.1` | `84.2.1` | `84.2.1` | — | — |
| `shellingham` | `1.5.4` | `1.5.4` | `1.5.4` | `1.5.4` | — | — |
| `sherpa-onnx` | — | — | — | — | `2.0.4` | `2.0.4` |
| `sherpa-onnx-core` | — | — | — | — | `2.0.4` | `2.0.4` |
| `sounddevice` | — | — | — | — | `0.5.6` | `0.5.6` |
| `soundfile` | `0.14.0` | `0.14.0` | `0.14.0` | `0.14.0` | `0.14.0` | `0.14.0` |
| `sympy` | `1.14.0` | `1.14.0` | `1.14.0` | `1.14.0` | — | `1.14.0` |
| `tiktoken` | `0.14.0` | `0.14.0` | — | — | — | — |
| `tokenizers` | `0.23.3` | `0.23.3` | `0.22.2` | `0.22.2` | — | — |
| `tomlkit` | `0.15.3` | `0.15.3` | — | — | — | — |
| `torch` | `2.9.1` | `2.9.1+cpu` | `2.9.1` | `2.9.1+cpu` | — | — |
| `tqdm` | `4.70.2` | `4.70.2` | `4.70.2` | `4.70.2` | — | — |
| `transformers` | `5.27.1` | `5.27.1` | `5.8.1` | `5.8.1` | — | — |
| `triton` | `3.5.1` | — | `3.5.1` | — | — | — |
| `truststore` | `0.10.5` | `0.10.5` | — | — | — | — |
| `typer` | `0.29.5` | `0.29.5` | `0.29.5` | `0.29.5` | — | — |
| `typing-extensions` | `4.16.0` | `4.16.0` | `4.16.0` | `4.16.0` | `4.16.0` | `4.16.0` |
| `typing-inspection` | `0.4.5` | `0.4.5` | `0.4.5` | `0.4.5` | — | — |
| `urllib3` | `2.8.1` | `2.8.1` | — | — | — | — |
| `websockets` | — | — | — | — | `17.4` | `17.4` |
| `wheel` | `0.46.3` | — | `0.46.3` | — | — | — |

## Desktop libraries · 原生桌面库

These come from [runtime.json](../desktop/runtime.json). The native apps load libraries extracted from the pinned wheels. Rust packages are locked separately by `Code/desktop/windows/Cargo.lock`.

以下由 [runtime.json](../desktop/runtime.json) 锁定。原生应用从指定 wheel 提取动态库。Rust 依赖另由 `Code/desktop/windows/Cargo.lock` 锁定。

| Platform / 平台 | Wheel / 文件 | SHA-256 |
| --- | --- | --- |
| macos-arm64 | [sherpa_onnx_core-2.0.4-py3-none-macosx_11_0_arm64.whl](https://files.pythonhosted.org/packages/23/9b/28d6b76762ced68a3f90328b14117edece2e833f276526b4ef24a1d1197e/sherpa_onnx_core-2.0.4-py3-none-macosx_11_0_arm64.whl) | `e5ee190b0ec1ffb00b8bacb1b4b3aed1ad6ae4d4d16b9a4f245244cfe9c18e4a` |
| macos-x86_64 | [sherpa_onnx_core-2.0.4-py3-none-macosx_10_15_x86_64.whl](https://files.pythonhosted.org/packages/45/a3/2f56430a1ee89285ff7777d340a1ea243cec3344e72d2c57b8987477fdb2/sherpa_onnx_core-2.0.4-py3-none-macosx_10_15_x86_64.whl) | `aa987e6d3bc75b09608cb15b77d6310f5ca68e20c0ed0fd47cf973b1b3f852ca` |
| windows-x64 | [onnxruntime-1.32.0-cp312-cp312-win_amd64.whl](https://files.pythonhosted.org/packages/a9/3e/27039badc39a1b01628b6b40b1ff1bf4a886e6dfb2f311c483606b7c86f7/onnxruntime-1.32.0-cp312-cp312-win_amd64.whl) | `efe7456952c243a05a53d5b8732953625144642c2f3989094277f6217f0c0c40` |
