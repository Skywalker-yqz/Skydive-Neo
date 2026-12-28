# Licenses and attribution · 许可与署名

The authors release their original Skydive-Neo contributions under [CC0 1.0 Universal](LICENSE), with no added field-of-use or commercial restrictions. Third-party code, speech assets, model files and dependencies retain their respective terms. Preserve the associated notices and attribution when redistributing them. See also the [Apache License 2.0](LICENSE-APACHE) and the model repository's separate `LICENSES.md`.

作者对 Skydive-Neo 自有贡献采用 [CC0 1.0 Universal](LICENSE)，不另设用途或商业限制。第三方代码、语音资源、模型和依赖各自保留原许可。再分发时请保留相关声明和署名。另见 [Apache License 2.0](LICENSE-APACHE) 与模型仓库的 `LICENSES.md`。

## Engines and examples · 引擎与示例

- The runtime integrates [Transformers](https://github.com/huggingface/transformers) and the [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen3-Omni](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) and [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B) architectures. Adaptations include local shard loading, causal frame handling, vision processing and audio alignment. The causal CAM++ path follows [3D-Speaker](https://github.com/modelscope/3D-Speaker). Applicable upstream material retains Apache-2.0.

  运行代码使用 Transformers 及相关 Qwen 架构。适配涉及本地分片读取、因果音频帧处理、视觉处理及声学对齐。因果 CAM++ 路径基于 3D-Speaker。相应上游材料保留 Apache-2.0。

- The [Open Skydive subset](internal/open-skydive/README.md) retains its [MIT notice](internal/open-skydive/LICENSE) for Freefall and Open Skydive contributors. It supports the legacy Python client.

  [Open Skydive 子集](internal/open-skydive/README.md)用于旧版 Python 客户端，保留 Freefall 与 Open Skydive 贡献者的 [MIT 声明](internal/open-skydive/LICENSE)。

- The [simulator and synthesized prompts](internal/benchmarks/assets/README.md) are evaluation fixtures. SR13 uses an illustrative account, a reserved [documentation address](https://www.rfc-editor.org/rfc/rfc5737) and a replacement clip synthesized with [Qwen3-TTS 0.6B CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice). Product names identify examples. The synthesizer is distributed separately.

  [模拟场景和合成语音](internal/benchmarks/assets/README.md)用于评测。SR13 采用示例账户、文档保留地址及使用 Qwen3-TTS 0.6B CustomVoice 合成的替换音频。产品名称仅标识示例。合成模型独立分发。

## Desktop and build dependencies · 桌面与构建依赖

- Silero Team, [Silero VAD 6.3](https://pypi.org/project/silero-vad/6.3/), [MIT](desktop/Resources/models/LICENSE-SILERO). The app uses the original ONNX asset. The C API header in `desktop/macos/Sources/CSkydiveMediaTransport` is from [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Xiaomi Corporation, Apache-2.0). The audio libraries, including [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE), are retrieved separately.

  Silero VAD 保留 MIT 声明及原始 ONNX 内容。Mac 的 C API 头文件来自 sherpa-onnx（Xiaomi Corporation，Apache-2.0）。ONNX Runtime 等原生音频库分开获取。

- The Windows desktop uses Slint 1.19.1. This source distribution includes a [Cargo lockfile](desktop/windows/Cargo.lock) and an [AboutSlint](https://docs.slint.dev/latest/docs/slint/reference/std-widgets/misc/aboutslint/) attribution widget in Preferences. Choose the appropriate upstream Slint terms for your build. If relying on the [royalty-free desktop license](https://github.com/slint-ui/slint/blob/master/LICENSES/LicenseRef-Slint-Royalty-free-2.0.md), keep the attribution visible and observe the license conditions.

  Windows 端使用 Slint 1.19.1，包含版本锁和设置页的 AboutSlint 署名控件。请根据构建场景选用合适的 Slint 许可。采用其免版税桌面许可时，须保留可见署名并遵守其余条款。

- The [package matrix](env/PACKAGES.md) and native library manifests identify independently distributed packages. Locally built binaries may incorporate additional third-party libraries. Retain all applicable licenses and notices if you redistribute binaries. The source release contains no prebuilt app, wheel cache, driver or system image.

  [软件包表](env/PACKAGES.md)和原生库清单列出独立分发的软件。自行构建的二进制程序可能包含其他库。若再分发程序，请保留相关许可与声明。源代码包不附预编译应用、wheel 缓存、驱动或系统镜像。
