# Qwen4 engine · Qwen4 引擎

Load this engine through the OSS launcher. `qwen4_model.py` constructs the frozen backbone, vision encoder and matching bridge. `omni_hearing.py` handles the streaming encoder, Thinker prefix, station features and turn heads. `causal_cam.py` extracts speaker features. `visual_inputs.py` prepares patch sequences and position indices.

请通过 OSS 启动器加载。`qwen4_model.py` 构造冻结主干、视觉编码器和桥接模块。`omni_hearing.py` 处理流式编码器、Thinker 前缀、各位置特征和双工头。`causal_cam.py` 提取声纹特征。`visual_inputs.py` 生成图像分块与位置索引。

`tp_qwen4_mtp_engine.py` loads the sharded model and native draft head. `fast_qwen4_kernels.py` compiles device-specific operations. Use `python tests/check_oss_shards.py` from the code root for a CPU-only shape check. Use `python tests/check_oss_components.py --full` to include the real Thinker prefix on CPU.

张量并行引擎加载分片及原生 MTP，CUDA 文件负责设备相关算子。从代码根目录运行上列测试，可分别核对分片形状与真实听觉前缀。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/BRIDGE.md) · [License notices · 许可声明](../../LICENSES.md)
