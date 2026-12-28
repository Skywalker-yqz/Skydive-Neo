# Skydive-Neo-OSS · 公开架构

Use this architecture with the complete OSS weights. A streaming AuT, the 24-layer Qwen3-Omni Thinker prefix and CAM++ feed a 16-station adapter coupled to Qwen4-35B-A3B. The desktop service uses Qwen4's native MTP. Both CPU checks and GPU operations use the same file layout.

使用完整公开权重请选择此架构。流式 AuT、24 层 Qwen3-Omni Thinker 前缀和 CAM++ 接入 16 个桥接位置，连接到 Qwen4-35B-A3B。桌面推理使用 Qwen4 原生 MTP。CPU 预检和 GPU 执行共用目录布局。

```bash
# From Code
python serve.py --arch oss --check
python train.py --arch oss --help
```

[Engine · 引擎](engine/README.md) · [Service · 服务](server/README.md) · [Interaction policy · 交互策略](Config/README.md) · [Training · 训练](training/README.md) · [Benchmarks · 测试](benchmarks/README.md)

[Skydive-Neo](../README.md) · [Related guide · 相关指南](../docs/BRIDGE.md) · [License notices · 许可声明](../LICENSES.md)
