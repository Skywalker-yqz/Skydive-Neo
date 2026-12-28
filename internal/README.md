# Skydive-Neo-Internal · 部分公开架构

This is the Skydive-4T architecture. It retains the 27B visual language path, trained bridge and both native and distilled draft choices. The public model distribution excludes the private 15B acoustic bundle. You can inspect the architecture, check the public files and run mocked protocol tests without that bundle. Running the full model requires separately authorized local audio weights.

这是 Skydive-4T 架构。保留 27B 视觉语言链路、训练好的桥接及两种草稿头。公开包排除私有 15B 声学组件。可以直接检查结构、公开文件和模拟协议。完整运行须由已获授权的用户在本地另行提供配套声学权重。

```bash
# From Code with the combined public model
python verify.py --arch internal --quick
python tests/test_protocol.py --arch internal
# On an authorized host only
python serve.py --arch internal --audio-dir "$SKYDIVE_PRIVATE_AUDIO" --check
```

[Engine · 引擎](engine/README.md) · [Service · 服务](server/README.md) · [Training · 训练](training/README.md) · [Benchmarks · 测试](benchmarks/README.md) · [Legacy Mac · 旧版 Mac](mac_client/README.md) · [Shared clients · 共用桌面端](../desktop/README.md)

[Skydive-Neo](../README.md) · [Related guide · 相关指南](../docs/BRIDGE.md) · [License notices · 许可声明](../LICENSES.md)
