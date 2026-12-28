# Skydive-4T engine · 四塔引擎

`skydive_paths.py` resolves the bridge, VLM and external audio files. `aut.py` and `backbone_15b.py` implement the frozen acoustic path. `bridges_skydive.py` defines the 16 attachment points. The Q8 language layers have separate files and a dedicated loader in `backbone_27b.py`. `mtp_4t_av_gui.py` handles native and distilled MTP.

`skydive_paths.py` 解析桥接、视觉语言和外部声学路径。`aut.py` 与 `backbone_15b.py` 实现冻结声学路径，`bridges_skydive.py` 定义 16 个桥接位置。Q8 语言层由 `backbone_27b.py` 的专用加载器逐层读取。`mtp_4t_av_gui.py` 支持原生及蒸馏 MTP。

Use the [service launcher](../server/README.md) to keep the selected architecture isolated. Private audio weights are excluded. / 请通过[服务入口](../server/README.md)隔离架构。私有声学权重不随包提供。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/BRIDGE.md) · [License notices · 许可声明](../../LICENSES.md)
