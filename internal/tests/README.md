# Internal argument tests · Internal 参数测试

Run `python internal/tests/test_arguments.py` from the code root with `linux-check` active. The test captures launcher arguments before hardware initialization. It checks isolated model roots, space-containing paths, draft choices, trainer options, simulator fixtures and legacy client flags.

在代码仓库根目录激活 `linux-check`，运行 `python internal/tests/test_arguments.py`。测试在硬件初始化前截取启动参数，覆盖独立模型根目录、带空格路径、草稿头选择、训练参数、模拟评测输入与旧客户端选项。

These tests need no private weights. / 这些测试无需私有权重。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/CHECKS.md) · [License notices · 许可声明](../../LICENSES.md)
