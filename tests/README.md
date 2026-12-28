# Offline checks · 离线校验

Start with [the test commands](../docs/CHECKS.md). `test_oss.py` verifies options, tokenizer behavior, local alignment and the OSS session interface. `test_protocol.py` checks either backend in memory. `test_benchmarks.py` exercises simulator requests and the parity report with mocked steps. `test_training_inputs.py` creates a temporary synthetic episode and tests the CLI without optimization.

请按[检查命令](../docs/CHECKS.md)操作。测试覆盖启动参数、分词行为、本地对齐和 OSS 会话接口，两个后端的内存协议、模拟评测请求和数值报告。训练入口测试使用临时合成样本，不执行优化。

`check_oss_shards.py` checks the tensor layout on the meta device. `check_oss_components.py` tests actual CPU components. Keep assertions enabled. / 分片测试在 meta 设备核对形状。组件测试实际在 CPU 上读取权重，请开启断言。

[Skydive-Neo](../README.md) · [Related guide · 相关指南](../docs/CHECKS.md) · [License notices · 许可声明](../LICENSES.md)
