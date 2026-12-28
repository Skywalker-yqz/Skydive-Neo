# Interaction policy · 交互策略

`hot_harness.json` supplies the OSS prompts, defaults and rules. The server uses this file unless `--policy FILE` or `SKYDIVE_HOT_HARNESS_JSON` selects another one. The Mac bundle includes a copy. To test a change, put your edited copy outside the checkout and point both sides at the intended policy.

`hot_harness.json` 包含 OSS 提示、默认值与交互规则。服务端可通过 `--policy FILE` 或 `SKYDIVE_HOT_HARNESS_JSON` 更换文件。Mac 应用打包时也会复制一份。调试时请在仓库外编辑副本，并为两端指定对应策略。

Validate the syntax with `python -m json.tool oss/Config/hot_harness.json` from the code root. Preserve the template parameters, tool names and JSON types. Treat policy changes as executable session configuration. Use only trusted files and check `supports_hot_reload` on `/health`.

从代码根目录使用上述命令检查语法。请保留模板参数、工具名称和 JSON 字段类型。交互策略会影响实际任务，只加载可信文件，并确认 `/health` 中的 `supports_hot_reload`。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/ARGUMENTS.md) · [License notices · 许可声明](../../LICENSES.md)
