# Internal duplex service · Internal 双工服务

This backend requires the authorized external acoustic directory and the combined model repository. Run from `Code` with `linux-cuda` active. The wrapper passes quoted path arguments to the original live engine. The desktop clients detect its capabilities through `/health`.

该后端需要另行授权的声学目录和合版模型仓库。激活 `linux-cuda` 并在 `Code` 根目录运行。启动器将各个路径参数独立传给原有实时引擎。桌面端通过 `/health` 判断功能支持。

```bash
python serve.py --arch internal --audio-dir "$SKYDIVE_PRIVATE_AUDIO" --check
python serve.py --arch internal --audio-dir "$SKYDIVE_PRIVATE_AUDIO" --tp 8 --mtp native --port 18086
```

The second command starts the server. For the distilled head, change `--mtp native` to `--mtp distilled`. The client sends a fresh frame when screen reuse is unavailable. Runtime prompt reload is specific to the OSS backend.

第二条命令启动服务。蒸馏头请改用 `--mtp distilled`。服务端不支持画面复用时，客户端会发送新帧。运行中更新提示的功能由 OSS 后端提供。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/ARGUMENTS.md) · [License notices · 许可声明](../../LICENSES.md)
