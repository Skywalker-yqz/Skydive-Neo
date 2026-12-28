# Duplex HTTP · 双工通信

Both services use `duplex_http.py` for the binary screen, audio and final-step requests under `/v1/duplex/`. The handlers adapt the payload to the corresponding engine without importing the other architecture. Keep the server on loopback and use an SSH tunnel from the desktop.

两个后端共用 `duplex_http.py` 处理屏幕、音频和最终步骤的二进制请求。处理器将载荷适配到对应引擎，不导入另一个架构。后端绑定回环地址，桌面通过 SSH 隧道连接。

| Endpoint / 端点 | Body / 内容 |
| --- | --- |
| `pre_encode_screen_bin` | JPEG and frame ID / JPEG 和帧编号 |
| `pre_stream_audio_bin` | Mono PCM16, 16 kHz. Offsets in bytes. / 16 kHz 单声道 PCM16，按字节计偏移 |
| `step_live_bin` | JPEG alone or JPEG followed by PCM16. `X-Jpeg-Length` and `X-Pcm16-Length` count bytes. / 单帧或拼接语音，长度按字节标注 |

For a pre-streamed voice turn, use the same session and stream IDs and the acknowledged offset. A zero audio length finishes an existing stream. An absent audio length denotes a JPEG-only step. Read `/health` before using screen reuse or hot reload. See [in-memory tests](../tests/test_protocol.py).

增量语音沿用同一会话、音频流编号和已确认的偏移。音频长度为零可以结束已有流，未提供该长度则按纯 JPEG 处理。复用画面或热更新前应检查 `/health`。参见[内存协议测试](../tests/test_protocol.py)。

`checkpoints.py` checks the CAM++ state dictionary against the selected engine on the PyTorch meta device during `--check`. This path uses `weights_only=True` and does not initialize CUDA. Use `verify.py` to check the distributed file hashes.

`--check` 期间，`checkpoints.py` 在 PyTorch 的 meta 设备上用当前架构的 CAM++ 类严格核对声纹权重。该预检使用 `weights_only=True`，无需初始化 CUDA。发布文件的哈希仍由 `verify.py` 核对。

[Skydive-Neo](../README.md) · [Related guide · 相关指南](../docs/DESKTOP.md) · [License notices · 许可声明](../LICENSES.md)
