# OSS duplex service · OSS 双工服务

Run from `Code` in `linux-oss-cuda`. `settings.py` resolves paths and arguments before workers start. `duplex.py` manages the session and tensor-parallel worker protocol. `live_server.py` owns the live request queue, screen and audio prefill, interruption handling and decoding.

从 `Code` 根目录使用 `linux-oss-cuda` 运行。`settings.py` 在启动进程前解析路径及参数。`duplex.py` 管理会话和并行进程协议。`live_server.py` 负责实时请求队列、屏幕和语音预填充、打断与解码。

```bash
python serve.py --arch oss --check
python serve.py --arch oss --port 18710 --tp 2 --quant hybrid --mtp-draft-k 11
```

The second command starts a single-user backend. A successful `GET /health` reports `Skydive-Neo-OSS`. Use [the policy file](../Config/README.md) to customize supported prompts. In the desktop client, select the duplex connection.

第二条命令启动单用户后端。`GET /health` 应返回 `Skydive-Neo-OSS`。可通过[交互策略文件](../Config/README.md)定制提示。桌面客户端选双工连接。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/ARGUMENTS.md) · [License notices · 许可声明](../../LICENSES.md)
