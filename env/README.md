# Environment locks · 环境锁文件

Start with [the setup guide](../docs/ENVIRONMENT.md) and [the package matrix](PACKAGES.md). Use a separate CPython 3.12 virtual environment per target. `install.py` fetches each wheel from its recorded public URL, validates length and SHA-256, then calls pip with `--no-index --no-deps --require-hashes`. `check.py` verifies the installed versions, imports, ABI and optional hardware requirements. The same files ship with the model.

请先阅读[环境搭建](../docs/ENVIRONMENT.md)和[完整包表](PACKAGES.md)。每个目标使用单独的 CPython 3.12 虚拟环境。`install.py` 根据公开网址下载和校验 wheel，交给 pip 在本地安装。`check.py` 核对包版本、导入、ABI 和相应硬件。模型仓库也随附相同文件。

| Target / 目标 | Use / 场景 |
| --- | --- |
| `linux-oss-cuda` | Skydive-Neo-OSS inference and training / OSS 推理与训练 |
| `linux-oss-check` | OSS CPU tests and input validation / OSS 的 CPU 测试与输入校验 |
| `linux-cuda` | Skydive-Neo-Internal with separately authorized audio / Internal 加独立授权的声学组件 |
| `linux-check` | Internal CPU tests / Internal 的 CPU 检查 |
| `macos-arm64`, `macos-x86_64` | Optional legacy Internal Python client / 可选的旧版 Internal Python 客户端 |

Use [desktop/runtime.py](../desktop/runtime.py) for the current Swift and Rust clients. The model and code repositories contain the same native library pins. Run the desktop commands in the code tree so build tools can find the resulting files.

当前 Swift 和 Rust 客户端使用 [desktop/runtime.py](../desktop/runtime.py)。模型仓库和代码仓库使用相同的原生库版本。桌面命令在代码仓库执行，构建脚本可直接找到输出。
