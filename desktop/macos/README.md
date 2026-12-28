# macOS · Swift and C++

Target macOS 14 or newer with a Swift 6 toolchain and C++20. Use the native CPU architecture throughout. Build the CLI and menu bar application together. The client retains short single-character speech handling and relative pointer movement for 3D views. [Sources](Sources/README.md) and [tests](Tests/README.md) use Swift Package Manager.

面向 macOS 14 及以上版本，使用 Swift 6 工具链和 C++20。全程使用机器原生架构，CLI 和菜单栏应用配套构建。保留单字语音指令处理及 3D 视角相对指针移动。[源码](Sources/README.md)和[测试](Tests/README.md)使用 Swift Package Manager。

From the code root, install resources, check them, then compile and sign. / 在代码根目录依次安装资源、预检、编译并签名。

```bash
export SKYDIVE_MODEL="$(cd ../Model && pwd -P)"
python3 verify.py --arch desktop
python3 desktop/runtime.py --target "macos-$(uname -m)"
bash desktop/macos/scripts/bundle.sh --model-dir "$SKYDIVE_MODEL" --check
bash desktop/macos/scripts/bundle.sh --model-dir "$SKYDIVE_MODEL" --test
```

`build/SkydiveNeo.app` and `build/skydiveneo-cli` must stay together. Before the first connection, follow the [permissions and connection guide](../../docs/DESKTOP.md). Start with **Dry-Run**. The microphone starts off.

请将 `build/SkydiveNeo.app` 与 `build/skydiveneo-cli` 放在一起。首次连接前完成[授权和连接配置](../../docs/DESKTOP.md)。先使用 **Dry-Run**，麦克风启动时默认关闭。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/DESKTOP.md) · [License notices · 许可声明](../../LICENSES.md)
