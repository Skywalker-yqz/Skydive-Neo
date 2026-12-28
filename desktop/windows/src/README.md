# Rust client modules · Rust 客户端模块

`main.rs` and `ui.rs` implement the desktop application. `protocol.rs` owns the duplex HTTP session. `action.rs` parses desktop actions. `config.rs` and `preferences.rs` manage options. [Platform services](windows/README.md) provide native media and input. The [CLI](bin/README.md) reuses the same library.

`main.rs` 和 `ui.rs` 实现桌面应用，`protocol.rs` 管理双工 HTTP 会话，`action.rs` 解析桌面操作，`config.rs` 和 `preferences.rs` 管理配置。[平台服务](windows/README.md)提供原生媒体及输入功能，[命令行](bin/README.md)复用相同的库。

[Skydive-Neo](../../../README.md) · [Related guide · 相关指南](../../../docs/DESKTOP.md) · [License notices · 许可声明](../../../LICENSES.md)
