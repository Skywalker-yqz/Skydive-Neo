# Duplex integration tests · 双工集成测试

`duplex.rs` uses a local test peer to exercise streaming, short audio, acknowledgements, session continuity, rollback and stale-frame protection. Run `cargo test --locked --no-default-features` in `desktop/windows` to exercise the portable core. Run `build.ps1 -Verify` on Windows for the full feature set.

`duplex.rs` 通过本地测试端检查流式及短语音、确认包、会话连续性、回滚与过期画面拦截。在 `desktop/windows` 运行 `cargo test --locked --no-default-features` 可核验可移植核心。完整功能请在 Windows 用 `build.ps1 -Verify` 检查。

[Skydive-Neo](../../../README.md) · [Related guide · 相关指南](../../../docs/DESKTOP.md) · [License notices · 许可声明](../../../LICENSES.md)
