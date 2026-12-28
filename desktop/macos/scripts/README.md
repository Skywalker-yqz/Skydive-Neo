# Build and sign · 构建与签名

Run `bash desktop/macos/scripts/bundle.sh --help` from the code root. `--check` only verifies resources. `--test` adds Swift tests before the release build. `--lib-dir` selects a directory with both pinned dylibs. `--sign` selects a local identity. The default signature is ad hoc and intended for the local machine.

从代码根目录执行 `bash desktop/macos/scripts/bundle.sh --help`。`--check` 仅核验资源，`--test` 在正式构建前执行 Swift 测试。`--lib-dir` 可指定两份固定版本动态库的目录，`--sign` 指定本地签名身份。默认临时签名仅供本机使用。

[Skydive-Neo](../../../README.md) · [Related guide · 相关指南](../../../docs/DESKTOP.md) · [License notices · 许可声明](../../../LICENSES.md)
