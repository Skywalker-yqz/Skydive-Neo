# Internal CUDA primitives · CUDA 基础算子

The frozen tensor operations in `frozen_matgptq.py` build `skydive_cuda_ops.cu` through the PyTorch C++ extension loader when required. Keep the source next to its Python wrapper. Use a local, writable build cache and a matching CUDA 12.8 toolkit.

冻结张量算子在需要时由 `frozen_matgptq.py` 通过 PyTorch C++ 扩展机制编译 `skydive_cuda_ops.cu`。请保留源码与 Python 封装的相对位置，配置可写的本机编译缓存和匹配的 CUDA 12.8 工具链。

Rebuild after changing the toolchain or ABI. Keep generated libraries outside source control. / 更换工具链或 ABI 后重新编译。请勿把生成的动态库加入仓库。

[Skydive-Neo](../../../README.md) · [Related guide · 相关指南](../../../docs/ENVIRONMENT.md) · [License notices · 许可声明](../../../LICENSES.md)
