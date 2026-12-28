# Evaluation inputs · 评测输入

These are synthetic evaluation inputs. Each scenario describes a simulated initial screen, timed events, expected goals and corresponding voice IDs. Use the matching test clips by replacing every colon in `utt_id` with two underscores and appending `.wav`. The manifests are for inspection. The audio is already present.

本目录提供合成评测输入。每个场景包含模拟初始界面、事件、目标和配套语音编号。将 `utt_id` 中的每个冒号替换为两个下划线并加上 `.wav` 即为音频文件名。语音清单供核查，配套音频已经提供。

| Suite / 评测 | Scenario file / 场景 | Clips / 音频 |
| --- | --- | --- |
| Skydive-12 | [skydive_cua_bench_12.json](skydive_cua_bench_12.json) | [24 WAVs](skydive_wavs/README.md) |
| Skydive-Real-20 | [skydive_real_20_bench.json](skydive_real_20_bench.json) | [30 WAVs](skydive_real20_wavs/README.md) |

Of the 54 clips, 53 match the audio used in the original evaluation byte for byte. In SR13, a simulated terminal uses an example account and a [documentation address](https://www.rfc-editor.org/rfc/rfc5737). The paired command clip was regenerated to match. The simulator draws a terminal. It does not open a network session. See [evaluation commands](../README.md).

54 条音频中有 53 条与原始评测用音频逐字节一致。SR13 的模拟终端使用示例账户与[文档保留地址](https://www.rfc-editor.org/rfc/rfc5737)，对应语音已同步重制。模拟器绘制终端画面，不会建立真实网络连接。详见[评测命令](../README.md)。
