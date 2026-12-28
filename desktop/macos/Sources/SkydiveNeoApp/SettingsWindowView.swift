import AppKit
import SwiftUI
import UniformTypeIdentifiers
import SkydiveCore
import SkydiveHarness
import SkydiveMacPlatform

@MainActor
public final class SettingsUIState: ObservableObject {
    @Published public var selectedPane: SettingsWindowView.Pane?
    @Published public var importExportNote: String = ""

    public init(initialPane: SettingsWindowView.Pane = .hyperparameters) {
        self.selectedPane = initialPane
    }
}

public struct SettingsWindowView: View {
    public enum Pane: String, CaseIterable, Identifiable {
        case general = "通用 (General)"
        case hyperparameters = "超参数 (Hyperparams)"
        case harness = "底层 Harness"
        case voice = "语音与 VAD"
        case safety = "安全与快捷键"
        case about = "关于 SkydiveNeo"

        public var id: String { rawValue }

        var icon: (String, Color) {
            switch self {
            case .general: return ("gearshape.fill", .gray)
            case .hyperparameters: return ("slider.horizontal.3", NeoPalette.canopy)
            case .harness: return ("cpu.fill", NeoPalette.sky)
            case .voice: return ("mic.fill", NeoPalette.landed)
            case .safety: return ("shield.fill", NeoPalette.hold)
            case .about: return ("info.circle.fill", .secondary)
            }
        }
    }

    @ObservedObject var orchestrator: SkydiveNeoOrchestrator
    @ObservedObject var uiState: SettingsUIState

    public init(orchestrator: SkydiveNeoOrchestrator, uiState: SettingsUIState) {
        self.orchestrator = orchestrator
        self.uiState = uiState
    }

    private func binding<T>(_ keyPath: WritableKeyPath<HyperparameterConfig, T>, pushRemote: Bool = true) -> Binding<T> {
        Binding(
            get: { orchestrator.config[keyPath: keyPath] },
            set: { newVal in
                var updated = orchestrator.config
                updated[keyPath: keyPath] = newVal
                orchestrator.applyConfig(updated, pushToRemote: pushRemote)
            }
        )
    }

    public var body: some View {
        NavigationSplitView {
            List(Pane.allCases, selection: $uiState.selectedPane) { pane in
                Label {
                    Text(pane.rawValue)
                        .font(.system(size: 12.5, weight: .medium))
                } icon: {
                    Image(systemName: pane.icon.0)
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(.white)
                        .frame(width: 20, height: 20)
                        .background(RoundedRectangle(cornerRadius: 5).fill(pane.icon.1))
                }
                .tag(pane)
            }
            .navigationSplitViewColumnWidth(195)
        } detail: {
            Group {
                switch uiState.selectedPane ?? .hyperparameters {
                case .general: generalPane
                case .hyperparameters: hyperparametersPane
                case .harness: harnessPane
                case .voice: voicePane
                case .safety: safetyPane
                case .about: aboutPane
                }
            }
            .formStyle(.grouped)
        }
        .tint(NeoPalette.canopy)
        .frame(width: 800, height: 580)
    }

    // MARK: - 1. General Pane

    private var generalPane: some View {
        Form {
            Section("操控模式与桌面伴随 UI") {
                Picker("执行模式", selection: binding(\.executionMode, pushRemote: false)) {
                    ForEach(AgentExecutionMode.allCases) { m in
                        Text("\(m.rawValue) — \(m.subtitle)").tag(m)
                    }
                }
                Toggle("开启 Live 全双工常驻语音（支持中途说话实时打断）", isOn: Binding(
                    get: { orchestrator.config.liveFullDuplex },
                    set: { orchestrator.setLiveMode($0) }
                ))
                Toggle("启用语音与声学理解 (<audio_cap>，默认关闭：开启后支持音色/语气/环境声学理解)", isOn: Binding(
                    get: { orchestrator.config.enableAudioUnderstanding },
                    set: { orchestrator.setAudioUnderstanding($0) }
                ))

                HStack {
                    Text("单步动作后屏幕稳定等待 (step_settle_ms)")
                    Spacer()
                    Slider(
                        value: Binding(
                            get: { Double(orchestrator.config.stepSettleMs) },
                            set: { var c = orchestrator.config; c.stepSettleMs = Int($0); orchestrator.applyConfig(c, pushToRemote: false) }
                        ),
                        in: 60...1000,
                        step: 20
                    )
                    .frame(width: 180)
                    Text("\(orchestrator.config.stepSettleMs) ms")
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 64, alignment: .trailing)
                }
            }

            Section("macOS 系统权限状态") {
                HStack {
                    Label(
                        ScreenCaptureService.hasScreenCapturePermission ? "屏幕录制权限：已授权" : "屏幕录制权限：未授权",
                        systemImage: ScreenCaptureService.hasScreenCapturePermission ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                    )
                    .foregroundStyle(ScreenCaptureService.hasScreenCapturePermission ? NeoPalette.landed : NeoPalette.hold)
                    Spacer()
                    Button("请求授权") {
                        _ = ScreenCaptureService.requestScreenCapturePermission()
                    }
                }

                HStack {
                    Label(
                        MacOSActionExecutor.hasAccessibilityPermission ? "辅助功能 (CGEvent 操控与录制)：已授权" : "辅助功能：未授权",
                        systemImage: MacOSActionExecutor.hasAccessibilityPermission ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                    )
                    .foregroundStyle(MacOSActionExecutor.hasAccessibilityPermission ? NeoPalette.landed : NeoPalette.hold)
                    Spacer()
                    Button("打开授权提示") {
                        MacOSActionExecutor.promptAccessibilityPermission()
                    }
                }
            }
        }
    }

    // MARK: - 2. Hyperparameters Pane (超参数调节)

    private var hyperparametersPane: some View {
        Form {
            Section("一键超参数预设与配置导入导出") {
                HStack(spacing: 8) {
                    Button("Skydive-Neo") {
                        orchestrator.applyConfig(.presetDuplex())
                    }
                    Button("OSWorld 1080P 高精度") {
                        orchestrator.applyConfig(.presetOSWorldHighAccuracy1080P())
                    }
                    Button("Non-Thinking 超低延迟") {
                        orchestrator.applyConfig(.presetUltraFastNonThinking())
                    }
                    Spacer()
                    Button("导出 JSON") { exportHyperparamsJSON() }
                    Button("导入 JSON") { importHyperparamsJSON() }
                }
                if !uiState.importExportNote.isEmpty {
                    Text(uiState.importExportNote)
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }
            }

            Section("生成与采样超参数 (Generation & Sampling)") {
                HStack {
                    Text("Temperature (采样温度)")
                    Spacer()
                    Slider(value: binding(\.temperature), in: 0.0...1.5, step: 0.05)
                        .frame(width: 190)
                    Text(String(format: "%.2f", orchestrator.config.temperature))
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 48, alignment: .trailing)
                }
                HStack {
                    Text("Top-P (核采样阈值)")
                    Spacer()
                    Slider(value: binding(\.topP), in: 0.10...1.0, step: 0.05)
                        .frame(width: 190)
                    Text(String(format: "%.2f", orchestrator.config.topP))
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 48, alignment: .trailing)
                }
                Stepper(value: binding(\.maxNewTokens), in: 64...8192, step: 128) {
                    HStack {
                        Text("单步最大生成 Token 数 (max_new_tokens)")
                        Spacer()
                        Text("\(orchestrator.config.maxNewTokens)")
                            .font(.system(size: 12, design: .monospaced))
                    }
                }
                Stepper(value: binding(\.maxStepsPerGoal, pushRemote: false), in: 4...512, step: 4) {
                    HStack {
                        Text("单轮指令最大自主执行步数 (max_steps)")
                        Spacer()
                        Text("\(orchestrator.config.maxStepsPerGoal)")
                            .font(.system(size: 12, design: .monospaced))
                    }
                }
                Toggle("快速直接工具调用 (fast_direct_tool_call)", isOn: binding(\.fastDirectToolCall))
            }

            Section("两阶段预算思考 (Qwen4 Native Thinking: Off / Low / High)") {
                Picker(
                    "思考强度 (thinking_effort)",
                    selection: Binding(
                        get: {
                            orchestrator.config.thinkingMode == "non-thinking"
                                ? ThinkingEffortLevel.nonThinking
                                : (ThinkingEffortLevel(rawValue: ThinkingEffortLevel.normalizedEffortString(orchestrator.config.thinkingEffort)) ?? .low)
                        },
                        set: { level in
                            var c = orchestrator.config
                            if level == .nonThinking {
                                c.thinkingMode = "non-thinking"
                                c.thinkingBudget = 0
                            } else {
                                c.thinkingMode = "thinking"
                                c.thinkingEffort = level.rawValue
                                c.thinkingBudget = HyperparameterConfig.snappedThinkingBudget(c.thinkingBudget)
                            }
                            orchestrator.applyConfig(c)
                        }
                    )
                ) {
                    ForEach(ThinkingEffortLevel.allCases) { lv in
                        Text(lv.displayName).tag(lv)
                    }
                }

                if orchestrator.config.thinkingMode == "thinking" {
                    Picker(
                        "思考 Token 预算 (thinking_budget)",
                        selection: Binding(
                            get: { HyperparameterConfig.snappedThinkingBudget(orchestrator.config.thinkingBudget) },
                            set: { newBud in
                                var c = orchestrator.config
                                c.thinkingBudget = newBud
                                orchestrator.applyConfig(c)
                            }
                        )
                    ) {
                        ForEach(HyperparameterConfig.thinkingBudgetSteps, id: \.self) { step in
                            Text("\(step) tokens").tag(step)
                        }
                    }
                    .pickerStyle(.segmented)
                }
            }

            Section("128K 上下文与视觉截图折叠 (Context & Visual Folding)") {
                Stepper(value: binding(\.imageMax), in: 4...64, step: 2) {
                    HStack {
                        Text("活跃未折叠截图上限 (image_max)")
                        Spacer()
                        Text("\(orchestrator.config.imageMax) 张").font(.system(size: 12, design: .monospaced))
                    }
                }
                Stepper(value: binding(\.foldSize), in: 1...48, step: 2) {
                    HStack {
                        Text("触发折叠时单批压缩张数 (fold_size)")
                        Spacer()
                        Text("\(orchestrator.config.foldSize) 张").font(.system(size: 12, design: .monospaced))
                    }
                }
                HStack {
                    Text("长上下文规则压缩阈值 (compress_threshold_ratio)")
                    Spacer()
                    Slider(value: binding(\.compressThresholdRatio), in: 0.50...0.95, step: 0.05)
                        .frame(width: 170)
                    Text("\(Int(orchestrator.config.compressThresholdRatio * 100))%")
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 44, alignment: .trailing)
                }
                Stepper(value: binding(\.keepRecentToolRounds), in: 6...60, step: 2) {
                    HStack {
                        Text("规则压缩保留最近交互轮数 (keep_recent_tool_rounds)")
                        Spacer()
                        Text("\(orchestrator.config.keepRecentToolRounds) 轮").font(.system(size: 12, design: .monospaced))
                    }
                }
            }

            Section("工具集与 C++ 音视频传输超参数") {
                Toggle("启用语音与声学理解 (<audio_cap>，默认关闭)", isOn: Binding(
                    get: { orchestrator.config.enableAudioUnderstanding },
                    set: { orchestrator.setAudioUnderstanding($0) }
                ))
                Toggle("启用 `<function=reply>` 屏幕问答与弹窗对话工具", isOn: binding(\.enableReplyTool))
                Toggle("禁用 `wait` 等待工具（强制模型每步直接交互）", isOn: binding(\.disableWaitTool))
                Stepper(value: binding(\.waitCapMs, pushRemote: false), in: 100...5000, step: 100) {
                    HStack {
                        Text("单次 `wait` 休眠上限 (wait_cap_ms)")
                        Spacer()
                        Text("\(orchestrator.config.waitCapMs) ms").font(.system(size: 12, design: .monospaced))
                    }
                }
                Toggle("任务 Done 后保留 128K 上下文支持多轮续聊 (continue_after_done)", isOn: binding(\.continueAfterDone, pushRemote: false))
                Toggle("macOS 智能快捷键适配（非终端窗口自动将 Ctrl 映射为 Cmd）", isOn: binding(\.adaptCtrlToCmdOnMac, pushRemote: false))

                HStack {
                    Text("当前检测显示器分辨率")
                    Spacer()
                    Text("\(orchestrator.detectedDisplay.pixelWidth)×\(orchestrator.detectedDisplay.pixelHeight) px (实际传输 \(orchestrator.transmittedFrameWidth)×\(orchestrator.transmittedFrameHeight))")
                        .font(.system(size: 11.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                }

                Picker(
                    "图像传输分辨率 (resolution_mode)",
                    selection: Binding(
                        get: { ScreenResolutionPreset(rawValue: orchestrator.config.resolutionMode) ?? .auto },
                        set: { orchestrator.setResolutionMode($0.rawValue) }
                    )
                ) {
                    ForEach(ScreenResolutionPreset.allCases) { preset in
                        let sz = {
                            var tmp = orchestrator.config
                            tmp.resolutionMode = preset.rawValue
                            return tmp.targetTransmittedSize(for: orchestrator.detectedDisplay)
                        }()
                        Text("\(preset.title) → \(sz.width)×\(sz.height)").tag(preset)
                    }
                }
                HStack {
                    Text("C++ JPEG 编码质量 (jpeg_quality)")
                    Spacer()
                    Slider(
                        value: Binding(
                            get: { Double(orchestrator.config.jpegQuality) },
                            set: { var c = orchestrator.config; c.jpegQuality = Int($0); orchestrator.applyConfig(c, pushToRemote: false) }
                        ),
                        in: 45...95,
                        step: 1
                    )
                    .frame(width: 170)
                    Text("\(orchestrator.config.jpegQuality)").font(.system(size: 12, design: .monospaced)).frame(width: 36, alignment: .trailing)
                }
                HStack {
                    Text("C++ 96×60 亮度帧差分阈值 (ChangeGate)")
                    Spacer()
                    Slider(value: binding(\.changeGateThreshold, pushRemote: false), in: 0.4...6.0, step: 0.2)
                        .frame(width: 170)
                    Text(String(format: "%.1f", orchestrator.config.changeGateThreshold))
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 36, alignment: .trailing)
                }
            }
        }
    }

    // MARK: - 3. Pluggable Harness & Server Pane

    private var harnessPane: some View {
        let harnesses = HarnessRegistry.shared.availableHarnesses
        let activeDesc = harnesses.first(where: { $0.id == orchestrator.config.harnessId }) ?? harnesses[0]

        return Form {
            Section("热插拔底层 Agent Harness 选择") {
                Picker("当前 Harness", selection: binding(\.harnessId, pushRemote: false)) {
                    ForEach(harnesses) { desc in
                        Text(desc.displayName).tag(desc.id)
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text(activeDesc.summary)
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                    HStack(spacing: 6) {
                        capabilityChip("ScreenPreEncode", on: activeDesc.capabilities.supportsScreenPreEncode)
                        capabilityChip("AudioPreStream", on: activeDesc.capabilities.supportsAudioPreStream)
                        capabilityChip("C++ BinaryStep", on: activeDesc.capabilities.supportsBinaryGUIStep)
                        capabilityChip("GDN Rollback", on: activeDesc.capabilities.supportsStepRollback)
                    }
                }
                .padding(.vertical, 4)
            }

            Section("远端推理服务端点 (Server Endpoint)") {
                HStack(spacing: 8) {
                    Text("快速切换模型服务")
                    Spacer()
                    Button("Skydive-Neo-OSS · 18710") {
                        orchestrator.switchModelBackendQuick(useInternal: false)
                    }
                    .buttonStyle(.bordered)
                    Button("Skydive-Neo-Internal · 18086") {
                        orchestrator.switchModelBackendQuick(useInternal: true)
                    }
                    .buttonStyle(.borderedProminent)
                }
                HStack {
                    Text("Server URL")
                    Spacer()
                    TextField("http://127.0.0.1:18710", text: binding(\.serverURL, pushRemote: false))
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 260)
                    Button("连接并重置") {
                        Task { await orchestrator.connectAndResetSession(createNewUITask: false) }
                    }
                }
                Picker("协议版本 (protocol)", selection: binding(\.protocolVersion)) {
                    Text("v3 (Layer-0 + 16-Station 推荐)").tag("v3")
                    Text("v2").tag("v2")
                    Text("v1").tag("v1")
                    Text("auto").tag("auto")
                }

                LabeledContent("当前连接状态") {
                    Text(orchestrator.serverHealth.reachable
                         ? "已连接 · \(orchestrator.serverHealth.serverBadge) · \(orchestrator.serverHealth.gpuName)"
                         : "未连接")
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(orchestrator.serverHealth.reachable ? NeoPalette.landed : NeoPalette.hold)
                }
            }

            Section("如何快速更换或扩展新 Harness") {
                Text("Sources/SkydiveHarness/AgentHarness.swift 定义桌面适配器。两套架构使用同一客户端。")
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func capabilityChip(_ label: String, on: Bool) -> some View {
        Text(label)
            .font(.system(size: 10, weight: .medium, design: .monospaced))
            .foregroundStyle(on ? NeoPalette.canopy : .secondary)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(Capsule().fill(on ? NeoPalette.canopy.opacity(0.14) : Color.primary.opacity(0.05)))
    }

    // MARK: - 4. Voice & C++ Adaptive VAD Pane

    private var voicePane: some View {
        Form {
            Section("音频输入源与系统内录") {
                HStack {
                    Picker("麦克风设备", selection: binding(\.selectedMicDeviceUID, pushRemote: false)) {
                        ForEach(orchestrator.availableMics) { dev in
                            Text(dev.name).tag(dev.id)
                        }
                    }
                    Button("刷新") {
                        orchestrator.availableMics = AudioCaptureService.availableMicrophones()
                    }
                }
                Picker("识别与交互主语言", selection: binding(\.language)) {
                    Text("中文 / 中英混说 (zh)").tag("zh")
                    Text("English (en)").tag("en")
                }
                Toggle("启用语音与声学理解 (<audio_cap>，默认关闭：开启后支持音色/情绪/环境声学理解，关闭时仅响应纯语音口令)", isOn: Binding(
                    get: { orchestrator.config.enableAudioUnderstanding },
                    set: { orchestrator.setAudioUnderstanding($0) }
                ))
                Toggle("同时接收电脑系统播放音频（默认关闭：仅接收麦克风人声并自动消除电脑外放/耳机串音）", isOn: binding(\.captureSystemAudio, pushRemote: false))
            }

            Section("C++ 自适应室内增益与 VAD 端点检测参数") {
                Toggle("启用 自适应室内麦克风增益与 Tanh 软限幅", isOn: binding(\.enableIndoorGain, pushRemote: false))
                HStack {
                    Text("基础室内增益倍数 (indoor_gain)")
                    Spacer()
                    Slider(value: binding(\.indoorMicGain, pushRemote: false), in: 1.0...6.0, step: 0.1)
                        .frame(width: 180)
                    Text(String(format: "%.1fx", orchestrator.config.indoorMicGain))
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 48, alignment: .trailing)
                }
                HStack {
                    Text("语音起始概率阈值 (vad_onset)")
                    Spacer()
                    Slider(value: binding(\.vadOnsetThreshold, pushRemote: false), in: 0.25...0.85, step: 0.05)
                        .frame(width: 180)
                    Text(String(format: "%.2f", orchestrator.config.vadOnsetThreshold))
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 48, alignment: .trailing)
                }
                HStack {
                    Text("语音保持概率阈值 (vad_offset)")
                    Spacer()
                    Slider(value: binding(\.vadOffsetThreshold, pushRemote: false), in: 0.15...0.70, step: 0.05)
                        .frame(width: 180)
                    Text(String(format: "%.2f", orchestrator.config.vadOffsetThreshold))
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 48, alignment: .trailing)
                }
                Stepper(value: binding(\.vadHangoverMs, pushRemote: false), in: 96...640, step: 32) {
                    HStack {
                        Text("句尾静音收尾等待 (vad_hangover_ms)")
                        Spacer()
                        Text("\(orchestrator.config.vadHangoverMs) ms").font(.system(size: 12, design: .monospaced))
                    }
                }
            }
        }
    }

    // MARK: - 6. Safety & Shortcuts Pane

    private var safetyPane: some View {
        Form {
            Section("紧急停止与安全门控") {
                LabeledContent("全局紧急急停 (KillSwitch)") {
                    HStack(spacing: 6) {
                        KeycapBadge(text: "Esc × 2")
                        Text("连按两次 Esc 立即释放所有键鼠并中止任务（始终生效）")
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                }
                Toggle("执行高风险快捷键或敏感输入前提示确认", isOn: binding(\.confirmRiskyActions, pushRemote: false))
            }

            Section("全局快捷键") {
                LabeledContent("按住说话 (Push-to-Talk)") {
                    KeycapBadge(text: "⌥ Space")
                }
                LabeledContent("打开 / 隐藏 SkydiveNeo 悬浮指令框") {
                    KeycapBadge(text: "⌥ ⌘ K")
                }
            }
        }
    }

    // MARK: - 7. About Pane

    private var aboutPane: some View {
        Form {
            Section("SkydiveNeo · Native macOS Full-Duplex Voice Desktop Agent") {
                HStack(spacing: 12) {
                    NeoDropMark(size: 40)
                    VStack(alignment: .leading, spacing: 3) {
                        Text("SkydiveNeo 1.0.0")
                            .font(.system(size: 16, weight: .bold, design: .rounded))
                        Text("Swift 6 + C++20 · Voice and desktop control")
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 4)

                LabeledContent("底层音视频引擎") {
                    Text("CSkydiveMediaTransport (C++20 -O3: writev TCP_NODELAY / vImage 96×60 Gate / 16kHz VAD)")
                        .font(.system(size: 11, design: .monospaced))
                }
            }
        }
    }

    // MARK: - JSON Export / Import

    private func exportHyperparamsJSON() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.json]
        panel.nameFieldStringValue = "skydiveneo_hyperparams.json"
        if panel.runModal() == .OK, let url = panel.url {
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let data = try? enc.encode(orchestrator.config) {
                try? data.write(to: url)
                uiState.importExportNote = "已导出超参数配置至 \(url.path)"
            }
        }
    }

    private func importHyperparamsJSON() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url,
           let data = try? Data(contentsOf: url),
           let cfg = try? JSONDecoder().decode(HyperparameterConfig.self, from: data) {
            orchestrator.applyConfig(cfg)
            uiState.importExportNote = "已导入并应用超参数配置：\(url.lastPathComponent)"
        }
    }
}
