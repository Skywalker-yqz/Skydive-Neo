import AppKit
import SwiftUI
import SkydiveCore
import SkydiveMacPlatform

@MainActor
public final class FloatingPillUIState: ObservableObject {
    @Published public var isHoveringPill: Bool = false
    @Published public var isHoveringClose: Bool = false
    @Published public var isExpanded: Bool = false
    public init() {}
}

@MainActor
private final class TemperaturePopupMenuHandler: NSObject {
    static let shared = TemperaturePopupMenuHandler()
    var onSelect: ((Double) -> Void)?

    @objc func handleSelect(_ sender: NSMenuItem) {
        let val = Double(sender.tag) / 10.0
        onSelect?(val)
    }

    func popUp(currentTemp: Double, onSelect: @escaping (Double) -> Void) {
        self.onSelect = onSelect
        let menu = NSMenu(title: "Temperature")
        menu.font = NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .medium)
        let curTenths = Int((min(1.0, max(0.0, currentTemp)) * 10.0).rounded())
        for step in HyperparameterConfig.temperatureSteps {
            let tenths = Int((step * 10.0).rounded())
            let label: String
            if tenths == 0 {
                label = "0.0 (Greedy)"
            } else if tenths == 3 {
                label = "0.3 (默认)"
            } else {
                label = String(format: "%.1f", step)
            }
            let item = NSMenuItem(title: label, action: #selector(handleSelect(_:)), keyEquivalent: "")
            item.target = self
            item.tag = tenths
            item.state = (tenths == curTenths) ? .on : .off
            menu.addItem(item)
        }
        let mouseScreen = NSEvent.mouseLocation
        if let win = NSApp.keyWindow ?? NSApp.windows.first(where: { $0.isVisible }),
           let cv = win.contentView {
            let ptInWin = win.convertPoint(fromScreen: mouseScreen)
            let ptInView = cv.convert(ptInWin, from: nil)
            menu.popUp(positioning: menu.items.first(where: { $0.state == .on }), at: ptInView, in: cv)
        } else {
            menu.popUp(positioning: menu.items.first(where: { $0.state == .on }), at: mouseScreen, in: nil)
        }
    }
}

@MainActor
private final class ResolutionPopupMenuHandler: NSObject {
    static let shared = ResolutionPopupMenuHandler()
    var onSelect: ((String) -> Void)?
    private var modes: [String] = []

    @objc func handleSelect(_ sender: NSMenuItem) {
        let idx = sender.tag
        guard idx >= 0 && idx < modes.count else { return }
        onSelect?(modes[idx])
    }

    func popUp(
        currentMode: String,
        display: DisplayGeometry,
        actualTxWidth: Int,
        actualTxHeight: Int,
        onSelect: @escaping (String) -> Void
    ) {
        self.onSelect = onSelect
        self.modes = ScreenResolutionPreset.allCases.map(\.rawValue)

        let menu = NSMenu(title: "Image Resolution")
        menu.autoenablesItems = false
        menu.font = NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .medium)

        let scaleStr = abs(display.scaleFactor - display.scaleFactor.rounded()) < 0.05
            ? "\(Int(display.scaleFactor.rounded()))x"
            : String(format: "%.1fx", display.scaleFactor)
        let hdrScreen = NSMenuItem(
            title: "🖥 当前检测屏幕: \(display.pixelWidth)×\(display.pixelHeight) (逻辑 \(Int(display.widthPt))×\(Int(display.heightPt)) @\(scaleStr))",
            action: nil,
            keyEquivalent: ""
        )
        hdrScreen.isEnabled = false
        menu.addItem(hdrScreen)

        let hdrTx = NSMenuItem(
            title: "📤 当前传输图像: \(actualTxWidth)×\(actualTxHeight)",
            action: nil,
            keyEquivalent: ""
        )
        hdrTx.isEnabled = false
        menu.addItem(hdrTx)
        menu.addItem(.separator())

        let normCur = currentMode.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        for (idx, preset) in ScreenResolutionPreset.allCases.enumerated() {
            var tmpCfg = HyperparameterConfig()
            tmpCfg.resolutionMode = preset.rawValue
            let sz = tmpCfg.targetTransmittedSize(for: display)
            let item = NSMenuItem(
                title: "\(preset.title)  →  \(sz.width)×\(sz.height)",
                action: #selector(handleSelect(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.tag = idx
            item.isEnabled = true
            item.state = (preset.rawValue == normCur) ? .on : .off
            menu.addItem(item)
        }

        let mouseScreen = NSEvent.mouseLocation
        if let win = NSApp.keyWindow ?? NSApp.windows.first(where: { $0.isVisible }),
           let cv = win.contentView {
            let ptInWin = win.convertPoint(fromScreen: mouseScreen)
            let ptInView = cv.convert(ptInWin, from: nil)
            menu.popUp(positioning: menu.items.first(where: { $0.state == .on }), at: ptInView, in: cv)
        } else {
            menu.popUp(positioning: menu.items.first(where: { $0.state == .on }), at: mouseScreen, in: nil)
        }
    }
}

/// SkydiveNeo Command Dialog:
/// - When `isFloatingPanel == true`: renders the minimalist, translucent frosted-glass capsule dialog (`436 × 54 pt`)
/// - When `isFloatingPanel == false` (menu-bar detail popover): renders the expanded telemetry & history inspector.
public struct ComposerView: View {
    @ObservedObject var orchestrator: SkydiveNeoOrchestrator
    var pillUIState: FloatingPillUIState = FloatingPillUIState()
    var isFloatingPanel: Bool = false
    var onOpenSettings: () -> Void = {}
    var onOpenHistory: () -> Void = {}
    var onToggleFloating: () -> Void = {}

    public var body: some View {
        if isFloatingPanel {
            FloatingFrostedPillView(
                orchestrator: orchestrator,
                uiState: pillUIState,
                onClose: onToggleFloating,
                onOpenSettings: onOpenSettings,
                onOpenHistory: onOpenHistory
            )
        } else {
            expandedInspectorBody
        }
    }

    private var expandedInspectorBody: some View {
        VStack(spacing: 0) {
            headerBar
                .padding(.horizontal, 14)
                .padding(.top, 12)
                .padding(.bottom, 10)

            connectionBanner

            voiceAndCommandInput
                .padding(.horizontal, 14)

            shortcutAndWaveformRow
                .padding(.horizontal, 14)
                .padding(.top, 7)

            liveAndModeSection
                .padding(.horizontal, 14)
                .padding(.top, 10)
                .padding(.bottom, 10)

            Divider().overlay(NeoPalette.hairline)

            activeTaskSection
                .padding(12)

            Divider().overlay(NeoPalette.hairline)

            footerBar
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
        }
        .frame(width: 392)
        .background(.ultraThinMaterial)
    }

    // MARK: - Header

    private var statusBadge: (text: String, color: Color) {
        switch orchestrator.connectionState {
        case .disconnected:
            return ("Not connected", .secondary)
        case .connecting:
            return ("Connecting…", NeoPalette.hold)
        case .unreachable:
            return ("Unreachable", NeoPalette.recordRed)
        case .connected:
            switch orchestrator.activity {
            case .idle: return ("Ready · \(orchestrator.serverHealth.serverBadge)", NeoPalette.landed)
            case .listening: return ("Listening…", NeoPalette.canopy)
            case .thinking: return ("Thinking…", NeoPalette.sky)
            case .acting: return ("Working", NeoPalette.canopy)
            case .paused: return ("Paused", NeoPalette.hold)
            case .stopped: return ("Stopped", .secondary)
            }
        }
    }

    private var headerBar: some View {
        HStack(spacing: 8) {
            NeoDropMark(size: 20, recording: false)
            Text("SkydiveNeo")
                .font(.system(size: 14.5, weight: .semibold, design: .rounded))
            Spacer()

            HStack(spacing: 5) {
                Circle().fill(statusBadge.color).frame(width: 6.5, height: 6.5)
                Text(statusBadge.text)
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(Capsule().fill(Color.primary.opacity(0.05)))

            Button(action: onToggleFloating) {
                Image(systemName: isFloatingPanel ? "pin.fill" : "pin")
                    .font(.system(size: 11.5))
                    .foregroundStyle(isFloatingPanel ? NeoPalette.canopy : .secondary)
                    .frame(width: 24, height: 24)
            }
            .buttonStyle(.plain)
            .help(isFloatingPanel ? "已固定为桌面悬浮窗" : "脱离菜单栏固定为桌面悬浮窗 (⌥⌘K)")

            Button(action: onOpenSettings) {
                Image(systemName: "gearshape")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                    .frame(width: 24, height: 24)
            }
            .buttonStyle(.plain)
            .help("打开 SkydiveNeo 设置与超参数面板")
        }
    }

    @ViewBuilder
    private var connectionBanner: some View {
        if case let .unreachable(reason) = orchestrator.connectionState {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(NeoPalette.hold)
                VStack(alignment: .leading, spacing: 3) {
                    Text("远端推理服务未就绪 (\(orchestrator.config.serverURL))")
                        .font(.system(size: 11.5, weight: .medium))
                    Text(reason)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
                Spacer()
                Button("重试") {
                    Task { await orchestrator.connectAndResetSession(createNewUITask: false) }
                }
                .controlSize(.mini)
            }
            .padding(9)
            .background(RoundedRectangle(cornerRadius: 8).fill(NeoPalette.hold.opacity(0.10)))
            .padding(.horizontal, 14)
            .padding(.bottom, 9)
        }
    }

    // MARK: - Voice Orb & Command Box

    private var voiceAndCommandInput: some View {
        HStack(spacing: 8) {
            Button {
                if orchestrator.vadTelemetry.vadActive {
                    orchestrator.audioCapture.endPushToTalk()
                } else {
                    orchestrator.audioCapture.beginPushToTalk()
                }
            } label: {
                ZStack {
                    Circle()
                        .fill(orchestrator.vadTelemetry.vadActive ? NeoPalette.canopy : NeoPalette.canopy.opacity(0.12))
                    Circle()
                        .stroke(NeoPalette.canopy, lineWidth: 1.2)
                    Image(systemName: orchestrator.vadTelemetry.vadActive ? "waveform" : "mic.fill")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(orchestrator.vadTelemetry.vadActive ? .white : NeoPalette.canopy)
                }
                .frame(width: 30, height: 30)
            }
            .buttonStyle(.plain)
            .help("点击或按住 ⌥Space 说话")

            TextField("直接开口说话，或输入指令合成纯语音发送…", text: $orchestrator.draftCommandText)
                .textFieldStyle(.plain)
                .font(.system(size: 12.5))
                .onSubmit {
                    orchestrator.submitTypedCommand(orchestrator.draftCommandText)
                }

            if !orchestrator.draftCommandText.isEmpty {
                Button {
                    orchestrator.submitTypedCommand(orchestrator.draftCommandText)
                } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.system(size: 16))
                        .foregroundStyle(NeoPalette.canopy)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 8)
        .frame(height: 42)
        .background(
            RoundedRectangle(cornerRadius: 10)
                .fill(Color.primary.opacity(0.05))
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(NeoPalette.canopy.opacity(0.35), lineWidth: 1.0)
                )
        )
    }

    private var shortcutAndWaveformRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 5) {
                    Circle()
                        .fill(orchestrator.vadTelemetry.vadActive ? Color(red: 0.20, green: 0.96, blue: 0.64) : Color.secondary.opacity(0.45))
                        .frame(width: 6.5, height: 6.5)
                    Text(orchestrator.vadTelemetry.vadActive ? "VAD采集中(送入模型)" : "VAD波形(绿=送入模型)")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(orchestrator.vadTelemetry.vadActive ? NeoPalette.canopy : .primary.opacity(0.82))
                    Text(orchestrator.vadTelemetry.usingNeuralSilero ? "Silero-v6" : "Band-VAD")
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
                        .foregroundStyle(NeoPalette.sky)
                        .padding(.horizontal, 4.5)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(NeoPalette.sky.opacity(0.14)))
                    Spacer()
                    Text(String(format: "p=%.2f · %.1fx · %.0fdB", orchestrator.vadTelemetry.vadProb, orchestrator.vadTelemetry.effectiveGain, orchestrator.vadTelemetry.micDb))
                        .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                }

                LiveWaveformStrip(
                    bars: orchestrator.vadTelemetry.waveBars,
                    gated: orchestrator.vadTelemetry.waveGated,
                    active: orchestrator.config.liveFullDuplex || orchestrator.vadTelemetry.vadActive
                )
                .frame(height: 24)
                .padding(.horizontal, 4)
                .background(RoundedRectangle(cornerRadius: 5).fill(Color.black.opacity(0.68)))
            }

            // Row B: Local Streaming Sherpa-Zipformer ASR + Last Utterance Envelope + Shortcut Hint (aligned with SkydiveHUD)
            VStack(alignment: .leading, spacing: 3.5) {
                HStack(spacing: 6) {
                    let isStreamingASR = orchestrator.vadTelemetry.asrStreaming
                    Text(isStreamingASR ? "流式ASR ▋" : "本地流式ASR")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundStyle(isStreamingASR ? .white : NeoPalette.sky)
                        .padding(.horizontal, 5.5)
                        .padding(.vertical, 1.5)
                        .background(
                            RoundedRectangle(cornerRadius: 4)
                                .fill(isStreamingASR ? NeoPalette.canopy : NeoPalette.sky.opacity(0.15))
                        )

                    if orchestrator.vadTelemetry.lastUtteranceDurationSec > 0.05 {
                        Text(String(format: "已送入 %.2fs", orchestrator.vadTelemetry.lastUtteranceDurationSec))
                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(NeoPalette.landed)
                    }

                    if !orchestrator.vadTelemetry.lastUtteranceBars.isEmpty {
                        MiniUtteranceBarsView(bars: orchestrator.vadTelemetry.lastUtteranceBars)
                            .frame(width: 58, height: 12)
                    }

                    Spacer()

                    Text("按住").font(.system(size: 10)).foregroundStyle(.secondary)
                    KeycapBadge(text: "⌥Space")
                }

                let asrTxt = orchestrator.vadTelemetry.asrText.trimmingCharacters(in: .whitespacesAndNewlines)
                let streamingNow = orchestrator.vadTelemetry.asrStreaming
                HStack(spacing: 4) {
                    Text(
                        !asrTxt.isEmpty
                            ? (streamingNow ? "🗣️ \(asrTxt)▋" : "🗣️ \(asrTxt)")
                            : (orchestrator.vadTelemetry.vadActive
                                ? "正在听取语音并流式转写..."
                                : (orchestrator.vadTelemetry.asrAvailable
                                    ? "等待语音输入 (Sherpa-Zipformer 本地实时流式识别)"
                                    : "等待语音输入 (Silero VAD v6 实时监听中)"))
                    )
                    .font(.system(size: 10.5, weight: asrTxt.isEmpty ? .regular : .semibold))
                    .foregroundStyle(asrTxt.isEmpty ? .secondary : .primary)
                    .lineLimit(1)
                    .truncationMode(.head)
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 7)
                .padding(.vertical, 4)
                .background(RoundedRectangle(cornerRadius: 5).fill(Color.primary.opacity(0.05)))
            }
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.035)))
    }

    // MARK: - Live Full-Duplex & Execution Mode

    private var liveAndModeSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Circle()
                    .fill(orchestrator.config.liveFullDuplex ? NeoPalette.canopy : .secondary.opacity(0.4))
                    .frame(width: 7, height: 7)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Live 全双工模式")
                        .font(.system(size: 12.5, weight: .medium))
                    Text(orchestrator.statusHeadline)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
                Toggle(
                    "",
                    isOn: Binding(
                        get: { orchestrator.config.liveFullDuplex },
                        set: { orchestrator.setLiveMode($0) }
                    )
                )
                .toggleStyle(.switch)
                .controlSize(.small)
                .labelsHidden()
            }

            HStack(spacing: 8) {
                Image(systemName: orchestrator.config.enableAudioUnderstanding ? "waveform.badge.magnifyingglass" : "waveform.slash")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(orchestrator.config.enableAudioUnderstanding ? NeoPalette.landed : .secondary)
                    .frame(width: 14)
                VStack(alignment: .leading, spacing: 1) {
                    Text("语音与声学理解 (Audio-Cap)")
                        .font(.system(size: 12, weight: .medium))
                    Text(orchestrator.config.enableAudioUnderstanding ? "已开启声学理解：支持语音指令 + 音色/情绪/环境声学理解" : "默认关闭声学理解：仅响应纯语音口令")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
                Toggle(
                    "",
                    isOn: Binding(
                        get: { orchestrator.config.enableAudioUnderstanding },
                        set: { orchestrator.setAudioUnderstanding($0) }
                    )
                )
                .toggleStyle(.switch)
                .controlSize(.small)
                .labelsHidden()
            }

            ModeSegmentedControl(
                selection: Binding(
                    get: { orchestrator.config.executionMode },
                    set: { mode in
                        var c = orchestrator.config
                        c.executionMode = mode
                        orchestrator.applyConfig(c, pushToRemote: false)
                    }
                )
            )

            HStack {
                Text(orchestrator.config.executionMode.subtitle)
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(orchestrator.config.thinkingMode == "thinking" ? "\(orchestrator.config.thinkingEffort)·\(orchestrator.config.thinkingBudget)" : "no-think") · T=\(String(format: "%.1f", orchestrator.config.temperature))")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(NeoPalette.sky)
            }
        }
    }

    // MARK: - Reply Card

    private func replyCard(_ text: String) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack {
                Label("助手回复", systemImage: "bubble.left.and.bubble.right.fill")
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(NeoPalette.canopy)
                if orchestrator.latestReplyContinuingGUI {
                    Text("回复后继续执行")
                        .font(.system(size: 9.5))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(NeoPalette.sky.opacity(0.15)))
                }
                Spacer()
                Button("关闭") { orchestrator.latestReplyText = nil }
                    .buttonStyle(.plain)
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
            }
            Text(text)
                .font(.system(size: 12))
                .textSelection(.enabled)
                .lineLimit(6)
            HStack(spacing: 8) {
                Button("复制") { orchestrator.copyLatestReply() }
                    .controlSize(.small)
                Button("输入到当前窗口") { orchestrator.insertLatestReplyIntoActiveApp() }
                    .controlSize(.small)
                Spacer()
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 9).fill(Color.primary.opacity(0.05)))
    }

    // MARK: - Active Task & Step Feed

    private var activeTaskSection: some View {
        let curTask = orchestrator.tasks.first
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(curTask?.title ?? "当前任务")
                    .font(.system(size: 12, weight: .semibold))
                if let st = curTask?.status {
                    Text(st)
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1.5)
                        .background(Capsule().fill(Color.primary.opacity(0.06)))
                }
                Spacer()

                Toggle("详情", isOn: $orchestrator.showStepDetails)
                    .toggleStyle(.checkbox)
                    .controlSize(.mini)
                    .font(.system(size: 10.5))

                if orchestrator.activity == .acting || orchestrator.activity == .thinking {
                    Button("急停") {
                        orchestrator.stopCurrentGoal(reason: "已手动停止当前任务")
                    }
                    .controlSize(.mini)
                    .tint(.red)
                }

                Button("新会话") {
                    Task { await orchestrator.startNewRemoteSession(createNewUITask: true) }
                }
                .controlSize(.mini)
            }

            if let steps = curTask?.steps, !steps.isEmpty {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 6) {
                        ForEach(steps.suffix(12).reversed()) { s in
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Text("#\(s.step)")
                                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                                        .foregroundStyle(NeoPalette.canopy)
                                    Text(s.badge)
                                        .font(.system(size: 9.5, weight: .medium))
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 1)
                                        .background(RoundedRectangle(cornerRadius: 4).fill(NeoPalette.sky.opacity(0.14)))
                                    Text(s.summary)
                                        .font(.system(size: 11.5))
                                        .lineLimit(orchestrator.showStepDetails ? 4 : 1)
                                    Spacer()
                                    Text("\(Int(s.latencyMs))ms")
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundStyle(.secondary)
                                }
                                if orchestrator.showStepDetails {
                                    if !s.thinkingText.isEmpty {
                                        Text("💭 \(s.thinkingText)")
                                            .font(.system(size: 10))
                                            .foregroundStyle(.secondary)
                                            .lineLimit(3)
                                    }
                                    if !s.rawToolCall.isEmpty {
                                        Text(s.rawToolCall)
                                            .font(.system(size: 9.5, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                            .lineLimit(4)
                                    }
                                }
                            }
                            .padding(6)
                            .background(RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.035)))
                        }
                    }
                }
                .frame(maxHeight: 165)
            } else {
                HStack {
                    Image(systemName: "sparkles")
                        .font(.system(size: 11))
                        .foregroundStyle(NeoPalette.canopy)
                    Text("尚无执行步骤 — 直接开口说出要让电脑完成的操作")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 8)
            }
        }
    }

    private var footerBar: some View {
        HStack(spacing: 10) {
            Text("Ctx \(orchestrator.contextTelemetry.contextTokens / 1000)K/128K")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)

            Spacer()

            Button("会话历史", action: onOpenHistory)
                .buttonStyle(.plain)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(NeoPalette.sky)

            Button("超参数", action: onOpenSettings)
                .buttonStyle(.plain)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(NeoPalette.canopy)

            Button("退出") {
                NSApplication.shared.terminate(nil)
            }
            .buttonStyle(.plain)
            .font(.system(size: 11))
            .foregroundStyle(.secondary)
        }
    }
}

// MARK: - Minimalist Frosted-Glass Floating Pill Dialog (Matches Reference UI)

private struct FloatingFrostedPillView: View {
    @ObservedObject var orchestrator: SkydiveNeoOrchestrator
    @ObservedObject var uiState: FloatingPillUIState
    var onClose: () -> Void
    var onOpenSettings: () -> Void
    var onOpenHistory: () -> Void

    private var isWorkingOrThinking: Bool {
        orchestrator.activity == .thinking || orchestrator.activity == .acting
    }

    private var needsPermissionWarning: Bool {
        !orchestrator.hasScreenPermission || !orchestrator.hasAccessibilityPermission || orchestrator.micPermissionDenied
    }

    private var rimColors: [Color] {
        if orchestrator.vadTelemetry.vadActive {
            return [
                Color(red: 0.40, green: 0.82, blue: 1.0).opacity(0.92),
                Color(red: 0.24, green: 0.64, blue: 0.98).opacity(0.72)
            ]
        }
        return [
            NeoPalette.pillRimTop.opacity(0.78),
            NeoPalette.pillRimBottom.opacity(0.54)
        ]
    }

    private var inlinePlaceholderText: String {
        if orchestrator.isPaused {
            return "Paused — click Start to resume"
        }
        let asr = orchestrator.vadTelemetry.asrText.trimmingCharacters(in: .whitespacesAndNewlines)
        if orchestrator.vadTelemetry.vadActive {
            if !asr.isEmpty && !asr.hasPrefix("[") {
                return asr
            }
            return "Listening…"
        }
        if orchestrator.activity == .thinking {
            return "Thinking…"
        }
        if orchestrator.activity == .acting {
            return "Controlling computer…"
        }
        if case .unreachable = orchestrator.connectionState {
            return "Control computer (Server offline)"
        }
        return "Control computer"
    }

    private var shortContextLabel: String {
        let usedK = Double(orchestrator.contextTelemetry.contextTokens) / 1000.0
        let rawMax = orchestrator.contextTelemetry.maxContextTokens
        let maxK = max(1, (rawMax % 1024 == 0) ? (rawMax / 1024) : (rawMax / 1000))
        if usedK < 10.0 {
            return String(format: "%.1fK/%dK", usedK, maxK)
        }
        return String(format: "%.0fK/%dK", usedK, maxK)
    }

    private var shortThinkingEffortLabel: String {
        if orchestrator.config.thinkingMode == "non-thinking" {
            return "Off"
        }
        let effShort = ThinkingEffortLevel.normalizedEffortString(orchestrator.config.thinkingEffort)
        return effShort == "high" ? "High" : "Low"
    }

    private var shortThinkingBudgetOnlyLabel: String {
        if orchestrator.config.thinkingMode == "non-thinking" {
            return "0"
        }
        let bud = HyperparameterConfig.snappedThinkingBudget(orchestrator.config.thinkingBudget)
        if orchestrator.lastStepThinkingTokens > 0 {
            return "\(orchestrator.lastStepThinkingTokens)/\(bud)"
        }
        return "\(bud)"
    }

    private var shortTemperatureLabel: String {
        String(format: "T %.1f", orchestrator.config.temperature)
    }

    private var shortResolutionLabel: String {
        "\(orchestrator.transmittedFrameWidth)×\(orchestrator.transmittedFrameHeight)"
    }

    private var shortLatencyLabel: String {
        let ms = orchestrator.lastStepLatencyMs > 0 ? orchestrator.lastStepLatencyMs : orchestrator.lastStepServerMs
        if ms <= 0 {
            return "--ms"
        }
        return "\(Int(ms.rounded()))ms"
    }

    private var isPausedOrInactive: Bool {
        orchestrator.isPaused
            || orchestrator.activity == .stopped
            || (!orchestrator.config.liveFullDuplex && !isWorkingOrThinking)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            // Row 1: Main Frosted-Glass Capsule + Overlapping Top-Left `✕` Badge
            topCapsuleRow

            // Row 2: Clean Two-Row Frosted Settings & Quick Action Sub-Bar directly under the capsule
            minimalistSubBar
                .padding(.leading, 6)

            // Row 3: Expandable Frosted-Glass Detail Drawer
            if uiState.isExpanded {
                expandedDetailDrawer
                    .padding(.leading, 6)
                    .padding(.top, 1)
            }
        }
        .padding(.top, 24)
        .padding(.leading, 28)
        .padding(.trailing, 34)
        .padding(.bottom, 34)
        .frame(width: 520, alignment: .topLeading)
        .frame(maxHeight: .infinity, alignment: .topLeading)
        .onHover { hovering in
            uiState.isHoveringPill = hovering
        }
        .contextMenu {
            Button(isPausedOrInactive ? "开始 / 恢复监听与执行" : "暂停监听与执行") {
                orchestrator.togglePauseOrStart()
            }
            if isWorkingOrThinking {
                Button("紧急停止当前任务 (Esc×2)") {
                    orchestrator.stopCurrentGoal(reason: "已手动停止当前任务")
                }
            }
            Button("新建对话 (重置 128K 上下文)") {
                Task { await orchestrator.startNewRemoteSession(createNewUITask: true) }
            }
            Button(orchestrator.config.enableAudioUnderstanding ? "✓ 语音与声学理解 (<audio_cap>)：已开启" : "语音与声学理解 (<audio_cap>)：已关闭") {
                orchestrator.setAudioUnderstanding(!orchestrator.config.enableAudioUnderstanding)
            }
            Divider()
            Button(uiState.isExpanded ? "收起详情面板" : "展开详情面板") {
                uiState.isExpanded.toggle()
            }
            Button("设置与超参数面板 (⌘,)…", action: onOpenSettings)
            Button("会话历史…", action: onOpenHistory)
            Divider()
            Button("隐藏悬浮窗 (⌥⌘K)", action: onClose)
            Button("退出 SkydiveNeo") {
                NSApplication.shared.terminate(nil)
            }
        }
    }

    // MARK: - Row 1: Main Capsule

    private var topCapsuleRow: some View {
        ZStack(alignment: .topLeading) {
            HStack(spacing: 10) {
                if orchestrator.draftCommandText.isEmpty {
                    RoundedRectangle(cornerRadius: 1.2)
                        .fill(
                            orchestrator.isPaused
                                ? Color.white.opacity(0.32)
                                : Color(red: 0.28, green: 0.62, blue: 1.0).opacity(0.92)
                        )
                        .frame(width: 2.2, height: 22)
                }

                ZStack(alignment: .leading) {
                    if orchestrator.draftCommandText.isEmpty {
                        Text(inlinePlaceholderText)
                            .font(.system(size: 15.5, weight: .medium))
                            .foregroundStyle(
                                orchestrator.vadTelemetry.vadActive
                                    ? Color.white.opacity(0.94)
                                    : Color.white.opacity(orchestrator.isPaused ? 0.46 : 0.76)
                            )
                            .lineLimit(1)
                            .truncationMode(.head)
                            .allowsHitTesting(false)
                    }

                    TextField("", text: $orchestrator.draftCommandText)
                        .textFieldStyle(.plain)
                        .font(.system(size: 15.5, weight: .medium))
                        .foregroundStyle(Color.white.opacity(0.96))
                        .tint(Color(red: 0.30, green: 0.66, blue: 1.0))
                        .onSubmit {
                            orchestrator.submitTypedCommand(orchestrator.draftCommandText)
                        }
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                if !orchestrator.draftCommandText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    Button {
                        orchestrator.submitTypedCommand(orchestrator.draftCommandText)
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(Color(red: 0.38, green: 0.78, blue: 1.0))
                            .frame(width: 24, height: 24)
                    }
                    .buttonStyle(.plain)
                    .help("发送指令 (Return)")
                }

                if needsPermissionWarning {
                    Button {
                        orchestrator.requestMissingPermissionsOrOpenSettings()
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "shield.lefthalf.filled.badge.checkmark")
                                .font(.system(size: 10, weight: .semibold))
                            Text("授权")
                                .font(.system(size: 10.5, weight: .semibold))
                        }
                        .foregroundStyle(Color(red: 1.0, green: 0.78, blue: 0.34))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(Color.orange.opacity(0.18)))
                    }
                    .buttonStyle(.plain)
                    .help("点击开启屏幕录制与辅助功能权限")
                } else if case .unreachable = orchestrator.connectionState {
                    Button {
                        Task { await orchestrator.connectAndResetSession(createNewUITask: false) }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(Color(red: 1.0, green: 0.76, blue: 0.34))
                            .frame(width: 22, height: 22)
                    }
                    .buttonStyle(.plain)
                    .help("重新连接选定的推理服务")
                }

                MinimalistInlineVADView(
                    bars: orchestrator.vadTelemetry.waveBars,
                    gated: orchestrator.vadTelemetry.waveGated,
                    vadActive: orchestrator.vadTelemetry.vadActive,
                    listeningEnabled: orchestrator.config.liveFullDuplex && !orchestrator.isPaused
                )
                .frame(width: 46, height: 18)
                .help(
                    String(
                        format: "%@ · p=%.2f · %.1fx",
                        orchestrator.vadTelemetry.usingNeuralSilero ? "Silero-VAD v6" : "VAD",
                        orchestrator.vadTelemetry.vadProb,
                        orchestrator.vadTelemetry.effectiveGain
                    )
                )

                Button {
                    if orchestrator.isPaused {
                        orchestrator.togglePauseOrStart()
                    } else if orchestrator.config.liveFullDuplex {
                        if orchestrator.vadTelemetry.vadActive {
                            orchestrator.audioCapture.endPushToTalk()
                        } else {
                            orchestrator.setLiveMode(false)
                        }
                    } else {
                        orchestrator.setLiveMode(true)
                    }
                } label: {
                    Image(systemName: (!orchestrator.isPaused && (orchestrator.config.liveFullDuplex || orchestrator.vadTelemetry.vadActive)) ? "mic" : "mic.slash")
                        .font(.system(size: 16, weight: .regular))
                        .foregroundStyle(
                            orchestrator.vadTelemetry.vadActive
                                ? Color(red: 0.52, green: 0.90, blue: 1.0)
                                : ((!orchestrator.isPaused && orchestrator.config.liveFullDuplex) ? Color.white.opacity(0.84) : Color.white.opacity(0.38))
                        )
                        .frame(width: 24, height: 28)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(orchestrator.config.liveFullDuplex && !orchestrator.isPaused ? "Live 全双工语音监听中（点击静音）" : "已静音或已暂停（点击开启监听）")
            }
            .padding(.leading, 22)
            .padding(.trailing, 18)
            .frame(width: 446, height: 52)
            .background(
                ZStack {
                    FrostedGlassBlurView(material: .hudWindow, blendingMode: .behindWindow, cornerRadius: 26)
                    Capsule(style: .continuous)
                        .fill(
                            LinearGradient(
                                colors: [
                                    Color(red: 0.19, green: 0.21, blue: 0.24).opacity(0.40),
                                    Color(red: 0.13, green: 0.15, blue: 0.18).opacity(0.48)
                                ],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                        )
                        .shadow(color: Color.black.opacity(0.26), radius: 10, x: 0, y: 5)
                        .shadow(color: Color.black.opacity(0.14), radius: 3, x: 0, y: 1.5)
                }
            )
            .overlay(
                Capsule(style: .continuous)
                    .strokeBorder(
                        LinearGradient(colors: rimColors, startPoint: .top, endPoint: .bottom),
                        lineWidth: 1.55
                    )
            )
            .overlay(
                Capsule(style: .continuous)
                    .inset(by: 1.5)
                    .strokeBorder(Color.white.opacity(0.20), lineWidth: 0.65)
            )
            .padding(.top, 6)
            .padding(.leading, 6)

            // Overlapping Top-Left Circular Frosted `✕` Button
            Button {
                if isWorkingOrThinking {
                    orchestrator.stopCurrentGoal(reason: "已停止当前任务")
                } else {
                    onClose()
                }
            } label: {
                ZStack {
                    FrostedGlassBlurView(material: .hudWindow, blendingMode: .behindWindow, cornerRadius: 12)
                    Circle()
                        .fill(Color(white: uiState.isHoveringClose ? 0.36 : 0.26).opacity(0.52))
                        .shadow(color: Color.black.opacity(0.22), radius: 3.5, x: 0, y: 1.5)
                    Circle()
                        .strokeBorder(Color.white.opacity(0.28), lineWidth: 0.85)
                    Image(systemName: isWorkingOrThinking ? "stop.fill" : "xmark")
                        .font(.system(size: isWorkingOrThinking ? 8.5 : 10, weight: .semibold))
                        .foregroundStyle(Color.white.opacity(0.88))
                }
                .frame(width: 24, height: 24)
            }
            .buttonStyle(.plain)
            .onHover { uiState.isHoveringClose = $0 }
            .help(isWorkingOrThinking ? "急停当前执行任务 (Esc×2)" : "隐藏悬浮对话框 (⌥⌘K 重新唤出)")
        }
    }

    // MARK: - Row 2: Ultra-Minimalist Sub-Bar Beneath Capsule

    private var connectionDotColor: Color {
        if orchestrator.isPaused {
            return Color(red: 0.96, green: 0.72, blue: 0.30)
        }
        switch orchestrator.connectionState {
        case .connected:
            return isWorkingOrThinking
                ? Color(red: 0.44, green: 0.86, blue: 1.0)
                : Color(red: 0.34, green: 0.88, blue: 0.66)
        case .connecting:
            return Color(red: 0.96, green: 0.72, blue: 0.30)
        case .disconnected, .unreachable:
            return Color(red: 0.94, green: 0.36, blue: 0.42)
        }
    }

    private var minimalistSubBar: some View {
        let isThinkingOn = (orchestrator.config.thinkingMode != "non-thinking")
        return VStack(spacing: 4) {
            // Sub-Bar Line 1: Connection/Context + Thinking Effort + Temperature (0.0..1.0) + Budget (64..1024) + Latency
            HStack(spacing: 5.5) {
                Button {
                    orchestrator.switchModelBackendQuick(useInternal: !orchestrator.isUsingInternalBackend)
                } label: {
                    HStack(spacing: 4) {
                        Circle()
                            .fill(connectionDotColor)
                            .frame(width: 5.5, height: 5.5)
                        Text(orchestrator.isUsingInternalBackend ? "Internal" : "OSS")
                            .font(.system(size: 10, weight: .bold, design: .rounded))
                            .foregroundStyle(
                                orchestrator.isUsingInternalBackend
                                    ? Color(red: 0.72, green: 0.84, blue: 1.0)
                                    : Color(red: 0.56, green: 0.94, blue: 0.76)
                            )
                        Text(shortContextLabel)
                            .font(.system(size: 10.2, weight: .medium, design: .monospaced))
                            .foregroundStyle(Color.white.opacity(0.78))
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("切换本地端口 OSS 18710 / Internal 18086。自定义端口请在设置中修改。")

                Rectangle()
                    .fill(Color.white.opacity(0.14))
                    .frame(width: 0.8, height: 10)

                // 2) Thinking Mode / Effort Pill (Low -> High -> Off -> Low)
                Button {
                    orchestrator.cycleThinkingEffortQuick()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: isThinkingOn ? "brain.head.profile" : "bolt.slash")
                            .font(.system(size: 9, weight: .semibold))
                        Text("思考 \(shortThinkingEffortLabel)")
                            .font(.system(size: 10.5, weight: .semibold, design: .rounded))
                    }
                    .foregroundStyle(
                        isThinkingOn
                            ? Color(red: 0.62, green: 0.88, blue: 1.0)
                            : Color.white.opacity(0.48)
                    )
                    .padding(.horizontal, 6.5)
                    .padding(.vertical, 2.5)
                    .background(
                        Capsule().fill(
                            isThinkingOn
                                ? Color(red: 0.28, green: 0.64, blue: 0.98).opacity(0.22)
                                : Color.white.opacity(0.06)
                        )
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("点击切换思考强度：Low（默认）→ High → Off")

                // 3) Temperature Dropdown Pill (0.0 .. 1.0 list, directly to the right of Thinking Effort)
                Button {
                    TemperaturePopupMenuHandler.shared.popUp(currentTemp: orchestrator.config.temperature) { selected in
                        orchestrator.setTemperatureQuick(selected)
                    }
                } label: {
                    HStack(spacing: 2.5) {
                        Text(shortTemperatureLabel)
                            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        Image(systemName: "chevron.up.chevron.down")
                            .font(.system(size: 7.5, weight: .bold))
                            .opacity(0.8)
                    }
                    .foregroundStyle(Color(red: 0.98, green: 0.82, blue: 0.48))
                    .padding(.horizontal, 6.5)
                    .padding(.vertical, 2.5)
                    .background(
                        Capsule().fill(Color(red: 0.94, green: 0.68, blue: 0.24).opacity(0.18))
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("点击展开采样温度系数列表 (0.0 – 1.0，默认 0.3)")

                // 4) Thinking Token Budget Stepper Pill (64 -> 128 -> 256 -> 512 -> 1024 -> 64)
                Button {
                    orchestrator.cycleThinkingBudgetQuick()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "gauge.with.dots.needle.50percent")
                            .font(.system(size: 9, weight: .semibold))
                        Text("预算 \(shortThinkingBudgetOnlyLabel)")
                            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    }
                    .foregroundStyle(
                        isThinkingOn
                            ? Color(red: 0.50, green: 0.92, blue: 0.78)
                            : Color.white.opacity(0.44)
                    )
                    .padding(.horizontal, 6.5)
                    .padding(.vertical, 2.5)
                    .background(
                        Capsule().fill(
                            isThinkingOn
                                ? Color(red: 0.24, green: 0.78, blue: 0.62).opacity(0.18)
                                : Color.white.opacity(0.05)
                        )
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("点击步进调整思考 Token 预算：64 → 128 → 256（默认）→ 512 → 1024")

                Spacer(minLength: 3)

                // 5) E2E Latency
                HStack(spacing: 2.5) {
                    Image(systemName: "timer")
                        .font(.system(size: 8.5, weight: .medium))
                        .foregroundStyle(Color.white.opacity(0.45))
                    Text(shortLatencyLabel)
                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(Color.white.opacity(0.74))
                }
                .help(
                    String(
                        format: "最近一步端到端延时: %.0fms · 远端推理: %.0fms",
                        orchestrator.lastStepLatencyMs,
                        orchestrator.lastStepServerMs
                    )
                )
            }
            .frame(height: 21)

            Rectangle()
                .fill(Color.white.opacity(0.10))
                .frame(height: 0.6)

            // Sub-Bar Line 2: Acoustic Toggle + Execution Mode + Image Resolution Selector + Start/Pause + New Session + Settings + Expand
            HStack(spacing: 5.5) {
                // 1) Voice/Audio Understanding (<audio_cap>) Quick Toggle
                Button {
                    orchestrator.setAudioUnderstanding(!orchestrator.config.enableAudioUnderstanding)
                } label: {
                    HStack(spacing: 2.5) {
                        Image(systemName: orchestrator.config.enableAudioUnderstanding ? "waveform.badge.magnifyingglass" : "waveform.slash")
                            .font(.system(size: 9, weight: .semibold))
                        Text(orchestrator.config.enableAudioUnderstanding ? "声学开" : "声学关")
                            .font(.system(size: 10, weight: .medium))
                    }
                    .foregroundStyle(
                        orchestrator.config.enableAudioUnderstanding
                            ? Color(red: 0.44, green: 0.94, blue: 0.74)
                            : Color.white.opacity(0.50)
                    )
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        Capsule().fill(
                            orchestrator.config.enableAudioUnderstanding
                                ? Color(red: 0.24, green: 0.78, blue: 0.58).opacity(0.18)
                                : Color.white.opacity(0.05)
                        )
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .help(orchestrator.config.enableAudioUnderstanding ? "语音与声学理解 (<audio_cap>) 已开启（点击关闭）" : "语音与声学理解 (<audio_cap>) 已关闭（点击开启）")

                // 2) Execution Mode Quick Cycle (Drive / Guide / Dry-Run)
                Button {
                    let modes = AgentExecutionMode.allCases
                    let curIdx = modes.firstIndex(of: orchestrator.config.executionMode) ?? 0
                    var c = orchestrator.config
                    c.executionMode = modes[(curIdx + 1) % modes.count]
                    orchestrator.applyConfig(c, pushToRemote: false)
                } label: {
                    Text(orchestrator.config.executionMode.rawValue)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(Color.white.opacity(0.72))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(Color.white.opacity(0.06)))
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("执行模式：\(orchestrator.config.executionMode.subtitle)（点击切换）")

                // 3) Live Detected Screen & Transmitted Image Resolution Dropdown
                Button {
                    ResolutionPopupMenuHandler.shared.popUp(
                        currentMode: orchestrator.config.resolutionMode,
                        display: orchestrator.detectedDisplay,
                        actualTxWidth: orchestrator.transmittedFrameWidth,
                        actualTxHeight: orchestrator.transmittedFrameHeight
                    ) { selectedMode in
                        orchestrator.setResolutionMode(selectedMode)
                    }
                } label: {
                    HStack(spacing: 2.5) {
                        Image(systemName: "display")
                            .font(.system(size: 8.5, weight: .semibold))
                        Text(shortResolutionLabel)
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                        Image(systemName: "chevron.up.chevron.down")
                            .font(.system(size: 7, weight: .bold))
                            .opacity(0.8)
                    }
                    .foregroundStyle(Color(red: 0.78, green: 0.74, blue: 1.0))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        Capsule().fill(Color(red: 0.54, green: 0.46, blue: 0.98).opacity(0.20))
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("当前检测屏幕: \(orchestrator.detectedDisplay.pixelWidth)×\(orchestrator.detectedDisplay.pixelHeight) · 当前传输分辨率: \(shortResolutionLabel)（点击选择传输分辨率）")

                Spacer(minLength: 3)

                // 3) Pause / Start button
                Button {
                    orchestrator.togglePauseOrStart()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: isPausedOrInactive ? "play.fill" : "pause.fill")
                            .font(.system(size: 8.5, weight: .bold))
                        Text(isPausedOrInactive ? "开始" : "暂停")
                            .font(.system(size: 10.5, weight: .medium))
                    }
                    .foregroundStyle(
                        isPausedOrInactive
                            ? Color(red: 0.54, green: 0.90, blue: 1.0)
                            : Color.white.opacity(0.84)
                    )
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(
                        Capsule().fill(
                            isPausedOrInactive
                                ? Color(red: 0.28, green: 0.68, blue: 1.0).opacity(0.18)
                                : Color.white.opacity(0.06)
                        )
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .help(isPausedOrInactive ? "开始 / 恢复语音监听与任务执行" : "暂停语音监听与当前任务执行")

                // 4) New Conversation button
                Button {
                    Task { await orchestrator.startNewRemoteSession(createNewUITask: true) }
                } label: {
                    HStack(spacing: 2.5) {
                        Image(systemName: "plus")
                            .font(.system(size: 9, weight: .bold))
                        Text("新对话")
                            .font(.system(size: 10.5, weight: .medium))
                    }
                    .foregroundStyle(Color.white.opacity(0.80))
                    .padding(.horizontal, 6.5)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(Color.white.opacity(0.06)))
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("新建对话并重置远端 128K 上下文")

                Rectangle()
                    .fill(Color.white.opacity(0.14))
                    .frame(width: 0.8, height: 11)

                // 5) Settings micro-button
                Button(action: onOpenSettings) {
                    Image(systemName: "slider.horizontal.3")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(Color.white.opacity(0.74))
                        .frame(width: 20, height: 20)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("打开超参数与 Harness 设置 (⌘,)")

                // 6) Expand / Collapse Drawer button
                Button {
                    uiState.isExpanded.toggle()
                } label: {
                    Image(systemName: uiState.isExpanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundStyle(
                            uiState.isExpanded
                                ? Color(red: 0.56, green: 0.88, blue: 1.0)
                                : Color.white.opacity(0.76)
                        )
                        .frame(width: 20, height: 20)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(uiState.isExpanded ? "收起详细面板" : "展开悬浮胶囊查看详细状态与执行轨迹")
            }
            .frame(height: 21)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .frame(width: 446)
        .background(
            ZStack {
                FrostedGlassBlurView(material: .hudWindow, blendingMode: .behindWindow, cornerRadius: 15)
                RoundedRectangle(cornerRadius: 15, style: .continuous)
                    .fill(Color(red: 0.14, green: 0.16, blue: 0.19).opacity(0.44))
                    .shadow(color: Color.black.opacity(0.20), radius: 6, x: 0, y: 3)
            }
        )
        .overlay(
            RoundedRectangle(cornerRadius: 15, style: .continuous)
                .strokeBorder(Color.white.opacity(0.16), lineWidth: 0.8)
        )
    }

    // MARK: - Row 3: Expandable Frosted-Glass Detail Drawer

    private var expandedDetailDrawer: some View {
        let curTask = orchestrator.tasks.first
        let asrTxt = orchestrator.vadTelemetry.asrText.trimmingCharacters(in: .whitespacesAndNewlines)

        return VStack(alignment: .leading, spacing: 9) {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Text(orchestrator.vadTelemetry.usingNeuralSilero ? "Silero-VAD v6" : "Band-VAD")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Color(red: 0.58, green: 0.86, blue: 1.0))
                    Text(
                        String(
                            format: "p=%.2f · %.1fx · %.0fdB",
                            orchestrator.vadTelemetry.vadProb,
                            orchestrator.vadTelemetry.effectiveGain,
                            orchestrator.vadTelemetry.micDb
                        )
                    )
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(Color.white.opacity(0.54))

                    Spacer()

                    if orchestrator.vadTelemetry.lastUtteranceDurationSec > 0.05 {
                        Text(String(format: "上段 %.2fs", orchestrator.vadTelemetry.lastUtteranceDurationSec))
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(Color(red: 0.44, green: 0.88, blue: 0.70))
                    }
                    Text(orchestrator.serverHealth.serverBadge.isEmpty ? "offline" : orchestrator.serverHealth.serverBadge)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(Color.white.opacity(0.62))
                }

                LiveWaveformStrip(
                    bars: orchestrator.vadTelemetry.waveBars,
                    gated: orchestrator.vadTelemetry.waveGated,
                    active: orchestrator.config.liveFullDuplex && !orchestrator.isPaused
                )
                .frame(height: 20)
                .padding(.horizontal, 5)
                .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Color.black.opacity(0.26)))

                Text(
                    !asrTxt.isEmpty
                        ? (orchestrator.vadTelemetry.asrStreaming ? "🗣️ \(asrTxt)▋" : "🗣️ \(asrTxt)")
                        : (orchestrator.isPaused ? "已暂停语音监听" : "等待语音输入（Sherpa-Zipformer 实时双语流式转写）")
                )
                .font(.system(size: 11, weight: asrTxt.isEmpty ? .regular : .medium))
                .foregroundStyle(asrTxt.isEmpty ? Color.white.opacity(0.48) : Color.white.opacity(0.90))
                .lineLimit(1)
                .truncationMode(.head)
            }

            Rectangle()
                .fill(Color.white.opacity(0.10))
                .frame(height: 0.7)

            HStack(spacing: 6) {
                ForEach(AgentExecutionMode.allCases) { mode in
                    let sel = (orchestrator.config.executionMode == mode)
                    Button {
                        var c = orchestrator.config
                        c.executionMode = mode
                        orchestrator.applyConfig(c, pushToRemote: false)
                    } label: {
                        Text(mode.rawValue)
                            .font(.system(size: 10.5, weight: sel ? .semibold : .regular))
                            .foregroundStyle(sel ? Color.white : Color.white.opacity(0.60))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(
                                Capsule().fill(
                                    sel
                                        ? Color(red: 0.26, green: 0.62, blue: 0.96).opacity(0.42)
                                        : Color.white.opacity(0.06)
                                )
                            )
                    }
                    .buttonStyle(.plain)
                }

                Spacer()

            }

            Rectangle()
                .fill(Color.white.opacity(0.10))
                .frame(height: 0.7)

            // C) Recent Execution Steps & Reasoning Feed
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text(curTask?.title ?? "当前会话")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Color.white.opacity(0.86))
                    if let st = curTask?.status {
                        Text(st)
                            .font(.system(size: 10))
                            .foregroundStyle(Color.white.opacity(0.56))
                    }
                    Spacer()
                    if isWorkingOrThinking {
                        Button("急停") {
                            orchestrator.stopCurrentGoal(reason: "已手动停止当前任务")
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(Color(red: 0.98, green: 0.42, blue: 0.46))
                    }
                }

                if let steps = curTask?.steps, !steps.isEmpty {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 5) {
                            ForEach(steps.suffix(12).reversed()) { s in
                                VStack(alignment: .leading, spacing: 2.5) {
                                    HStack(spacing: 6) {
                                        Text("#\(s.step)")
                                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                                            .foregroundStyle(Color(red: 0.52, green: 0.86, blue: 1.0))
                                        Text(s.badge)
                                            .font(.system(size: 9.5, weight: .medium))
                                            .foregroundStyle(Color.white.opacity(0.74))
                                            .padding(.horizontal, 4.5)
                                            .padding(.vertical, 1)
                                            .background(RoundedRectangle(cornerRadius: 3.5).fill(Color.white.opacity(0.08)))
                                        Text(s.summary)
                                            .font(.system(size: 11))
                                            .foregroundStyle(Color.white.opacity(0.90))
                                            .lineLimit(2)
                                        Spacer()
                                        Text("\(Int(s.latencyMs))ms")
                                            .font(.system(size: 9.5, design: .monospaced))
                                            .foregroundStyle(Color.white.opacity(0.50))
                                    }
                                    if !s.thinkingText.isEmpty {
                                        Text(s.thinkingText)
                                            .font(.system(size: 9.5))
                                            .foregroundStyle(Color.white.opacity(0.46))
                                            .lineLimit(2)
                                    }
                                }
                                .padding(.horizontal, 7)
                                .padding(.vertical, 5)
                                .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(Color.white.opacity(0.05)))
                            }
                        }
                    }
                    .frame(height: 118)
                } else {
                    Text(orchestrator.statusHeadline)
                        .font(.system(size: 10.5))
                        .foregroundStyle(Color.white.opacity(0.50))
                        .lineLimit(2)
                        .frame(maxWidth: .infinity, minHeight: 54, alignment: .leading)
                }
            }

            // D) Minimalist Footer Bar
            HStack(spacing: 10) {
                Spacer()

                Button("会话历史…", action: onOpenHistory)
                    .buttonStyle(.plain)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(Color(red: 0.58, green: 0.84, blue: 1.0))

                Button("超参数设置…", action: onOpenSettings)
                    .buttonStyle(.plain)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.82))
            }
        }
        .padding(13)
        .frame(width: 446)
        .background(
            ZStack {
                FrostedGlassBlurView(material: .hudWindow, blendingMode: .behindWindow, cornerRadius: 18)
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [
                                Color(red: 0.16, green: 0.18, blue: 0.22).opacity(0.46),
                                Color(red: 0.11, green: 0.13, blue: 0.16).opacity(0.56)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                    .shadow(color: Color.black.opacity(0.26), radius: 10, x: 0, y: 5)
                    .shadow(color: Color.black.opacity(0.14), radius: 3, x: 0, y: 1.5)
            }
        )
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(
                    LinearGradient(
                        colors: [
                            NeoPalette.pillRimTop.opacity(0.52),
                            Color.white.opacity(0.16)
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    ),
                    lineWidth: 1.1
                )
        )
    }
}
