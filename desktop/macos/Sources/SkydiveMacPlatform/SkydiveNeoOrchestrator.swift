import AppKit
import Combine
import Foundation
import SkydiveCore
import SkydiveHarness

public enum OrchestratorConnectionState: Equatable, Sendable {
    case disconnected
    case connecting
    case connected
    case unreachable(String)
}

public enum OrchestratorActivityState: String, Equatable, Sendable {
    case idle = "Ready"
    case listening = "Listening"
    case thinking = "Thinking"
    case acting = "Working"
    case paused = "Paused"
    case stopped = "Stopped"
}

public struct UITaskStepSummary: Identifiable, Equatable, Sendable {
    public let id: UUID = UUID()
    public let step: Int
    public let userTurn: Int
    public let badge: String
    public let summary: String
    public let thinkingText: String
    public let rawToolCall: String
    public let latencyMs: Double
    public let serverMs: Double
    public let mtpTokensPerVerify: Double
    public let timestampStr: String
}

public struct UITaskSessionItem: Identifiable, Equatable, Sendable {
    public let id: Int
    public var title: String
    public var status: String
    public var sessionId: String
    public var startedAt: String
    public var steps: [UITaskStepSummary]
}

/// Central `@MainActor` Orchestrator uniting:
/// - Hot-swappable `AgentHarness` (C++20 Triple-Lane Full-Duplex by default)
/// - `ScreenCaptureService` + `AudioCaptureService` (C++20 ChangeGate, JPEG & Adaptive VAD)
/// - `MacOSActionExecutor` + `GlobalHotkeysAndInputTap` + `CompanionOverlayController`
@MainActor
public final class SkydiveNeoOrchestrator: ObservableObject {
    public static let shared = SkydiveNeoOrchestrator()

    @Published public var config: HyperparameterConfig
    @Published public var connectionState: OrchestratorConnectionState = .disconnected
    @Published public var serverHealth = ServerHealthInfo(reachable: false)
    @Published public var activity: OrchestratorActivityState = .idle
    @Published public var statusHeadline: String = "语音默认已关闭 — 点击麦克风或「开始」开启语音，或直接输入指令"
    @Published public var vadTelemetry = VADTelemetrySnapshot()
    @Published public var contextTelemetry = ContextTelemetry()

    @Published public var draftCommandText: String = ""
    @Published public var showStepDetails: Bool = false
    @Published public var latestReplyText: String? = nil
    @Published public var latestReplyContinuingGUI: Bool = false

    @Published public var tasks: [UITaskSessionItem] = []
    @Published public var currentTaskId: Int = 1
    @Published public var availableMics: [AudioInputDeviceItem] = AudioCaptureService.availableMicrophones()

    @Published public var hasScreenPermission: Bool = ScreenCaptureService.hasScreenCapturePermission
    @Published public var hasAccessibilityPermission: Bool = MacOSActionExecutor.hasAccessibilityPermission
    @Published public var micPermissionDenied: Bool = (AudioCaptureService.micAuthorizationStatusRaw == 2)
    @Published public var isPaused: Bool = false
    @Published public var lastStepLatencyMs: Double = 0
    @Published public var lastStepServerMs: Double = 0
    @Published public var lastStepThinkingTokens: Int = 0
    @Published public var detectedDisplay = DisplayGeometry(widthPt: 1920, heightPt: 1080, scaleFactor: 1.0)
    @Published public var transmittedFrameWidth: Int = 1920
    @Published public var transmittedFrameHeight: Int = 1080
    private var lastActiveThinkingBudget: Int = 256

    public let screenCapture: ScreenCaptureService
    public let audioCapture: AudioCaptureService
    public let executor = MacOSActionExecutor()
    public let hotkeys = GlobalHotkeysAndInputTap()
    public let overlay = CompanionOverlayController()

    private var harness: AgentHarness
    private var activeSessionId: String = "neo_\(UUID().uuidString.prefix(8).lowercased())"
    private var activeTaskSeq: Int = 1
    private var userTurnCount: Int = 0
    private var remoteStepCount: Int = 0
    private var pendingRollbackStep: Int = 0
    private var lastTurnFinishedDone: Bool = false
    private var nextVoiceOpensNewTask: Bool = false

    // Atomic flags shared with background execution closures
    private let goalRunningFlag = FlagBox(false)
    private let bargeInSpeakingFlag = FlagBox(false)
    private let stopRequestedFlag = FlagBox(false)
    private let pausedFlag = FlagBox(false)
    private var currentGoalTask: Task<Void, Never>?
    private var queuedUtterances: [AudioUtterancePacket] = []
    private var lockedSpeechFrame: (streamId: String, frame: EncodedVideoFrame, capturedMono: TimeInterval)?

    public var onToggleComposerRequested: (() -> Void)?
    public var onShowComposerRequested: (() -> Void)?
    public var onSetSyntheticInputPassThrough: ((Bool) -> Void)?

    private init() {
        var initialConfig = HyperparameterConfig.loadFromDefaults()
        if let override = ProcessInfo.processInfo.environment["SKYDIVE_SERVER_URL"], !override.isEmpty {
            initialConfig.serverURL = override
        }
        if !AudioCaptureService.isMicrophoneUIDAvailable(initialConfig.selectedMicDeviceUID) {
            initialConfig.selectedMicDeviceUID = "default"
            initialConfig.saveToDefaults()
        }
        self.config = initialConfig
        self.harness = HarnessRegistry.shared.makeHarness(config: initialConfig)
        self.screenCapture = ScreenCaptureService(config: initialConfig)
        self.audioCapture = AudioCaptureService(config: initialConfig)

        let t0 = UITaskSessionItem(
            id: 1,
            title: "任务 #1",
            status: "待命",
            sessionId: activeSessionId,
            startedAt: Self.timeString(),
            steps: []
        )
        self.tasks = [t0]

        wireCallbacks()
    }

    // MARK: - Startup & Wiring

    public func bootstrap() {
        overlay.model.visible = false
        hotkeys.start()
        overlay.show()
        hasScreenPermission = ScreenCaptureService.hasScreenCapturePermission
        hasAccessibilityPermission = MacOSActionExecutor.hasAccessibilityPermission
        if !hasScreenPermission {
            _ = ScreenCaptureService.requestScreenCapturePermission()
        }
        if !hasAccessibilityPermission {
            MacOSActionExecutor.promptAccessibilityPermission()
        }
        startPermissionWatcher()

        Task {
            let initDisp = screenCapture.refreshMainDisplayGeometry()
            self.detectedDisplay = initDisp
            let initTx = config.targetTransmittedSize(for: initDisp)
            self.transmittedFrameWidth = initTx.width
            self.transmittedFrameHeight = initTx.height
            try? await screenCapture.start()
            let probe = await screenCapture.grabLatestFrame(forceFresh: true)
            self.detectedDisplay = probe.display
            self.transmittedFrameWidth = probe.width
            self.transmittedFrameHeight = probe.height
            self.hasScreenPermission = !probe.frameId.hasPrefix("f_fallback_") || ScreenCaptureService.hasScreenCapturePermission
            self.hasAccessibilityPermission = MacOSActionExecutor.hasAccessibilityPermission

            if config.liveFullDuplex {
                try? audioCapture.start()
            }
            await connectAndResetSession(createNewUITask: false)
        }
    }

    private func startPermissionWatcher() {
        Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 2_000_000_000)
                guard let self else { return }
                let ax = MacOSActionExecutor.hasAccessibilityPermission
                if ax != self.hasAccessibilityPermission || (ax && !self.hotkeys.isEventTapInstalled) {
                    self.hasAccessibilityPermission = ax
                    if ax {
                        self.hotkeys.stop()
                        self.hotkeys.start()
                    }
                }
                if !self.screenCapture.isStreamRunning {
                    try? await self.screenCapture.start()
                }
                let liveDisp = self.screenCapture.refreshMainDisplayGeometry()
                if liveDisp != self.detectedDisplay {
                    self.detectedDisplay = liveDisp
                    let tx = self.config.targetTransmittedSize(for: liveDisp)
                    self.transmittedFrameWidth = tx.width
                    self.transmittedFrameHeight = tx.height
                    var c = self.config
                    c.maxEdge = c.effectiveMaxEdge(for: liveDisp)
                    self.applyConfig(c, pushToRemote: false)
                }
                let realCap = self.screenCapture.hasCapturedRealFrame || ScreenCaptureService.hasScreenCapturePermission
                if realCap != self.hasScreenPermission {
                    self.hasScreenPermission = realCap
                }
                let micRaw = AudioCaptureService.micAuthorizationStatusRaw
                let deniedNow = (micRaw == 2 || micRaw == 1)
                if deniedNow != self.micPermissionDenied {
                    self.micPermissionDenied = deniedNow
                }
                // Auto-heal stalled AVAudioEngine if Live mode is ON and mic is authorized (e.g. Bluetooth headset wake)
                if self.config.liveFullDuplex && !self.isPaused && micRaw == 3 && !self.audioCapture.isEngineActuallyRunning {
                    try? self.audioCapture.start()
                }
                // Auto-reconnect when remote server / SSH tunnel recovers from unreachable state
                if case .unreachable = self.connectionState, !self.goalRunningFlag.get() {
                    if let health = try? await self.harness.checkHealth(config: self.config), health.reachable {
                        await self.connectAndResetSession(createNewUITask: false)
                    }
                }
                self.availableMics = AudioCaptureService.availableMicrophones()
            }
        }
    }

    public func requestMissingPermissionsOrOpenSettings() {
        hasAccessibilityPermission = MacOSActionExecutor.hasAccessibilityPermission
        let micRaw = AudioCaptureService.micAuthorizationStatusRaw
        micPermissionDenied = (micRaw == 2 || micRaw == 1)
        if micRaw == 0 {
            NSApp.activate(ignoringOtherApps: true)
            try? audioCapture.start()
        } else if micPermissionDenied {
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
                NSWorkspace.shared.open(url)
            }
        }
        if !hasAccessibilityPermission {
            MacOSActionExecutor.promptAccessibilityPermission()
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
                NSWorkspace.shared.open(url)
            }
        }
        if !screenCapture.hasCapturedRealFrame && !ScreenCaptureService.hasScreenCapturePermission {
            _ = ScreenCaptureService.requestScreenCapturePermission()
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture") {
                NSWorkspace.shared.open(url)
            }
        }
    }

    public func shutdown() {
        stopCurrentGoal()
        audioCapture.stop()
        screenCapture.stop()
        hotkeys.stop()
    }

    private func wireCallbacks() {
        screenCapture.onFrameCaptured = { [weak self] frame in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if self.detectedDisplay != frame.display {
                    self.detectedDisplay = frame.display
                }
                if self.transmittedFrameWidth != frame.width || self.transmittedFrameHeight != frame.height {
                    self.transmittedFrameWidth = frame.width
                    self.transmittedFrameHeight = frame.height
                }
            }
        }

        screenCapture.onSystemAudioBuffer = { [weak self] sb in
            self?.audioCapture.ingestSystemAudioSampleBuffer(sb)
        }

        audioCapture.isGoalCurrentlyRunning = { [goalRunningFlag] in
            goalRunningFlag.get()
        }

        audioCapture.onMicPermissionOrEngineError = { [weak self] msg in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.micPermissionDenied = (AudioCaptureService.micAuthorizationStatusRaw == 2 || AudioCaptureService.micAuthorizationStatusRaw == 1)
                self.config.liveFullDuplex = false
                self.statusHeadline = "⚠️ 麦克风未能开启：\(msg)"
                self.latestReplyText = "⚠️ 麦克风未能开启：\(msg)"
            }
        }

        audioCapture.onTelemetryUpdate = { [weak self] snap in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.vadTelemetry = snap
                let normLv = min(1.0, max(0.0, (snap.micDb + 52.0) / 52.0))
                self.overlay.model.micLevel = normLv
                if snap.vadActive && self.activity == .idle {
                    self.overlay.model.state = .listening
                    self.overlay.model.pillText = "Listening…"
                } else if !snap.vadActive && self.activity == .idle {
                    self.overlay.model.state = .idle
                    self.overlay.model.pillText = ""
                }
            }
        }

        audioCapture.onVADStart = { [weak self] streamId, isBargeIn, isManualPTT in
            guard let self else { return }
            // Only abort/rollback an in-flight GUI task immediately on manual Push-to-Talk (or when ASR confirms words via onConfirmedSpeechBargeIn),
            // NEVER on unverified 128ms ambient room noise / keyboard thuds!
            if !isBargeIn || isManualPTT || !self.audioCapture.isStreamingASRAvailable {
                self.bargeInSpeakingFlag.set(true)
            }
            Task { @MainActor [weak self] in
                guard let self else { return }

                if !isBargeIn || isManualPTT {
                    self.activity = .listening
                    self.overlay.model.state = .listening
                    self.overlay.model.pillText = isBargeIn ? "Barge-In Listening…" : "Listening…"
                    self.statusHeadline = isBargeIn ? "检测到中途语音打断 — 正在边听边预编码当前屏幕..." : "正在聆听指令并预编码 720P 屏幕..."
                }
                if self.harness.descriptor.capabilities.supportsScreenPreEncode {
                    let frame = await self.screenCapture.grabLatestFrame(forceFresh: true)
                    self.lockedSpeechFrame = (
                        streamId: streamId,
                        frame: frame,
                        capturedMono: ProcessInfo.processInfo.systemUptime
                    )
                    self.harness.preEncodeScreen(sessionId: self.activeSessionId, frame: frame)
                }
            }
        }

        audioCapture.onConfirmedSpeechBargeIn = { [weak self] in
            guard let self else { return }
            if !self.bargeInSpeakingFlag.get() {
                self.bargeInSpeakingFlag.set(true)
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.activity = .listening
                    self.overlay.model.state = .listening
                    self.overlay.model.pillText = "Barge-In Listening…"
                    self.statusHeadline = "检测到中途语音打断 — 正在边听边预编码当前屏幕..."
                }
            }
        }

        audioCapture.onAudioPreStreamDelta = { [weak self] streamId, delta, offset in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if self.harness.descriptor.capabilities.supportsAudioPreStream {
                    self.harness.preStreamAudioDelta(
                        sessionId: self.activeSessionId,
                        streamId: streamId,
                        pcm16Delta: delta,
                        offsetBytes: offset,
                        lang: self.config.language
                    )
                }
            }
        }

        audioCapture.onUtteranceFinalized = { [weak self] pkt in
            guard let self else { return }
            self.bargeInSpeakingFlag.set(false)
            Task { @MainActor [weak self] in
                self?.enqueueUtterance(pkt)
            }
        }

        audioCapture.onAmbientNoiseFiltered = { [weak self] durSec, hadPreStream in
            guard let self else { return }
            self.bargeInSpeakingFlag.set(false)
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.vadTelemetry.asrStreaming = false
                self.vadTelemetry.asrText = "[环境音/无文字，已过滤]"
                self.statusHeadline = String(format: "已过滤无词环境杂音 (%.1fs)", durSec)
                if !self.goalRunningFlag.get() {
                    self.activity = .idle
                    self.overlay.model.state = .idle
                    self.overlay.model.pillText = ""
                }
                if hadPreStream && self.userTurnCount == 0 && !self.goalRunningFlag.get() {
                    let frame = await self.screenCapture.grabLatestFrame(forceFresh: false)
                    _ = try? await self.harness.resetSession(
                        sessionId: self.activeSessionId,
                        display: self.screenCapture.displayGeometry,
                        frame: frame,
                        config: self.config
                    )
                }
            }
        }

        executor.shouldAbortImmediately = { [stopRequestedFlag, bargeInSpeakingFlag, hotkeys] in
            stopRequestedFlag.get() || bargeInSpeakingFlag.get() || hotkeys.killSwitch.isStopped
        }

        executor.onPointerMotion = { [weak self] pt, ripple in
            Task { @MainActor [weak self] in
                self?.overlay.moveCursor(to: pt, ripple: ripple)
            }
        }

        executor.onGuideAnnotation = { [weak self] cmd, mapper in
            Task { @MainActor [weak self] in
                self?.overlay.addGuideAnnotation(command: cmd, mapper: mapper)
            }
        }

        executor.onSetSyntheticInputPassThrough = { [weak self] passThrough in
            self?.onSetSyntheticInputPassThrough?(passThrough)
        }

        hotkeys.onPushToTalkDown = { [weak self] in
            Task { @MainActor [weak self] in
                self?.audioCapture.beginPushToTalk()
            }
        }

        hotkeys.onPushToTalkUp = { [weak self] in
            Task { @MainActor [weak self] in
                self?.audioCapture.endPushToTalk()
            }
        }

        hotkeys.onToggleComposer = { [weak self] in
            Task { @MainActor [weak self] in
                self?.onToggleComposerRequested?()
            }
        }

        hotkeys.onSingleEscape = { [weak self] in
            Task { @MainActor [weak self] in
                self?.overlay.clearInk()
            }
        }

        hotkeys.onEmergencyStop = { [weak self] in
            Task { @MainActor [weak self] in
                self?.pauseAndStopViaDoubleEscape()
            }
        }

        hotkeys.onHumanMouseMoved = { [weak self] pt in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if self.config.followCursorWhenIdle && !self.goalRunningFlag.get() {
                    self.overlay.moveCursor(to: pt, ripple: false)
                }
            }
        }

    }

    // MARK: - Live Hyperparameter & Harness Updates

    public func applyConfig(_ rawConfig: HyperparameterConfig, pushToRemote: Bool = true) {
        var newConfig = rawConfig
        newConfig.thinkingEffort = ThinkingEffortLevel.normalizedEffortString(newConfig.thinkingEffort)
        if newConfig.thinkingMode == "thinking" {
            newConfig.thinkingBudget = HyperparameterConfig.snappedThinkingBudget(newConfig.thinkingBudget)
            lastActiveThinkingBudget = newConfig.thinkingBudget
        }
        let old = self.config
        self.config = newConfig
        newConfig.saveToDefaults()

        overlay.model.visible = false
        screenCapture.updateConfig(newConfig)
        audioCapture.updateConfig(newConfig)

        var micError: String? = nil
        if newConfig.liveFullDuplex {
            do {
                try audioCapture.start()
            } catch {
                micError = error.localizedDescription
                self.micPermissionDenied = (AudioCaptureService.micAuthorizationStatusRaw == 2 || AudioCaptureService.micAuthorizationStatusRaw == 1)
                self.config.liveFullDuplex = false
                statusHeadline = "麦克风启动失败: \(error.localizedDescription)"
                latestReplyText = "⚠️ 麦克风未能开启：\(error.localizedDescription)"
            }
        }
        _ = micError

        // Hot-swap Harness immediately if harnessId changed!
        if old.harnessId != newConfig.harnessId {
            harness = HarnessRegistry.shared.makeHarness(config: newConfig)
            statusHeadline = "已热切换底层 Harness 为：\(harness.descriptor.displayName)"
            Task { await connectAndResetSession(createNewUITask: true) }
            return
        }

        if old.serverURL != newConfig.serverURL {
            harness.updateEndpoint(config: newConfig)
            Task { await connectAndResetSession(createNewUITask: false) }
            return
        }

        if pushToRemote, connectionState == .connected {
            let sid = activeSessionId
            Task {
                if let ctx = try? await harness.pushLiveConfig(sessionId: sid, config: newConfig) {
                    self.contextTelemetry = ctx
                }
            }
        }
    }

    public func setLiveMode(_ enabled: Bool) {
        if enabled && isPaused {
            isPaused = false
            pausedFlag.set(false)
            stopRequestedFlag.set(false)
            hotkeys.killSwitch.reset()
        }
        var c = config
        c.liveFullDuplex = enabled
        applyConfig(c, pushToRemote: false)
        if !enabled {
            audioCapture.stop()
            statusHeadline = "已切换为按住说话模式 — 按住 ⌥Space 或麦克风按钮发起语音指令"
        } else if config.liveFullDuplex {
            if AudioCaptureService.micAuthorizationStatusRaw == 0 {
                statusHeadline = "正在请求 macOS 麦克风权限 — 请在弹出的系统对话框点击「允许」"
            } else {
                statusHeadline = "Live 全双工监听已开启 — 直接开口说话，执行中途随时说话可实时打断改需求"
            }
        }
    }

    public func togglePauseOrStart() {
        let activelyRunningOrListening = !isPaused
            && activity != .stopped
            && (config.liveFullDuplex || goalRunningFlag.get() || activity == .listening || activity == .thinking || activity == .acting)

        if activelyRunningOrListening {
            isPaused = true
            pausedFlag.set(true)
            bargeInSpeakingFlag.set(false)
            executor.releaseAllHeldState()
            audioCapture.resetVAD()
            audioCapture.stop()
            activity = .paused
            statusHeadline = "已暂停语音监听与动作执行 — 点击「开始」恢复"
            if !tasks.isEmpty && goalRunningFlag.get() {
                tasks[0].status = "已暂停"
            }
        } else {
            isPaused = false
            pausedFlag.set(false)
            stopRequestedFlag.set(false)
            hotkeys.killSwitch.reset()
            if !config.liveFullDuplex {
                var c = config
                c.liveFullDuplex = true
                applyConfig(c, pushToRemote: false)
            } else {
                try? audioCapture.start()
            }
            activity = goalRunningFlag.get() ? .acting : .idle
            statusHeadline = goalRunningFlag.get() ? "已恢复当前任务执行" : "已开启 Live 全双工语音监听"
            if !tasks.isEmpty {
                tasks[0].status = goalRunningFlag.get() ? "进行中" : "监听中"
            }
        }
    }

    public func setAudioUnderstanding(_ enabled: Bool) {
        var c = config
        c.enableAudioUnderstanding = enabled
        applyConfig(c, pushToRemote: true)
        statusHeadline = enabled
            ? "已开启语音与声学理解 (<audio_cap> 已启用：语调/情绪/环境声学 + 语音指令)"
            : "已关闭声学理解 (<audio_cap> 默认关闭：仅处理纯语音口令)"
    }

    public func cycleThinkingEffortQuick() {
        // Independently cycles Thinking mode/effort: low -> high -> off ("non-thinking") -> low,
        // while preserving the user's chosen discrete thinkingBudget (64..1024, default 256).
        var c = config
        if c.thinkingMode == "non-thinking" {
            c.thinkingMode = "thinking"
            c.thinkingEffort = "low"
            c.thinkingBudget = HyperparameterConfig.snappedThinkingBudget(lastActiveThinkingBudget)
        } else if ThinkingEffortLevel.normalizedEffortString(c.thinkingEffort) == "low" {
            c.thinkingMode = "thinking"
            c.thinkingEffort = "high"
            c.thinkingBudget = HyperparameterConfig.snappedThinkingBudget(c.thinkingBudget)
        } else {
            lastActiveThinkingBudget = HyperparameterConfig.snappedThinkingBudget(c.thinkingBudget)
            c.thinkingMode = "non-thinking"
            c.thinkingEffort = "low"
            c.thinkingBudget = 0
        }
        applyConfig(c, pushToRemote: true)
    }

    public func cycleThinkingBudgetQuick() {
        // Independently steps Thinking token budget: 64 -> 128 -> 256 -> 512 -> 1024 -> 64.
        // If currently in non-thinking mode, automatically enables low thinking at 64.
        var c = config
        if c.thinkingMode == "non-thinking" {
            c.thinkingMode = "thinking"
            c.thinkingEffort = ThinkingEffortLevel.normalizedEffortString(c.thinkingEffort)
            c.thinkingBudget = 64
        } else {
            c.thinkingBudget = HyperparameterConfig.nextThinkingBudgetStep(c.thinkingBudget)
        }
        applyConfig(c, pushToRemote: true)
    }

    public func setTemperatureQuick(_ temp: Double) {
        var c = config
        c.temperature = (min(1.0, max(0.0, temp)) * 10.0).rounded() / 10.0
        applyConfig(c, pushToRemote: true)
    }


    public var isUsingInternalBackend: Bool {
        if connectionState == .connected {
            if serverHealth.modelName == "Skydive-Neo-Internal" { return true }
            if serverHealth.modelName == "Skydive-Neo-OSS" { return false }
        }
        return config.parsedHostAndPort.port == 18086
    }

    public func switchModelBackendQuick(useInternal: Bool) {
        var c = config
        c.harnessId = "skydive-neo-duplex"
        c.serverURL = useInternal ? "http://127.0.0.1:18086" : "http://127.0.0.1:18710"

        applyConfig(c, pushToRemote: false)
        Task {
            await self.connectAndResetSession(createNewUITask: true)
        }
    }

    public func setResolutionMode(_ mode: String) {
        let disp = screenCapture.refreshMainDisplayGeometry()
        detectedDisplay = disp
        var c = config
        c.resolutionMode = mode
        c.maxEdge = c.effectiveMaxEdge(for: disp)
        let tx = c.targetTransmittedSize(for: disp)
        transmittedFrameWidth = tx.width
        transmittedFrameHeight = tx.height
        applyConfig(c, pushToRemote: false)
        statusHeadline = "已切换图像传输分辨率为 \(tx.width)×\(tx.height)（检测屏幕 \(disp.pixelWidth)×\(disp.pixelHeight)）"
        let sid = activeSessionId
        Task {
            try? await Task.sleep(nanoseconds: 120_000_000)
            let freshFrame = await self.screenCapture.grabLatestFrame(forceFresh: true)
            self.detectedDisplay = freshFrame.display
            self.transmittedFrameWidth = freshFrame.width
            self.transmittedFrameHeight = freshFrame.height
            if self.connectionState == .connected, self.harness.descriptor.capabilities.supportsScreenPreEncode {
                self.harness.preEncodeScreen(sessionId: sid, frame: freshFrame)
            }
        }
    }

    // MARK: - Connection & Session Management

    public func connectAndResetSession(createNewUITask: Bool = false) async {
        connectionState = .connecting
        do {
            let health = try await harness.checkHealth(config: config)
            self.serverHealth = health
            self.connectionState = .connected
            await startNewRemoteSession(createNewUITask: createNewUITask)
            self.statusHeadline = self.config.liveFullDuplex
                ? "已连接 \(health.serverBadge) (\(health.gpuName)) — 请直接开口说话"
                : "已连接 \(health.serverBadge) (\(health.gpuName)) — 语音已关闭，点击麦克风或「开始」启用"
        } catch {
            self.connectionState = .unreachable(error.localizedDescription)
            self.serverHealth = ServerHealthInfo(reachable: false)
            self.statusHeadline = "远端服务未连通 (\(config.serverURL)) — 请检查 SSH 隧道或切换为本地 Mock Harness"
        }
    }

    public func startNewRemoteSession(createNewUITask: Bool = true) async {
        if createNewUITask && currentGoalTask != nil {
            stopRequestedFlag.set(true)
            bargeInSpeakingFlag.set(false)
            queuedUtterances.removeAll()
            executor.releaseAllHeldState()
            audioCapture.resetVAD()
            currentGoalTask?.cancel()
            currentGoalTask = nil
            goalRunningFlag.set(false)
        }

        hotkeys.killSwitch.reset()
        stopRequestedFlag.set(false)
        if createNewUITask {
            if isPaused {
                isPaused = false
                pausedFlag.set(false)
                if config.liveFullDuplex {
                    try? audioCapture.start()
                }
            }
            activity = .idle
            overlay.clearInk()
            latestReplyText = nil
            lastStepLatencyMs = 0
            lastStepServerMs = 0
            lastStepThinkingTokens = 0
        }
        userTurnCount = 0
        remoteStepCount = 0
        pendingRollbackStep = 0
        lastTurnFinishedDone = false
        nextVoiceOpensNewTask = false
        activeSessionId = "neo_\(UUID().uuidString.prefix(8).lowercased())"

        let frame = await screenCapture.grabLatestFrame(forceFresh: true)
        if let ctx = try? await harness.resetSession(
            sessionId: activeSessionId,
            display: screenCapture.displayGeometry,
            frame: frame,
            config: config
        ) {
            self.contextTelemetry = ctx
        }

        if createNewUITask {
            activeTaskSeq += 1
            currentTaskId = activeTaskSeq
            let item = UITaskSessionItem(
                id: activeTaskSeq,
                title: "任务 #\(activeTaskSeq)",
                status: config.liveFullDuplex ? "监听中" : "待命",
                sessionId: activeSessionId,
                startedAt: Self.timeString(),
                steps: []
            )
            tasks.insert(item, at: 0)
        } else if !tasks.isEmpty {
            tasks[0].sessionId = activeSessionId
        }
    }

    public func pauseAndStopViaDoubleEscape() {
        stopRequestedFlag.set(true)
        bargeInSpeakingFlag.set(false)
        queuedUtterances.removeAll()
        executor.releaseAllHeldState()
        currentGoalTask?.cancel()
        currentGoalTask = nil
        goalRunningFlag.set(false)

        isPaused = true
        pausedFlag.set(true)
        audioCapture.resetVAD()
        audioCapture.stop()
        activity = .paused
        overlay.model.state = .idle
        overlay.model.pillText = ""
        statusHeadline = "已通过 Esc×2 暂停语音监听与动作执行 — 点击「开始」恢复"
        if !tasks.isEmpty {
            tasks[0].status = "已暂停"
        }
        nextVoiceOpensNewTask = true
    }

    public func stopCurrentGoal(reason: String = "已停止当前任务") {
        stopRequestedFlag.set(true)
        bargeInSpeakingFlag.set(false)
        queuedUtterances.removeAll()
        executor.releaseAllHeldState()
        audioCapture.resetVAD()
        currentGoalTask?.cancel()
        currentGoalTask = nil
        goalRunningFlag.set(false)
        activity = .stopped
        overlay.model.state = .idle
        overlay.model.pillText = ""
        statusHeadline = reason
        if !tasks.isEmpty {
            tasks[0].status = "已停止"
        }
        nextVoiceOpensNewTask = true
    }

    // MARK: - Typed Command Submission -> Synthesized Pure 16kHz Spoken Waveform

    public func submitTypedCommand(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        draftCommandText = ""
        statusHeadline = "正在将指令「\(trimmed)」合成为 16kHz 纯语音流发送..."

        Task {
            do {

                let frame = await screenCapture.grabLatestFrame(forceFresh: true)
                if harness.descriptor.capabilities.supportsScreenPreEncode {
                    harness.preEncodeScreen(sessionId: activeSessionId, frame: frame)
                }
                let pkt = try await AudioCaptureService.synthesizeSpokenPCM16FromText(trimmed, language: config.language)
                self.lockedSpeechFrame = (
                    streamId: pkt.streamId,
                    frame: frame,
                    capturedMono: ProcessInfo.processInfo.systemUptime
                )
                if harness.descriptor.capabilities.supportsAudioPreStream && pkt.pcm16Data.count > config.preStreamFirstBytes {
                    let preLen = pkt.pcm16Data.count - min(3200, pkt.pcm16Data.count / 4)
                    if preLen >= config.preStreamFirstBytes {
                        harness.preStreamAudioDelta(
                            sessionId: activeSessionId,
                            streamId: pkt.streamId,
                            pcm16Delta: pkt.pcm16Data.subdata(in: 0..<preLen),
                            offsetBytes: 0,
                            lang: config.language
                        )
                    }
                }
                enqueueUtterance(pkt)
            } catch {
                statusHeadline = "语音合成失败: \(error.localizedDescription)"
            }
        }
    }

    // MARK: - Answer Card Helpers

    public func copyLatestReply() {
        guard let text = latestReplyText else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    public func insertLatestReplyIntoActiveApp() {
        guard let text = latestReplyText else { return }
        Task {
            let frame = await screenCapture.grabLatestFrame(forceFresh: false)
            _ = await executor.execute(
                commands: [.typeText(text, useClipboardPaste: text.count > 80 || text.contains("\n"))],
                frame: frame,
                mode: config.executionMode
            )
        }
    }

    // MARK: - Full-Duplex Voice & Autonomous ReAct Loop

    private func enqueueUtterance(_ pkt: AudioUtterancePacket) {
        if isPaused {
            isPaused = false
            pausedFlag.set(false)
        }
        hotkeys.killSwitch.reset()
        stopRequestedFlag.set(false)
        queuedUtterances.append(pkt)
        if currentGoalTask == nil {
            currentGoalTask = Task { [weak self] in
                await self?.drainUtteranceLoop()
            }
        }
    }

    private func coalesceQueuedUtterances() -> AudioUtterancePacket? {
        guard !queuedUtterances.isEmpty else { return nil }
        if queuedUtterances.count == 1 {
            return queuedUtterances.removeFirst()
        }
        var mergedPCM = Data()
        let first = queuedUtterances.first!
        let last = queuedUtterances.last!
        let anyBarge = queuedUtterances.contains(where: \.isBargeIn)
        let hint = queuedUtterances.map(\.transcriptHint).filter { !$0.isEmpty }.joined(separator: " ")
        let gapSilence = Data(repeating: 0, count: 16000 * 100 / 1000 * 2)
        for (idx, p) in queuedUtterances.enumerated() {
            if idx > 0 { mergedPCM.append(gapSilence) }
            mergedPCM.append(p.pcm16Data)
        }
        queuedUtterances.removeAll()
        return AudioUtterancePacket(
            streamId: "utt_merged_\(UUID().uuidString.prefix(8).lowercased())",
            pcm16Data: mergedPCM,
            speechStartMono: first.speechStartMono,
            speechEndMono: last.speechEndMono,
            vadDetectEndMono: last.vadDetectEndMono,
            isBargeIn: anyBarge,
            transcriptHint: hint
        )
    }

    private func drainUtteranceLoop() async {
        defer {
            currentGoalTask = nil
            goalRunningFlag.set(false)
            if activity != .stopped {
                activity = .idle
                overlay.model.state = .idle
                overlay.model.pillText = ""
            }
        }

        while !Task.isCancelled && !stopRequestedFlag.get() {
            while bargeInSpeakingFlag.get() && !stopRequestedFlag.get() {
                try? await Task.sleep(nanoseconds: 18_000_000)
            }
            guard let rawPkt = coalesceQueuedUtterances() else { break }

            if nextVoiceOpensNewTask {
                nextVoiceOpensNewTask = false
                await startNewRemoteSession(createNewUITask: true)
            }

            userTurnCount += 1
            let curTurn = userTurnCount
            let wasFollowup = lastTurnFinishedDone && curTurn > 1
            lastTurnFinishedDone = false

            let pkt = AudioUtterancePacket(
                streamId: rawPkt.streamId,
                pcm16Data: rawPkt.pcm16Data,
                speechStartMono: rawPkt.speechStartMono,
                speechEndMono: rawPkt.speechEndMono,
                vadDetectEndMono: rawPkt.vadDetectEndMono,
                isBargeIn: rawPkt.isBargeIn,
                userTurnIndex: curTurn,
                wasPostDoneFollowup: wasFollowup,
                transcriptHint: rawPkt.transcriptHint,
                waveformBars: rawPkt.waveformBars
            )

            await executeSingleVoiceTurnAndAutonomousLoop(pkt)
        }
    }

    private func executeSingleVoiceTurnAndAutonomousLoop(_ pkt: AudioUtterancePacket) async {
        goalRunningFlag.set(true)
        activity = .thinking
        overlay.model.state = .thinking
        overlay.model.pillText = "Thinking…"
        let asrDisp = pkt.transcriptHint.isEmpty ? "" : "「\(pkt.transcriptHint)」"
        statusHeadline = "🎙 第\(pkt.userTurnIndex)轮语音 (\(String(format: "%.1f", pkt.durationSeconds))s) \(asrDisp) — 远端推理中..."
        if !tasks.isEmpty {
            tasks[0].status = "进行中(第\(pkt.userTurnIndex)轮)"
        }

        let rbStep = pendingRollbackStep > 0 ? pendingRollbackStep : nil
        pendingRollbackStep = 0
        let nowMono = ProcessInfo.processInfo.systemUptime
        let frame0: EncodedVideoFrame
        if let locked = lockedSpeechFrame,
           locked.streamId == pkt.streamId,
           (nowMono - locked.capturedMono) < 12.0 {
            frame0 = locked.frame
        } else {
            frame0 = await screenCapture.grabLatestFrame(forceFresh: false)
        }
        lockedSpeechFrame = nil
        let fb0 = MacOSActionExecutor.frontmostBundleId()

        let voiceOut: HarnessStepOutput
        do {
            voiceOut = try await harness.stepVoiceTurn(
                HarnessVoiceTurnRequest(
                    sessionId: activeSessionId,
                    utterance: pkt,
                    frame: frame0,
                    config: config,
                    rollbackUnexecutedStep: rbStep,
                    frontmostBundleId: fb0
                )
            )
        } catch {
            // Attempt immediate 1-shot session auto-recovery & retry (e.g. transient tunnel reset or server hot-restart)
            statusHeadline = "远端连接波动，正在自动重连并重试本轮推理..."
            if let health = try? await harness.checkHealth(config: config), health.reachable {
                self.serverHealth = health
                self.connectionState = .connected
                if let ctx = try? await harness.resetSession(
                    sessionId: activeSessionId,
                    display: screenCapture.displayGeometry,
                    frame: frame0,
                    config: config
                ) {
                    self.contextTelemetry = ctx
                }
                do {
                    voiceOut = try await harness.stepVoiceTurn(
                        HarnessVoiceTurnRequest(
                            sessionId: activeSessionId,
                            utterance: pkt,
                            frame: frame0,
                            config: config,
                            rollbackUnexecutedStep: nil,
                            frontmostBundleId: fb0
                        )
                    )
                } catch {
                    statusHeadline = "远端推理异常: \(error.localizedDescription)"
                    latestReplyText = "⚠️ 远端推理连接异常：\(error.localizedDescription)（后台将在服务恢复后自动重连）"
                    connectionState = .unreachable(error.localizedDescription)
                    return
                }
            } else {
                statusHeadline = "远端推理异常: \(error.localizedDescription)"
                latestReplyText = "⚠️ 远端推理连接异常：\(error.localizedDescription)（后台将在服务恢复后自动重连）"
                connectionState = .unreachable(error.localizedDescription)
                return
            }
        }

        remoteStepCount = max(remoteStepCount + 1, voiceOut.step)

        let isConversationalReply = (voiceOut.terminalStatus == .replyDone || voiceOut.terminalStatus == .replyContinue || !voiceOut.parsedTool.replyText.isEmpty)

        // Hesitation preempt for GUI-only actions: if user resumed speaking a NEW utterance during inference,
        // schedule <0.1ms server GDN rollback of the unexecuted assistant step (NEVER re-queue the old pkt!).
        if !isConversationalReply && (bargeInSpeakingFlag.get() || !queuedUtterances.isEmpty) && !stopRequestedFlag.get() {
            if harness.descriptor.capabilities.supportsStepRollback && !voiceOut.context.foldedThisStep && voiceOut.step > 1 {
                pendingRollbackStep = voiceOut.step
            }
            return
        }

        activity = .acting
        overlay.model.state = .working
        overlay.model.pillText = "Step \(voiceOut.step)"

        let tCtrlStart = ProcessInfo.processInfo.systemUptime
        let execRes0 = await executor.execute(commands: voiceOut.actions, frame: frame0, mode: config.executionMode)
        let tCtrlEnd = ProcessInfo.processInfo.systemUptime

        let eotToCtrlMs = max(0, (tCtrlStart - pkt.vadDetectEndMono) * 1000.0)
        let execMs0 = (tCtrlEnd - tCtrlStart) * 1000.0

        publishStep(
            out: voiceOut,
            phase: pkt.isBargeIn ? "barge_in_voice_pivot" : "initial_or_followup_voice",
            frame: frame0,
            isVoiceTurn: true,
            execResults: execRes0,
            latencyMs: eotToCtrlMs,
            execMs: execMs0
        )

        if handlePostStepTermination(status: voiceOut.terminalStatus) {
            if !stopRequestedFlag.get() && !bargeInSpeakingFlag.get() && queuedUtterances.isEmpty {
                if harness.descriptor.capabilities.supportsScreenPreEncode {
                    let endFrame = await screenCapture.grabLatestFrame(forceFresh: false)
                    harness.preEncodeScreen(sessionId: activeSessionId, frame: endFrame)
                }
            }

            return
        }

        // Autonomous Multi-Step GUI ReAct Loop
        var prevWasReplyContinue = (voiceOut.terminalStatus == .replyContinue)
        var hop = 1

        while hop < config.maxStepsPerGoal && !stopRequestedFlag.get() && !Task.isCancelled {
            while pausedFlag.get() && !stopRequestedFlag.get() && !Task.isCancelled {
                activity = .paused
                try? await Task.sleep(nanoseconds: 60_000_000)
            }
            if !prevWasReplyContinue {
                // Poll in 20ms slices during screen settle for <20ms mid-task voice barge-in responsiveness
                let settleTotalMs = max(40, config.stepSettleMs)
                var settledMs = 0
                while settledMs < settleTotalMs {
                    if stopRequestedFlag.get() || bargeInSpeakingFlag.get() || !queuedUtterances.isEmpty || hotkeys.killSwitch.isStopped {
                        executor.releaseAllHeldState()

                        return
                    }
                    try? await Task.sleep(nanoseconds: 20_000_000)
                    settledMs += 20
                }
            }

            if stopRequestedFlag.get() || bargeInSpeakingFlag.get() || !queuedUtterances.isEmpty {

                return
            }

            let frameN = prevWasReplyContinue ? frame0 : await screenCapture.grabLatestFrame(forceFresh: true)
            if bargeInSpeakingFlag.get() || !queuedUtterances.isEmpty {
                if harness.descriptor.capabilities.supportsScreenPreEncode {
                    harness.preEncodeScreen(sessionId: activeSessionId, frame: frameN)
                }

                return
            }

            overlay.model.state = .thinking
            overlay.model.pillText = "Thinking · Step \(remoteStepCount + 1)"

            let tStep0 = ProcessInfo.processInfo.systemUptime
            let outN: HarnessStepOutput
            do {
                outN = try await harness.stepAutonomousGUI(
                    HarnessGUIStepRequest(
                        sessionId: activeSessionId,
                        frame: frameN,
                        config: config,
                        reuseLastScreen: prevWasReplyContinue,
                        frontmostBundleId: MacOSActionExecutor.frontmostBundleId()
                    )
                )
            } catch {
                statusHeadline = "ReAct 步推理失败: \(error.localizedDescription)"
                break
            }

            remoteStepCount = max(remoteStepCount + 1, outN.step)

            // Mid-inference voice barge-in check right before OS action injection!
            if stopRequestedFlag.get() || bargeInSpeakingFlag.get() || !queuedUtterances.isEmpty {
                if harness.descriptor.capabilities.supportsStepRollback {
                    pendingRollbackStep = outN.step
                }

                return
            }

            activity = .acting
            overlay.model.state = .working
            overlay.model.pillText = "Working · Step \(outN.step)"

            let tExec0 = ProcessInfo.processInfo.systemUptime
            let execN = await executor.execute(commands: outN.actions, frame: frameN, mode: config.executionMode)
            let tExec1 = ProcessInfo.processInfo.systemUptime

            prevWasReplyContinue = (outN.terminalStatus == .replyContinue)
            publishStep(
                out: outN,
                phase: "autonomous_long_horizon_step",
                frame: frameN,
                isVoiceTurn: false,
                execResults: execN,
                latencyMs: (tExec0 - tStep0) * 1000.0,
                execMs: (tExec1 - tExec0) * 1000.0
            )

            if handlePostStepTermination(status: outN.terminalStatus) {
                break
            }
            hop += 1
        }

        if !stopRequestedFlag.get() && !bargeInSpeakingFlag.get() && queuedUtterances.isEmpty {
            if harness.descriptor.capabilities.supportsScreenPreEncode {
                let endFrame = await screenCapture.grabLatestFrame(forceFresh: true)
                harness.preEncodeScreen(sessionId: activeSessionId, frame: endFrame)
            }
        }

    }

    private func publishStep(
        out: HarnessStepOutput,
        phase: String,
        frame: EncodedVideoFrame,
        isVoiceTurn: Bool,
        execResults: [String],
        latencyMs: Double,
        execMs: Double
    ) {
        contextTelemetry = out.context
        lastStepLatencyMs = latencyMs
        lastStepServerMs = out.serverWallMs
        lastStepThinkingTokens = out.thinkingTokens
        let actionStrings = out.actions.map(\.summaryDSL)

        if !out.parsedTool.replyText.isEmpty {
            latestReplyText = out.parsedTool.replyText
            latestReplyContinuingGUI = (out.terminalStatus == .replyContinue)
        }

        let badge: String
        if out.terminalStatus == .replyDone || out.terminalStatus == .replyContinue {
            badge = "User#\(out.userTurn)·回复"
        } else if phase.contains("barge_in") {
            badge = "User#\(out.userTurn)·打断"
        } else if isVoiceTurn {
            badge = "User#\(out.userTurn)·语音"
        } else {
            badge = "ReAct"
        }

        let dispSummary: String
        if !out.parsedTool.replyText.isEmpty {
            dispSummary = "💬 \(out.parsedTool.replyText)"
        } else if !actionStrings.isEmpty {
            dispSummary = actionStrings.joined(separator: "; ")
        } else if !out.parsedTool.spokenSummary.isEmpty {
            dispSummary = out.parsedTool.spokenSummary
        } else {
            dispSummary = out.terminalStatus.rawValue
        }

        statusHeadline = "\(dispSummary) (\(Int(latencyMs))ms)"

        // Floating 15-second bubble is STRICTLY reserved for conversational text replies ONLY!
        // GUI actions (`click`, `type`, `key`, `scroll`, `wait`, `screenshot`, etc.) and silent autonomous
        // self-talk auto-continuations (`!isVoiceTurn && replyText.isEmpty`) MUST NEVER trigger the bubble.
        let isSilentAutonomousContinue = (!isVoiceTurn && out.terminalStatus == .replyContinue && out.parsedTool.replyText.isEmpty)
        let isPureTextReply = !isSilentAutonomousContinue && (
            out.terminalStatus == .replyDone
            || out.terminalStatus == .replyContinue
            || out.terminalStatus == .callUser
            || !out.parsedTool.replyText.isEmpty
        )
        if isPureTextReply {
            let replyBody = (!out.parsedTool.replyText.isEmpty ? out.parsedTool.replyText : out.parsedTool.spokenSummary)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !replyBody.isEmpty {
                latestReplyText = replyBody
                latestReplyContinuingGUI = (out.terminalStatus == .replyContinue)
                let sub = (out.terminalStatus == .replyContinue) ? "继续执行中" : ""
                overlay.showFloatingBubble(
                    replyBody,
                    title: "SkydiveNeo",
                    subtitle: sub,
                    duration: 15.0
                )
            }
        }

        let uiStep = UITaskStepSummary(
            step: out.step,
            userTurn: out.userTurn,
            badge: badge,
            summary: dispSummary,
            thinkingText: out.thinkingText,
            rawToolCall: out.parsedTool.rawToolCallXML,
            latencyMs: latencyMs,
            serverMs: out.serverWallMs,
            mtpTokensPerVerify: out.mtpStats.tokensPerVerify,
            timestampStr: Self.timeString()
        )
        if !tasks.isEmpty {
            tasks[0].steps.append(uiStep)
        }

    }

    private func handlePostStepTermination(status: AgentTerminalStatus) -> Bool {
        switch status {
        case .replyDone:
            if !tasks.isEmpty { tasks[0].status = "已回复(待续聊)" }
            return true
        case .wait:
            return false
        case .done, .fail, .callUser:
            overlay.model.state = (status == .done) ? .done : .paused
            if config.continueAfterDone {
                lastTurnFinishedDone = true
                if !tasks.isEmpty { tasks[0].status = status == .done ? "已完成(可续聊)" : status.rawValue }
            } else {
                if !tasks.isEmpty { tasks[0].status = status == .done ? "已完成" : status.rawValue }
                nextVoiceOpensNewTask = true
            }
            return true
        case .continue, .replyContinue:
            return false
        }
    }

    private static func timeString() -> String {
        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss"
        return df.string(from: Date())
    }
}

private final class FlagBox: @unchecked Sendable {
    private let lock = NSLock()
    private var val: Bool
    init(_ initial: Bool) { self.val = initial }
    func get() -> Bool { lock.lock(); defer { lock.unlock() }; return val }
    func set(_ v: Bool) { lock.lock(); val = v; lock.unlock() }
}
