import Foundation

public enum AgentExecutionMode: String, Codable, CaseIterable, Identifiable, Sendable {
    case drive = "Drive"
    case guide = "Guide"
    case dryRun = "Dry-Run"

    public var id: String { rawValue }

    public var subtitle: String {
        switch self {
        case .drive:
            return "直接操控鼠标与键盘（连按两次 Esc 立即急停）"
        case .guide:
            return "仅在屏幕绘制高亮框与引导箭头，不触发真实点击"
        case .dryRun:
            return "仅执行远端推理与轨迹记录，不注入任何系统事件"
        }
    }
}

public enum ThinkingEffortLevel: String, Codable, CaseIterable, Identifiable, Sendable {
    case nonThinking = "non-thinking"
    case low = "low"
    case high = "high"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .nonThinking: return "Off / Non-Thinking (0 Budget)"
        case .low: return "Low (推荐)"
        case .high: return "High"
        }
    }

    public static func normalizedEffortString(_ raw: String) -> String {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "high", "xhigh":
            return "high"
        default:
            return "low"
        }
    }

    public init(from decoder: Decoder) throws {
        let raw = (try? decoder.singleValueContainer().decode(String.self)) ?? "low"
        let lowRaw = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch lowRaw {
        case "non-thinking", "off", "none":
            self = .nonThinking
        case "high", "xhigh":
            self = .high
        default:
            self = .low
        }
    }
}

public enum ScreenResolutionPreset: String, Codable, CaseIterable, Identifiable, Sendable {
    case auto = "auto"
    case native = "native"
    case edge2560 = "2560"
    case edge1920 = "1920"
    case edge1600 = "1600"
    case edge1280 = "1280"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .auto: return "自动高清 (推荐)"
        case .native: return "原屏点对点 (Native)"
        case .edge2560: return "2K 超清 (长边 2560)"
        case .edge1920: return "1080p 高清 (长边 1920)"
        case .edge1600: return "900p 均衡 (长边 1600)"
        case .edge1280: return "720p 极速 (长边 1280)"
        }
    }
}

public struct HyperparameterConfig: Codable, Equatable, Sendable {
    public static let thinkingBudgetSteps: [Int] = [64, 128, 256, 512, 1024]
    public static let temperatureSteps: [Double] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    /// Clamps/snaps any thinking budget into the supported `[64, 128, 256, 512, 1024]` ladder (defaulting `<= 0` to `256`).
    public static func snappedThinkingBudget(_ raw: Int) -> Int {
        guard raw > 0 else { return 256 }
        let clamped = min(1024, max(64, raw))
        return thinkingBudgetSteps.min(by: { abs($0 - clamped) < abs($1 - clamped) }) ?? 256
    }

    /// Advances to the next discrete thinking budget step (`64 -> 128 -> 256 -> 512 -> 1024 -> 64`).
    public static func nextThinkingBudgetStep(_ current: Int) -> Int {
        if current <= 0 {
            return 64
        }
        let snapped = snappedThinkingBudget(current)
        if let idx = thinkingBudgetSteps.firstIndex(of: snapped) {
            return thinkingBudgetSteps[(idx + 1) % thinkingBudgetSteps.count]
        }
        return 256
    }

    // 1. Harness & Endpoint
    public var harnessId: String = "skydive-neo-duplex"
    public var serverURL: String = "http://127.0.0.1:18710"
    public var protocolVersion: String = "v3"
    public var language: String = "zh"

    // 2. Sampling & Generation Hyperparameters
    public var temperature: Double = 0.0
    public var topP: Double = 0.90
    public var maxNewTokens: Int = 2048
    public var maxStepsPerGoal: Int = 128
    public var fastDirectToolCall: Bool = true

    // 3. Thinking / Two-Stage Reasoning Budget (Qwen4 native: non-thinking ("off") | low | high)
    public var thinkingMode: String = "thinking" // "thinking" | "non-thinking"
    public var thinkingEffort: String = "low" // "low" | "high"
    public var thinkingBudget: Int = 256

    // 4. Context Window & Visual Folding
    public var imageMax: Int = 24
    public var foldSize: Int = 16
    public var compressThresholdRatio: Double = 0.80
    public var keepRecentToolRounds: Int = 20

    // 5. Tools & Execution Behaviour
    public var executionMode: AgentExecutionMode = .dryRun
    public var liveFullDuplex: Bool = false
    public var enableAudioUnderstanding: Bool = false
    public var enableReplyTool: Bool = false
    public var disableWaitTool: Bool = false
    public var waitCapMs: Int = 500
    public var stepSettleMs: Int = 150
    public var continueAfterDone: Bool = true
    public var adaptCtrlToCmdOnMac: Bool = true
    public var showCompanionCursor: Bool = false
    public var followCursorWhenIdle: Bool = false
    public var confirmRiskyActions: Bool = false

    // 6. C++ Accelerated Video & Audio Streaming Parameters
    public var resolutionMode: String = "auto" // "auto" | "native" | "2560" | "1920" | "1600" | "1280"
    public var maxEdge: Int = 1920
    public var jpegQuality: Int = 85
    public var changeGateThreshold: Double = 1.5
    public var heartbeatSeconds: Double = 2.0
    public var preStreamFirstBytes: Int = 7680
    public var preStreamStepBytes: Int = 5120

    // 7. Microphone, System Audio & Adaptive VAD
    public var selectedMicDeviceUID: String = "default"
    public var captureSystemAudio: Bool = false
    public var enableIndoorGain: Bool = true
    public var indoorMicGain: Double = 2.2
    public var vadOnsetThreshold: Double = 0.50
    public var vadOffsetThreshold: Double = 0.24
    public var vadMinSpeechMs: Int = 96
    public var vadHangoverMs: Int = 300
    public var vadPreRollMs: Int = 256

    public func effectiveMaxEdge(for display: DisplayGeometry) -> Int {
        let pxW = max(2, display.pixelWidth)
        let pxH = max(2, display.pixelHeight)
        let longest = max(pxW, pxH)
        let shortest = max(1, min(pxW, pxH))
        let aspect = Double(longest) / Double(shortest)
        switch resolutionMode.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "auto":
            // For 21:9 ultrawide displays (e.g. 2560x1080, 3440x1440), keep up to 2560 long edge so vertical height stays >= 1080px!
            if aspect >= 1.95 {
                return min(2560, max(1920, longest))
            }
            return min(1920, max(1280, longest))
        case "native":
            return min(3840, max(640, longest))
        case "2560":
            return 2560
        case "1920":
            return 1920
        case "1600":
            return 1600
        case "1280":
            return 1280
        default:
            if let explicitEdge = Int(resolutionMode), explicitEdge >= 640 {
                return min(3840, explicitEdge)
            }
            return max(640, min(3840, maxEdge))
        }
    }

    public static func transmittedSize(for display: DisplayGeometry, maxEdge edge: Int) -> (width: Int, height: Int) {
        let pxW = max(2, display.pixelWidth)
        let pxH = max(2, display.pixelHeight)
        let longest = max(pxW, pxH)
        let effEdge = max(320, edge)
        let ratio = longest > effEdge ? (Double(effEdge) / Double(longest)) : 1.0
        let outW = max(2, Int((Double(pxW) * ratio).rounded()) & ~1)
        let outH = max(2, Int((Double(pxH) * ratio).rounded()) & ~1)
        return (outW, outH)
    }

    public func targetTransmittedSize(for display: DisplayGeometry) -> (width: Int, height: Int) {
        Self.transmittedSize(for: display, maxEdge: effectiveMaxEdge(for: display))
    }

    public init() {}

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = HyperparameterConfig()
        harnessId = try c.decodeIfPresent(String.self, forKey: .harnessId) ?? d.harnessId
        serverURL = try c.decodeIfPresent(String.self, forKey: .serverURL) ?? d.serverURL
        protocolVersion = try c.decodeIfPresent(String.self, forKey: .protocolVersion) ?? d.protocolVersion
        language = try c.decodeIfPresent(String.self, forKey: .language) ?? d.language
        temperature = try c.decodeIfPresent(Double.self, forKey: .temperature) ?? d.temperature
        topP = try c.decodeIfPresent(Double.self, forKey: .topP) ?? d.topP
        maxNewTokens = try c.decodeIfPresent(Int.self, forKey: .maxNewTokens) ?? d.maxNewTokens
        maxStepsPerGoal = try c.decodeIfPresent(Int.self, forKey: .maxStepsPerGoal) ?? d.maxStepsPerGoal
        fastDirectToolCall = try c.decodeIfPresent(Bool.self, forKey: .fastDirectToolCall) ?? d.fastDirectToolCall
        thinkingMode = try c.decodeIfPresent(String.self, forKey: .thinkingMode) ?? d.thinkingMode
        let rawEffort = try c.decodeIfPresent(String.self, forKey: .thinkingEffort) ?? d.thinkingEffort
        thinkingEffort = ThinkingEffortLevel.normalizedEffortString(rawEffort)
        thinkingBudget = try c.decodeIfPresent(Int.self, forKey: .thinkingBudget) ?? d.thinkingBudget
        imageMax = try c.decodeIfPresent(Int.self, forKey: .imageMax) ?? d.imageMax
        foldSize = try c.decodeIfPresent(Int.self, forKey: .foldSize) ?? d.foldSize
        compressThresholdRatio = try c.decodeIfPresent(Double.self, forKey: .compressThresholdRatio) ?? d.compressThresholdRatio
        keepRecentToolRounds = try c.decodeIfPresent(Int.self, forKey: .keepRecentToolRounds) ?? d.keepRecentToolRounds
        executionMode = try c.decodeIfPresent(AgentExecutionMode.self, forKey: .executionMode) ?? d.executionMode
        liveFullDuplex = try c.decodeIfPresent(Bool.self, forKey: .liveFullDuplex) ?? d.liveFullDuplex
        enableAudioUnderstanding = try c.decodeIfPresent(Bool.self, forKey: .enableAudioUnderstanding) ?? false
        enableReplyTool = try c.decodeIfPresent(Bool.self, forKey: .enableReplyTool) ?? d.enableReplyTool
        disableWaitTool = try c.decodeIfPresent(Bool.self, forKey: .disableWaitTool) ?? d.disableWaitTool
        waitCapMs = try c.decodeIfPresent(Int.self, forKey: .waitCapMs) ?? d.waitCapMs
        stepSettleMs = try c.decodeIfPresent(Int.self, forKey: .stepSettleMs) ?? d.stepSettleMs
        continueAfterDone = try c.decodeIfPresent(Bool.self, forKey: .continueAfterDone) ?? d.continueAfterDone
        adaptCtrlToCmdOnMac = try c.decodeIfPresent(Bool.self, forKey: .adaptCtrlToCmdOnMac) ?? d.adaptCtrlToCmdOnMac
        showCompanionCursor = try c.decodeIfPresent(Bool.self, forKey: .showCompanionCursor) ?? d.showCompanionCursor
        followCursorWhenIdle = try c.decodeIfPresent(Bool.self, forKey: .followCursorWhenIdle) ?? d.followCursorWhenIdle
        confirmRiskyActions = try c.decodeIfPresent(Bool.self, forKey: .confirmRiskyActions) ?? d.confirmRiskyActions
        maxEdge = try c.decodeIfPresent(Int.self, forKey: .maxEdge) ?? d.maxEdge
        if let rm = try c.decodeIfPresent(String.self, forKey: .resolutionMode), !rm.isEmpty {
            resolutionMode = rm
        } else {
            resolutionMode = "auto"
        }
        jpegQuality = try c.decodeIfPresent(Int.self, forKey: .jpegQuality) ?? d.jpegQuality
        changeGateThreshold = try c.decodeIfPresent(Double.self, forKey: .changeGateThreshold) ?? d.changeGateThreshold
        heartbeatSeconds = try c.decodeIfPresent(Double.self, forKey: .heartbeatSeconds) ?? d.heartbeatSeconds
        preStreamFirstBytes = try c.decodeIfPresent(Int.self, forKey: .preStreamFirstBytes) ?? d.preStreamFirstBytes
        preStreamStepBytes = try c.decodeIfPresent(Int.self, forKey: .preStreamStepBytes) ?? d.preStreamStepBytes
        selectedMicDeviceUID = try c.decodeIfPresent(String.self, forKey: .selectedMicDeviceUID) ?? d.selectedMicDeviceUID
        captureSystemAudio = try c.decodeIfPresent(Bool.self, forKey: .captureSystemAudio) ?? d.captureSystemAudio
        enableIndoorGain = try c.decodeIfPresent(Bool.self, forKey: .enableIndoorGain) ?? d.enableIndoorGain
        indoorMicGain = try c.decodeIfPresent(Double.self, forKey: .indoorMicGain) ?? d.indoorMicGain
        vadOnsetThreshold = try c.decodeIfPresent(Double.self, forKey: .vadOnsetThreshold) ?? d.vadOnsetThreshold
        vadOffsetThreshold = try c.decodeIfPresent(Double.self, forKey: .vadOffsetThreshold) ?? d.vadOffsetThreshold
        vadMinSpeechMs = try c.decodeIfPresent(Int.self, forKey: .vadMinSpeechMs) ?? d.vadMinSpeechMs
        vadHangoverMs = try c.decodeIfPresent(Int.self, forKey: .vadHangoverMs) ?? d.vadHangoverMs
        vadPreRollMs = try c.decodeIfPresent(Int.self, forKey: .vadPreRollMs) ?? d.vadPreRollMs
    }

    public static func defaultRepoBaseDir() -> URL {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return appSup.appendingPathComponent("SkydiveNeo")
    }

    // Built-in Hyperparameter Presets
    public static func presetDuplex() -> HyperparameterConfig {
        var c = HyperparameterConfig()
        c.harnessId = "skydive-neo-duplex"
        c.protocolVersion = "v3"
        c.temperature = 0.0
        c.thinkingMode = "thinking"
        c.thinkingEffort = "low"
        c.thinkingBudget = 256
        c.maxNewTokens = 2048
        c.maxStepsPerGoal = 128
        c.maxEdge = 1280
        c.jpegQuality = 85
        c.enableReplyTool = false
        c.continueAfterDone = true
        c.captureSystemAudio = false
        return c
    }

    public static func presetOSWorldHighAccuracy1080P() -> HyperparameterConfig {
        var c = HyperparameterConfig.presetDuplex()
        c.temperature = 0.70
        c.topP = 0.90
        c.thinkingMode = "thinking"
        c.thinkingEffort = "high"
        c.thinkingBudget = 512
        c.maxEdge = 1920
        c.jpegQuality = 86
        c.maxStepsPerGoal = 100
        c.imageMax = 32
        c.foldSize = 20
        return c
    }

    public static func presetUltraFastNonThinking() -> HyperparameterConfig {
        var c = HyperparameterConfig.presetDuplex()
        c.temperature = 0.0
        c.thinkingMode = "non-thinking"
        c.thinkingEffort = "low"
        c.thinkingBudget = 0
        c.disableWaitTool = true
        c.stepSettleMs = 150
        c.vadHangoverMs = 300
        c.preStreamFirstBytes = 7680
        c.preStreamStepBytes = 5120
        return c
    }


    /// The triple-lane client carries unencrypted HTTP. Use a loopback SSH tunnel.
    public var isLoopbackEndpoint: Bool {
        guard let u = URLComponents(string: serverURL), u.scheme == "http",
              let host = u.host?.lowercased(), ["localhost", "127.0.0.1"].contains(host),
              u.user == nil, u.password == nil, u.query == nil, u.fragment == nil,
              u.path.isEmpty || u.path == "/" else { return false }
        return (1...65535).contains(u.port ?? 18710)
    }
    public var parsedHostAndPort: (host: String, port: Int) {
        guard isLoopbackEndpoint, let u = URLComponents(string: serverURL) else { return ("127.0.0.1", 0) }
        return ("127.0.0.1", u.port ?? 18710)
    }

    private static let defaultsKey = "ai.skydiveneo.desktop.profile"

    public static func loadFromDefaults() -> HyperparameterConfig {
        guard let data = UserDefaults.standard.data(forKey: defaultsKey),
              var decoded = try? JSONDecoder().decode(HyperparameterConfig.self, from: data)
        else {
            var preset = HyperparameterConfig()
            preset.harnessId = "skydive-neo-duplex"
            preset.serverURL = "http://127.0.0.1:18710"
            preset.protocolVersion = "v3"
            preset.temperature = 0.0
            preset.thinkingMode = "thinking"
            preset.thinkingEffort = "low"
            preset.thinkingBudget = 256
            preset.fastDirectToolCall = true
            preset.enableAudioUnderstanding = false
            preset.enableReplyTool = false
            preset.liveFullDuplex = false
            preset.enableIndoorGain = true
            preset.indoorMicGain = 2.2
            preset.vadOffsetThreshold = 0.24
            preset.vadHangoverMs = 300
            preset.vadPreRollMs = 256
            preset.stepSettleMs = 150
            preset.preStreamFirstBytes = 7680
            preset.preStreamStepBytes = 5120
            preset.jpegQuality = 85
            preset.captureSystemAudio = false
            preset.saveToDefaults()
            return preset
        }
        // Always boot with microphone voice listening OFF and system/computer audio capture OFF on fresh launch
        decoded.liveFullDuplex = false
        decoded.captureSystemAudio = false

        if decoded.thinkingMode == "thinking" {
            decoded.thinkingBudget = Self.snappedThinkingBudget(decoded.thinkingBudget)
        }
        return decoded
    }

    public func saveToDefaults() {
        if let data = try? JSONEncoder().encode(self) {
            UserDefaults.standard.set(data, forKey: Self.defaultsKey)
        }
    }
}
