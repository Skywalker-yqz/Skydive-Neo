import CoreGraphics
import Foundation
import SkydiveCore

public struct HarnessCapabilities: Codable, Equatable, Sendable {
    public var supportsScreenPreEncode: Bool
    public var supportsAudioPreStream: Bool
    public var supportsBinaryGUIStep: Bool
    public var supportsStepRollback: Bool
    public var requiresPureVoiceWaveform: Bool

    public init(
        supportsScreenPreEncode: Bool = true,
        supportsAudioPreStream: Bool = true,
        supportsBinaryGUIStep: Bool = true,
        supportsStepRollback: Bool = true,
        requiresPureVoiceWaveform: Bool = true
    ) {
        self.supportsScreenPreEncode = supportsScreenPreEncode
        self.supportsAudioPreStream = supportsAudioPreStream
        self.supportsBinaryGUIStep = supportsBinaryGUIStep
        self.supportsStepRollback = supportsStepRollback
        self.requiresPureVoiceWaveform = requiresPureVoiceWaveform
    }
}

public struct HarnessDescriptor: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let displayName: String
    public let summary: String
    public let protocolTag: String
    public let capabilities: HarnessCapabilities

    public init(
        id: String,
        displayName: String,
        summary: String,
        protocolTag: String,
        capabilities: HarnessCapabilities
    ) {
        self.id = id
        self.displayName = displayName
        self.summary = summary
        self.protocolTag = protocolTag
        self.capabilities = capabilities
    }
}

public struct ServerHealthInfo: Codable, Equatable, Sendable {
    public var reachable: Bool
    public var serverBadge: String
    public var modelName: String
    public var protocolVersion: String
    public var tpSize: Int
    public var mtpDraftK: Int
    public var gpuName: String
    public var rawJSON: String

    public init(
        reachable: Bool,
        serverBadge: String = "offline",
        modelName: String = "-",
        protocolVersion: String = "v3",
        tpSize: Int = 8,
        mtpDraftK: Int = 6,
        gpuName: String = "-",
        rawJSON: String = "{}"
    ) {
        self.reachable = reachable
        self.serverBadge = serverBadge
        self.modelName = modelName
        self.protocolVersion = protocolVersion
        self.tpSize = tpSize
        self.mtpDraftK = mtpDraftK
        self.gpuName = gpuName
        self.rawJSON = rawJSON
    }
}

public struct ContextTelemetry: Codable, Equatable, Sendable {
    public var contextTokens: Int = 1231
    public var maxContextTokens: Int = 131072
    public var activeImages: Int = 0
    public var totalFoldedImages: Int = 0
    public var totalRuleCompressions: Int = 0
    public var ruleCompressedThisStep: Bool = false
    public var foldedThisStep: Bool = false

    public init() {}

    public var usageRatio: Double {
        Double(contextTokens) / Double(max(1, maxContextTokens))
    }
}

public struct MTPSpecStats: Codable, Equatable, Sendable {
    public var verifySteps: Int = 0
    public var drafted: Int = 0
    public var accepted: Int = 0
    public var acceptRate: Double = 0.0
    public var tokensPerVerify: Double = 0.0

    public init() {}
}

public struct ParsedToolInvocation: Codable, Equatable, Sendable {
    public var hasToolCall: Bool = false
    public var toolName: String = ""
    public var actionType: String = ""
    public var normalizedCoord1000: [Double]? = nil
    public var spokenSummary: String = ""
    public var replyText: String = ""
    public var shouldContinueGUI: Bool = false
    public var rawToolCallXML: String = ""
    public var argumentsJSON: String = "{}"

    public init() {}
}

public struct HarnessStepOutput: Sendable {
    public var sessionId: String
    public var step: Int
    public var userTurn: Int
    public var rawOutput: String
    public var thinkingText: String
    public var thinkingTokens: Int
    public var parsedTool: ParsedToolInvocation
    public var actions: [DesktopActionCommand]
    public var terminalStatus: AgentTerminalStatus
    public var screenPreEncoded: Bool
    public var screenUnchanged: Bool
    public var preStreamedAudioChunks: Int
    public var serverWallMs: Double
    public var hearTowerMs: Double
    public var prefillMs: Double
    public var decodeMs: Double
    public var httpRttMs: Double
    public var pureDecodeTPS: Double
    public var mtpStats: MTPSpecStats
    public var context: ContextTelemetry
    public var rawResponseJSON: String

    public init(
        sessionId: String,
        step: Int,
        userTurn: Int = 1,
        rawOutput: String,
        thinkingText: String = "",
        thinkingTokens: Int = 0,
        parsedTool: ParsedToolInvocation = ParsedToolInvocation(),
        actions: [DesktopActionCommand] = [],
        terminalStatus: AgentTerminalStatus = .continue,
        screenPreEncoded: Bool = false,
        screenUnchanged: Bool = false,
        preStreamedAudioChunks: Int = 0,
        serverWallMs: Double = 0,
        hearTowerMs: Double = 0,
        prefillMs: Double = 0,
        decodeMs: Double = 0,
        httpRttMs: Double = 0,
        pureDecodeTPS: Double = 0,
        mtpStats: MTPSpecStats = MTPSpecStats(),
        context: ContextTelemetry = ContextTelemetry(),
        rawResponseJSON: String = "{}"
    ) {
        self.sessionId = sessionId
        self.step = step
        self.userTurn = userTurn
        self.rawOutput = rawOutput
        self.thinkingText = thinkingText
        self.thinkingTokens = thinkingTokens
        self.parsedTool = parsedTool
        self.actions = actions
        self.terminalStatus = terminalStatus
        self.screenPreEncoded = screenPreEncoded
        self.screenUnchanged = screenUnchanged
        self.preStreamedAudioChunks = preStreamedAudioChunks
        self.serverWallMs = serverWallMs
        self.hearTowerMs = hearTowerMs
        self.prefillMs = prefillMs
        self.decodeMs = decodeMs
        self.httpRttMs = httpRttMs
        self.pureDecodeTPS = pureDecodeTPS
        self.mtpStats = mtpStats
        self.context = context
        self.rawResponseJSON = rawResponseJSON
    }
}

public struct HarnessVoiceTurnRequest: Sendable {
    public let sessionId: String
    public let utterance: AudioUtterancePacket
    public let frame: EncodedVideoFrame
    public let config: HyperparameterConfig
    public let rollbackUnexecutedStep: Int?
    public let frontmostBundleId: String

    public init(
        sessionId: String,
        utterance: AudioUtterancePacket,
        frame: EncodedVideoFrame,
        config: HyperparameterConfig,
        rollbackUnexecutedStep: Int? = nil,
        frontmostBundleId: String = ""
    ) {
        self.sessionId = sessionId
        self.utterance = utterance
        self.frame = frame
        self.config = config
        self.rollbackUnexecutedStep = rollbackUnexecutedStep
        self.frontmostBundleId = frontmostBundleId
    }
}

public struct HarnessGUIStepRequest: Sendable {
    public let sessionId: String
    public let frame: EncodedVideoFrame
    public let config: HyperparameterConfig
    public let reuseLastScreen: Bool
    public let frontmostBundleId: String

    public init(
        sessionId: String,
        frame: EncodedVideoFrame,
        config: HyperparameterConfig,
        reuseLastScreen: Bool = false,
        frontmostBundleId: String = ""
    ) {
        self.sessionId = sessionId
        self.frame = frame
        self.config = config
        self.reuseLastScreen = reuseLastScreen
        self.frontmostBundleId = frontmostBundleId
    }
}

/// Decoupled tool-call parser protocol so new prompt templates or action schemas can be swapped independently of transport.
public protocol ToolCallParser: Sendable {
    func parseModelOutput(
        rawOutput: String,
        serverParsedDict: [String: Any]?,
        config: HyperparameterConfig,
        frontmostBundleId: String
    ) -> (parsed: ParsedToolInvocation, commands: [DesktopActionCommand], status: AgentTerminalStatus)
}

/// Core Pluggable Agent Harness Protocol.
/// Replace or add any model backend by implementing `AgentHarness` and registering it in `HarnessRegistry`.
public protocol AgentHarness: AnyObject, Sendable {
    var descriptor: HarnessDescriptor { get }
    func updateEndpoint(config: HyperparameterConfig)
    func checkHealth(config: HyperparameterConfig) async throws -> ServerHealthInfo
    func resetSession(sessionId: String, display: DisplayGeometry, frame: EncodedVideoFrame?, config: HyperparameterConfig) async throws -> ContextTelemetry
    func pushLiveConfig(sessionId: String, config: HyperparameterConfig) async throws -> ContextTelemetry
    func preEncodeScreen(sessionId: String, frame: EncodedVideoFrame)
    func preStreamAudioDelta(sessionId: String, streamId: String, pcm16Delta: Data, offsetBytes: Int, lang: String)
    func ackedAudioBytes(streamId: String) -> Int
    func isFramePreEncoded(_ frameId: String) -> Bool
    func stepVoiceTurn(_ request: HarnessVoiceTurnRequest) async throws -> HarnessStepOutput
    func stepAutonomousGUI(_ request: HarnessGUIStepRequest) async throws -> HarnessStepOutput
}

public enum HarnessError: LocalizedError {
    case unreachable(String)
    case httpStatus(Int, String)
    case malformedResponse(String)

    public var errorDescription: String? {
        switch self {
        case let .unreachable(msg): return "Harness unreachable: \(msg)"
        case let .httpStatus(code, msg): return "Harness HTTP \(code): \(msg)"
        case let .malformedResponse(msg): return "Malformed harness response: \(msg)"
        }
    }
}

/// Central Harness Factory & Registry for hot-swapping harnesses at runtime from Settings or CLI.
public final class HarnessRegistry: @unchecked Sendable {
    public static let shared = HarnessRegistry()

    private let lock = NSLock()
    private var factories: [String: (HyperparameterConfig) -> AgentHarness] = [:]
    private var descriptors: [HarnessDescriptor] = []

    private init() {
        registerBuiltInHarnesses()
    }

    private func registerBuiltInHarnesses() {
        register(descriptor: SkydiveNeoDuplexHarness.staticDescriptor) { cfg in
            SkydiveNeoDuplexHarness(config: cfg)
        }
        register(descriptor: SkydiveNeoRESTHarness.staticDescriptor) { cfg in
            SkydiveNeoRESTHarness(config: cfg)
        }
        register(descriptor: OpenAICompatibleHarness.staticDescriptor) { cfg in
            OpenAICompatibleHarness(config: cfg)
        }
        register(descriptor: DryRunMockHarness.staticDescriptor) { _ in
            DryRunMockHarness()
        }
    }

    public func register(
        descriptor: HarnessDescriptor,
        factory: @escaping (HyperparameterConfig) -> AgentHarness
    ) {
        lock.lock()
        defer { lock.unlock() }
        factories[descriptor.id] = factory
        if let idx = descriptors.firstIndex(where: { $0.id == descriptor.id }) {
            descriptors[idx] = descriptor
        } else {
            descriptors.append(descriptor)
        }
    }

    public var availableHarnesses: [HarnessDescriptor] {
        lock.lock()
        defer { lock.unlock() }
        return descriptors
    }

    public func makeHarness(config: HyperparameterConfig) -> AgentHarness {
        lock.lock()
        let f = factories[config.harnessId] ?? factories[SkydiveNeoDuplexHarness.staticDescriptor.id]
        lock.unlock()
        if let f {
            return f(config)
        }
        return SkydiveNeoDuplexHarness(config: config)
    }
}
