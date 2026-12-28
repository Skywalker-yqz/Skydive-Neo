import Foundation
import SkydiveCore

/// Built-in Offline Deterministic Mock Harness for instant local UI testing, Dry-Run verification & CI unit tests.
public final class DryRunMockHarness: AgentHarness, @unchecked Sendable {
    public static let staticDescriptor = HarnessDescriptor(
        id: "local-dryrun-mock",
        displayName: "Local Deterministic Mock Harness (Offline Test)",
        summary: "本地离线调试 Harness：无需 SSH 隧道或远端 GPU，确定性模拟两步 GUI 操作与完成状态，用于验证 UI、C++ 音视频流水线与回流存储。",
        protocolTag: "mock-v1",
        capabilities: HarnessCapabilities(
            supportsScreenPreEncode: true,
            supportsAudioPreStream: true,
            supportsBinaryGUIStep: true,
            supportsStepRollback: true,
            requiresPureVoiceWaveform: false
        )
    )

    public let descriptor: HarnessDescriptor = DryRunMockHarness.staticDescriptor
    private let parser = QwenToolParser()
    private let lock = NSLock()
    private var stepCount = 0
    private var turnCount = 0
    private var preEncodedFrame = ""
    private var ackedBytes: [String: Int] = [:]

    public init() {}

    public func updateEndpoint(config: HyperparameterConfig) {}

    public func checkHealth(config: HyperparameterConfig) async throws -> ServerHealthInfo {
        ServerHealthInfo(
            reachable: true,
            serverBadge: "mock·local",
            modelName: "SkydiveNeo-LocalMock",
            protocolVersion: config.protocolVersion,
            tpSize: 1,
            mtpDraftK: 6,
            gpuName: "Apple Silicon (Mock)",
            rawJSON: #"{"status":"ok","model":"SkydiveNeo-LocalMock"}"#
        )
    }

    public func resetSession(sessionId: String, display: DisplayGeometry, frame: EncodedVideoFrame?, config: HyperparameterConfig) async throws -> ContextTelemetry {
        lock.withLock {
            stepCount = 0
            turnCount = 0
            preEncodedFrame = frame?.frameId ?? ""
            ackedBytes.removeAll()
        }
        return ContextTelemetry()
    }

    public func pushLiveConfig(sessionId: String, config: HyperparameterConfig) async throws -> ContextTelemetry {
        ContextTelemetry()
    }

    public func preEncodeScreen(sessionId: String, frame: EncodedVideoFrame) {
        lock.lock()
        preEncodedFrame = frame.frameId
        lock.unlock()
    }

    public func preStreamAudioDelta(sessionId: String, streamId: String, pcm16Delta: Data, offsetBytes: Int, lang: String) {
        lock.lock()
        ackedBytes[streamId] = offsetBytes + pcm16Delta.count
        lock.unlock()
    }

    public func ackedAudioBytes(streamId: String) -> Int {
        lock.lock()
        defer { lock.unlock() }
        return ackedBytes[streamId] ?? 0
    }

    public func isFramePreEncoded(_ frameId: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return preEncodedFrame == frameId
    }

    public func stepVoiceTurn(_ request: HarnessVoiceTurnRequest) async throws -> HarnessStepOutput {
        let (s, t, pre) = lock.withLock { () -> (Int, Int, Bool) in
            turnCount += 1
            stepCount += 1
            return (stepCount, turnCount, preEncodedFrame == request.frame.frameId)
        }

        let raw: String
        if !request.utterance.transcriptHint.isEmpty && request.utterance.transcriptHint.contains("?") {
            raw = """
            <think>The user asked a question in mock mode; respond via reply tool.</think>
            Reply directly to the user's question.
            <tool_call>
            <function=reply>
            <parameter=text>
            SkydiveNeo 本地模拟 Harness 已收到您的语音指令（时长 \(String(format: "%.2f", request.utterance.durationSeconds))s）。
            </parameter>
            <parameter=continue_previous_task>
            false
            </parameter>
            </function>
            </tool_call>
            """
        } else {
            raw = """
            <think>Move pointer gently to center of screen as step 1 of mock trajectory.</think>
            Move cursor to the center of the workspace.
            <tool_call>
            <function=computer_use>
            <parameter=action>
            mouse_move
            </parameter>
            <parameter=coordinate>
            [500, 500]
            </parameter>
            </function>
            </tool_call>
            """
        }
        let (parsed, cmds, status) = parser.parseModelOutput(rawOutput: raw, serverParsedDict: nil, config: request.config, frontmostBundleId: request.frontmostBundleId)
        var mtp = MTPSpecStats()
        mtp.tokensPerVerify = 5.12
        mtp.acceptRate = 0.70
        return HarnessStepOutput(
            sessionId: request.sessionId,
            step: s,
            userTurn: t,
            rawOutput: raw,
            thinkingText: QwenToolParser.extractThinkAndBody(raw).think,
            thinkingTokens: 14,
            parsedTool: parsed,
            actions: cmds,
            terminalStatus: status,
            screenPreEncoded: pre,
            serverWallMs: 18.5,
            hearTowerMs: 6.2,
            prefillMs: 4.1,
            decodeMs: 8.2,
            httpRttMs: 19.0,
            pureDecodeTPS: 660.0,
            mtpStats: mtp,
            rawResponseJSON: #"{"mock":true}"#
        )
    }

    public func stepAutonomousGUI(_ request: HarnessGUIStepRequest) async throws -> HarnessStepOutput {
        let (s, t) = lock.withLock { () -> (Int, Int) in
            stepCount += 1
            return (stepCount, max(1, turnCount))
        }

        let raw = """
        <think>Mock step completed; terminate cleanly.</think>
        Task complete.
        <tool_call>
        <function=computer_use>
        <parameter=action>
        terminate
        </parameter>
        <parameter=status>
        success
        </parameter>
        </function>
        </tool_call>
        """
        let (parsed, cmds, status) = parser.parseModelOutput(rawOutput: raw, serverParsedDict: nil, config: request.config, frontmostBundleId: request.frontmostBundleId)
        return HarnessStepOutput(
            sessionId: request.sessionId,
            step: s,
            userTurn: t,
            rawOutput: raw,
            thinkingText: "Mock step completed; terminate cleanly.",
            thinkingTokens: 8,
            parsedTool: parsed,
            actions: cmds,
            terminalStatus: status,
            serverWallMs: 9.4,
            httpRttMs: 9.8,
            pureDecodeTPS: 680.0,
            rawResponseJSON: #"{"mock":true,"done":true}"#
        )
    }
}
