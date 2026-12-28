import CSkydiveMediaTransport
import Foundation
import SkydiveCore

/// Simplified Single-Lane REST Harness (`/v1/duplex/step` without pre-stream slots).
/// Useful when testing newly trained experimental checkpoints or lightweight prototype servers.
public final class SkydiveNeoRESTHarness: AgentHarness, @unchecked Sendable {
    public static let staticDescriptor = HarnessDescriptor(
        id: "skydive-neo-rest",
        displayName: "Skydive-Neo Simple REST (Single-Lane)",
        summary: "轻量单通道 REST Harness：不依赖远端预编码槽位，每次 step 直接通过 C++ 长连接发送完整音频与截图，适合快速验证新训练权重或实验性服务端。",
        protocolTag: "rest-v1",
        capabilities: HarnessCapabilities(
            supportsScreenPreEncode: false,
            supportsAudioPreStream: false,
            supportsBinaryGUIStep: false,
            supportsStepRollback: false,
            requiresPureVoiceWaveform: true
        )
    )

    public let descriptor: HarnessDescriptor = SkydiveNeoRESTHarness.staticDescriptor
    private let inner: SkydiveNeoDuplexHarness

    public init(config: HyperparameterConfig, parser: ToolCallParser = QwenToolParser()) {
        self.inner = SkydiveNeoDuplexHarness(config: config, parser: parser)
    }

    public func updateEndpoint(config: HyperparameterConfig) { inner.updateEndpoint(config: config) }
    public func checkHealth(config: HyperparameterConfig) async throws -> ServerHealthInfo { try await inner.checkHealth(config: config) }
    public func resetSession(sessionId: String, display: DisplayGeometry, frame: EncodedVideoFrame?, config: HyperparameterConfig) async throws -> ContextTelemetry {
        try await inner.resetSession(sessionId: sessionId, display: display, frame: nil, config: config)
    }
    public func pushLiveConfig(sessionId: String, config: HyperparameterConfig) async throws -> ContextTelemetry {
        try await inner.pushLiveConfig(sessionId: sessionId, config: config)
    }
    public func preEncodeScreen(sessionId: String, frame: EncodedVideoFrame) {}
    public func preStreamAudioDelta(sessionId: String, streamId: String, pcm16Delta: Data, offsetBytes: Int, lang: String) {}
    public func ackedAudioBytes(streamId: String) -> Int { 0 }
    public func isFramePreEncoded(_ frameId: String) -> Bool { false }

    public func stepVoiceTurn(_ request: HarnessVoiceTurnRequest) async throws -> HarnessStepOutput {
        try await inner.stepVoiceTurn(request)
    }

    public func stepAutonomousGUI(_ request: HarnessGUIStepRequest) async throws -> HarnessStepOutput {
        try await inner.stepAutonomousGUI(request)
    }
}
