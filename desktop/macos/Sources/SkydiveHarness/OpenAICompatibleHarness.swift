import CSkydiveMediaTransport
import Foundation
import SkydiveCore

/// Standard OpenAI-Compatible Multimodal VLM / Omni `/v1/chat/completions` Harness (vLLM / SGLang / Qwen / GPT-4o).
/// Allows zero-code switching in Settings to benchmark standard serving frameworks against Skydive-Neo Duplex!
public final class OpenAICompatibleHarness: AgentHarness, @unchecked Sendable {
    public static let staticDescriptor = HarnessDescriptor(
        id: "openai-compatible-vlm",
        displayName: "OpenAI-Compatible VLM / Omni (/v1/chat/completions)",
        summary: "标准 OpenAI `/v1/chat/completions` 多模态 Harness：可直接连接 vLLM、SGLang 或任何兼容端点，自动维护多轮图像与音频上下文。",
        protocolTag: "openai-chat",
        capabilities: HarnessCapabilities(
            supportsScreenPreEncode: false,
            supportsAudioPreStream: false,
            supportsBinaryGUIStep: false,
            supportsStepRollback: false,
            requiresPureVoiceWaveform: false
        )
    )

    public let descriptor: HarnessDescriptor = OpenAICompatibleHarness.staticDescriptor
    private let parser: ToolCallParser
    private let cppTransport: SkydiveCppTransportHandle
    private let lock = NSLock()
    private var messages: [[String: Any]] = []
    private var stepSeq: Int = 0
    private var turnSeq: Int = 0

    public init(config: HyperparameterConfig, parser: ToolCallParser = QwenToolParser()) {
        self.parser = parser
        let ep = config.parsedHostAndPort
        self.cppTransport = ep.host.withCString { skydive_transport_create($0, Int32(ep.port), 90_000) }
    }

    deinit {
        skydive_transport_destroy(cppTransport)
    }

    public func updateEndpoint(config: HyperparameterConfig) {
        let ep = config.parsedHostAndPort
        ep.host.withCString { skydive_transport_set_endpoint(cppTransport, $0, Int32(ep.port), 90_000) }
    }

    public func checkHealth(config: HyperparameterConfig) async throws -> ServerHealthInfo {
        updateEndpoint(config: config)
        return try await Task.detached(priority: .userInitiated) { [cppTransport] in
            var resp = SkydiveHttpResponse()
            let code = "/v1/models".withCString { skydive_transport_get_json(cppTransport, Int32(SKYDIVE_LANE_MAIN), $0, &resp) }
            defer { skydive_http_response_free(&resp) }
            if code == 200, let b = resp.body, resp.body_len > 0 {
                let raw = String(data: Data(bytes: b, count: resp.body_len), encoding: .utf8) ?? "{}"
                return ServerHealthInfo(reachable: true, serverBadge: "OpenAI·VLM", modelName: "vllm-omni", protocolVersion: "openai", tpSize: 1, mtpDraftK: 0, gpuName: "Remote", rawJSON: raw)
            }
            throw HarnessError.unreachable("GET /v1/models returned \(code)")
        }.value
    }

    public func resetSession(sessionId: String, display: DisplayGeometry, frame: EncodedVideoFrame?, config: HyperparameterConfig) async throws -> ContextTelemetry {
        lock.withLock {
            messages = [
                [
                    "role": "system",
                    "content": Self.defaultComputerUseSystemPrompt(enableReply: config.enableReplyTool)
                ]
            ]
            stepSeq = 0
            turnSeq = 0
        }
        return ContextTelemetry()
    }

    public func pushLiveConfig(sessionId: String, config: HyperparameterConfig) async throws -> ContextTelemetry {
        ContextTelemetry()
    }

    public func preEncodeScreen(sessionId: String, frame: EncodedVideoFrame) {}
    public func preStreamAudioDelta(sessionId: String, streamId: String, pcm16Delta: Data, offsetBytes: Int, lang: String) {}
    public func ackedAudioBytes(streamId: String) -> Int { 0 }
    public func isFramePreEncoded(_ frameId: String) -> Bool { false }

    public func stepVoiceTurn(_ request: HarnessVoiceTurnRequest) async throws -> HarnessStepOutput {
        let wavData = CppMediaBridge.makeWAV16kMonoData(fromPCM16: request.utterance.pcm16Data)
        let wavB64 = CppMediaBridge.base64Encode(wavData)
        let imgB64 = request.frame.fastBase64String()

        var contentArr: [[String: Any]] = [
            ["type": "image_url", "image_url": ["url": "data:image/jpeg;base64,\(imgB64)"]],
            ["type": "input_audio", "input_audio": ["data": wavB64, "format": "wav"]],
        ]
        if !request.utterance.transcriptHint.isEmpty {
            contentArr.append(["type": "text", "text": request.utterance.transcriptHint])
        }

        let (curTurn, msgsSnapshot) = lock.withLock { () -> (Int, [[String: Any]]) in
            turnSeq += 1
            messages.append(["role": "user", "content": contentArr])
            return (turnSeq, messages)
        }

        return try await runChatCompletion(
            sessionId: request.sessionId,
            messagesSnapshot: msgsSnapshot,
            userTurn: curTurn,
            config: request.config,
            frontmostBundleId: request.frontmostBundleId
        )
    }

    public func stepAutonomousGUI(_ request: HarnessGUIStepRequest) async throws -> HarnessStepOutput {
        let imgB64 = request.frame.fastBase64String()
        let (curTurn, msgsSnapshot) = lock.withLock { () -> (Int, [[String: Any]]) in
            let t = max(1, turnSeq)
            messages.append([
                "role": "user",
                "content": [
                    ["type": "image_url", "image_url": ["url": "data:image/jpeg;base64,\(imgB64)"]]
                ]
            ])
            return (t, messages)
        }

        return try await runChatCompletion(
            sessionId: request.sessionId,
            messagesSnapshot: msgsSnapshot,
            userTurn: curTurn,
            config: request.config,
            frontmostBundleId: request.frontmostBundleId
        )
    }

    private func runChatCompletion(
        sessionId: String,
        messagesSnapshot: [[String: Any]],
        userTurn: Int,
        config: HyperparameterConfig,
        frontmostBundleId: String
    ) async throws -> HarnessStepOutput {
        let payload: [String: Any] = [
            "model": "default",
            "messages": messagesSnapshot,
            "temperature": config.temperature,
            "top_p": config.topP,
            "max_tokens": config.maxNewTokens,
        ]
        let reqData = try JSONSerialization.data(withJSONObject: payload)
        let (rawJSON, contentText, rttMs) = try await Task.detached(priority: .userInitiated) { [cppTransport] () -> (String, String, Double) in
            var resp = SkydiveHttpResponse()
            let code = reqData.withUnsafeBytes { rawBuf -> Int32 in
                guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return -1 }
                return "/v1/chat/completions".withCString {
                    skydive_transport_post_json(cppTransport, Int32(SKYDIVE_LANE_MAIN), $0, base, reqData.count, &resp)
                }
            }
            defer { skydive_http_response_free(&resp) }
            guard code == 200, let b = resp.body, resp.body_len > 0 else {
                throw HarnessError.httpStatus(Int(code), "chat/completions failed")
            }
            let d = Data(bytes: b, count: resp.body_len)
            let rawStr = String(data: d, encoding: .utf8) ?? "{}"
            let obj = (try? JSONSerialization.jsonObject(with: d) as? [String: Any]) ?? [:]
            let choices = (obj["choices"] as? [[String: Any]]) ?? []
            let msg = (choices.first?["message"] as? [String: Any]) ?? [:]
            let txt = (msg["content"] as? String) ?? ""
            return (rawStr, txt, resp.elapsed_ms)
        }.value

        let stepNum = lock.withLock { () -> Int in
            stepSeq += 1
            messages.append(["role": "assistant", "content": contentText])
            return stepSeq
        }

        let (think, _) = QwenToolParser.extractThinkAndBody(contentText)
        let (parsed, cmds, status) = parser.parseModelOutput(
            rawOutput: contentText,
            serverParsedDict: nil,
            config: config,
            frontmostBundleId: frontmostBundleId
        )
        return HarnessStepOutput(
            sessionId: sessionId,
            step: stepNum,
            userTurn: userTurn,
            rawOutput: contentText,
            thinkingText: think,
            parsedTool: parsed,
            actions: cmds,
            terminalStatus: status,
            serverWallMs: rttMs,
            httpRttMs: rttMs,
            rawResponseJSON: rawJSON
        )
    }

    public static func defaultComputerUseSystemPrompt(enableReply: Bool) -> String {
        var tools = ""
        if enableReply {
            tools += #"{"type": "function", "function": {"name": "reply", "description": "Reply directly to the user in natural language.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "continue_previous_task": {"type": "boolean"}}, "required": ["text", "continue_previous_task"]}}}"# + "\n"
        }
        tools += #"{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a desktop GUI. Raw desktop coordinates use a top-left 0-1000 grid, not pixels.", "parameters": {"type": "object", "properties": {"action": {"type": "string"}, "coordinate": {"type": "array", "items": {"type": "integer"}, "description": "Raw desktop coordinates use a top-left 0-1000 grid, not pixels."}, "keys": {"type": "array", "items": {"type": "string"}}, "text": {"type": "string"}, "pixels": {"type": "integer"}, "time": {"type": "number"}, "status": {"type": "string"}}, "required": ["action"]}}}"#
        return "# Tools\n\nYou have access to the following functions:\n\n<tools>\n\(tools)\n</tools>\n\nReply with `<think>...</think>`, short action description, and `<tool_call><function=...>...</function></tool_call>`."
    }
}
