import CSkydiveMediaTransport
import Foundation
import SkydiveCore

/// - Lane 0 (`MAIN`): `/health`, `/v1/duplex/reset`, `/v1/duplex/config`, `/v1/duplex/step_live`, and zero-copy `writev` `/v1/duplex/step_live_bin`
/// - Lane 1 (`SCREEN`): Latest-frame coalesced background `/v1/duplex/pre_encode_screen` while user speaks
/// - Lane 2 (`AUDIO`): Ordered 0.72s PCM16 delta streaming `/v1/duplex/pre_stream_audio` while user speaks
public final class SkydiveNeoDuplexHarness: AgentHarness, @unchecked Sendable {
    public static let staticDescriptor = HarnessDescriptor(
        id: "skydive-neo-duplex",
        displayName: "Skydive-Neo Full-Duplex (C++ Triple-Lane)",
        summary: "C++ 三通道长连接、屏幕预编码、增量音频流和二进制请求。",
        protocolTag: "duplex-v3",
        capabilities: HarnessCapabilities(
            supportsScreenPreEncode: true,
            supportsAudioPreStream: true,
            supportsBinaryGUIStep: true,
            supportsStepRollback: true,
            requiresPureVoiceWaveform: true
        )
    )

    public let descriptor: HarnessDescriptor = SkydiveNeoDuplexHarness.staticDescriptor
    public let parser: ToolCallParser

    private let featureLock = NSLock()
    private var features: (hot: Bool, reuse: Bool) = (false, false)

    private func setFeatures(hot: Bool, reuse: Bool) {
        featureLock.lock()
        features = (hot, reuse)
        featureLock.unlock()
    }

    private var supported: (hot: Bool, reuse: Bool) {
        featureLock.lock()
        defer { featureLock.unlock() }
        return features
    }

    private let cppTransport: SkydiveCppTransportHandle

    public init(config: HyperparameterConfig, parser: ToolCallParser = QwenToolParser()) {
        self.parser = parser
        let ep = config.parsedHostAndPort
        self.cppTransport = ep.host.withCString { hostCStr in
            skydive_transport_create(hostCStr, Int32(ep.port), 90_000)
        }
    }

    deinit {
        skydive_transport_destroy(cppTransport)
    }

    public func updateEndpoint(config: HyperparameterConfig) {
        let ep = config.parsedHostAndPort
        ep.host.withCString { hostCStr in
            skydive_transport_set_endpoint(cppTransport, hostCStr, Int32(ep.port), 90_000)
        }
    }

    public func checkHealth(config: HyperparameterConfig) async throws -> ServerHealthInfo {
        guard config.isLoopbackEndpoint else {
            throw HarnessError.unreachable("Use a local HTTP endpoint such as http://127.0.0.1:18710")
        }
        setFeatures(hot: false, reuse: false)
        updateEndpoint(config: config)
        let result: ServerHealthInfo = try await Task.detached(priority: .userInitiated) { [cppTransport] in
            var resp = SkydiveHttpResponse()
            let code = "/health".withCString { p in
                skydive_transport_get_json(cppTransport, Int32(SKYDIVE_LANE_MAIN), p, &resp)
            }
            defer { skydive_http_response_free(&resp) }
            guard code == 200, let bodyPtr = resp.body, resp.body_len > 0 else {
                let errStr = withUnsafePointer(to: &resp.error_msg) {
                    $0.withMemoryRebound(to: CChar.self, capacity: 256) { String(cString: $0) }
                }
                throw HarnessError.unreachable(errStr.isEmpty ? "HTTP \(code)" : errStr)
            }
            let data = Data(bytes: bodyPtr, count: resp.body_len)
            let rawStr = String(data: data, encoding: .utf8) ?? "{}"
            let dict = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
            let verTag = (dict["architecture"] as? String)
                ?? ((dict["is_qwen4"] as? Bool) == true ? "Skydive-Neo-OSS" : "Skydive-Neo-Internal")
            let tpSize = (dict["tp_size"] as? Int) ?? 1
            let mtpK = (dict["mtp_draft_k"] as? Int) ?? 0
            let badge = "\(verTag)·TP\(tpSize)·k=\(mtpK)"
            return ServerHealthInfo(
                reachable: true,
                serverBadge: badge,
                modelName: (dict["model"] as? String) ?? verTag,
                protocolVersion: (dict["protocol"] as? String) ?? "v3",
                tpSize: tpSize,
                mtpDraftK: mtpK,
                gpuName: (dict["gpu_name"] as? String) ?? "CUDA",
                rawJSON: rawStr
            )
        }.value
        let info = (try? JSONSerialization.jsonObject(with: Data(result.rawJSON.utf8)) as? [String:Any]) ?? [:]
        setFeatures(hot: info["supports_hot_reload"] as? Bool ?? false,
                    reuse: info["supports_reuse_last_screen"] as? Bool ?? false)
        return result
    }

    public func resetSession(
        sessionId: String,
        display: DisplayGeometry,
        frame: EncodedVideoFrame?,
        config: HyperparameterConfig
    ) async throws -> ContextTelemetry {
        updateEndpoint(config: config)
        skydive_transport_clear_pre_encoded_frame(cppTransport)
        skydive_transport_reset_audio_stream(cppTransport, nil)

        var payload: [String: Any] = [
            "session_id": sessionId,
            "screen_w": frame?.width ?? Int(display.widthPt),
            "screen_h": frame?.height ?? Int(display.heightPt),
            "image_max": config.imageMax,
            "fold_size": config.foldSize,
            "temperature": config.temperature,
            "thinking_mode": config.thinkingMode,
            "thinking_effort": config.thinkingEffort,
            "thinking_budget": config.thinkingBudget,
            "enable_reply_tool": config.enableReplyTool,
            "disable_wait_tool": config.disableWaitTool,
            "enable_audio_cap": config.enableAudioUnderstanding,
            "lang": config.language,
            "compress_threshold_ratio": config.compressThresholdRatio,
            "keep_recent_tool_rounds": config.keepRecentToolRounds,
        ]
        let hotSnap = HotHarnessFileWatcher.shared.currentSnapshot()
        if supported.hot, let hotDict = hotSnap.dict {
            payload["hot_harness_override"] = hotDict
        }
        let (dict, _) = try await postJSONOnMain(path: "/v1/duplex/reset", payload: payload)
        if supported.hot { HotHarnessFileWatcher.shared.markSynced(hash: hotSnap.hash) }
        skydive_transport_warm_lanes(cppTransport)
        if let frame {
            preEncodeScreen(sessionId: sessionId, frame: frame)
        }
        return Self.parseContextTelemetry(dict)
    }

    public func pushLiveConfig(sessionId: String, config: HyperparameterConfig) async throws -> ContextTelemetry {
        updateEndpoint(config: config)
        var payload: [String: Any] = [
            "session_id": sessionId,
            "temperature": config.temperature,
            "thinking_mode": config.thinkingMode,
            "thinking_effort": config.thinkingEffort,
            "thinking_budget": config.thinkingBudget,
            "enable_reply_tool": config.enableReplyTool,
            "disable_wait_tool": config.disableWaitTool,
            "enable_audio_cap": config.enableAudioUnderstanding,
            "lang": config.language,
            "image_max": config.imageMax,
            "fold_size": config.foldSize,
            "compress_threshold_ratio": config.compressThresholdRatio,
            "keep_recent_tool_rounds": config.keepRecentToolRounds,
        ]
        let hotSnap = HotHarnessFileWatcher.shared.currentSnapshot()
        if supported.hot, let hotDict = hotSnap.dict {
            payload["hot_harness_override"] = hotDict
        }
        let (dict, _) = try await postJSONOnMain(path: "/v1/duplex/config", payload: payload)
        if supported.hot { HotHarnessFileWatcher.shared.markSynced(hash: hotSnap.hash) }
        return Self.parseContextTelemetry(dict)
    }

    /// Hot-pushes `Config/hot_harness.json` to `/v1/duplex/hot_reload` if modified on disk (~10ms, zero GPU restart).
    public func syncHotHarnessIfModifiedOnDisk() async {
        guard supported.hot, let pending = HotHarnessFileWatcher.shared.pendingUnsyncedOverride() else { return }
        if let _ = try? await postJSONOnMain(
            path: "/v1/duplex/hot_reload",
            payload: ["hot_harness_override": pending.dict, "force": true]
        ) {
            HotHarnessFileWatcher.shared.markSynced(hash: pending.hash)
        }
    }

    public func preEncodeScreen(sessionId: String, frame: EncodedVideoFrame) {
        frame.jpegData.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return }
            sessionId.withCString { sidCStr in
                frame.frameId.withCString { fidCStr in
                    skydive_transport_enqueue_pre_encode_screen(
                        cppTransport,
                        sidCStr,
                        fidCStr,
                        base,
                        frame.jpegData.count
                    )
                }
            }
        }
    }

    public func preStreamAudioDelta(
        sessionId: String,
        streamId: String,
        pcm16Delta: Data,
        offsetBytes: Int,
        lang: String
    ) {
        pcm16Delta.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return }
            sessionId.withCString { sidCStr in
                streamId.withCString { stCStr in
                    lang.withCString { langCStr in
                        skydive_transport_enqueue_pre_stream_audio(
                            cppTransport,
                            sidCStr,
                            stCStr,
                            langCStr,
                            base,
                            pcm16Delta.count,
                            Int32(offsetBytes)
                        )
                    }
                }
            }
        }
    }

    public func ackedAudioBytes(streamId: String) -> Int {
        streamId.withCString { stCStr in
            Int(skydive_transport_get_acked_audio_bytes(cppTransport, stCStr))
        }
    }

    public func isFramePreEncoded(_ frameId: String) -> Bool {
        var buf = [CChar](repeating: 0, count: 64)
        skydive_transport_get_last_pre_encoded_frame(cppTransport, &buf, buf.count)
        let lastId = String(cString: buf)
        return !lastId.isEmpty && lastId == frameId
    }

    public func flushInflightPrestreams(timeoutMs: Int32 = 2500) async {
        await Task.detached(priority: .userInitiated) { [cppTransport] in
            skydive_transport_flush_inflight_prestreams(cppTransport, timeoutMs)
        }.value
    }

    public func stepVoiceTurn(_ request: HarnessVoiceTurnRequest) async throws -> HarnessStepOutput {
        // Hot-push any edits to `Config/hot_harness.json` before firing the voice turn!
        await syncHotHarnessIfModifiedOnDisk()
        // Ensure any in-flight background screen pre-encode or audio delta pre-stream completes before reading acked state!
        await Task.detached(priority: .userInitiated) { [cppTransport] in
            skydive_transport_flush_inflight_prestreams(cppTransport, 2500)
        }.value

        let acked = ackedAudioBytes(streamId: request.utterance.streamId)
        defer {
            request.utterance.streamId.withCString {
                skydive_transport_reset_audio_stream(cppTransport, $0)
            }
        }

        let fullPCM = request.utterance.pcm16Data
        let deltaData: Data
        let offsetBytes: Int
        if acked > 0 && acked <= fullPCM.count {
            deltaData = fullPCM.subdata(in: acked..<fullPCM.count)
            offsetBytes = acked
        } else {
            deltaData = fullPCM
            offsetBytes = 0
        }

        let alreadyPre = isFramePreEncoded(request.frame.frameId)
        let cfg = request.config
        var extraHeaders = ""
        extraHeaders += "X-Session-Id: \(request.sessionId)\r\n"
        extraHeaders += "X-Frame-Id: \(request.frame.frameId)\r\n"
        extraHeaders += "X-Stream-Id: \(request.utterance.streamId)\r\n"
        extraHeaders += "X-Pcm16-Offset-Bytes: \(offsetBytes)\r\n"
        extraHeaders += "X-Lang: \(cfg.language)\r\n"
        extraHeaders += "X-Fast-Direct-Tool-Call: \(cfg.fastDirectToolCall ? 1 : 0)\r\n"
        extraHeaders += "X-Max-New-Tokens: \(cfg.maxNewTokens)\r\n"
        extraHeaders += String(format: "X-Temperature: %.4f\r\n", max(0.0, cfg.temperature))
        extraHeaders += "X-Thinking-Mode: \(cfg.thinkingMode)\r\n"
        extraHeaders += "X-Thinking-Effort: \(cfg.thinkingEffort)\r\n"
        extraHeaders += "X-Thinking-Budget: \(cfg.thinkingBudget)\r\n"
        extraHeaders += "X-Disable-Wait-Tool: \(cfg.disableWaitTool ? 1 : 0)\r\n"
        extraHeaders += "X-Enable-Reply-Tool: \(cfg.enableReplyTool ? 1 : 0)\r\n"
        extraHeaders += "X-Enable-Audio-Cap: \(cfg.enableAudioUnderstanding ? 1 : 0)\r\n"
        if let rb = request.rollbackUnexecutedStep, rb > 0 {
            extraHeaders += "X-Rollback-Step: \(rb)\r\n"
        }

        let jpegBytes = alreadyPre ? Data() : request.frame.jpegData
        let (dict, rttMs) = try await Task.detached(priority: .userInitiated) { [cppTransport] () -> ([String: Any], Double) in
            var resp = SkydiveHttpResponse()
            let code = jpegBytes.withUnsafeBytes { jpgBuf -> Int32 in
                let jpgBase = jpgBuf.bindMemory(to: UInt8.self).baseAddress
                return deltaData.withUnsafeBytes { pcmBuf -> Int32 in
                    let pcmBase = pcmBuf.bindMemory(to: UInt8.self).baseAddress
                    return extraHeaders.withCString { hdrCStr in
                        skydive_transport_post_binary_voice_step(
                            cppTransport,
                            hdrCStr,
                            jpgBase,
                            jpegBytes.count,
                            pcmBase,
                            deltaData.count,
                            &resp
                        )
                    }
                }
            }
            defer { skydive_http_response_free(&resp) }
            guard code == 200, let bodyPtr = resp.body, resp.body_len > 0 else {
                let msg = resp.body != nil ? String(bytes: Data(bytes: resp.body!, count: min(300, resp.body_len)), encoding: .utf8) ?? "" : ""
                if code < 0 {
                    let errStr = withUnsafePointer(to: &resp.error_msg) {
                        $0.withMemoryRebound(to: CChar.self, capacity: 256) { String(cString: $0) }
                    }
                    throw HarnessError.unreachable(errStr)
                }
                throw HarnessError.httpStatus(Int(code), msg)
            }
            let data = Data(bytes: bodyPtr, count: resp.body_len)
            guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw HarnessError.malformedResponse("Non-JSON response from binary voice step_live_bin")
            }
            return (obj, resp.elapsed_ms)
        }.value

        return buildStepOutput(
            dict: dict,
            sessionId: request.sessionId,
            defaultTurn: request.utterance.userTurnIndex,
            rttMs: rttMs,
            config: request.config,
            frontmostBundleId: request.frontmostBundleId,
            isAutonomousStep: false
        )
    }

    public func stepAutonomousGUI(_ request: HarnessGUIStepRequest) async throws -> HarnessStepOutput {
        await syncHotHarnessIfModifiedOnDisk()
        let cfg = request.config
        var extraHeaders = ""
        extraHeaders += "X-Session-Id: \(request.sessionId)\r\n"
        extraHeaders += "X-Frame-Id: \(request.frame.frameId)\r\n"
        extraHeaders += "X-Lang: \(cfg.language)\r\n"
        extraHeaders += "X-Fast-Direct-Tool-Call: \(cfg.fastDirectToolCall ? 1 : 0)\r\n"
        extraHeaders += "X-Max-New-Tokens: \(cfg.maxNewTokens)\r\n"
        extraHeaders += String(format: "X-Temperature: %.4f\r\n", max(0.0, cfg.temperature))
        extraHeaders += "X-Thinking-Mode: \(cfg.thinkingMode)\r\n"
        if cfg.thinkingMode == "thinking" {
            extraHeaders += "X-Thinking-Effort: \(cfg.thinkingEffort)\r\n"
            extraHeaders += "X-Thinking-Budget: \(cfg.thinkingBudget)\r\n"
        }
        extraHeaders += "X-Disable-Wait-Tool: \(cfg.disableWaitTool ? 1 : 0)\r\n"
        extraHeaders += "X-Enable-Reply-Tool: \(cfg.enableReplyTool ? 1 : 0)\r\n"
        extraHeaders += "X-Enable-Audio-Cap: \(cfg.enableAudioUnderstanding ? 1 : 0)\r\n"
        let canReuse = request.reuseLastScreen && supported.reuse
        if canReuse {
            extraHeaders += "X-Reuse-Last-Screen: 1\r\n"
        }

        let jpegBytes = canReuse ? Data() : request.frame.jpegData
        let (dict, rttMs) = try await Task.detached(priority: .userInitiated) { [cppTransport] () -> ([String: Any], Double) in
            var resp = SkydiveHttpResponse()
            let code = jpegBytes.withUnsafeBytes { rawBuf -> Int32 in
                let base = rawBuf.bindMemory(to: UInt8.self).baseAddress
                return extraHeaders.withCString { hdrCStr in
                    skydive_transport_post_binary_step(
                        cppTransport,
                        hdrCStr,
                        base,
                        jpegBytes.count,
                        &resp
                    )
                }
            }
            defer { skydive_http_response_free(&resp) }
            guard code == 200, let bodyPtr = resp.body, resp.body_len > 0 else {
                let msg = resp.body != nil ? String(bytes: Data(bytes: resp.body!, count: min(300, resp.body_len)), encoding: .utf8) ?? "" : ""
                throw HarnessError.httpStatus(Int(code), msg)
            }
            let data = Data(bytes: bodyPtr, count: resp.body_len)
            guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw HarnessError.malformedResponse("Non-JSON response from step_live_bin")
            }
            return (obj, resp.elapsed_ms)
        }.value

        return buildStepOutput(
            dict: dict,
            sessionId: request.sessionId,
            defaultTurn: 1,
            rttMs: rttMs,
            config: request.config,
            frontmostBundleId: request.frontmostBundleId,
            isAutonomousStep: true
        )
    }

    // MARK: - Internal Helpers

    private func postJSONOnMain(path: String, payload: [String: Any]) async throws -> ([String: Any], Double) {
        let jsonData = try JSONSerialization.data(withJSONObject: payload)
        return try await Task.detached(priority: .userInitiated) { [cppTransport] in
            var resp = SkydiveHttpResponse()
            let code = jsonData.withUnsafeBytes { rawBuf -> Int32 in
                guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return -1 }
                return path.withCString { pCStr in
                    skydive_transport_post_json(cppTransport, Int32(SKYDIVE_LANE_MAIN), pCStr, base, jsonData.count, &resp)
                }
            }
            defer { skydive_http_response_free(&resp) }
            guard code == 200, let bodyPtr = resp.body, resp.body_len > 0 else {
                let errMsg: String
                if let b = resp.body, resp.body_len > 0 {
                    errMsg = String(data: Data(bytes: b, count: min(300, resp.body_len)), encoding: .utf8) ?? ""
                } else {
                    errMsg = withUnsafePointer(to: &resp.error_msg) {
                        $0.withMemoryRebound(to: CChar.self, capacity: 256) { String(cString: $0) }
                    }
                }
                if code < 0 {
                    throw HarnessError.unreachable(errMsg)
                }
                throw HarnessError.httpStatus(Int(code), errMsg)
            }
            let data = Data(bytes: bodyPtr, count: resp.body_len)
            guard let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw HarnessError.malformedResponse("Expected JSON dictionary from \(path)")
            }
            return (dict, resp.elapsed_ms)
        }.value
    }

    func buildStepOutput(
        dict: [String: Any],
        sessionId: String,
        defaultTurn: Int,
        rttMs: Double,
        config: HyperparameterConfig,
        frontmostBundleId: String,
        isAutonomousStep: Bool = false
    ) -> HarnessStepOutput {
        let rawOut = (dict["raw_output"] as? String) ?? ""
        let thinkTxt = (dict["thinking_text"] as? String) ?? QwenToolParser.extractThinkAndBody(rawOut).think
        let thinkToks = (dict["thinking_tokens"] as? Int) ?? 0
        let serverParsed = dict["parsed"] as? [String: Any]
        let isSilentAuto = ((dict["silent_auto_continue"] as? Bool) == true)
            || ((serverParsed?["silent_auto_continue"] as? Bool) == true)

        var (parsedInv, commands, status) = parser.parseModelOutput(
            rawOutput: rawOut,
            serverParsedDict: serverParsed,
            config: config,
            frontmostBundleId: frontmostBundleId
        )
        if isSilentAuto {
            parsedInv.replyText = ""
            parsedInv.shouldContinueGUI = true
            status = .replyContinue
        } else if let topReply = dict["reply_text"] as? String, !topReply.isEmpty {
            parsedInv.replyText = topReply
        }
        // Client-side hot-harness guard: even if talking to an older server without `silent_auto_continue`,
        // prevent mid-task stopping or spam bubbles when an autonomous (`no-mic`) step emits transitional self-talk!
        if isAutonomousStep && commands.isEmpty && (status == .replyDone || status == .wait) {
            let candidateText = !parsedInv.replyText.isEmpty ? parsedInv.replyText : parsedInv.spokenSummary
            if HotHarnessFileWatcher.shared.matchesAutonomousContinuation(candidateText) {
                parsedInv.replyText = ""
                parsedInv.shouldContinueGUI = true
                status = .replyContinue
            }
        }
        if !isSilentAuto && (status == .replyDone || status == .replyContinue) {
            if let serverCont = dict["should_continue_gui"] as? Bool {
                parsedInv.shouldContinueGUI = serverCont
                status = serverCont ? .replyContinue : .replyDone
            }
        }

        var mtp = MTPSpecStats()
        if let ms = dict["mtp_spec_stats"] as? [String: Any] {
            mtp.verifySteps = (ms["verify_steps"] as? Int) ?? 0
            mtp.drafted = (ms["drafted"] as? Int) ?? 0
            mtp.accepted = (ms["accepted"] as? Int) ?? 0
            mtp.acceptRate = (ms["accept_rate"] as? Double) ?? 0
            mtp.tokensPerVerify = (ms["tokens_per_verify"] as? Double) ?? 0
        }

        let rawJSONStr: String
        if let jd = try? JSONSerialization.data(withJSONObject: dict),
           let js = String(data: jd, encoding: .utf8) {
            rawJSONStr = js
        } else {
            rawJSONStr = "{}"
        }

        return HarnessStepOutput(
            sessionId: (dict["session_id"] as? String) ?? sessionId,
            step: (dict["step"] as? Int) ?? 1,
            userTurn: (dict["user_turn"] as? Int) ?? defaultTurn,
            rawOutput: rawOut,
            thinkingText: thinkTxt,
            thinkingTokens: thinkToks,
            parsedTool: parsedInv,
            actions: commands,
            terminalStatus: status,
            screenPreEncoded: (dict["screen_pre_encoded"] as? Bool) ?? false,
            screenUnchanged: (dict["screen_unchanged"] as? Bool) ?? false,
            preStreamedAudioChunks: (dict["pre_streamed_audio_chunks"] as? Int) ?? 0,
            serverWallMs: (dict["server_wall_eot_to_tool_ms"] as? Double) ?? 0,
            hearTowerMs: (dict["hear_tower_ms"] as? Double) ?? 0,
            prefillMs: (dict["prefill_ms"] as? Double) ?? 0,
            decodeMs: (dict["decode_ms"] as? Double) ?? 0,
            httpRttMs: rttMs,
            pureDecodeTPS: (dict["pure_decode_tps"] as? Double) ?? 0,
            mtpStats: mtp,
            context: Self.parseContextTelemetry(dict),
            rawResponseJSON: rawJSONStr
        )
    }

    static func parseContextTelemetry(_ dict: [String: Any]) -> ContextTelemetry {
        var c = ContextTelemetry()
        c.contextTokens = (dict["context_tokens"] as? Int) ?? 1231
        c.maxContextTokens = (dict["max_context_tokens"] as? Int) ?? 131072
        c.activeImages = (dict["active_images"] as? Int) ?? 0
        c.totalFoldedImages = (dict["total_folded_images"] as? Int) ?? 0
        c.totalRuleCompressions = (dict["total_rule_compressions"] as? Int) ?? 0
        c.ruleCompressedThisStep = (dict["rule_compressed_this_step"] as? Bool) ?? false
        c.foldedThisStep = (dict["folded_this_step"] as? Bool) ?? false
        return c
    }
}
