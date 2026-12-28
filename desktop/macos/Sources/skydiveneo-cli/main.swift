import CoreGraphics
import CSkydiveMediaTransport
import Foundation
import SkydiveCore
import SkydiveHarness
import SkydiveMacPlatform

@main
struct SkydiveNeoCLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        let sub = args.first ?? "help"
        var cfg = HyperparameterConfig.loadFromDefaults()
        if let url = ProcessInfo.processInfo.environment["SKYDIVE_SERVER_URL"], !url.isEmpty {
            cfg.serverURL = url
        }

        switch sub {
        case "harnesses":
            print("=== Available Pluggable Harnesses ===")
            for h in HarnessRegistry.shared.availableHarnesses {
                print(" - [\(h.id)] \(h.displayName)")
                print("     \(h.summary)")
            }

        case "health":
            let urlOverride = args.count > 1 ? args[1] : cfg.serverURL
            var c = cfg
            c.serverURL = urlOverride
            let harness = HarnessRegistry.shared.makeHarness(config: c)
            do {
                let info = try await harness.checkHealth(config: c)
                print("[OK] Connected to \(c.serverURL) via C++20 Transport: badge=\(info.serverBadge) model=\(info.modelName) gpu=\(info.gpuName)")
            } catch {
                fputs("[WARN] \(c.serverURL) unreachable: \(error.localizedDescription)\n", stderr)
                exit(1)
            }

        case "bench":
            let urlOverride = args.count > 1 ? args[1] : cfg.serverURL
            guard let rounds = args.count > 2 ? Int(args[2]) : 3, rounds > 0,
                  args.count <= 4, args.count < 4 || ["auto","low","high","medium","xhigh","non-thinking"].contains(args[3]) else {
                fputs("Use bench [server_url] [positive_rounds] [auto|non-thinking|low|medium|high|xhigh]\n", stderr)
                exit(2)
            }
            let thinkArg = args.count > 3 ? args[3] : "auto"
            do {
                try await runEndToEndBenchmark(serverURL: urlOverride, rounds: max(1, rounds), thinkingPreset: thinkArg)
            } catch {
                fputs("[BENCH FAILED] \(error.localizedDescription)\n", stderr)
                exit(1)
            }

        case "test-vad":
            let wavPath = args.count > 1 ? args[1] : ""
            guard let undoGain = args.count > 2 ? Double(args[2]) : 1.0,
                  args.count <= 3, undoGain.isFinite, undoGain > 0 else {
                fputs("Use test-vad [wav_path] [positive_gain]\n", stderr)
                exit(2)
            }
            runNativeVADAndSherpaSelfTest(wavPath: wavPath, divideGain: undoGain)

        default:
            print("""
            SkydiveNeo CLI (1.0.0)
            Usage:
              skydiveneo-cli harnesses                      List all registered pluggable Agent Harnesses
              skydiveneo-cli health [server_url]            Check remote inference server health via C++20 transport
              skydiveneo-cli bench [server_url] [rounds=3] [effort]  Synthetic desktop and audio benchmark
              skydiveneo-cli test-vad [wav_path] [div=1.0]  Verify C++20 Silero-VAD v6 + Sherpa-Zipformer streaming ASR
            """)
        }
    }

    private static func makeSyntheticDesktopFrame(stepIdx: Int, gate: SkydiveCppVideoGateHandle, display: DisplayGeometry) -> EncodedVideoFrame {
        let w = 1280, h = 720
        var bgra = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let idx = (y * w + x) * 4
                if y < 52 {
                    bgra[idx] = 68; bgra[idx + 1] = 50; bgra[idx + 2] = 42; bgra[idx + 3] = 255
                } else if x >= 500 && x <= 780 && y >= (310 + stepIdx * 4) && y <= (370 + stepIdx * 4) {
                    bgra[idx] = 232; bgra[idx + 1] = 120; bgra[idx + 2] = 48; bgra[idx + 3] = 255
                } else if x >= 100 && x <= 1180 && y >= 90 && y <= 650 {
                    bgra[idx] = 250; bgra[idx + 1] = 246; bgra[idx + 2] = 244; bgra[idx + 3] = 255
                } else {
                    bgra[idx] = 46; bgra[idx + 1] = 32; bgra[idx + 2] = 26; bgra[idx + 3] = 255
                }
            }
        }
        var out = SkydiveEncodedFrame()
        let now = ProcessInfo.processInfo.systemUptime
        _ = skydive_video_gate_process_bgra(gate, &bgra, Int32(w), Int32(h), Int32(w * 4), 1280, 85, now, 1, &out)
        defer { skydive_encoded_frame_free(&out) }
        let fid = withUnsafePointer(to: &out.frame_id) {
            $0.withMemoryRebound(to: CChar.self, capacity: 48) { String(cString: $0) }
        }
        let jpg = Data(bytes: out.jpeg_bytes!, count: out.jpeg_len)
        return EncodedVideoFrame(
            frameId: "neo_f\(stepIdx)_\(fid)",
            seq: out.seq,
            width: w,
            height: h,
            timestamp: now,
            diffScore: out.diff_score,
            changed: true,
            encodeMs: out.encode_ms,
            jpegData: jpg,
            display: display
        )
    }

    private static func loadOrSynthBenchUtterance() async throws -> AudioUtterancePacket {
        return try await AudioCaptureService.synthesizeSpokenPCM16FromText(
            "请帮我点击页面中间蓝色的确认按钮，然后检查页面状态",
            language: "zh"
        )
    }

    private static func runEndToEndBenchmark(serverURL: String, rounds: Int, thinkingPreset: String = "auto") async throws {
        var cfg = HyperparameterConfig.presetDuplex()
        cfg.serverURL = serverURL
        cfg.harnessId = SkydiveNeoDuplexHarness.staticDescriptor.id
        cfg.temperature = 0.0
        cfg.enableReplyTool = true
        cfg.disableWaitTool = false

        let harness = SkydiveNeoDuplexHarness(config: cfg)
        let health = try await harness.checkHealth(config: cfg)
        let effThink = (thinkingPreset == "auto")
            ? (health.tpSize <= 2 ? "non-thinking" : "medium")
            : thinkingPreset
        if effThink == "non-thinking" {
            cfg.thinkingMode = "non-thinking"
            cfg.thinkingEffort = "low"
            cfg.thinkingBudget = 0
        } else if effThink == "low" {
            cfg.thinkingMode = "thinking"
            cfg.thinkingEffort = "low"
            cfg.thinkingBudget = 48
        } else {
            cfg.thinkingMode = "thinking"
            cfg.thinkingEffort = effThink
            cfg.thinkingBudget = 200
        }
        print("[SkydiveNeo C++20 Bench] Connected to \(serverURL): badge=\(health.serverBadge) model=\(health.modelName) gpu=\(health.gpuName) thinking=\(effThink)")

        let baseUtt = try await loadOrSynthBenchUtterance()
        let disp = DisplayGeometry(displayID: 1, originXPt: 0, originYPt: 0, widthPt: 1920, heightPt: 1080, scaleFactor: 2.0)
        let gate = skydive_video_gate_create(1.5, 2.0)!
        defer { skydive_video_gate_destroy(gate) }
        let cppSynthFrames = (0..<6).map { makeSyntheticDesktopFrame(stepIdx: $0, gate: gate, display: disp) }
        let cppAvgEncodeMs = cppSynthFrames.map(\.encodeMs).reduce(0, +) / Double(cppSynthFrames.count)
        let frames = cppSynthFrames
        var voiceTTFT: [Double] = []
        var voiceServerWall: [Double] = []
        var voiceClientRTT: [Double] = []
        var voiceTPS: [Double] = []
        var reactTTFT: [Double] = []
        var reactServerWall: [Double] = []
        var reactClientRTT: [Double] = []
        var reactTPS: [Double] = []
        var screenPreHits = 0
        var preStreamedChunksTotal = 0
        for rIdx in 0..<rounds {
            let sid = "skydiveneo_cpp_r\(rIdx)_\(Int(Date().timeIntervalSince1970))"
            _ = try await harness.resetSession(sessionId: sid, display: disp, frame: frames[0], config: cfg)

            let streamId = "neo_utt_r\(rIdx)"
            let pcm = baseUtt.pcm16Data
            var acked = 0
            let firstB = 16000, stepB = 23040, minTail = 8000
            if pcm.count > firstB + minTail {
                var endB = firstB
                while endB <= pcm.count - minTail {
                    let delta = pcm.subdata(in: acked..<endB)
                    harness.preStreamAudioDelta(sessionId: sid, streamId: streamId, pcm16Delta: delta, offsetBytes: acked, lang: "zh")
                    acked = endB
                    endB += stepB
                }
            }

            let utt = AudioUtterancePacket(
                streamId: streamId,
                pcm16Data: pcm,
                speechStartMono: baseUtt.speechStartMono,
                speechEndMono: baseUtt.speechEndMono,
                vadDetectEndMono: ProcessInfo.processInfo.systemUptime,
                userTurnIndex: 1,
                transcriptHint: baseUtt.transcriptHint
            )

            // In real speech (~2.5s), background screen pre-encode + 0.72s audio chunks finish while speaking before EOT:
            await harness.flushInflightPrestreams()

            let t0 = ProcessInfo.processInfo.systemUptime
            let out0 = try await harness.stepVoiceTurn(
                HarnessVoiceTurnRequest(sessionId: sid, utterance: utt, frame: frames[0], config: cfg)
            )
            let rtt0 = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
            let ttft0 = out0.hearTowerMs + out0.prefillMs
            voiceTTFT.append(ttft0)
            voiceServerWall.append(out0.serverWallMs)
            voiceClientRTT.append(rtt0)
            voiceTPS.append(out0.pureDecodeTPS)
            if out0.screenPreEncoded { screenPreHits += 1 }
            preStreamedChunksTotal += out0.preStreamedAudioChunks

            // Two binary zero-copy `step_live_bin` ReAct GUI steps
            for sIdx in 1...2 {
                let ts0 = ProcessInfo.processInfo.systemUptime
                let outS = try await harness.stepAutonomousGUI(
                    HarnessGUIStepRequest(sessionId: sid, frame: frames[sIdx], config: cfg)
                )
                let rttS = (ProcessInfo.processInfo.systemUptime - ts0) * 1000.0
                reactTTFT.append(outS.prefillMs)
                reactServerWall.append(outS.serverWallMs)
                reactClientRTT.append(rttS)
                reactTPS.append(outS.pureDecodeTPS)

            }
        }

        func mean(_ xs: [Double]) -> Double {
            guard !xs.isEmpty else { return 0 }
            return (xs.reduce(0, +) / Double(xs.count) * 100.0).rounded() / 100.0
        }

        let report: [String: Any] = [
            "client": "SkydiveNeo (Swift 6 + C++20 Triple-Lane writev TCP_NODELAY)",
            "server_badge": health.serverBadge,
            "gpu": health.gpuName,
            "audio_dur_s": (baseUtt.durationSeconds * 100).rounded() / 100,
            "cpp_video_gate_encode_mean_ms": (cppAvgEncodeMs * 100).rounded() / 100,
            "rounds": rounds,
            "screen_pre_encoded_hits": "\(screenPreHits)/\(rounds)",
            "pre_streamed_audio_chunks_total": preStreamedChunksTotal,
            "voice_ttft_mean_ms": mean(voiceTTFT),
            "voice_server_eot_to_tool_mean_ms": mean(voiceServerWall),
            "voice_client_rtt_mean_ms": mean(voiceClientRTT),
            "voice_pure_decode_tps_mean": mean(voiceTPS),
            "react_ttft_mean_ms": mean(reactTTFT),
            "react_server_step_mean_ms": mean(reactServerWall),
            "react_client_rtt_mean_ms": mean(reactClientRTT),
            "react_pure_decode_tps_mean": mean(reactTPS),
        ]
        if let json = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]),
           let str = String(data: json, encoding: .utf8) {
            print(str)
        }
    }

    private static func runNativeVADAndSherpaSelfTest(wavPath: String, divideGain: Double) {
        let proc = skydive_audio_create(2.8, 0.50, 0.30, 128, 192, 224)!
        defer { skydive_audio_destroy(proc) }
        let sileroOn = skydive_audio_is_using_silero(proc) != 0
        let asrOn = skydive_audio_is_asr_available(proc) != 0
        print("[C++20 Audio Front-End] SileroVADv6=\(sileroOn) | SherpaZipformerASR=\(asrOn)")
        guard sileroOn && asrOn else {
            fputs("Check ONNX Runtime, Sherpa, VAD and ASR resource paths.\n", stderr)
            exit(1)
        }
        guard !wavPath.isEmpty else { return }
        guard let raw = try? Data(contentsOf: URL(fileURLWithPath: wavPath)), !raw.isEmpty else {
            fputs("Cannot read the WAV file.\n", stderr)
            exit(1)
        }
        let pcmData = AudioCaptureService.extractWAVPCM16Data(raw)
        let nSamples = pcmData.count / 2
        var samples = [Int16](repeating: 0, count: nSamples)
        _ = samples.withUnsafeMutableBytes { dst in
            pcmData.copyBytes(to: dst)
        }
        if abs(divideGain - 1.0) > 1e-4 {
            for i in 0..<nSamples {
                let scaled = Double(samples[i]) / divideGain
                samples[i] = Int16(max(-32768.0, min(32767.0, scaled.rounded())))
            }
        }
        let step = 320 // 20ms @ 16kHz
        var idx = 0
        var segCount = 0
        while idx < nSamples {
            let cnt = min(step, nSamples - idx)
            var res = SkydiveAudioProcessResult()
            samples.withUnsafeBufferPointer { ptr in
                _ = skydive_audio_process_mic_i16(proc, ptr.baseAddress!.advanced(by: idx), Int32(cnt), 1, 16000, 0, &res)
            }
            let tSec = Double(idx + cnt) / 16000.0
            if res.vad_event == SKYDIVE_VAD_START {
                print(String(format: "  [VAD_START] t=%.2fs prob=%.3f gain=%.2fx", tSec, res.vad_prob, res.effective_gain))
            } else if res.vad_event == SKYDIVE_VAD_END, let uPtr = res.utterance_pcm16, res.utterance_pcm16_len > 0 {
                segCount += 1
                let dur = Double(res.utterance_pcm16_len) / 2.0 / 16000.0
                var txtBuf = [CChar](repeating: 0, count: 512)
                _ = skydive_audio_finalize_asr(proc, "seg_\(segCount)", uPtr, res.utterance_pcm16_len, &txtBuf, txtBuf.count)
                let txt = String(cString: txtBuf)
                print(String(format: "  [VAD_END #%d] t=%.2fs dur=%.2fs gain=%.2fx ASR='%@'", segCount, tSec, dur, res.effective_gain, txt))
            }
            skydive_audio_result_free(&res)
            idx += cnt
        }
        print("[DONE] Total utterances segmented: \(segCount)")
    }
}
