import CSkydiveMediaTransport
import Foundation
import Testing
@testable import SkydiveCore
@testable import SkydiveHarness
@testable import SkydiveMacPlatform

@Suite("SkydiveNeo End-to-End Core, C++ Media, Harness Tests")
struct SkydiveNeoTests {

    @Test("C++20 Lookup-Table Base64 matches Foundation Base64 byte-for-byte")
    func testCppBase64Encoding() {
        for len in [0, 1, 2, 3, 17, 255, 4096] {
            var bytes = [UInt8](repeating: 0, count: len)
            for i in 0..<len { bytes[i] = UInt8((i * 73 + 19) & 0xFF) }
            let d = Data(bytes)
            #expect(CppMediaBridge.base64Encode(d) == d.base64EncodedString())
        }
    }

    @Test("C++20 Video Pipeline: 96x60 Luma ChangeGate + vImage Downscale + JPEG Encode")
    func testCppVideoChangeGateAndJPEGEncoder() {
        let gate = skydive_video_gate_create(1.5, 2.0)
        defer { skydive_video_gate_destroy(gate) }

        let srcW = 1920, srcH = 1080
        var bgra = [UInt8](repeating: 0, count: srcW * srcH * 4)
        for i in stride(from: 0, to: bgra.count, by: 4) {
            bgra[i] = 60     // B
            bgra[i + 1] = 120 // G
            bgra[i + 2] = 180 // R
            bgra[i + 3] = 255 // A
        }

        // Frame 1: initial frame MUST be kept and downscaled to 1280x720 JPEG
        var f1 = SkydiveEncodedFrame()
        let rc1 = skydive_video_gate_process_bgra(gate, &bgra, Int32(srcW), Int32(srcH), Int32(srcW * 4), 1280, 85, 10.0, 0, &f1)
        defer { skydive_encoded_frame_free(&f1) }
        #expect(rc1 == 0)
        #expect(f1.kept == 1)
        #expect(f1.width == 1280)
        #expect(f1.height == 720)
        #expect(f1.jpeg_len > 500)
        // Verify JPEG SOI marker 0xFF 0xD8
        #expect(f1.jpeg_bytes[0] == 0xFF && f1.jpeg_bytes[1] == 0xD8)

        // Frame 2 (identical pixels, 100ms later): ChangeGate MUST skip JPEG encoding (`kept == 0`)
        var f2 = SkydiveEncodedFrame()
        let rc2 = skydive_video_gate_process_bgra(gate, &bgra, Int32(srcW), Int32(srcH), Int32(srcW * 4), 1280, 85, 10.1, 0, &f2)
        defer { skydive_encoded_frame_free(&f2) }
        #expect(rc2 == 0)
        #expect(f2.kept == 0)
        #expect(f2.diff_score == 0.0)

        // Frame 3 (visual window opened): ChangeGate MUST detect change and re-encode
        for y in 200..<700 {
            for x in 300..<1200 {
                let idx = (y * srcW + x) * 4
                bgra[idx] = 240
                bgra[idx + 1] = 245
                bgra[idx + 2] = 250
            }
        }
        var f3 = SkydiveEncodedFrame()
        let rc3 = skydive_video_gate_process_bgra(gate, &bgra, Int32(srcW), Int32(srcH), Int32(srcW * 4), 1280, 85, 10.2, 0, &f3)
        defer { skydive_encoded_frame_free(&f3) }
        #expect(rc3 == 0)
        #expect(f3.kept == 1)
        #expect(f3.changed == 1)
        #expect(f3.diff_score > 5.0)
    }

    @Test("C++20 Audio Pipeline: 48kHz -> 16kHz Resampling + Silero VAD v6 + Sherpa ASR")
    func testCppAudioResamplerAndVAD() throws {
        let proc = skydive_audio_create(2.8, 0.50, 0.30, 128, 192, 224)!
        defer { skydive_audio_destroy(proc) }
        #expect(skydive_audio_is_using_silero(proc) == 1)
        #expect(skydive_audio_is_asr_available(proc) == 1)

        // Check 48kHz -> 16kHz resampler frame length + 60Hz hum immunity
        let sr48 = 48000
        let chunkFrames48 = 960 // 20ms @ 48kHz -> 320 samples @ 16kHz (640 bytes)
        var hum48 = [Float](repeating: 0, count: chunkFrames48)
        for i in 0..<chunkFrames48 {
            let t = Double(i) / Double(sr48)
            hum48[i] = Float(0.02 * sin(2 * .pi * 60.0 * t))
        }
        for _ in 0..<15 {
            var res = SkydiveAudioProcessResult()
            _ = hum48.withUnsafeBufferPointer {
                skydive_audio_process_mic_f32(proc, $0.baseAddress, Int32(chunkFrames48), 1, 1, Int32(sr48), 0, &res)
            }
            #expect(res.chunk_pcm16_len == 640)
            #expect(res.vad_active == 0)
            skydive_audio_result_free(&res)
        }

        // Feed real spoken Chinese audio surrounded by leading/trailing silence
        guard let path = ProcessInfo.processInfo.environment["SKYDIVE_TEST_PCM"] else { return }
        let benchPCMURL = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: benchPCMURL.path),
              let speechPCM = try? Data(contentsOf: benchPCMURL),
              speechPCM.count > 8000 else {
            return
        }
        let nSpeech = speechPCM.count / 2
        var speechI16 = [Int16](repeating: 0, count: nSpeech)
        _ = speechI16.withUnsafeMutableBytes { speechPCM.copyBytes(to: $0) }

        var sawStart = false
        var sawEnd = false
        var finalBytes = 0
        var recognized = ""

        let step16 = 320 // 20ms @ 16kHz
        var idx = 0
        while idx < nSpeech {
            let cnt = min(step16, nSpeech - idx)
            var res = SkydiveAudioProcessResult()
            speechI16.withUnsafeBufferPointer { ptr in
                _ = skydive_audio_process_mic_i16(proc, ptr.baseAddress!.advanced(by: idx), Int32(cnt), 1, 16000, 0, &res)
            }
            if res.vad_event == SKYDIVE_VAD_START || res.vad_active == 1 {
                sawStart = true
            }
            if res.vad_event == SKYDIVE_VAD_END, let uPtr = res.utterance_pcm16 {
                sawEnd = true
                finalBytes = res.utterance_pcm16_len
                var txtBuf = [CChar](repeating: 0, count: 512)
                _ = skydive_audio_finalize_asr(proc, "unit_utt", uPtr, res.utterance_pcm16_len, &txtBuf, txtBuf.count)
                recognized = String(cString: txtBuf)
            }
            skydive_audio_result_free(&res)
            idx += cnt
        }

        let silence16 = [Int16](repeating: 0, count: step16)
        for _ in 0..<20 {
            var res = SkydiveAudioProcessResult()
            silence16.withUnsafeBufferPointer { ptr in
                _ = skydive_audio_process_mic_i16(proc, ptr.baseAddress, Int32(step16), 1, 16000, 0, &res)
            }
            if res.vad_event == SKYDIVE_VAD_END, let uPtr = res.utterance_pcm16 {
                sawEnd = true
                finalBytes = res.utterance_pcm16_len
                var txtBuf = [CChar](repeating: 0, count: 512)
                _ = skydive_audio_finalize_asr(proc, "unit_utt", uPtr, res.utterance_pcm16_len, &txtBuf, txtBuf.count)
                recognized = String(cString: txtBuf)
            }
            skydive_audio_result_free(&res)
        }

        #expect(sawStart)
        #expect(sawEnd)
        #expect(finalBytes >= 9600)
        if skydive_audio_is_asr_available(proc) == 1 {
            #expect(!recognized.isEmpty)
        }
    }

    @Test("QwenToolParser parses <think>, computer_use, reply, and adapts Ctrl->Cmd on macOS")
    func testQwenToolParser() {
        let parser = QwenToolParser()
        var cfg = HyperparameterConfig.presetDuplex()
        cfg.adaptCtrlToCmdOnMac = true

        let rawClick = """
        <think>Need to click the Safari search bar.</think>
        Click on the address bar.
        <tool_call>
        <function=computer_use>
        <parameter=action>
        left_click
        </parameter>
        <parameter=coordinate>
        [420, 88]
        </parameter>
        </function>
        </tool_call>
        """
        let r1 = parser.parseModelOutput(rawOutput: rawClick, serverParsedDict: nil, config: cfg, frontmostBundleId: "com.apple.Safari")
        #expect(r1.status == .continue)
        #expect(r1.commands == [.click(xNorm: 420, yNorm: 88, button: .left, count: 1)])

        // Ctrl+C in Safari -> automatically adapted to Cmd+C; in Terminal -> stays Control+C!
        let rawKey = """
        <tool_call>
        <function=computer_use>
        <parameter=action>
        key
        </parameter>
        <parameter=keys>
        ["ctrl", "c"]
        </parameter>
        </function>
        </tool_call>
        """
        let rSafari = parser.parseModelOutput(rawOutput: rawKey, serverParsedDict: nil, config: cfg, frontmostBundleId: "com.apple.Safari")
        #expect(rSafari.commands == [.keyCombo(["cmd", "c"])])
        let rTerm = parser.parseModelOutput(rawOutput: rawKey, serverParsedDict: nil, config: cfg, frontmostBundleId: "com.apple.Terminal")
        #expect(rTerm.commands == [.keyCombo(["control", "c"])])

        // OSWorld Win / Super / Win+R launcher keys -> macOS Spotlight Cmd+Space
        let rawWin = """
        <tool_call>
        <function=computer_use>
        <parameter=action>
        key
        </parameter>
        <parameter=keys>
        ["win"]
        </parameter>
        </function>
        </tool_call>
        """
        let rWin = parser.parseModelOutput(rawOutput: rawWin, serverParsedDict: nil, config: cfg, frontmostBundleId: "com.apple.finder")
        #expect(rWin.commands == [.keyCombo(["cmd", "space"])])

        let rawWinR = """
        <tool_call>
        <function=computer_use>
        <parameter=action>
        key
        </parameter>
        <parameter=keys>
        ["win", "r"]
        </parameter>
        </function>
        </tool_call>
        """
        let rWinR = parser.parseModelOutput(rawOutput: rawWinR, serverParsedDict: nil, config: cfg, frontmostBundleId: "com.apple.finder")
        #expect(rWinR.commands == [.keyCombo(["cmd", "space"])])

        let rawCmdR = """
        <tool_call>
        <function=computer_use>
        <parameter=action>
        key
        </parameter>
        <parameter=keys>
        ["cmd", "r"]
        </parameter>
        </function>
        </tool_call>
        """
        let rCmdR = parser.parseModelOutput(rawOutput: rawCmdR, serverParsedDict: nil, config: cfg, frontmostBundleId: "com.google.Chrome")
        #expect(rCmdR.commands == [.keyCombo(["cmd", "r"])])

        // Reply tool with continue_previous_task=true
        let rawReply = """
        <tool_call>
        <function=reply>
        <parameter=text>
        正在为您下载文件，请稍候。
        </parameter>
        <parameter=continue_previous_task>
        true
        </parameter>
        </function>
        </tool_call>
        """
        let rRep = parser.parseModelOutput(rawOutput: rawReply, serverParsedDict: nil, config: cfg, frontmostBundleId: "")
        #expect(rRep.status == .replyContinue)
        #expect(rRep.parsed.replyText.contains("下载文件"))
    }

    @Test("Pluggable harness with a synthetic frame and PCM")
    func testPluggableHarness() async throws {
        var cfg = HyperparameterConfig.presetDuplex()
        cfg.harnessId = "local-dryrun-mock"
        let harness = HarnessRegistry.shared.makeHarness(config: cfg)
        #expect(harness.descriptor.id == "local-dryrun-mock")

        let disp = DisplayGeometry(displayID: 1, originXPt: 0, originYPt: 0, widthPt: 1920, heightPt: 1080, scaleFactor: 2.0)
        let dummyJPEG = Data([0xFF, 0xD8, 0xFF, 0xD9])
        let frame = EncodedVideoFrame(frameId: "f1_test", seq: 1, width: 1280, height: 720, timestamp: 1.0, diffScore: 10.0, changed: true, jpegData: dummyJPEG, display: disp)
        let pcm = Data(repeating: 0x10, count: 16000 * 2) // 1.0s 16kHz PCM16
        let utt = AudioUtterancePacket(streamId: "utt_test01", pcm16Data: pcm, speechStartMono: 0.0, speechEndMono: 1.0, vadDetectEndMono: 1.05, transcriptHint: "点击屏幕中心")

        _ = try await harness.resetSession(sessionId: "sess_test", display: disp, frame: frame, config: cfg)
        let step1 = try await harness.stepVoiceTurn(HarnessVoiceTurnRequest(sessionId: "sess_test", utterance: utt, frame: frame, config: cfg))
        #expect(step1.step == 1)
        #expect(step1.screenPreEncoded == true)
    }

    @Test("C++20 Triple-Lane Socket Transport & SkydiveNeoDuplexHarness Wire Protocol Compatibility")
    func testCppTripleLaneWireProtocol() {
        // Verify C++ transport struct creation, endpoint switching, and pre-encode/pre-stream queues cleanly initialize & tear down
        let handle = "127.0.0.1".withCString { skydive_transport_create($0, 18710, 500) }
        #expect(handle != nil)
        "127.0.0.1".withCString { skydive_transport_set_endpoint(handle, $0, 18711, 500) }
        #expect("utt_1".withCString { skydive_transport_get_acked_audio_bytes(handle, $0) } == 0)
        var fidBuf = [CChar](repeating: 0, count: 48)
        skydive_transport_get_last_pre_encoded_frame(handle, &fidBuf, fidBuf.count)
        #expect(String(cString: fidBuf).isEmpty)
        skydive_transport_destroy(handle)
    }

    @Test("Voice/Audio Understanding (<audio_cap>) Default OFF, Backward-Compatible JSON & Quiet Bluetooth Mic AGC")
    func testVoiceUnderstandingToggleAndQuietMicAGC() throws {
        let defCfg = HyperparameterConfig()
        #expect(defCfg.enableAudioUnderstanding == false)
        #expect(defCfg.vadHangoverMs == 300)
        #expect(defCfg.vadOffsetThreshold == 0.24)

        // Legacy saved JSON missing enableAudioUnderstanding must decode with enableAudioUnderstanding == false
        let legacyJSON = Data(#"{"harnessId":"skydive-neo-duplex","serverURL":"http://127.0.0.1:18710","language":"zh"}"#.utf8)
        let decodedLegacy = try JSONDecoder().decode(HyperparameterConfig.self, from: legacyJSON)
        #expect(decodedLegacy.enableAudioUnderstanding == false)

        var toggledOn = decodedLegacy
        toggledOn.enableAudioUnderstanding = true
        let reEncoded = try JSONEncoder().encode(toggledOn)
        let decodedOn = try JSONDecoder().decode(HyperparameterConfig.self, from: reEncoded)
        #expect(decodedOn.enableAudioUnderstanding == true)

        // Simulate -47 dBFS quiet Bluetooth HFP speech (peak ~ 0.045, rms ~ 0.0045)
        let n = 16000
        var raw = Data(count: n * 2)
        raw.withUnsafeMutableBytes { buf in
            let p = buf.bindMemory(to: Int16.self)
            for i in 0..<n {
                let env = (i > 1600 && i < 14400) ? 0.045 : 0.001
                let s = sin(2.0 * Double.pi * 220.0 * Double(i) / 16000.0) * env
                p[i] = Int16((s * 32767.0).rounded())
            }
        }
        let (norm, gain) = AudioCaptureService.normalizeQuietSpeechPCM16(raw)
        #expect(gain > 2.0)
        #expect(norm.count == raw.count)
    }

    @Test("Qwen4 Native ThinkingEffortLevel (off -> low -> high, no medium) & 240ms Pre-Stream Defaults")
    func testQwen4ThinkingEffortLevelsAndPreStreamParams() throws {
        #expect(ThinkingEffortLevel.allCases == [.nonThinking, .low, .high])
        #expect(ThinkingEffortLevel.normalizedEffortString("medium") == "low")
        #expect(ThinkingEffortLevel.normalizedEffortString("xhigh") == "high")
        #expect(ThinkingEffortLevel.normalizedEffortString("low") == "low")
        #expect(ThinkingEffortLevel.normalizedEffortString("high") == "high")

        let defCfg = HyperparameterConfig()
        #expect(defCfg.thinkingMode == "thinking")
        #expect(defCfg.thinkingEffort == "low")
        #expect(defCfg.thinkingBudget == 256)
        #expect(HyperparameterConfig.thinkingBudgetSteps == [64, 128, 256, 512, 1024])
        #expect(HyperparameterConfig.nextThinkingBudgetStep(64) == 128)
        #expect(HyperparameterConfig.nextThinkingBudgetStep(128) == 256)
        #expect(HyperparameterConfig.nextThinkingBudgetStep(256) == 512)
        #expect(HyperparameterConfig.nextThinkingBudgetStep(512) == 1024)
        #expect(HyperparameterConfig.nextThinkingBudgetStep(1024) == 64)
        #expect(defCfg.preStreamFirstBytes == 7680)
        #expect(defCfg.preStreamStepBytes == 5120)
        #expect(HyperparameterConfig.presetDuplex().thinkingEffort == "low")
        #expect(HyperparameterConfig.presetOSWorldHighAccuracy1080P().thinkingEffort == "high")

        let legacyMed = Data(#"{"thinkingMode":"thinking","thinkingEffort":"medium","thinkingBudget":200}"#.utf8)
        let decodedMed = try JSONDecoder().decode(HyperparameterConfig.self, from: legacyMed)
        #expect(decodedMed.thinkingEffort == "low")

        let legacyXHigh = Data(#"{"thinkingMode":"thinking","thinkingEffort":"xhigh","thinkingBudget":512}"#.utf8)
        let decodedXHigh = try JSONDecoder().decode(HyperparameterConfig.self, from: legacyXHigh)
        #expect(decodedXHigh.thinkingEffort == "high")

        // Verify 21:9 ultrawide (2560x1080) Auto resolution -> native 2560x1080, and >1000 pixel-coordinate auto-mapping
        let uwDisp = DisplayGeometry(displayID: 1, originXPt: 0, originYPt: 0, widthPt: 2560, heightPt: 1080, scaleFactor: 1.0)
        var autoCfg = HyperparameterConfig()
        autoCfg.resolutionMode = "auto"
        let uwTx = autoCfg.targetTransmittedSize(for: uwDisp)
        #expect(uwTx.width == 2560 && uwTx.height == 1080)

        autoCfg.resolutionMode = "1920"
        let uw1920 = autoCfg.targetTransmittedSize(for: uwDisp)
        #expect(uw1920.width == 1920 && uw1920.height == 810)

        let mapper540 = ScreenCoordinateMapper(shotWidth: 1280, shotHeight: 540, display: uwDisp)
        let ptOverflow = mapper540.normalized1000ToQuartzPoint(nx: 1108, ny: 40)
        #expect(abs(ptOverflow.x - 2216.0) < 1.0)
        #expect(abs(ptOverflow.y - 80.0) < 1.0)
    }

    @Test("Loopback profiles and independent inference ports")
    func testEndpoints() {
        var cfg = HyperparameterConfig.presetDuplex()
        #expect(cfg.executionMode == .dryRun)
        #expect(cfg.parsedHostAndPort.port == 18710)
        cfg.serverURL = "http://127.0.0.1:18086"
        #expect(cfg.isLoopbackEndpoint)
        #expect(cfg.parsedHostAndPort.port == 18086)
        for invalid in ["http://example.org", "http://127.0.0.1:0", "http://127.0.0.1:65536",
                        "https://127.0.0.1", "http://127.0.0.1:18710/query"] {
            cfg.serverURL = invalid
            #expect(!cfg.isLoopbackEndpoint)
            #expect(cfg.parsedHostAndPort.port == 0)
        }
    }
}
