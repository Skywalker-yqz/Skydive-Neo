import AppKit
import AudioToolbox
import AVFoundation
import CoreAudio
import CoreMedia
import CSkydiveMediaTransport
import Foundation
import SkydiveCore

public struct AudioInputDeviceItem: Identifiable, Equatable, Sendable {
    public let id: String // CoreAudio UID or "default"
    public let audioDeviceID: AudioDeviceID?
    public let name: String

    public init(id: String, audioDeviceID: AudioDeviceID?, name: String) {
        self.id = id
        self.audioDeviceID = audioDeviceID
        self.name = name
    }
}

/// Real-time CoreAudio / AVAudioEngine microphone + optional system-audio streamer backed by C++ `SkydiveCppAudioProcessorHandle`.
/// Supports both:
/// - **Live Full-Duplex VAD Mode**: C++ adaptive indoor gain + hysteresis VAD segments natural speech & streams 0.72s chunks while speaking.
/// - **Push-to-Talk Mode**: Accumulates exact 16kHz PCM16 while hotkey/button is held and flushes immediately on release.
public final class AudioCaptureService: @unchecked Sendable {
    private let lock = NSLock()
    private let cppAudio: SkydiveCppAudioProcessorHandle
    private var config: HyperparameterConfig
    private var engine: AVAudioEngine?
    private var configChangeObserver: NSObjectProtocol?
    private var outputDeviceListenerBlock: AudioObjectPropertyListenerBlock?
    private var running = false
    private var voiceProcessingActive = false
    private var tapCallbacks: UInt64 = 0
    private var lastErrorStr: String = ""

    public var tapCallbackCount: UInt64 {
        lock.withLock { tapCallbacks }
    }

    public var isVoiceProcessingActive: Bool {
        lock.withLock { running && voiceProcessingActive }
    }

    public var lastStartError: String {
        lock.withLock { lastErrorStr }
    }

    public var isEngineActuallyRunning: Bool {
        lock.withLock { running && (engine?.isRunning ?? false) }
    }

    public static var micAuthorizationStatusRaw: Int {
        AVCaptureDevice.authorizationStatus(for: .audio).rawValue
    }

    public var onMicPermissionOrEngineError: ((String) -> Void)?

    // Streaming utterance tracking
    private var activeStreamId: String = ""
    private var sentDeltaBytes: Int = 0
    private var speechStartMono: TimeInterval = 0
    private var lastVoicedMono: TimeInterval = 0
    private var lastTelemetryPushMono: TimeInterval = 0
    private var lastFinalizedBars: [Float] = []
    private var lastFinalizedDurationSec: Double = 0.0
    private var lastOverrideASRText: String = ""
    private var simulatingStream: Bool = false

    // Push-to-talk manual capture state
    private var pttActive: Bool = false
    private var pttBuffer = Data()
    private var pttStreamId: String = ""
    private var pttSentBytes: Int = 0
    private var pttStartMono: TimeInterval = 0

    public var isGoalCurrentlyRunning: () -> Bool = { false }
    public var onVADStart: ((_ streamId: String, _ isBargeIn: Bool, _ isManualPTT: Bool) -> Void)?
    public var onConfirmedSpeechBargeIn: (() -> Void)?
    public var onAudioPreStreamDelta: ((_ streamId: String, _ deltaPCM16: Data, _ offsetBytes: Int) -> Void)?
    public var onUtteranceFinalized: ((AudioUtterancePacket) -> Void)?
    public var onAmbientNoiseFiltered: ((_ durationSec: Double, _ hadPreStreamBytes: Bool) -> Void)?
    public var onTelemetryUpdate: ((VADTelemetrySnapshot) -> Void)?

    public var isUsingNeuralSileroVAD: Bool {
        skydive_audio_is_using_silero(cppAudio) != 0
    }

    public var isStreamingASRAvailable: Bool {
        skydive_audio_is_asr_available(cppAudio) != 0
    }

    public init(config: HyperparameterConfig) {
        self.config = config
        self.cppAudio = skydive_audio_create(
            config.indoorMicGain,
            config.vadOnsetThreshold,
            config.vadOffsetThreshold,
            Int32(config.vadMinSpeechMs),
            Int32(config.vadHangoverMs),
            Int32(config.vadPreRollMs)
        )
        skydive_audio_configure(
            self.cppAudio,
            config.indoorMicGain,
            config.vadOnsetThreshold,
            config.vadOffsetThreshold,
            Int32(config.vadMinSpeechMs),
            Int32(config.vadHangoverMs),
            Int32(config.vadPreRollMs),
            config.enableIndoorGain ? 1 : 0
        )
    }

    deinit {
        stop()
        skydive_audio_destroy(cppAudio)
    }

    public static func availableMicrophones() -> [AudioInputDeviceItem] {
        var list: [AudioInputDeviceItem] = [
            AudioInputDeviceItem(id: "default", audioDeviceID: nil, name: "系统默认麦克风")
        ]
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.microphone, .external],
            mediaType: .audio,
            position: .unspecified
        )
        for dev in discovery.devices {
            if Self.isVirtualLoopbackDevice(uid: dev.uniqueID, name: dev.localizedName) {
                continue
            }
            list.append(AudioInputDeviceItem(id: dev.uniqueID, audioDeviceID: Self.lookupCoreAudioID(uid: dev.uniqueID), name: dev.localizedName))
        }
        return list
    }

    public func updateConfig(_ newConfig: HyperparameterConfig) {
        lock.lock()
        let micChanged = (self.config.selectedMicDeviceUID != newConfig.selectedMicDeviceUID)
        let sysAudioModeChanged = (self.config.captureSystemAudio != newConfig.captureSystemAudio)
        let sysAudioDisabled = (self.config.captureSystemAudio && !newConfig.captureSystemAudio)
        let wasRunning = self.running
        self.config = newConfig
        lock.unlock()

        if sysAudioDisabled {
            skydive_audio_reset(cppAudio)
        }

        skydive_audio_configure(
            cppAudio,
            newConfig.indoorMicGain,
            newConfig.vadOnsetThreshold,
            newConfig.vadOffsetThreshold,
            Int32(newConfig.vadMinSpeechMs),
            Int32(newConfig.vadHangoverMs),
            Int32(newConfig.vadPreRollMs),
            newConfig.enableIndoorGain ? 1 : 0
        )

        if (micChanged || sysAudioModeChanged) && wasRunning {
            stop()
            try? start()
        }
    }

    public func resetVAD() {
        skydive_audio_reset(cppAudio)
        lock.lock()
        activeStreamId = ""
        sentDeltaBytes = 0
        lock.unlock()
    }

    public func start() throws {
        try startInternal(allowVoiceProcessing: true)
    }

    private func startInternal(allowVoiceProcessing: Bool) throws {
        lock.lock()
        if running, let existing = engine, existing.isRunning {
            lock.unlock()
            return
        }
        // Clean up any stale stopped engine (e.g. after Bluetooth HFP profile switch)
        let staleEng = engine
        let staleObs = configChangeObserver
        let staleOutListener = outputDeviceListenerBlock
        engine = nil
        configChangeObserver = nil
        outputDeviceListenerBlock = nil
        running = false
        voiceProcessingActive = false
        let micUID = config.selectedMicDeviceUID
        let wantSystemAudio = config.captureSystemAudio
        lock.unlock()

        if let staleObs {
            NotificationCenter.default.removeObserver(staleObs)
        }
        Self.removeDefaultOutputDeviceListener(staleOutListener)
        if let staleEng {
            staleEng.inputNode.removeTap(onBus: 0)
            staleEng.stop()
        }

        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        if status == .notDetermined {
            DispatchQueue.main.async {
                NSApp.activate(ignoringOtherApps: true)
            }
            AVCaptureDevice.requestAccess(for: .audio) { [weak self] granted in
                guard let self else { return }
                if granted {
                    do {
                        try self.start()
                    } catch {
                        self.lock.withLock { self.lastErrorStr = error.localizedDescription }
                        self.onMicPermissionOrEngineError?(error.localizedDescription)
                    }
                } else {
                    let msg = "请在系统设置 → 隐私与安全性 → 麦克风 中勾选授权 SkydiveNeo"
                    self.lock.withLock { self.lastErrorStr = msg }
                    self.onMicPermissionOrEngineError?(msg)
                }
            }
            return
        }
        guard status == .authorized else {
            let msg = "请在系统设置 → 隐私与安全性 → 麦克风 中勾选授权 SkydiveNeo"
            lock.withLock { lastErrorStr = msg }
            throw NSError(domain: "SkydiveNeoAudio", code: 1, userInfo: [NSLocalizedDescriptionKey: msg])
        }

        let eng = AVAudioEngine()
        let input = eng.inputNode
        let effectiveMicUID = Self.resolvePhysicalMicUIDIfLoopbackDefault(micUID)

        // When captureSystemAudio is OFF (default), enable macOS hardware VoiceProcessingIO (AUVoiceIO)
        // Acoustic Echo Cancellation so computer playback audio (speakers or 3.5mm headset crosstalk) is removed!
        var vpEnabled = false
        if allowVoiceProcessing && !wantSystemAudio {
            do {
                try input.setVoiceProcessingEnabled(true)
                input.isVoiceProcessingBypassed = false
                // Keep calibrated C++ MicGainState in charge of gain to avoid double-AGC saturation
                input.isVoiceProcessingAGCEnabled = false
                if #available(macOS 14.0, *) {
                    input.voiceProcessingOtherAudioDuckingConfiguration = AVAudioVoiceProcessingOtherAudioDuckingConfiguration(
                        enableAdvancedDucking: false,
                        duckingLevel: .min
                    )
                }
                vpEnabled = input.isVoiceProcessingEnabled
            } catch {
                vpEnabled = false
            }
        }

        if effectiveMicUID != "default",
           var devID = Self.lookupCoreAudioID(uid: effectiveMicUID),
           let au = input.audioUnit {
            // On VoiceProcessingIO, element 1 is the microphone uplink bus while element 0 is the output AEC reference bus!
            let targetElement: AudioUnitElement = vpEnabled ? 1 : 0
            _ = AudioUnitSetProperty(
                au,
                kAudioOutputUnitProperty_CurrentDevice,
                kAudioUnitScope_Global,
                targetElement,
                &devID,
                UInt32(MemoryLayout<AudioDeviceID>.size)
            )
        }

        if vpEnabled, let au = input.audioUnit {
            let vpOut = input.outputFormat(forBus: 0)
            if vpOut.sampleRate > 0,
               let monoVP = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: vpOut.sampleRate, channels: 1, interleaved: false) {
                var monoASBD = monoVP.streamDescription.pointee
                _ = AudioUnitSetProperty(
                    au,
                    kAudioUnitProperty_StreamFormat,
                    kAudioUnitScope_Output,
                    1,
                    &monoASBD,
                    UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
                )
            }
        }

        let hwFmt = input.inputFormat(forBus: 0)
        let outFmt = input.outputFormat(forBus: 0)
        let sr = outFmt.sampleRate > 0 ? outFmt.sampleRate : hwFmt.sampleRate
        guard sr > 0 else {
            if vpEnabled {
                try startInternal(allowVoiceProcessing: false)
                return
            }
            let msg = "无效的音频输入设备采样率（请检查蓝牙耳机/麦克风连接）"
            lock.withLock { lastErrorStr = msg }
            throw NSError(domain: "SkydiveNeoAudio", code: 2, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        let tapFmt: AVAudioFormat
        if vpEnabled {
            tapFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sr, channels: 1, interleaved: false) ?? outFmt
        } else {
            let ch = max(1, min(2, outFmt.channelCount > 0 ? outFmt.channelCount : max(1, hwFmt.channelCount)))
            tapFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sr, channels: ch, interleaved: false) ?? outFmt
        }

        skydive_audio_reset(cppAudio)
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: tapFmt) { [weak self] buf, _ in
            self?.processInputBuffer(buf)
        }

        let obs = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: eng,
            queue: nil
        ) { [weak self] _ in
            // Bluetooth A2DP -> HFP 16kHz profile switch or speaker route switch stops AVAudioEngine; auto-restart seamlessly!
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.18) { [weak self] in
                guard let self else { return }
                let wantRestart = self.lock.withLock { self.running || self.pttActive || self.config.liveFullDuplex }
                if wantRestart {
                    self.stop()
                    try? self.start()
                }
            }
        }

        var outListener: AudioObjectPropertyListenerBlock? = nil
        if vpEnabled {
            outListener = Self.installDefaultOutputDeviceListener { [weak self] in
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.20) { [weak self] in
                    guard let self else { return }
                    let shouldRebind = self.lock.withLock { self.running && !self.config.captureSystemAudio }
                    if shouldRebind {
                        self.stop()
                        try? self.start()
                    }
                }
            }
        }

        do {
            eng.prepare()
            try eng.start()
        } catch {
            NotificationCenter.default.removeObserver(obs)
            Self.removeDefaultOutputDeviceListener(outListener)
            input.removeTap(onBus: 0)
            if vpEnabled {
                try startInternal(allowVoiceProcessing: false)
                return
            }
            lock.withLock { lastErrorStr = error.localizedDescription }
            throw error
        }

        lock.lock()
        self.engine = eng
        self.configChangeObserver = obs
        self.outputDeviceListenerBlock = outListener
        self.running = true
        self.voiceProcessingActive = vpEnabled
        self.lastErrorStr = ""
        lock.unlock()
    }

    public func stop() {
        lock.lock()
        let eng = engine
        let obs = configChangeObserver
        let outListener = outputDeviceListenerBlock
        engine = nil
        configChangeObserver = nil
        outputDeviceListenerBlock = nil
        running = false
        voiceProcessingActive = false
        pttActive = false
        pttBuffer.removeAll()
        lock.unlock()

        if let obs {
            NotificationCenter.default.removeObserver(obs)
        }
        Self.removeDefaultOutputDeviceListener(outListener)
        if let eng {
            eng.inputNode.removeTap(onBus: 0)
            eng.stop()
        }
    }

    // MARK: - Push-To-Talk Manual Hold Control

    public func beginPushToTalk() {
        if !running { try? start() }
        let sid = "ptt_\(UUID().uuidString.prefix(8).lowercased())"
        let now = ProcessInfo.processInfo.systemUptime
        let barge = isGoalCurrentlyRunning()

        lock.lock()
        pttActive = true
        pttBuffer.removeAll(keepingCapacity: true)
        pttStreamId = sid
        pttSentBytes = 0
        pttStartMono = now
        lock.unlock()

        onVADStart?(sid, barge, true)
    }

    public func endPushToTalk() {
        let now = ProcessInfo.processInfo.systemUptime
        lock.lock()
        guard pttActive else {
            lock.unlock()
            return
        }
        pttActive = false
        let pttRaw = pttBuffer
        let sid = pttStreamId
        let startM = pttStartMono
        let hadPreSent = (pttSentBytes > 0)
        let cfgSnapshot = config
        pttBuffer.removeAll()
        lock.unlock()

        guard pttRaw.count >= 6400 else { return } // >= 0.20s
        let (normPCM, gainApplied) = cfgSnapshot.enableIndoorGain
            ? Self.normalizeQuietSpeechPCM16(pttRaw)
            : (pttRaw, 1.0)
        let finalSid = (gainApplied > 1.20 && hadPreSent) ? "\(sid)_agc" : sid
        let pkt = AudioUtterancePacket(
            streamId: finalSid,
            pcm16Data: normPCM,
            speechStartMono: startM,
            speechEndMono: now,
            vadDetectEndMono: now,
            isBargeIn: isGoalCurrentlyRunning()
        )
        onUtteranceFinalized?(pkt)
    }

    // MARK: - System Audio Feed (from ScreenCaptureService)

    public func ingestSystemAudioSampleBuffer(_ sampleBuffer: CMSampleBuffer) {
        let allowSystemAudio = lock.withLock { config.captureSystemAudio }
        guard allowSystemAudio else { return }
        let numSamples = CMSampleBufferGetNumSamples(sampleBuffer)
        guard numSamples > 0,
              let fmtDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fmtDesc)
        else { return }
        let asbd = asbdPtr.pointee
        let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        let isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
        let channels = max(1, Int(asbd.mChannelsPerFrame))

        var blockBuf: CMBlockBuffer?
        var ablSize: Int = 0
        CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer, bufferListSizeNeededOut: &ablSize, bufferListOut: nil, bufferListSize: 0,
            blockBufferAllocator: nil, blockBufferMemoryAllocator: nil, flags: 0, blockBufferOut: nil
        )
        guard ablSize > 0 else { return }
        let rawPtr = UnsafeMutableRawPointer.allocate(byteCount: ablSize, alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { rawPtr.deallocate() }
        let ablPtr = rawPtr.assumingMemoryBound(to: AudioBufferList.self)
        guard CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer, bufferListSizeNeededOut: nil, bufferListOut: ablPtr, bufferListSize: ablSize,
            blockBufferAllocator: nil, blockBufferMemoryAllocator: nil,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment, blockBufferOut: &blockBuf
        ) == noErr else { return }

        let abl = UnsafeMutableAudioBufferListPointer(ablPtr)
        guard let d = abl.first?.mData, isFloat else { return }
        skydive_audio_push_system_f32(
            cppAudio,
            d.assumingMemoryBound(to: Float.self),
            Int32(numSamples),
            Int32(isNonInterleaved ? 1 : channels),
            isNonInterleaved ? 0 : 1,
            Int32(asbd.mSampleRate.rounded())
        )
    }

    // MARK: - Text -> Pure 16kHz Spoken Waveform Synthesizer (for Typed Composer Commands)

    public static func synthesizeSpokenPCM16FromText(_ text: String, language: String) async throws -> AudioUtterancePacket {
        try await Task.detached(priority: .userInitiated) {
            let tmpDir = URL(fileURLWithPath: NSTemporaryDirectory())
            let uid = UUID().uuidString.prefix(8)
            let aiffURL = tmpDir.appendingPathComponent("skydiveneo_tts_\(uid).aiff")
            let wavURL = tmpDir.appendingPathComponent("skydiveneo_tts_\(uid).wav")
            defer {
                try? FileManager.default.removeItem(at: aiffURL)
                try? FileManager.default.removeItem(at: wavURL)
            }

            let voices = language.lowercased().hasPrefix("zh")
                ? ["Tingting", "Tingting (中文（中国大陆）)", "Eddy (中文（中国大陆）)", "Eddy (Chinese (China mainland))", "Meijia"]
                : ["Samantha", "Eddy (English (US))"]

            var synthesized = false
            for v in voices {
                let p = Process()
                p.executableURL = URL(fileURLWithPath: "/usr/bin/say")
                p.arguments = ["-v", v, "-r", "175", "-o", aiffURL.path, text]
                p.standardOutput = FileHandle.nullDevice
                p.standardError = FileHandle.nullDevice
                try? p.run()
                p.waitUntilExit()
                if p.terminationStatus == 0,
                   let attr = try? FileManager.default.attributesOfItem(atPath: aiffURL.path),
                   let sz = attr[.size] as? Int, sz > 1024 {
                    synthesized = true
                    break
                }
            }
            if !synthesized {
                let p = Process()
                p.executableURL = URL(fileURLWithPath: "/usr/bin/say")
                p.arguments = ["-r", "195", "-o", aiffURL.path, text]
                try p.run()
                p.waitUntilExit()
            }

            let conv = Process()
            conv.executableURL = URL(fileURLWithPath: "/usr/bin/afconvert")
            conv.arguments = ["-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiffURL.path, wavURL.path]
            try conv.run()
            conv.waitUntilExit()

            let wavData = try Data(contentsOf: wavURL)
            let rawSpeechPCM = Self.extractWAVPCM16Data(wavData)
            // Pad 0.16s leading + 0.24s trailing silence so short 1-2 word greetings (e.g. "你好") frame cleanly in 240ms chunks
            let leadPad = Data(repeating: 0, count: 16000 * 16 / 100 * 2)
            let tailPad = Data(repeating: 0, count: 16000 * 24 / 100 * 2)
            var pcmData = Data(capacity: leadPad.count + rawSpeechPCM.count + tailPad.count)
            pcmData.append(leadPad)
            pcmData.append(rawSpeechPCM)
            pcmData.append(tailPad)
            let now = ProcessInfo.processInfo.systemUptime
            let dur = Double(pcmData.count) / 2.0 / 16000.0
            return AudioUtterancePacket(
                streamId: "tts_\(uid.lowercased())",
                pcm16Data: pcmData,
                speechStartMono: now - dur,
                speechEndMono: now,
                vadDetectEndMono: now,
                isBargeIn: false,
                transcriptHint: text
            )
        }.value
    }

    public static func extractWAVPCM16Data(_ raw: Data) -> Data {
        guard raw.count > 44 else { return raw }
        var pos = 12
        while pos + 8 <= raw.count {
            let tag = String(data: raw.subdata(in: pos..<(pos + 4)), encoding: .ascii) ?? ""
            let chunkLen = raw.subdata(in: (pos + 4)..<(pos + 8)).withUnsafeBytes {
                Int(UInt32(littleEndian: $0.load(as: UInt32.self)))
            }
            let dataStart = pos + 8
            if tag == "data", dataStart <= raw.count {
                let end = min(raw.count, dataStart + max(0, chunkLen))
                return raw.subdata(in: dataStart..<end)
            }
            if chunkLen < 0 { break }
            pos = dataStart + chunkLen + (chunkLen % 2)
        }
        return raw.subdata(in: 44..<raw.count)
    }

    // MARK: - Core C++ Audio Tap Callback

    private func processInputBuffer(_ buffer: AVAudioPCMBuffer) {
        let frames = Int(buffer.frameLength)
        guard frames > 0 else { return }
        let sr = Int(buffer.format.sampleRate.rounded())
        let ch = max(1, Int(buffer.format.channelCount))

        lock.lock()
        tapCallbacks &+= 1
        if simulatingStream {
            lock.unlock()
            return
        }
        let cfg = config
        let isPTT = pttActive
        lock.unlock()

        var res = SkydiveAudioProcessResult()
        let rc: Int32
        if let chData = buffer.floatChannelData {
            rc = skydive_audio_process_mic_f32(
                cppAudio,
                chData[0],
                Int32(frames),
                1,
                1,
                Int32(sr),
                cfg.captureSystemAudio ? 1 : 0,
                &res
            )
        } else if let i16Data = buffer.int16ChannelData {
            rc = skydive_audio_process_mic_i16(
                cppAudio,
                i16Data[0],
                Int32(frames),
                Int32(buffer.format.isInterleaved ? ch : 1),
                Int32(sr),
                cfg.captureSystemAudio ? 1 : 0,
                &res
            )
        } else {
            return
        }
        defer { skydive_audio_result_free(&res) }
        guard rc == 0 else { return }

        consumeProcessedAudioResult(&res, cfg: cfg, isPTT: isPTT)
    }

    /// Streams raw 16kHz mono PCM16 bytes at real-time 20ms cadence through the exact live C++ Silero-VAD + Sherpa-ASR pipeline.
    public func streamSimulated16kPCM(_ pcm16Data: Data, realtimeSleep: Bool = true) async {
        lock.withLock { simulatingStream = true }
        defer {
            resetVAD()
            lock.withLock { simulatingStream = false }
        }
        resetVAD()
        let stepBytes = 640 // 20ms @ 16kHz PCM16
        var off = 0
        while off < pcm16Data.count {
            let end = min(pcm16Data.count, off + stepBytes)
            let chunk = pcm16Data.subdata(in: off..<end)
            off = end
            let cfg = lock.withLock { config }
            var res = SkydiveAudioProcessResult()
            let rc = chunk.withUnsafeBytes { rawBuf -> Int32 in
                guard let base = rawBuf.bindMemory(to: Int16.self).baseAddress else { return -1 }
                return skydive_audio_process_mic_i16(cppAudio, base, Int32(chunk.count / 2), 1, 16000, 0, &res)
            }
            if rc == 0 {
                consumeProcessedAudioResult(&res, cfg: cfg, isPTT: false)
            }
            skydive_audio_result_free(&res)
            if realtimeSleep {
                try? await Task.sleep(nanoseconds: 18_000_000)
            }
        }
    }

    private func consumeProcessedAudioResult(_ res: inout SkydiveAudioProcessResult, cfg: HyperparameterConfig, isPTT: Bool) {

        let now = ProcessInfo.processInfo.systemUptime

        // Push 16fps UI telemetry snapshot (aligned with SkydiveHUD 64ms cadence)
        let liveCppASR = withUnsafePointer(to: &res.asr_text) {
            $0.withMemoryRebound(to: CChar.self, capacity: 512) { String(cString: $0) }
        }
        // Confirm real spoken barge-in during an active running task ONLY once Sherpa ASR emits >= 1 character!
        if !isPTT, res.vad_active != 0, !liveCppASR.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, isGoalCurrentlyRunning() {
            onConfirmedSpeechBargeIn?()
        }

        if (now - lastTelemetryPushMono) >= 0.062 || res.vad_event != SKYDIVE_VAD_NONE {
            lastTelemetryPushMono = now
            var snap = VADTelemetrySnapshot()
            snap.vadActive = isPTT || (res.vad_active != 0)
            snap.isFrameVoiced = (res.is_frame_voiced != 0)
            snap.usingNeuralSilero = (res.using_neural_silero != 0)
            snap.asrAvailable = (res.asr_available != 0)
            snap.asrStreaming = (res.asr_streaming != 0)
            snap.micDb = res.mic_db
            snap.sysDb = res.sys_db
            snap.vadProb = res.vad_prob
            snap.effectiveGain = res.effective_gain
            let cppASR = liveCppASR
            lock.lock()
            if !cppASR.isEmpty {
                lastOverrideASRText = ""
                snap.asrText = cppASR
            } else {
                snap.asrText = lastOverrideASRText
            }
            snap.lastUtteranceBars = lastFinalizedBars
            snap.lastUtteranceDurationSec = lastFinalizedDurationSec
            lock.unlock()

            snap.waveBars = withUnsafePointer(to: &res.wave_bars) {
                $0.withMemoryRebound(to: Float.self, capacity: 56) { Array(UnsafeBufferPointer(start: $0, count: 56)) }
            }
            snap.waveGated = withUnsafePointer(to: &res.wave_gated) {
                $0.withMemoryRebound(to: Int32.self, capacity: 56) { Array(UnsafeBufferPointer(start: $0, count: 56)).map(Int.init) }
            }
            onTelemetryUpdate?(snap)
        }

        // Manual Push-to-Talk path
        if isPTT {
            if let cPtr = res.chunk_pcm16, res.chunk_pcm16_len > 0 {
                let chunk = Data(bytes: cPtr, count: res.chunk_pcm16_len)
                var deltaToStream: (String, Data, Int)? = nil
                lock.lock()
                pttBuffer.append(chunk)
                let need = pttSentBytes == 0 ? cfg.preStreamFirstBytes : cfg.preStreamStepBytes
                if pttBuffer.count - pttSentBytes >= need {
                    let delta = pttBuffer.subdata(in: pttSentBytes..<pttBuffer.count)
                    let off = pttSentBytes
                    pttSentBytes = pttBuffer.count
                    deltaToStream = (pttStreamId, delta, off)
                }
                lock.unlock()
                if let (sid, d, off) = deltaToStream {
                    onAudioPreStreamDelta?(sid, d, off)
                }
            }
            return
        }

        // Live Full-Duplex VAD path
        guard cfg.liveFullDuplex else { return }

        switch Int(res.vad_event) {
        case SKYDIVE_VAD_START:
            let sid = "utt_\(UUID().uuidString.prefix(8).lowercased())"
            let barge = isGoalCurrentlyRunning()
            lock.lock()
            activeStreamId = sid
            sentDeltaBytes = 0
            speechStartMono = now
            lastVoicedMono = now
            lastOverrideASRText = ""
            lock.unlock()
            onVADStart?(sid, barge, false)

        case SKYDIVE_VAD_SPEECH:
            let frameVoiced = (res.is_frame_voiced != 0)
            if frameVoiced {
                lastVoicedMono = now
            }
            // Stream 0.72s chunks strictly while actively neural-voiced (never during hangover right before EOT!)
            if frameVoiced, let uPtr = res.utterance_pcm16, res.utterance_pcm16_len > 0 {
                var deltaToStream: (String, Data, Int)? = nil
                lock.lock()
                if !activeStreamId.isEmpty {
                    let need = sentDeltaBytes == 0 ? cfg.preStreamFirstBytes : cfg.preStreamStepBytes
                    if res.utterance_pcm16_len - sentDeltaBytes >= need {
                        let off = sentDeltaBytes
                        let count = res.utterance_pcm16_len - off
                        let delta = Data(bytes: uPtr.advanced(by: off), count: count)
                        sentDeltaBytes = res.utterance_pcm16_len
                        deltaToStream = (activeStreamId, delta, off)
                    }
                }
                lock.unlock()
                if let (sid, delta, off) = deltaToStream {
                    onAudioPreStreamDelta?(sid, delta, off)
                }
            }

        case SKYDIVE_VAD_END:
            guard let uPtr = res.utterance_pcm16, res.utterance_pcm16_len >= 4800 else {
                lock.lock()
                activeStreamId = ""
                sentDeltaBytes = 0
                lock.unlock()
                return
            }
            let rawPCM = Data(bytes: uPtr, count: res.utterance_pcm16_len)
            let bars = withUnsafePointer(to: &res.utterance_bars) {
                $0.withMemoryRebound(to: Float.self, capacity: 36) { Array(UnsafeBufferPointer(start: $0, count: 36)) }
            }
            let hasASR = (res.asr_available != 0)

            lock.lock()
            let sid = activeStreamId.isEmpty ? "utt_\(UUID().uuidString.prefix(8).lowercased())" : activeStreamId
            let alreadySent = sentDeltaBytes
            // Ensure trimmed buffer never cuts below already pre-streamed bytes
            let sMono = speechStartMono > 0 ? speechStartMono : (now - Double(rawPCM.count) / 32000.0)
            let eMono = lastVoicedMono > 0 ? lastVoicedMono : now
            activeStreamId = ""
            sentDeltaBytes = 0
            lastFinalizedBars = bars
            lastFinalizedDurationSec = Double(rawPCM.count) / 2.0 / 16000.0
            lock.unlock()

            let bargeNow = isGoalCurrentlyRunning()
            let durSec = Double(rawPCM.count) / 2.0 / 16000.0

            // Finalize Sherpa-Zipformer streaming ASR off the real-time CoreAudio tap thread (~3-6ms)
            Task.detached(priority: .userInitiated) { [weak self] in
                guard let self else { return }
                var asrFinal = ""
                if hasASR {
                    asrFinal = self.finalizeASR(streamId: sid, pcm16: rawPCM)
                    // Always enforce VAD+ASR Ambient Noise Guard in Live Full-Duplex mode:
                    // filter 0-token room noise / keyboard clicks / breaths / distant chatter so background noise
                    // NEVER triggers repeated unsolicited model replies or false barge-in rollbacks!
                    if asrFinal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        // Retry ASR once on normalized PCM in case an ultra-quiet Bluetooth HFP mic (< -42 dBFS) caused 0-token ASR
                        let (probePCM, probeGain) = Self.normalizeQuietSpeechPCM16(rawPCM)
                        if probeGain > 1.3 {
                            asrFinal = self.finalizeASR(streamId: sid, pcm16: probePCM)
                        }
                    }
                    if asrFinal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        self.lock.withLock {
                            self.lastOverrideASRText = "[环境音/无文字，已过滤]"
                        }
                        self.onAmbientNoiseFiltered?(durSec, alreadySent > 0)
                        return
                    }
                    self.lock.withLock {
                        self.lastOverrideASRText = asrFinal
                    }
                }
                if bargeNow {
                    self.onConfirmedSpeechBargeIn?()
                }
                // Preserve exact `streamId` (`sid`) whenever audio chunks were already pre-streamed (`alreadySent > 0`),
                // guaranteeing 100% hit rate on both `lockedSpeechFrame` (`pre_encode_screen`) and `pre_stream_audio`!
                let normPCM: Data
                if cfg.enableIndoorGain && alreadySent == 0 {
                    normPCM = Self.normalizeQuietSpeechPCM16(rawPCM).pcm
                } else {
                    normPCM = rawPCM
                }
                let pkt = AudioUtterancePacket(
                    streamId: sid,
                    pcm16Data: normPCM,
                    speechStartMono: sMono,
                    speechEndMono: eMono,
                    vadDetectEndMono: ProcessInfo.processInfo.systemUptime,
                    isBargeIn: bargeNow,
                    transcriptHint: asrFinal,
                    waveformBars: bars
                )
                self.onUtteranceFinalized?(pkt)
            }

        default:
            break
        }
    }

    public func finalizeASR(streamId: String, pcm16: Data) -> String {
        var outBuf = [CChar](repeating: 0, count: 512)
        _ = pcm16.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return Int32(0) }
            return streamId.withCString { sidCStr in
                skydive_audio_finalize_asr(cppAudio, sidCStr, base, pcm16.count, &outBuf, outBuf.count)
            }
        }
        return String(cString: outBuf).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Utterance-level zero-clipping AGC for quiet Bluetooth HFP / far-field microphones (e.g. -48 dBFS RMS -> ~ -22 dBFS)
    /// so the remote Qwen3-Omni AuT hearing tower receives training-distribution speech amplitude without clipping.
    public static func normalizeQuietSpeechPCM16(_ rawPCM: Data) -> (pcm: Data, gainApplied: Double) {
        let numSamples = rawPCM.count / 2
        guard numSamples >= 1600 else { return (rawPCM, 1.0) }
        var sumSq: Double = 0
        var peak: Double = 0
        rawPCM.withUnsafeBytes { rawBuf in
            let ptr = rawBuf.bindMemory(to: Int16.self)
            for i in 0..<numSamples {
                let v = Double(ptr[i]) / 32768.0
                let a = abs(v)
                if a > peak { peak = a }
                sumSq += v * v
            }
        }
        let rms = sqrt(sumSq / Double(numSamples))
        // Only boost genuinely quiet near-end speech (`rms >= -54 dBFS`, `peak > -42 dBFS`, `peak < 0.18`),
        // never ultra-faint post-AEC residual speaker bleed!
        guard rms >= 0.0020, peak > 0.008, peak < 0.18 else {
            return (rawPCM, 1.0)
        }
        let targetGain = min(7.5, max(1.0, min(0.48 / peak, 0.095 / rms)))
        guard targetGain > 1.15 else {
            return (rawPCM, 1.0)
        }

        var out = Data(count: rawPCM.count)
        rawPCM.withUnsafeBytes { srcRaw in
            out.withUnsafeMutableBytes { dstRaw in
                let src = srcRaw.bindMemory(to: Int16.self)
                let dst = dstRaw.bindMemory(to: Int16.self)
                for i in 0..<numSamples {
                    let x = (Double(src[i]) / 32768.0) * targetGain
                    let ax = abs(x)
                    let lim: Double
                    if ax <= 0.85 {
                        lim = x
                    } else {
                        let s = 0.85 + 0.14 * tanh((ax - 0.85) / 0.14)
                        lim = x >= 0 ? s : -s
                    }
                    let q = Int( (max(-1.0, min(1.0, lim)) * 32767.0).rounded() )
                    dst[i] = Int16(max(-32768, min(32767, q)))
                }
            }
        }
        return (out, targetGain)
    }

    public static func isMicrophoneUIDAvailable(_ uid: String) -> Bool {
        if uid.isEmpty || uid == "default" { return true }
        if isVirtualLoopbackDevice(uid: uid, name: "") { return false }
        return lookupCoreAudioID(uid: uid) != nil
    }

    private static func isVirtualLoopbackDevice(uid: String, name: String) -> Bool {
        let combined = "\(uid) \(name)".lowercased()
        let loopbackTokens = [
            "blackhole",
            "soundflower",
            "loopback",
            "background music",
            "bgmdevice",
            "vb-cable",
            "swoosh",
            "existential.audio"
        ]
        return loopbackTokens.contains { combined.contains($0) }
    }

    /// Ensures `"default"` never accidentally binds to a virtual system-audio loopback driver if one is installed as macOS Default Input.
    private static func resolvePhysicalMicUIDIfLoopbackDefault(_ requestedUID: String) -> String {
        if requestedUID != "default" && !requestedUID.isEmpty {
            if !isVirtualLoopbackDevice(uid: requestedUID, name: "") {
                return requestedUID
            }
        }
        var defDevID = AudioDeviceID(0)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var sz = UInt32(MemoryLayout<AudioDeviceID>.size)
        if AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &sz, &defDevID) == noErr,
           defDevID != 0 {
            let uid = coreAudioStringProperty(defDevID, selector: kAudioDevicePropertyDeviceUID)
            let name = coreAudioStringProperty(defDevID, selector: kAudioObjectPropertyName)
            if isVirtualLoopbackDevice(uid: uid, name: name) {
                let discovery = AVCaptureDevice.DiscoverySession(
                    deviceTypes: [.microphone, .external],
                    mediaType: .audio,
                    position: .unspecified
                )
                if let physical = discovery.devices.first(where: { !isVirtualLoopbackDevice(uid: $0.uniqueID, name: $0.localizedName) }) {
                    return physical.uniqueID
                }
            }
        }
        return "default"
    }

    private static func coreAudioStringProperty(_ obj: AudioObjectID, selector: AudioObjectPropertySelector) -> String {
        var addr = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var val: Unmanaged<CFString>?
        var sz = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        if AudioObjectGetPropertyData(obj, &addr, 0, nil, &sz, &val) == noErr,
           let cf = val?.takeUnretainedValue() {
            return cf as String
        }
        return ""
    }

    private static func installDefaultOutputDeviceListener(_ handler: @escaping @Sendable () -> Void) -> AudioObjectPropertyListenerBlock {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let block: AudioObjectPropertyListenerBlock = { _, _ in
            handler()
        }
        _ = AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            DispatchQueue.global(qos: .utility),
            block
        )
        return block
    }

    private static func removeDefaultOutputDeviceListener(_ block: AudioObjectPropertyListenerBlock?) {
        guard let block else { return }
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        _ = AudioObjectRemovePropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            DispatchQueue.global(qos: .utility),
            block
        )
    }

    private static func lookupCoreAudioID(uid: String) -> AudioDeviceID? {
        var propAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfUID: CFString = uid as CFString
        var devID = AudioDeviceID(0)
        var outSize = UInt32(MemoryLayout<AudioDeviceID>.size)
        let status = withUnsafeMutablePointer(to: &cfUID) { uidPtr in
            AudioObjectGetPropertyData(
                AudioObjectID(kAudioObjectSystemObject),
                &propAddr,
                UInt32(MemoryLayout<CFString>.size),
                uidPtr,
                &outSize,
                &devID
            )
        }
        return (status == noErr && devID != 0) ? devID : nil
    }
}
