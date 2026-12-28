import CSkydiveMediaTransport
import Foundation

public struct EncodedVideoFrame: Sendable {
    public let frameId: String
    public let seq: UInt32
    public let width: Int
    public let height: Int
    public let timestamp: TimeInterval
    public let diffScore: Double
    public let changed: Bool
    public let changedBBox: [Int]
    public let encodeMs: Double
    public let jpegData: Data
    public let display: DisplayGeometry

    public init(
        frameId: String,
        seq: UInt32,
        width: Int,
        height: Int,
        timestamp: TimeInterval,
        diffScore: Double,
        changed: Bool,
        changedBBox: [Int] = [0, 0, 0, 0],
        encodeMs: Double = 0,
        jpegData: Data,
        display: DisplayGeometry
    ) {
        self.frameId = frameId
        self.seq = seq
        self.width = width
        self.height = height
        self.timestamp = timestamp
        self.diffScore = diffScore
        self.changed = changed
        self.changedBBox = changedBBox
        self.encodeMs = encodeMs
        self.jpegData = jpegData
        self.display = display
    }

    /// Fast C++ lookup-table base64 encoding (~2.5 GB/s, avoids Foundation extra copies).
    public func fastBase64String() -> String {
        return CppMediaBridge.base64Encode(jpegData)
    }

    public var mapper: ScreenCoordinateMapper {
        ScreenCoordinateMapper(shotWidth: width, shotHeight: height, display: display)
    }
}

public struct AudioUtterancePacket: Sendable {
    public let streamId: String
    public let pcm16Data: Data
    public let speechStartMono: TimeInterval
    public let speechEndMono: TimeInterval
    public let vadDetectEndMono: TimeInterval
    public let isBargeIn: Bool
    public let userTurnIndex: Int
    public let wasPostDoneFollowup: Bool
    public let transcriptHint: String
    public let waveformBars: [Float]

    public init(
        streamId: String = "utt_\(UUID().uuidString.prefix(8).lowercased())",
        pcm16Data: Data,
        speechStartMono: TimeInterval,
        speechEndMono: TimeInterval,
        vadDetectEndMono: TimeInterval,
        isBargeIn: Bool = false,
        userTurnIndex: Int = 1,
        wasPostDoneFollowup: Bool = false,
        transcriptHint: String = "",
        waveformBars: [Float] = []
    ) {
        self.streamId = streamId
        self.pcm16Data = pcm16Data
        self.speechStartMono = speechStartMono
        self.speechEndMono = speechEndMono
        self.vadDetectEndMono = vadDetectEndMono
        self.isBargeIn = isBargeIn
        self.userTurnIndex = userTurnIndex
        self.wasPostDoneFollowup = wasPostDoneFollowup
        self.transcriptHint = transcriptHint
        self.waveformBars = waveformBars
    }

    public var durationSeconds: Double {
        Double(pcm16Data.count) / 2.0 / 16000.0
    }
}

public struct VADTelemetrySnapshot: Equatable, Sendable {
    public var vadActive: Bool = false
    public var isFrameVoiced: Bool = false
    public var usingNeuralSilero: Bool = false
    public var asrAvailable: Bool = false
    public var asrStreaming: Bool = false
    public var asrText: String = ""
    public var micDb: Double = -60.0
    public var sysDb: Double = -60.0
    public var vadProb: Double = 0.0
    public var effectiveGain: Double = 2.8
    public var waveBars: [Float] = Array(repeating: 0.03, count: 56)
    public var waveGated: [Int] = Array(repeating: 0, count: 56)
    public var lastUtteranceBars: [Float] = []
    public var lastUtteranceDurationSec: Double = 0.0

    public init() {}
}

public enum CppMediaBridge {
    public static func base64Encode(_ data: Data) -> String {
        guard !data.isEmpty else { return "" }
        return data.withUnsafeBytes { rawBuf -> String in
            guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return "" }
            var outPtr: UnsafeMutablePointer<CChar>?
            var outLen: Int = 0
            let rc = skydive_base64_encode_alloc(base, data.count, &outPtr, &outLen)
            guard rc == 0, let ptr = outPtr else { return data.base64EncodedString() }
            defer { skydive_buffer_free(ptr) }
            return String(cString: ptr)
        }
    }

    /// Write 16kHz mono 16-bit little-endian WAV header + PCM16 payload.
    public static func makeWAV16kMonoData(fromPCM16 pcm16: Data) -> Data {
        var wav = Data(capacity: 44 + pcm16.count)
        let dataSize = UInt32(pcm16.count)
        let riffSize = UInt32(36) &+ dataSize
        let sampleRate: UInt32 = 16000
        let byteRate: UInt32 = sampleRate * 2
        let blockAlign: UInt16 = 2
        let bitsPerSample: UInt16 = 16
        let audioFormat: UInt16 = 1
        let numChannels: UInt16 = 1

        func appendU32LE(_ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { wav.append(contentsOf: $0) }
        }
        func appendU16LE(_ v: UInt16) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { wav.append(contentsOf: $0) }
        }

        wav.append("RIFF".data(using: .ascii)!)
        appendU32LE(riffSize)
        wav.append("WAVE".data(using: .ascii)!)
        wav.append("fmt ".data(using: .ascii)!)
        appendU32LE(16)
        appendU16LE(audioFormat)
        appendU16LE(numChannels)
        appendU32LE(sampleRate)
        appendU32LE(byteRate)
        appendU16LE(blockAlign)
        appendU16LE(bitsPerSample)
        wav.append("data".data(using: .ascii)!)
        appendU32LE(dataSize)
        wav.append(pcm16)
        return wav
    }
}
