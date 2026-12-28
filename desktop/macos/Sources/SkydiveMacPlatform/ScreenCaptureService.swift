import AppKit
import CoreGraphics
import CoreMedia
import CSkydiveMediaTransport
import Foundation
import ScreenCaptureKit
import SkydiveCore

/// High-speed ScreenCaptureKit service backed by C++20 `SkydiveCppVideoGateHandle` (96x60 Luma ChangeGate + vImage downscale + JPEG).
/// Excludes `SkydiveNeo`'s own windows so the model always sees the clean underlying desktop 1:1 with mouse/keyboard focus.
public final class ScreenCaptureService: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private let captureQueue = DispatchQueue(label: "ai.skydiveneo.screencapture", qos: .userInteractive)
    private let videoGate: SkydiveCppVideoGateHandle
    private var stream: SCStream?
    private var config: HyperparameterConfig
    private var latestFrame: EncodedVideoFrame?
    private var currentDisplay = DisplayGeometry()
    private var isRunning = false
    private var lastRealCaptureMono: TimeInterval = 0

    public var onFrameCaptured: ((EncodedVideoFrame) -> Void)?
    public var onSystemAudioBuffer: ((CMSampleBuffer) -> Void)?

    public var isStreamRunning: Bool {
        lock.withLock { isRunning }
    }

    public var hasCapturedRealFrame: Bool {
        lock.withLock {
            guard let f = latestFrame else { return false }
            return !f.frameId.hasPrefix("f_fallback_")
        }
    }

    public init(config: HyperparameterConfig) {
        self.config = config
        self.videoGate = skydive_video_gate_create(config.changeGateThreshold, config.heartbeatSeconds)
        super.init()
        refreshMainDisplayGeometry()
    }

    deinit {
        stop()
        skydive_video_gate_destroy(videoGate)
    }

    public static var hasScreenCapturePermission: Bool {
        CGPreflightScreenCaptureAccess()
    }

    @discardableResult
    public static func requestScreenCapturePermission() -> Bool {
        CGRequestScreenCaptureAccess()
    }

    public func updateConfig(_ newConfig: HyperparameterConfig) {
        lock.lock()
        let prevEdge = self.config.effectiveMaxEdge(for: self.currentDisplay)
        let nextEdge = newConfig.effectiveMaxEdge(for: self.currentDisplay)
        let streamCfgChanged = (self.config.captureSystemAudio != newConfig.captureSystemAudio)
            || (self.config.resolutionMode != newConfig.resolutionMode)
            || (prevEdge != nextEdge)
        let wasRunning = self.isRunning
        self.config = newConfig
        if streamCfgChanged {
            self.latestFrame = nil
        }
        lock.unlock()

        skydive_video_gate_configure(videoGate, newConfig.changeGateThreshold, newConfig.heartbeatSeconds)
        if streamCfgChanged && wasRunning {
            Task {
                self.stop()
                try? await self.start()
            }
        }
    }

    public var displayGeometry: DisplayGeometry {
        lock.lock()
        defer { lock.unlock() }
        return currentDisplay
    }

    @discardableResult
    public func refreshMainDisplayGeometry() -> DisplayGeometry {
        let mainID = CGMainDisplayID()
        let bounds = CGDisplayBounds(mainID)
        let wPt = Double(max(1, bounds.width))
        let hPt = Double(max(1, bounds.height))
        let scale: Double
        if let mode = CGDisplayCopyDisplayMode(mainID), mode.pixelWidth > 0, bounds.width > 0 {
            scale = max(1.0, Double(mode.pixelWidth) / wPt)
        } else if Thread.isMainThread {
            scale = Double(NSScreen.main?.backingScaleFactor ?? 1.0)
        } else {
            scale = 1.0
        }
        let geom = DisplayGeometry(
            displayID: mainID,
            originXPt: Double(bounds.origin.x),
            originYPt: Double(bounds.origin.y),
            widthPt: wPt,
            heightPt: hPt,
            scaleFactor: scale
        )
        lock.lock()
        currentDisplay = geom
        lock.unlock()
        return geom
    }

    public func start() async throws {
        let (alreadyRunning, cfg) = lock.withLock { (isRunning, config) }
        if alreadyRunning { return }

        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        guard let scDisplay = content.displays.first else {
            throw NSError(domain: "SkydiveNeoCapture", code: 1, userInfo: [NSLocalizedDescriptionKey: "未检测到显示器"])
        }

        let modeScale: Double? = CGDisplayCopyDisplayMode(scDisplay.displayID).flatMap { m in
            (m.pixelWidth > 0 && scDisplay.width > 0) ? max(1.0, Double(m.pixelWidth) / Double(scDisplay.width)) : nil
        }
        let scale: Double
        if let modeScale {
            scale = modeScale
        } else {
            scale = await MainActor.run { Double(NSScreen.main?.backingScaleFactor ?? 1.0) }
        }
        let disp = DisplayGeometry(
            displayID: scDisplay.displayID,
            originXPt: Double(scDisplay.frame.origin.x),
            originYPt: Double(scDisplay.frame.origin.y),
            widthPt: Double(scDisplay.width),
            heightPt: Double(scDisplay.height),
            scaleFactor: scale
        )

        let myPID = ProcessInfo.processInfo.processIdentifier
        let excludedApps = content.applications.filter { app in
            app.processID == myPID
                || app.bundleIdentifier == "ai.skydiveneo.app"
                || app.bundleIdentifier == "ai.skydiveneo.desktop"
        }
        let filter: SCContentFilter
        if !excludedApps.isEmpty {
            filter = SCContentFilter(display: scDisplay, excludingApplications: excludedApps, exceptingWindows: [])
        } else {
            let excludedWins = content.windows.filter { win in
                guard let app = win.owningApplication else { return false }
                return app.processID == myPID || app.bundleIdentifier == "ai.skydiveneo.desktop"
            }
            filter = SCContentFilter(display: scDisplay, excludingWindows: excludedWins)
        }

        let scCfg = SCStreamConfiguration()
        let targetSz = cfg.targetTransmittedSize(for: disp)
        scCfg.width = targetSz.width
        scCfg.height = targetSz.height
        scCfg.pixelFormat = kCVPixelFormatType_32BGRA
        scCfg.minimumFrameInterval = CMTime(value: 1, timescale: 12) // 12 FPS low-latency feed into C++ ChangeGate
        scCfg.showsCursor = true
        scCfg.queueDepth = 3

        scCfg.capturesAudio = cfg.captureSystemAudio
        scCfg.excludesCurrentProcessAudio = true
        if cfg.captureSystemAudio {
            scCfg.sampleRate = 16000
            scCfg.channelCount = 1
        }

        let s = SCStream(filter: filter, configuration: scCfg, delegate: self)
        try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: captureQueue)
        if cfg.captureSystemAudio {
            try s.addStreamOutput(self, type: .audio, sampleHandlerQueue: captureQueue)
        }
        try await s.startCapture()

        lock.withLock {
            self.currentDisplay = disp
            self.stream = s
            self.isRunning = true
        }
    }

    public func stop() {
        lock.lock()
        let s = stream
        stream = nil
        isRunning = false
        lock.unlock()
        if let s {
            Task { try? await s.stopCapture() }
        }
    }

    /// Returns the freshest `EncodedVideoFrame` immediately (or captures a one-shot frame via ScreenCaptureKit).
    public func grabLatestFrame(forceFresh: Bool = false) async -> EncodedVideoFrame {
        let (quickReturn, existing, cfg, disp) = lock.withLock { () -> (EncodedVideoFrame?, EncodedVideoFrame?, HyperparameterConfig, DisplayGeometry) in
            if !forceFresh, let f = latestFrame, !f.frameId.hasPrefix("f_fallback_") {
                return (f, f, config, currentDisplay)
            }
            return (nil, latestFrame, config, currentDisplay)
        }
        if let quickReturn { return quickReturn }

        if let existing, !existing.frameId.hasPrefix("f_fallback_"),
           (ProcessInfo.processInfo.systemUptime - existing.timestamp) < 0.12 {
            return existing
        }

        // Always attempt live ScreenCaptureKit one-shot capture (do not gate solely on cached CGPreflightScreenCaptureAccess,
        // and exclude the entire SkydiveNeo application so floating UI & bubbles never appear in screenshots!).
        if let content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false),
           let scDisplay = content.displays.first {
            let myPID = ProcessInfo.processInfo.processIdentifier
            let excludedApps = content.applications.filter { app in
                app.processID == myPID
                    || app.bundleIdentifier == "ai.skydiveneo.app"
                    || app.bundleIdentifier == "ai.skydiveneo.desktop"
            }
            let filter: SCContentFilter
            if !excludedApps.isEmpty {
                filter = SCContentFilter(display: scDisplay, excludingApplications: excludedApps, exceptingWindows: [])
            } else {
                let excludedWins = content.windows.filter { $0.owningApplication?.processID == myPID }
                filter = SCContentFilter(display: scDisplay, excludingWindows: excludedWins)
            }
            let freshDisp = refreshMainDisplayGeometry()
            let scCfg = SCStreamConfiguration()
            let targetSz = cfg.targetTransmittedSize(for: freshDisp)
            scCfg.width = targetSz.width
            scCfg.height = targetSz.height
            scCfg.pixelFormat = kCVPixelFormatType_32BGRA
            scCfg.showsCursor = true
            scCfg.capturesAudio = false

            if let cgImg = try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: scCfg),
               let encoded = encodeCGImageThroughCppGate(cgImg, display: freshDisp, config: cfg, forceKeep: true) {
                lock.withLock {
                    latestFrame = encoded
                    lastRealCaptureMono = encoded.timestamp
                }
                if !isStreamRunning {
                    Task { try? await self.start() }
                }
                return encoded
            }
        }

        if let existing, !existing.frameId.hasPrefix("f_fallback_") {
            return existing
        }
        return makeFallbackBlankFrame(display: disp, config: cfg)
    }

    // MARK: - SCStreamOutput

    public func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of outputType: SCStreamOutputType) {
        guard CMSampleBufferDataIsReady(sampleBuffer) else { return }
        switch outputType {
        case .screen:
            guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return }

            let w = CVPixelBufferGetWidth(pb)
            let h = CVPixelBufferGetHeight(pb)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let now = ProcessInfo.processInfo.systemUptime

            lock.lock()
            let cfg = config
            let disp = currentDisplay
            let force = (latestFrame == nil) ? 1 : 0
            lock.unlock()

            let effEdge = cfg.effectiveMaxEdge(for: disp)
            var out = SkydiveEncodedFrame()
            let rc = skydive_video_gate_process_bgra(
                videoGate,
                base.assumingMemoryBound(to: UInt8.self),
                Int32(w),
                Int32(h),
                Int32(bpr),
                Int32(effEdge),
                Int32(cfg.jpegQuality),
                now,
                Int32(force),
                &out
            )
            defer { skydive_encoded_frame_free(&out) }
            guard rc == 0, out.kept != 0, let ptr = out.jpeg_bytes, out.jpeg_len > 0 else { return }

            let fid = withUnsafePointer(to: &out.frame_id) {
                $0.withMemoryRebound(to: CChar.self, capacity: 48) { String(cString: $0) }
            }
            let bbox = [
                Int(out.changed_bbox.0),
                Int(out.changed_bbox.1),
                Int(out.changed_bbox.2),
                Int(out.changed_bbox.3),
            ]
            let frame = EncodedVideoFrame(
                frameId: fid,
                seq: out.seq,
                width: Int(out.width),
                height: Int(out.height),
                timestamp: now,
                diffScore: out.diff_score,
                changed: out.changed != 0,
                changedBBox: bbox,
                encodeMs: out.encode_ms,
                jpegData: Data(bytes: ptr, count: out.jpeg_len),
                display: disp
            )
            lock.lock()
            latestFrame = frame
            lock.unlock()
            onFrameCaptured?(frame)

        case .audio:
            let allowSystemAudio = lock.withLock { config.captureSystemAudio }
            if allowSystemAudio {
                onSystemAudioBuffer?(sampleBuffer)
            }

        default:
            break
        }
    }

    // MARK: - Helpers

    private func encodeCGImageThroughCppGate(
        _ cgImage: CGImage,
        display: DisplayGeometry,
        config: HyperparameterConfig,
        forceKeep: Bool
    ) -> EncodedVideoFrame? {
        let w = cgImage.width
        let h = cgImage.height
        let bpr = w * 4
        var bgra = [UInt8](repeating: 0, count: bpr * h)
        let cs = CGColorSpaceCreateDeviceRGB()
        let bmpInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: &bgra,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: bpr,
            space: cs,
            bitmapInfo: bmpInfo
        ) else { return nil }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))

        let effEdge = config.effectiveMaxEdge(for: display)
        let now = ProcessInfo.processInfo.systemUptime
        var out = SkydiveEncodedFrame()
        let rc = skydive_video_gate_process_bgra(
            videoGate,
            &bgra,
            Int32(w),
            Int32(h),
            Int32(bpr),
            Int32(effEdge),
            Int32(config.jpegQuality),
            now,
            forceKeep ? 1 : 0,
            &out
        )
        defer { skydive_encoded_frame_free(&out) }
        guard rc == 0, out.kept != 0, let ptr = out.jpeg_bytes, out.jpeg_len > 0 else { return nil }
        let fid = withUnsafePointer(to: &out.frame_id) {
            $0.withMemoryRebound(to: CChar.self, capacity: 48) { String(cString: $0) }
        }
        return EncodedVideoFrame(
            frameId: fid,
            seq: out.seq,
            width: Int(out.width),
            height: Int(out.height),
            timestamp: now,
            diffScore: out.diff_score,
            changed: out.changed != 0,
            encodeMs: out.encode_ms,
            jpegData: Data(bytes: ptr, count: out.jpeg_len),
            display: display
        )
    }

    private func makeFallbackBlankFrame(display: DisplayGeometry, config: HyperparameterConfig) -> EncodedVideoFrame {
        let w = 1280, h = 720
        var bgra = [UInt8](repeating: 24, count: w * h * 4)
        for i in stride(from: 3, to: bgra.count, by: 4) {
            bgra[i] = 255
        }
        var out = SkydiveEncodedFrame()
        let now = ProcessInfo.processInfo.systemUptime
        _ = skydive_video_gate_process_bgra(videoGate, &bgra, Int32(w), Int32(h), Int32(w * 4), Int32(config.maxEdge), Int32(config.jpegQuality), now, 1, &out)
        defer { skydive_encoded_frame_free(&out) }
        let jpg = (out.jpeg_bytes != nil && out.jpeg_len > 0) ? Data(bytes: out.jpeg_bytes!, count: out.jpeg_len) : Data()
        return EncodedVideoFrame(
            frameId: "f_fallback_\(Int(now * 1000))",
            seq: out.seq,
            width: w,
            height: h,
            timestamp: now,
            diffScore: 0,
            changed: false,
            jpegData: jpg,
            display: display
        )
    }
}
