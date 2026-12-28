import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import SkydiveCore

/// Native macOS CGEvent executor tagged with `SkydiveInputTag.value` (`0x534B4E45`),
/// supporting `Drive` (real mouse/keyboard), `Guide` (screen ink annotations only), and `Dry-Run`,
/// with `< 20ms` mid-trajectory voice barge-in & `Esc × 2` kill-switch preemption.
public final class MacOSActionExecutor: @unchecked Sendable {
    private let eventSource: CGEventSource?
    private let lock = NSLock()
    private var heldButton: MouseButtonKind? = nil
    private var heldKeys: Set<CGKeyCode> = []
    private static let synthEscLock = NSLock()
    private static var _lastSyntheticEscapeMono: TimeInterval = -10.0

    public static var lastSyntheticEscapeMono: TimeInterval {
        synthEscLock.lock()
        defer { synthEscLock.unlock() }
        return _lastSyntheticEscapeMono
    }

    public var shouldAbortImmediately: () -> Bool = { false }
    public var onPointerMotion: ((CGPoint, Bool) -> Void)?
    public var onGuideAnnotation: ((DesktopActionCommand, ScreenCoordinateMapper) -> Void)?
    public var onSetSyntheticInputPassThrough: ((Bool) -> Void)?

    public init() {
        let src = CGEventSource(stateID: .hidSystemState)
        src?.userData = SkydiveInputTag.value
        src?.localEventsSuppressionInterval = 0
        self.eventSource = src
    }

    public static var hasAccessibilityPermission: Bool {
        AXIsProcessTrusted()
    }

    public static func promptAccessibilityPermission() {
        let opts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(opts)
    }

    public static func frontmostBundleId() -> String {
        if Thread.isMainThread {
            return NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
        }
        var bid = ""
        DispatchQueue.main.sync {
            bid = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
        }
        return bid
    }

    public func releaseAllHeldState() {
        lock.lock()
        let btn = heldButton
        heldButton = nil
        let keys = Array(heldKeys)
        heldKeys.removeAll()
        lock.unlock()
        if let btn {
            let cur = CGEvent(source: nil)?.location ?? .zero
            postMouse(type: mouseUpType(btn), button: cgButton(btn), point: cur, clickCount: 1)
        }
        for code in keys {
            postKey(code: code, down: false, flags: [])
        }
    }

    public func execute(
        commands: [DesktopActionCommand],
        frame: EncodedVideoFrame,
        mode: AgentExecutionMode
    ) async -> [String] {
        guard !commands.isEmpty else { return [] }
        let mapper = frame.mapper
        var results: [String] = []

        if mode == .drive {
            await MainActor.run { [onSetSyntheticInputPassThrough] in
                onSetSyntheticInputPassThrough?(true)
            }
        }
        defer {
            if mode == .drive {
                Task { @MainActor [onSetSyntheticInputPassThrough] in
                    onSetSyntheticInputPassThrough?(false)
                }
            }
        }

        for cmd in commands {
            if shouldAbortImmediately() {
                releaseAllHeldState()
                results.append("\(cmd.summaryDSL) -> interrupted")
                break
            }

            let safety = SafetyGate.inspect(cmd)
            if !safety.allowed {
                results.append("\(cmd.summaryDSL) -> blocked(\(safety.riskyReason ?? "safety"))")
                continue
            }

            switch mode {
            case .dryRun:
                if let (nx, ny) = cmd.targetNormalizedPoint {
                    let pt = mapper.normalized1000ToQuartzPoint(nx: nx, ny: ny)
                    onPointerMotion?(pt, false)
                }
                results.append("\(cmd.summaryDSL) -> dry_run")

            case .guide:
                onGuideAnnotation?(cmd, mapper)
                if let (nx, ny) = cmd.targetNormalizedPoint {
                    let pt = mapper.normalized1000ToQuartzPoint(nx: nx, ny: ny)
                    onPointerMotion?(pt, true)
                }
                results.append("\(cmd.summaryDSL) -> guide_ink")

            case .drive:
                let status = await executeSingleDriveCommand(cmd, mapper: mapper)
                results.append("\(cmd.summaryDSL) -> \(status)")
            }
        }
        return results
    }

    // MARK: - Drive Execution

    private func executeSingleDriveCommand(
        _ cmd: DesktopActionCommand,
        mapper: ScreenCoordinateMapper
    ) async -> String {
        switch cmd {
        case let .click(nx, ny, button, count):
            let pt = mapper.normalized1000ToQuartzPoint(nx: nx, ny: ny)
            postMouse(type: .mouseMoved, button: .left, point: pt, clickCount: 0)
            onPointerMotion?(pt, true)
            try? await Task.sleep(nanoseconds: 14_000_000)
            for c in 1...max(1, count) {
                if shouldAbortImmediately() { return "interrupted" }
                postMouse(type: mouseDownType(button), button: cgButton(button), point: pt, clickCount: c)
                try? await Task.sleep(nanoseconds: 18_000_000)
                postMouse(type: mouseUpType(button), button: cgButton(button), point: pt, clickCount: c)
                if c < count {
                    try? await Task.sleep(nanoseconds: 25_000_000)
                }
            }
            return "ok"

        case let .move(nx, ny):
            let pt = mapper.normalized1000ToQuartzPoint(nx: nx, ny: ny)
            let cur = CGEvent(source: nil)?.location ?? pt
            let totDx = Double(pt.x - cur.x)
            let totDy = Double(pt.y - cur.y)
            let dist = hypot(totDx, totDy)
            let activeBtn = lock.withLock { heldButton }
            let evType: CGEventType = activeBtn.map { mouseDragType($0) } ?? .mouseMoved
            let cgBtn: CGMouseButton = activeBtn.map { cgButton($0) } ?? .left
            if dist > 4.0 {
                let nSub = max(6, min(36, Int((dist / 8.0).rounded())))
                var sentIx: Int64 = 0
                var sentIy: Int64 = 0
                for i in 1...nSub {
                    if shouldAbortImmediately() { return "interrupted" }
                    let frac = Double(i) / Double(nSub)
                    let wantIx = Int64((totDx * frac).rounded())
                    let wantIy = Int64((totDy * frac).rounded())
                    let stepIx = wantIx - sentIx
                    let stepIy = wantIy - sentIy
                    sentIx = wantIx
                    sentIy = wantIy
                    let subPt = CGPoint(x: Double(cur.x) + totDx * frac, y: Double(cur.y) + totDy * frac)
                    postMouseWithDelta(type: evType, button: cgBtn, point: subPt, dx: stepIx, dy: stepIy, clickCount: 0)
                    onPointerMotion?(subPt, false)
                    if i < nSub {
                        try? await Task.sleep(nanoseconds: 4_000_000)
                    }
                }
            } else {
                postMouseWithDelta(
                    type: evType,
                    button: cgBtn,
                    point: pt,
                    dx: Int64(totDx.rounded()),
                    dy: Int64(totDy.rounded()),
                    clickCount: 0
                )
                onPointerMotion?(pt, false)
            }
            return "ok"

        case let .movePath(waypointsNorm):
            let qPts = waypointsNorm.compactMap { pair -> CGPoint? in
                guard pair.count >= 2 else { return nil }
                return mapper.normalized1000ToQuartzPoint(nx: pair[0], ny: pair[1])
            }
            let dense = CurveResampler.resampleQuartzWaypoints(qPts, stepPt: 6.5)
            let activeBtn = lock.withLock { heldButton }
            let evType: CGEventType = activeBtn.map { mouseDragType($0) } ?? .mouseMoved
            let cgBtn: CGMouseButton = activeBtn.map { cgButton($0) } ?? .left
            var prev = CGEvent(source: nil)?.location ?? (dense.first ?? .zero)
            for pt in dense {
                if shouldAbortImmediately() { return "interrupted" }
                let dx = Int64((pt.x - prev.x).rounded())
                let dy = Int64((pt.y - prev.y).rounded())
                postMouseWithDelta(type: evType, button: cgBtn, point: pt, dx: dx, dy: dy, clickCount: 0)
                onPointerMotion?(pt, false)
                prev = pt
                try? await Task.sleep(nanoseconds: 5_000_000)
            }
            return "ok"

        case let .relativeMove(dx, dy):
            // 1) Map [-1000..1000] normalized delta to display points.
            // 2) Sub-step in 4ms increments AND explicitly populate `mouseEventDeltaX` / `mouseEventDeltaY`
            //    so HTML5 Pointer Lock (`MouseEvent.movementX/Y` in WebGL/3D games like Bloxd.io) rotates smoothly!
            let totDx = dx * mapper.display.widthPt / 1000.0
            let totDy = dy * mapper.display.heightPt / 1000.0
            let cur = CGEvent(source: nil)?.location ?? CGPoint(
                x: mapper.display.originXPt + mapper.display.widthPt * 0.5,
                y: mapper.display.originYPt + mapper.display.heightPt * 0.5
            )
            let dist = hypot(totDx, totDy)
            let nSub = dist > 4.0 ? max(1, min(36, Int((dist / 10.0).rounded()))) : 1
            let activeBtn = lock.withLock { heldButton }
            let evType: CGEventType = activeBtn.map { mouseDragType($0) } ?? .mouseMoved
            let cgBtn: CGMouseButton = activeBtn.map { cgButton($0) } ?? .left
            let minX = mapper.display.originXPt + 2.0
            let maxX = max(minX, mapper.display.originXPt + mapper.display.widthPt - 2.0)
            let minY = mapper.display.originYPt + 2.0
            let maxY = max(minY, mapper.display.originYPt + mapper.display.heightPt - 2.0)
            var sentIx: Int64 = 0
            var sentIy: Int64 = 0
            var lastPt = cur
            for i in 1...nSub {
                if shouldAbortImmediately() { return "interrupted" }
                let frac = Double(i) / Double(nSub)
                let wantIx = Int64((totDx * frac).rounded())
                let wantIy = Int64((totDy * frac).rounded())
                let stepIx = wantIx - sentIx
                let stepIy = wantIy - sentIy
                sentIx = wantIx
                sentIy = wantIy
                let cx = min(maxX, max(minX, Double(cur.x) + totDx * frac))
                let cy = min(maxY, max(minY, Double(cur.y) + totDy * frac))
                let subPt = CGPoint(x: cx, y: cy)
                postMouseWithDelta(type: evType, button: cgBtn, point: subPt, dx: stepIx, dy: stepIy, clickCount: 0)
                onPointerMotion?(subPt, false)
                lastPt = subPt
                if i < nSub {
                    try? await Task.sleep(nanoseconds: 4_000_000)
                }
            }
            onPointerMotion?(lastPt, false)
            return "ok"

        case let .drag(startNorm, endNorm, waypointsNorm):
            let cur = CGEvent(source: nil)?.location ?? .zero
            let startPt: CGPoint
            if let s = startNorm, s.count >= 2 {
                startPt = mapper.normalized1000ToQuartzPoint(nx: s[0], ny: s[1])
            } else {
                startPt = cur
            }
            let endPt = mapper.normalized1000ToQuartzPoint(nx: endNorm[0], ny: endNorm[1])
            let rawPath: [CGPoint]
            if let wps = waypointsNorm, wps.count >= 2 {
                rawPath = wps.compactMap { $0.count >= 2 ? mapper.normalized1000ToQuartzPoint(nx: $0[0], ny: $0[1]) : nil }
            } else {
                rawPath = [startPt, endPt]
            }
            let dense = CurveResampler.resampleQuartzWaypoints(rawPath, stepPt: 5.5)
            guard let first = dense.first, let last = dense.last else { return "noop" }

            postMouse(type: .mouseMoved, button: .left, point: first, clickCount: 0)
            try? await Task.sleep(nanoseconds: 18_000_000)
            lock.withLock { heldButton = .left }
            postMouse(type: .leftMouseDown, button: .left, point: first, clickCount: 1)
            onPointerMotion?(first, true)
            try? await Task.sleep(nanoseconds: 25_000_000)

            var prev = first
            for pt in dense.dropFirst() {
                if shouldAbortImmediately() {
                    releaseAllHeldState()
                    return "interrupted"
                }
                postMouseDrag(point: pt, prevPoint: prev)
                onPointerMotion?(pt, false)
                prev = pt
                try? await Task.sleep(nanoseconds: 6_500_000)
            }
            try? await Task.sleep(nanoseconds: 16_000_000)
            postMouse(type: .leftMouseUp, button: .left, point: last, clickCount: 1)
            lock.withLock { heldButton = nil }
            return "ok"

        case let .mouseDown(nx, ny, button):
            let pt = (nx != nil && ny != nil)
                ? mapper.normalized1000ToQuartzPoint(nx: nx!, ny: ny!)
                : (CGEvent(source: nil)?.location ?? .zero)
            lock.withLock { heldButton = button }
            postMouse(type: mouseDownType(button), button: cgButton(button), point: pt, clickCount: 1)
            onPointerMotion?(pt, true)
            return "ok"

        case let .mouseUp(nx, ny, button):
            let pt = (nx != nil && ny != nil)
                ? mapper.normalized1000ToQuartzPoint(nx: nx!, ny: ny!)
                : (CGEvent(source: nil)?.location ?? .zero)
            postMouse(type: mouseUpType(button), button: cgButton(button), point: pt, clickCount: 1)
            lock.withLock { heldButton = nil }
            return "ok"

        case let .typeText(text, useClipboardPaste):
            if useClipboardPaste {
                await MainActor.run {
                    let pb = NSPasteboard.general
                    pb.clearContents()
                    pb.setString(text, forType: .string)
                }
                try? await Task.sleep(nanoseconds: 15_000_000)
                postKeyCombo(["cmd", "v"])
                try? await Task.sleep(nanoseconds: 25_000_000)
            } else {
                // Chunk UTF-16 by 16 code units per event so macOS Cocoa / Electron apps receive clean CJK & ASCII
                let utf16 = Array(text.utf16)
                var idx = 0
                while idx < utf16.count {
                    if shouldAbortImmediately() { return "interrupted" }
                    let end = min(utf16.count, idx + 16)
                    let slice = Array(utf16[idx..<end])
                    postUnicodeSlice(slice)
                    idx = end
                    try? await Task.sleep(nanoseconds: 6_000_000)
                }
            }
            return "ok"

        case let .keyCombo(keys):
            postKeyCombo(keys)
            return "ok"

        case let .keyDown(key):
            if let code = Self.virtualKeyCode(for: key) {
                lock.withLock { _ = heldKeys.insert(code) }
                postKey(code: code, down: true, flags: Self.modifierFlag(for: key))
            }
            return "ok"

        case let .keyUp(key):
            if let code = Self.virtualKeyCode(for: key) {
                lock.withLock { _ = heldKeys.remove(code) }
                postKey(code: code, down: false, flags: [])
            }
            return "ok"

        case let .scroll(nx, ny, dxPixels, dyPixels):
            let pt = mapper.normalized1000ToQuartzPoint(nx: nx, ny: ny)
            postMouse(type: .mouseMoved, button: .left, point: pt, clickCount: 0)
            onPointerMotion?(pt, false)
            // OpenSkydive convention: positive dyPixels = scroll down -> Quartz negative wheel1
            let wheelY = Int32(-dyPixels / 12)
            let wheelX = Int32(-dxPixels / 12)
            if let ev = CGEvent(
                scrollWheelEvent2Source: eventSource,
                units: .pixel,
                wheelCount: 2,
                wheel1: wheelY == 0 && dyPixels != 0 ? (dyPixels > 0 ? -15 : 15) : wheelY * 12,
                wheel2: wheelX * 12,
                wheel3: 0
            ) {
                ev.location = pt
                stampAndPost(ev)
            }
            return "ok"

        case let .wait(ms):
            var waited = 0
            while waited < ms {
                if shouldAbortImmediately() { return "interrupted" }
                let step = min(20, ms - waited)
                try? await Task.sleep(nanoseconds: UInt64(step) * 1_000_000)
                waited += step
            }
            return "ok"

        case .screenshot:
            return "ok"
        }
    }

    // MARK: - Low-level Tagged CGEvent Posting

    private func stampAndPost(_ event: CGEvent) {
        event.setIntegerValueField(.eventSourceUserData, value: SkydiveInputTag.value)
        event.post(tap: .cghidEventTap)
    }

    private func postMouse(type: CGEventType, button: CGMouseButton, point: CGPoint, clickCount: Int) {
        postMouseWithDelta(type: type, button: button, point: point, dx: 0, dy: 0, clickCount: clickCount)
    }

    private func postMouseWithDelta(
        type: CGEventType,
        button: CGMouseButton,
        point: CGPoint,
        dx: Int64,
        dy: Int64,
        clickCount: Int
    ) {
        guard let ev = CGEvent(mouseEventSource: eventSource, mouseType: type, mouseCursorPosition: point, mouseButton: button) else { return }
        ev.setIntegerValueField(.mouseEventDeltaX, value: dx)
        ev.setIntegerValueField(.mouseEventDeltaY, value: dy)
        if clickCount > 0 {
            ev.setIntegerValueField(.mouseEventClickState, value: Int64(clickCount))
        }
        stampAndPost(ev)
    }

    private func postMouseDrag(point: CGPoint, prevPoint: CGPoint) {
        guard let ev = CGEvent(mouseEventSource: eventSource, mouseType: .leftMouseDragged, mouseCursorPosition: point, mouseButton: .left) else { return }
        ev.setIntegerValueField(.mouseEventDeltaX, value: Int64((point.x - prevPoint.x).rounded()))
        ev.setIntegerValueField(.mouseEventDeltaY, value: Int64((point.y - prevPoint.y).rounded()))
        stampAndPost(ev)
    }

    private func postUnicodeSlice(_ units: [UniChar]) {
        for down in [true, false] {
            guard let ev = CGEvent(keyboardEventSource: eventSource, virtualKey: 0, keyDown: down) else { continue }
            units.withUnsafeBufferPointer { buf in
                ev.keyboardSetUnicodeString(stringLength: buf.count, unicodeString: buf.baseAddress)
            }
            stampAndPost(ev)
        }
    }

    private func postKey(code: CGKeyCode, down: Bool, flags: CGEventFlags) {
        if code == 53 {
            Self.synthEscLock.lock()
            Self._lastSyntheticEscapeMono = ProcessInfo.processInfo.systemUptime
            Self.synthEscLock.unlock()
        }
        guard let ev = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: down) else { return }
        ev.flags = flags
        stampAndPost(ev)
    }

    private func postKeyCombo(_ keys: [String]) {
        var modPairs: [(code: CGKeyCode, flag: CGEventFlags)] = []
        var nonModifiers: [CGKeyCode] = []
        var combinedFlags: CGEventFlags = []

        for raw in keys {
            let k = raw.lowercased()
            let mod = Self.modifierFlag(for: k)
            if !mod.isEmpty {
                combinedFlags.insert(mod)
                if let mCode = Self.virtualKeyCode(for: k) {
                    modPairs.append((mCode, mod))
                }
            } else if let code = Self.virtualKeyCode(for: k) {
                nonModifiers.append(code)
            }
        }

        if nonModifiers.isEmpty {
            var acc: CGEventFlags = []
            for m in modPairs {
                acc.insert(m.flag)
                postKey(code: m.code, down: true, flags: acc)
            }
            usleep(12_000)
            for m in modPairs.reversed() {
                acc.remove(m.flag)
                postKey(code: m.code, down: false, flags: acc)
            }
            return
        }

        // Match OpenSkydive's exact Quartz key chord sequence:
        // modifier keyDown (with accumulating flags) -> main keyDown/keyUp -> modifier keyUp (reverse order).
        var accFlags: CGEventFlags = []
        for m in modPairs {
            accFlags.insert(m.flag)
            postKey(code: m.code, down: true, flags: accFlags)
            usleep(3_500)
        }

        for code in nonModifiers {
            postKey(code: code, down: true, flags: combinedFlags)
        }
        usleep(14_000)
        for code in nonModifiers.reversed() {
            postKey(code: code, down: false, flags: combinedFlags)
        }

        for m in modPairs.reversed() {
            usleep(3_500)
            accFlags.remove(m.flag)
            postKey(code: m.code, down: false, flags: accFlags)
        }
    }

    private func mouseDragType(_ b: MouseButtonKind) -> CGEventType {
        switch b {
        case .left: return .leftMouseDragged
        case .right: return .rightMouseDragged
        case .middle: return .otherMouseDragged
        }
    }

    private func cgButton(_ b: MouseButtonKind) -> CGMouseButton {
        switch b {
        case .left: return .left
        case .right: return .right
        case .middle: return .center
        }
    }

    private func mouseDownType(_ b: MouseButtonKind) -> CGEventType {
        switch b {
        case .left: return .leftMouseDown
        case .right: return .rightMouseDown
        case .middle: return .otherMouseDown
        }
    }

    private func mouseUpType(_ b: MouseButtonKind) -> CGEventType {
        switch b {
        case .left: return .leftMouseUp
        case .right: return .rightMouseUp
        case .middle: return .otherMouseUp
        }
    }

    private static func modifierFlag(for key: String) -> CGEventFlags {
        switch key {
        case "cmd", "command": return .maskCommand
        case "control", "ctrl": return .maskControl
        case "option", "alt", "opt": return .maskAlternate
        case "shift": return .maskShift
        default: return []
        }
    }

    public static func virtualKeyCode(for key: String) -> CGKeyCode? {
        let map: [String: CGKeyCode] = [
            "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
            "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
            "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "+": 24, "9": 25, "7": 26, "-": 27,
            "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35,
            "enter": 36, "return": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42,
            ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50,
            "backspace": 51, "delete": 51, "escape": 53, "esc": 53,
            "cmd": 55, "shift": 56, "capslock": 57, "option": 58, "control": 59,
            "f5": 96, "f6": 97, "f7": 98, "f3": 99, "f8": 100, "f9": 101, "f11": 103,
            "f10": 109, "f12": 111, "home": 115, "pageup": 116, "forwarddelete": 117,
            "f4": 118, "end": 119, "f2": 120, "pagedown": 121, "f1": 122,
            "left": 123, "right": 124, "down": 125, "up": 126
        ]
        return map[key.lowercased()]
    }
}
