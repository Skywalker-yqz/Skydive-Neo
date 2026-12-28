import CoreGraphics
import Foundation

public enum MouseButtonKind: String, Codable, Sendable {
    case left
    case right
    case middle
}

public enum AgentTerminalStatus: String, Codable, Sendable {
    case `continue` = "CONTINUE"
    case done = "DONE"
    case fail = "FAIL"
    case callUser = "CALL_USER"
    case wait = "WAIT"
    case replyDone = "REPLY_DONE"
    case replyContinue = "REPLY_CONTINUE"

    public var isTerminalGoalEnd: Bool {
        switch self {
        case .done, .fail, .callUser:
            return true
        default:
            return false
        }
    }
}

/// Canonical desktop control action divorced from any specific model wire format.
/// Any Harness translates its output into `[DesktopActionCommand]`, so the macOS executor can be shared.
public enum DesktopActionCommand: Codable, Equatable, Sendable {
    case click(xNorm: Double, yNorm: Double, button: MouseButtonKind, count: Int)
    case move(xNorm: Double, yNorm: Double)
    case movePath(waypointsNorm: [[Double]])
    case relativeMove(dxPt: Double, dyPt: Double)
    case drag(startNorm: [Double]?, endNorm: [Double], waypointsNorm: [[Double]]?)
    case mouseDown(xNorm: Double?, yNorm: Double?, button: MouseButtonKind)
    case mouseUp(xNorm: Double?, yNorm: Double?, button: MouseButtonKind)
    case typeText(String, useClipboardPaste: Bool)
    case keyCombo([String])
    case keyDown(String)
    case keyUp(String)
    case scroll(xNorm: Double, yNorm: Double, dxPixels: Int, dyPixels: Int)
    case wait(milliseconds: Int)
    case screenshot

    public var summaryDSL: String {
        switch self {
        case let .click(x, y, btn, cnt):
            if btn == .left && cnt == 1 { return "click \(Int(x)) \(Int(y))" }
            if btn == .left && cnt == 2 { return "double \(Int(x)) \(Int(y))" }
            return "click \(Int(x)) \(Int(y)) \(btn.rawValue) x\(cnt)"
        case let .move(x, y):
            return "move \(Int(x)) \(Int(y))"
        case let .movePath(pts):
            return "move_path(\(pts.count) pts)"
        case let .relativeMove(dx, dy):
            return String(format: "rel_move %.1f %.1f", dx, dy)
        case let .drag(s, e, pts):
            if let pts, pts.count >= 2 {
                return "stroke_path(\(pts.count) pts -> [\(Int(e[0])), \(Int(e[1]))])"
            }
            if let s, s.count >= 2 {
                return "drag [\(Int(s[0])), \(Int(s[1]))] -> [\(Int(e[0])), \(Int(e[1]))]"
            }
            return "drag_to [\(Int(e[0])), \(Int(e[1]))]"
        case let .mouseDown(_, _, btn):
            return "mouse_down \(btn.rawValue)"
        case let .mouseUp(_, _, btn):
            return "mouse_up \(btn.rawValue)"
        case let .typeText(t, paste):
            let preview = t.replacingOccurrences(of: "\n", with: "\\n")
            let clipped = preview.count > 38 ? String(preview.prefix(38)) + "…" : preview
            return paste ? "paste_text \"\(clipped)\"" : "type \"\(clipped)\""
        case let .keyCombo(keys):
            return "press \(keys.joined(separator: "+"))"
        case let .keyDown(k):
            return "hold \(k)"
        case let .keyUp(k):
            return "release \(k)"
        case let .scroll(x, y, dx, dy):
            return "scroll \(Int(x)) \(Int(y)) \(dx) \(dy)"
        case let .wait(ms):
            return "wait \(ms)ms"
        case .screenshot:
            return "screenshot"
        }
    }

    /// Approximate center target in `[0..1000]` normalized space for Guide mode overlay ink.
    public var targetNormalizedPoint: (Double, Double)? {
        switch self {
        case let .click(x, y, _, _), let .move(x, y), let .scroll(x, y, _, _):
            return (x, y)
        case let .drag(_, end, _):
            return end.count >= 2 ? (end[0], end[1]) : nil
        case let .movePath(pts):
            return pts.last.flatMap { $0.count >= 2 ? ($0[0], $0[1]) : nil }
        default:
            return nil
        }
    }
}

public enum SafetyGate {
    private static let dangerousTokens = [
        "rm -rf /", "mkfs", "dd if=", ":(){:|:&};:", "diskutil eraseDisk", "csrutil disable"
    ]

    public static func inspect(_ command: DesktopActionCommand) -> (allowed: Bool, riskyReason: String?) {
        switch command {
        case let .typeText(txt, _):
            let lower = txt.lowercased()
            for tok in dangerousTokens where lower.contains(tok.lowercased()) {
                return (false, "Blocked destructive shell sequence: \(tok)")
            }
            if lower.contains("sudo rm ") || lower.contains("password") {
                return (true, "Sensitive text entry detected")
            }
            return (true, nil)
        case let .keyCombo(keys):
            let joined = keys.joined(separator: "+").lowercased()
            if joined == "cmd+q" || joined == "cmd+shift+delete" {
                return (true, "High-impact shortcut: \(joined)")
            }
            return (true, nil)
        default:
            return (true, nil)
        }
    }
}

/// Esc × 2 within 550ms emergency kill-switch tracker.
public final class DoubleEscapeKillSwitch: @unchecked Sendable {
    private let lock = NSLock()
    private var lastEscMonotonic: TimeInterval = -10.0
    private var _isStopped: Bool = false
    public let windowSeconds: TimeInterval

    public init(windowSeconds: TimeInterval = 0.55) {
        self.windowSeconds = windowSeconds
    }

    public var isStopped: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _isStopped
    }

    public func reset() {
        lock.lock()
        _isStopped = false
        lastEscMonotonic = -10.0
        lock.unlock()
    }

    /// Returns `true` when two Esc presses occur within `windowSeconds`.
    public func registerEscapePress(at now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if now - lastEscMonotonic <= windowSeconds {
            _isStopped = true
            lastEscMonotonic = -10.0
            return true
        }
        lastEscMonotonic = now
        return false
    }
}
