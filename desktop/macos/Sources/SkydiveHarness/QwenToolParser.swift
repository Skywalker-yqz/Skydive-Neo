import Foundation
import SkydiveCore

/// Supports both pre-parsed `parsed` dictionary from `live_server.py` AND direct raw XML/text parsing
/// so any custom vLLM/SGLang or C++/Rust backend works without server-side Python wrappers.
public struct QwenToolParser: ToolCallParser {
    private static let macCmdShortcutKeys: Set<String> = [
        "a", "c", "v", "x", "z", "s", "f", "l", "t", "w", "n", "r", "q", "=", "-", "+", "0", "[", "]"
    ]

    private static let terminalAppTokens = ["terminal", "iterm", "alacritty", "kitty", "wezterm", "warp"]

    public init() {}

    public static func normalizeKeyName(_ raw: String) -> String {
        let kl = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let alias: [String: String] = [
            "ctrl": "control",
            "control": "control",
            "cmd": "cmd",
            "command": "cmd",
            "super": "cmd",
            "win": "cmd",
            "meta": "cmd",
            "alt": "option",
            "opt": "option",
            "option": "option",
            "return": "enter",
            "enter": "enter",
            "esc": "escape",
            "escape": "escape",
            "bksp": "backspace",
            "backspace": "backspace",
            "del": "forwarddelete",
            "delete": "backspace",
            "pgup": "pageup",
            "page_up": "pageup",
            "pgdn": "pagedown",
            "page_down": "pagedown",
            "arrowup": "up",
            "arrowdown": "down",
            "arrowleft": "left",
            "arrowright": "right",
            "spacebar": "space",
        ]
        return alias[kl] ?? kl
    }

    public func parseModelOutput(
        rawOutput: String,
        serverParsedDict: [String: Any]?,
        config: HyperparameterConfig,
        frontmostBundleId: String
    ) -> (parsed: ParsedToolInvocation, commands: [DesktopActionCommand], status: AgentTerminalStatus) {
        let cleanedRaw = Self.stripThinkBlockIfPresent(rawOutput)
        var inv = ParsedToolInvocation()

        // Extract `<tool_call>...</tool_call>` XML block if present
        if let tcRange = cleanedRaw.range(of: "<tool_call>") {
            inv.spokenSummary = String(cleanedRaw[..<tcRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            inv.rawToolCallXML = String(cleanedRaw[tcRange.lowerBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            inv.spokenSummary = cleanedRaw.trimmingCharacters(in: .whitespacesAndNewlines)
        }

        // Merge server-side parsed dictionary or fall back to pure Swift XML `<function=...>` parser
        let argsDict: [String: Any]
        if let sp = serverParsedDict, (sp["has_tool_call"] as? Bool) == true {
            inv.hasToolCall = true
            inv.toolName = (sp["tool_name"] as? String) ?? "computer_use"
            inv.actionType = (sp["action_type"] as? String) ?? ""
            if let sr = sp["spoken_response"] as? String, !sr.isEmpty {
                inv.spokenSummary = sr
            }
            argsDict = (sp["arguments"] as? [String: Any]) ?? [:]
        } else if let xmlParsed = Self.parseToolCallXML(inv.rawToolCallXML) {
            inv.hasToolCall = true
            inv.toolName = xmlParsed.functionName
            argsDict = xmlParsed.parameters
            inv.actionType = (argsDict["action"] as? String) ?? ""
        } else {
            inv.hasToolCall = false
            argsDict = [:]
        }

        if let jsonData = try? JSONSerialization.data(withJSONObject: argsDict, options: [.sortedKeys]),
           let jsonStr = String(data: jsonData, encoding: .utf8) {
            inv.argumentsJSON = jsonStr
        }

        if !inv.hasToolCall {
            let isSilentAuto = (serverParsedDict?["silent_auto_continue"] as? Bool) == true
            if isSilentAuto {
                inv.replyText = ""
                inv.shouldContinueGUI = true
                return (inv, [], .replyContinue)
            }
            let osw = (serverParsedDict?["osworld_action"] as? String) ?? "WAIT"
            if osw == "REPLY_CONTINUE" {
                inv.replyText = (serverParsedDict?["reply_text"] as? String) ?? inv.spokenSummary
                inv.shouldContinueGUI = true
                return (inv, [], .replyContinue)
            }
            if !inv.spokenSummary.isEmpty && osw != "DONE" {
                inv.replyText = (serverParsedDict?["reply_text"] as? String) ?? inv.spokenSummary
                return (inv, [], .replyDone)
            }
            return (inv, [], osw == "DONE" ? .done : .wait)
        }

        // Handle `<function=reply>` (and `<function=computer_use><parameter=action>reply</parameter>`) conversational / mid-task answer tool
        let actLower = inv.actionType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if inv.toolName == "reply"
            || (inv.toolName == "computer_use" && actLower == "reply")
            || (serverParsedDict?["is_reply_tool"] as? Bool) == true {
            inv.toolName = "reply"
            let isSilentAuto = (serverParsedDict?["silent_auto_continue"] as? Bool) == true
            if isSilentAuto {
                inv.replyText = ""
                inv.shouldContinueGUI = true
                return (inv, [], .replyContinue)
            }
            inv.replyText = (serverParsedDict?["reply_text"] as? String)
                ?? (argsDict["text"] as? String)
                ?? inv.spokenSummary
            let contVal = serverParsedDict?["should_continue_gui"] ?? argsDict["continue_previous_task"]
            let cont = Self.asBool(contVal)
            inv.shouldContinueGUI = cont
            return (inv, [], cont ? .replyContinue : .replyDone)
        }

        let act = inv.actionType.trimmingCharacters(in: .whitespacesAndNewlines)
        // Prefer `[0..1000]` normalized `coordinate` from arguments so ScreenCoordinateMapper maps directly to Retina display!
        let coordPair = Self.extractDoublePair(argsDict["coordinate"])
            ?? Self.extractPixelFallbackToNorm1000(serverParsedDict)
        inv.normalizedCoord1000 = coordPair

        switch act {
        case "terminate":
            let st = ((argsDict["status"] as? String) ?? "success").lowercased()
            return (inv, [], st == "failure" ? .fail : .done)
        case "call_user":
            inv.replyText = (argsDict["text"] as? String) ?? inv.spokenSummary
            return (inv, [], .callUser)
        case "screenshot":
            return (inv, [.screenshot], .continue)
        case "wait":
            if config.disableWaitTool {
                return (inv, [], .continue)
            }
            let cap = Double(max(50, min(5000, config.waitCapMs)))
            let rawSec = Self.asDouble(argsDict["time"]) ?? 0.5
            let ms = Int(max(min(150.0, cap), min(cap, rawSec * 1000.0)))
            return (inv, [.wait(milliseconds: ms)], .continue)
        case "left_click":
            guard let c = coordPair else { return (inv, [], .continue) }
            return (inv, [.click(xNorm: c[0], yNorm: c[1], button: .left, count: 1)], .continue)
        case "double_click":
            guard let c = coordPair else { return (inv, [], .continue) }
            return (inv, [.click(xNorm: c[0], yNorm: c[1], button: .left, count: 2)], .continue)
        case "triple_click":
            guard let c = coordPair else { return (inv, [], .continue) }
            return (inv, [.click(xNorm: c[0], yNorm: c[1], button: .left, count: 3)], .continue)
        case "right_click":
            guard let c = coordPair else { return (inv, [], .continue) }
            return (inv, [.click(xNorm: c[0], yNorm: c[1], button: .right, count: 1)], .continue)
        case "middle_click":
            guard let c = coordPair else { return (inv, [], .continue) }
            return (inv, [.click(xNorm: c[0], yNorm: c[1], button: .middle, count: 1)], .continue)
        case "mouse_move":
            let pts = Self.extractWaypoints(argsDict["path"])
            if pts.count >= 2 {
                return (inv, [.movePath(waypointsNorm: pts)], .continue)
            }
            if let d = Self.extractDoublePair(argsDict["delta"]) {
                return (inv, [.relativeMove(dxPt: d[0], dyPt: d[1])], .continue)
            }
            if let c = coordPair {
                return (inv, [.move(xNorm: c[0], yNorm: c[1])], .continue)
            }
            return (inv, [], .continue)
        case "left_click_drag":
            let pts = Self.extractWaypoints(argsDict["path"])
            if pts.count >= 2, let last = pts.last {
                return (inv, [.drag(startNorm: pts.first, endNorm: last, waypointsNorm: pts)], .continue)
            }
            if let d = Self.extractDoublePair(argsDict["delta"]) {
                return (
                    inv,
                    [
                        .mouseDown(xNorm: coordPair?[0], yNorm: coordPair?[1], button: .left),
                        .wait(milliseconds: 20),
                        .relativeMove(dxPt: d[0], dyPt: d[1]),
                        .wait(milliseconds: 15),
                        .mouseUp(xNorm: nil, yNorm: nil, button: .left),
                    ],
                    .continue
                )
            }
            let startPair = Self.extractDoublePair(argsDict["start_coordinate"])
            if let c = coordPair {
                return (inv, [.drag(startNorm: startPair, endNorm: c, waypointsNorm: nil)], .continue)
            }
            return (inv, [], .continue)
        case "left_mouse_down":
            return (inv, [.mouseDown(xNorm: coordPair?[0], yNorm: coordPair?[1], button: .left)], .continue)
        case "left_mouse_up":
            return (inv, [.mouseUp(xNorm: coordPair?[0], yNorm: coordPair?[1], button: .left)], .continue)
        case "type":
            let txt = (argsDict["text"] as? String) ?? ""
            guard !txt.isEmpty else { return (inv, [], .continue) }
            let usePaste = txt.contains("\n") || txt.count > 120
            return (inv, [.typeText(txt, useClipboardPaste: usePaste)], .continue)
        case "hold_key":
            var rawKeys = Self.extractStringList(argsDict["keys"])
            if rawKeys.isEmpty, let singleKey = argsDict["key"] as? String, !singleKey.isEmpty {
                rawKeys = [singleKey]
            }
            let mappedHold = rawKeys.map { Self.normalizeKeyName($0) }.filter { !$0.isEmpty }
            guard !mappedHold.isEmpty else { return (inv, [], .continue) }
            let holdSec = Self.asDouble(argsDict["time"] ?? argsDict["duration"]) ?? 0.6
            let holdMs = Int(max(60.0, min(5000.0, holdSec * 1000.0)))
            var cmds: [DesktopActionCommand] = mappedHold.map { .keyDown($0) }
            cmds.append(.wait(milliseconds: holdMs))
            cmds.append(contentsOf: mappedHold.reversed().map { .keyUp($0) })
            return (inv, cmds, .continue)
        case "key", "key_down", "key_up":
            let rawKeys = Self.extractStringList(argsDict["keys"])
            let rawLower = rawKeys
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
                .filter { !$0.isEmpty }
            guard !rawLower.isEmpty else { return (inv, [], .continue) }

            // Adapt OSWorld Windows/Linux application-launcher & close shortcuts to native macOS Spotlight / Quit
            if act == "key" && config.adaptCtrlToCmdOnMac {
                let winTokens: Set<String> = ["win", "super", "meta"]
                if rawLower.count == 1 && winTokens.contains(rawLower[0]) {
                    return (inv, [.keyCombo(["cmd", "space"])], .continue)
                }
                if rawLower.count == 2,
                   winTokens.contains(rawLower[0]),
                   ["r", "s", "q"].contains(rawLower[1]) {
                    return (inv, [.keyCombo(["cmd", "space"])], .continue)
                }
                if rawLower == ["alt", "f4"] {
                    return (inv, [.keyCombo(["cmd", "q"])], .continue)
                }
            }

            var mapped = rawKeys.map { Self.normalizeKeyName($0) }.filter { !$0.isEmpty }
            guard !mapped.isEmpty else { return (inv, [], .continue) }
            if config.adaptCtrlToCmdOnMac,
               mapped.count == 2,
               mapped.contains("control"),
               !mapped.contains("cmd"),
               mapped.contains(where: { $0 != "control" && Self.macCmdShortcutKeys.contains($0) }) {
                let fb = frontmostBundleId.lowercased()
                let isTerminal = Self.terminalAppTokens.contains(where: { fb.contains($0) })
                if !isTerminal {
                    mapped = mapped.map { $0 == "control" ? "cmd" : $0 }
                }
            }
            if act == "key" {
                return (inv, [.keyCombo(mapped)], .continue)
            } else if act == "key_down" {
                return (inv, [.keyDown(mapped[0])], .continue)
            } else {
                return (inv, [.keyUp(mapped[0])], .continue)
            }
        case "scroll", "hscroll":
            var pix = Int(Self.asDouble(argsDict["pixels"]) ?? (act == "scroll" ? -300 : 300))
            if abs(pix) > 0 && abs(pix) <= 30 {
                pix *= 120
            }
            let cx = coordPair?[0] ?? 500.0
            let cy = coordPair?[1] ?? 500.0
            if act == "scroll" {
                return (inv, [.scroll(xNorm: cx, yNorm: cy, dxPixels: 0, dyPixels: -pix)], .continue)
            } else {
                return (inv, [.scroll(xNorm: cx, yNorm: cy, dxPixels: pix, dyPixels: 0)], .continue)
            }
        default:
            return (inv, [], .continue)
        }
    }

    // MARK: - XML & Value Helpers

    public static func extractThinkAndBody(_ raw: String) -> (think: String, body: String) {
        guard let start = raw.range(of: "<think>"),
              let end = raw.range(of: "</think>", range: start.upperBound..<raw.endIndex)
        else {
            return ("", raw)
        }
        let think = String(raw[start.upperBound..<end.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
        let body = String(raw[end.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        return (think, body)
    }

    private static func stripThinkBlockIfPresent(_ raw: String) -> String {
        extractThinkAndBody(raw).body
    }

    public static func parseToolCallXML(_ xml: String) -> (functionName: String, parameters: [String: Any])? {
        guard let fnStart = xml.range(of: "<function="),
              let fnCloseBracket = xml.range(of: ">", range: fnStart.upperBound..<xml.endIndex)
        else {
            return nil
        }
        let fnName = String(xml[fnStart.upperBound..<fnCloseBracket.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
        var params: [String: Any] = [:]
        var cursor = fnCloseBracket.upperBound

        while let pStart = xml.range(of: "<parameter=", range: cursor..<xml.endIndex),
              let pNameEnd = xml.range(of: ">", range: pStart.upperBound..<xml.endIndex),
              let pClose = xml.range(of: "</parameter>", range: pNameEnd.upperBound..<xml.endIndex) {
            let pName = String(xml[pStart.upperBound..<pNameEnd.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            var rawVal = String(xml[pNameEnd.upperBound..<pClose.lowerBound])
            if rawVal.hasPrefix("\n") { rawVal.removeFirst() }
            if rawVal.hasSuffix("\n") { rawVal.removeLast() }

            let trimmed = rawVal.trimmingCharacters(in: .whitespacesAndNewlines)
            if pName != "text",
               (trimmed.hasPrefix("[") || trimmed.hasPrefix("{")),
               let data = trimmed.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) {
                params[pName] = obj
            } else if pName != "text", let d = Double(trimmed), trimmed.range(of: #"^-?\d+(\.\d+)?$"#, options: .regularExpression) != nil {
                params[pName] = d
            } else if pName != "text", (trimmed.lowercased() == "true" || trimmed.lowercased() == "false") {
                params[pName] = (trimmed.lowercased() == "true")
            } else {
                params[pName] = rawVal
            }
            cursor = pClose.upperBound
        }
        return (fnName, params)
    }

    private static func asBool(_ v: Any?) -> Bool {
        if let b = v as? Bool { return b }
        if let n = v as? NSNumber { return n.boolValue }
        if let s = v as? String {
            return ["true", "1", "yes"].contains(s.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
        }
        return false
    }

    private static func asDouble(_ v: Any?) -> Double? {
        if let d = v as? Double { return d }
        if let i = v as? Int { return Double(i) }
        if let n = v as? NSNumber { return n.doubleValue }
        if let s = v as? String { return Double(s.trimmingCharacters(in: .whitespacesAndNewlines)) }
        return nil
    }

    private static func extractDoublePair(_ raw: Any?) -> [Double]? {
        if let str = raw as? String,
           let data = str.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) {
            return extractDoublePair(obj)
        }
        if let arr = raw as? [Any], arr.count >= 2,
           let x = asDouble(arr[0]), let y = asDouble(arr[1]) {
            return [x, y]
        }
        return nil
    }

    private static func extractPixelFallbackToNorm1000(_ serverParsed: [String: Any]?) -> [Double]? {
        guard let sp = serverParsed,
              let px = extractDoublePair(sp["pixel_coordinate"])
        else { return nil }
        let sw = asDouble(sp["screen_w"]) ?? 1920.0
        let sh = asDouble(sp["screen_h"]) ?? 1080.0
        guard sw > 1, sh > 1 else { return nil }
        return [(px[0] / sw) * 1000.0, (px[1] / sh) * 1000.0]
    }

    private static func extractWaypoints(_ raw: Any?) -> [[Double]] {
        if let str = raw as? String,
           let data = str.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) {
            return extractWaypoints(obj)
        }
        guard let arr = raw as? [Any] else { return [] }
        if arr.count >= 4 && arr.count % 2 == 0,
           arr.allSatisfy({ asDouble($0) != nil }) {
            var pairs: [[Double]] = []
            for i in stride(from: 0, to: arr.count, by: 2) {
                pairs.append([asDouble(arr[i])!, asDouble(arr[i + 1])!])
            }
            return pairs
        }
        var pts: [[Double]] = []
        for item in arr {
            if let pair = extractDoublePair(item) {
                pts.append(pair)
            } else if let dict = item as? [String: Any],
                      let x = asDouble(dict["x"]), let y = asDouble(dict["y"]) {
                pts.append([x, y])
            }
        }
        return pts
    }

    private static func extractStringList(_ raw: Any?) -> [String] {
        if let s = raw as? String {
            if s.trimmingCharacters(in: .whitespaces).hasPrefix("["),
               let d = s.data(using: .utf8),
               let arr = try? JSONSerialization.jsonObject(with: d) as? [Any] {
                return arr.compactMap { "\($0)" }
            }
            return s.split(separator: "+").map { String($0).trimmingCharacters(in: .whitespaces) }
        }
        if let arr = raw as? [Any] {
            return arr.map { "\($0)" }
        }
        return []
    }
}
