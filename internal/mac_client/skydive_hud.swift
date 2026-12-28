import AppKit
import Foundation
import SwiftUI

struct TrajectoryItem: Codable, Identifiable, Equatable {
    let id: Int
    var task_id: Int? = 1
    let step: Int
    let phase: String
    let latency_ms: Double
    let server_ms: Double
    var hear_ms: Double? = 0.0
    var prefill_ms: Double? = 0.0
    var decode_ms: Double? = 0.0
    var mtp_tpv: Double? = 0.0
    var context_tokens: Int? = 0
    let command: String
    var exec_detail: String? = ""
    var action_text: String? = ""
    var tool_call_raw: String? = ""
    var thinking_text: String? = ""
    var thinking_tokens: Int? = 0
    var thinking_label: String? = "non-thinking"
    var voice_note: String? = ""
    var asr_text: String? = ""
    var audio_dur_s: Double? = 0.0
    var utt_bars: [Double]? = []
    let badge: String
    let ts_str: String
}

struct TaskRecord: Codable, Identifiable, Equatable {
    var id: Int { task_id }
    let task_id: Int
    let title: String
    let status: String
    let started_at: String
    var session_id: String? = ""
    var step_count: Int? = 0
    var steps: [TrajectoryItem] = []
}

struct MicDeviceItem: Codable, Identifiable, Equatable {
    let id: Int
    let name: String
}

struct AgentUIState: Codable, Equatable {
    var connected: Bool = false
    var mode: String = "IDLE"
    var session_id: String = "-"
    var current_task_id: Int? = 1
    var mic_db: Double = -60.0
    var mic_device_id: Int? = -1
    var mic_device_name: String? = "系统默认"
    var mic_devices: [MicDeviceItem]? = []
    var vad_active: Bool? = false
    var vad_prob: Double? = 0.0
    var vad_gain: Double? = 2.8
    var vad_wave_bars: [Double]? = Array(repeating: 0.03, count: 56)
    var vad_wave_gated: [Int]? = Array(repeating: 0, count: 56)
    var last_utt_bars: [Double]? = []
    var last_utt_dur_s: Double? = 0.0
    var asr_streaming: Bool? = false
    var asr_text: String? = ""
    var context_tokens: Int = 1231
    var max_context_tokens: Int = 131072
    var context_usage_ratio: Double = 0.0094
    var active_images: Int = 0
    var total_folded_images: Int = 0
    var total_rule_compressions: Int = 0
    var rule_compressed_last: Bool = false
    var temperature: Double = 0.0
    var thinking_mode: String? = "non-thinking"
    var thinking_effort: String? = "low"
    var thinking_budget: Int? = 100
    var continue_after_done: Bool? = false
    var enable_reply_tool: Bool? = false
    var disable_wait_tool: Bool? = false
    var user_turn_count: Int? = 0
    var reply_seq: Int? = 0
    var reply_visible: Bool? = false
    var reply_text: String? = ""
    var reply_continuing_task: Bool? = false
    var reply_ts: String? = ""
    var image_max: Int = 24
    var fold_size: Int = 16
    var last_latency_ms: Double = 0.0
    var last_mtp_tpv: Double = 0.0
    var current_action: String = "等待点击「▶ 开始」启动纯语音控制..."
    var trajectory: [TrajectoryItem] = []
    var tasks: [TaskRecord]? = []
}

@MainActor
final class HUDViewModel: ObservableObject {
    @Published var state = AgentUIState()
    @Published var isCollapsed: Bool = false
    @Published var isDetailedTrajectory: Bool = false   // Default = false (简洁显示)
    @Published var selectedTaskFilter: Int = 0          // 0 = 跟随当前任务, -1 = 全部任务, >0 = 指定任务 #id

    @Published var tempDraft: Double = 0.0
    @Published var thinkingChoiceDraft: String = "non-thinking" // "non-thinking", "low", "medium", "xhigh"
    @Published var thinkingBudgetDraft: Int = 100
    @Published var continueAfterDoneDraft: Bool = false
    @Published var enableReplyToolDraft: Bool = false
    @Published var disableWaitToolDraft: Bool = false
    @Published var dismissedReplySeq: Int = 0
    @Published var imageMaxDraft: Int = 24
    @Published var foldSizeDraft: Int = 16
    @Published var windowID: Int = 0
    @Published var isBootingAgent: Bool = false
    var onReplyPopupUpdate: ((Bool, String) -> Void)? = nil

    private var isEditingTemp: Bool = false
    private var lastLocalConfigEdit: Date = .distantPast
    private let uiPort: Int
    private let baseURL: URL
    private let session: URLSession
    private var pollTimer: Timer?
    private var spawnedAgentProc: Process?

    init(port: Int = 18099) {
        self.uiPort = port
        self.baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 0.8
        cfg.timeoutIntervalForResource = 1.2
        cfg.connectionProxyDictionary = [:]
        self.session = URLSession(configuration: cfg)
        startPolling()
    }

    private func resolveRepoRootDir() -> URL {
        let bundleParent = Bundle.main.bundleURL.deletingLastPathComponent()
        let parentRepo = bundleParent.deletingLastPathComponent()
        if FileManager.default.fileExists(atPath: parentRepo.appendingPathComponent("open-skydive").path) {
            return parentRepo
        }
        if FileManager.default.fileExists(atPath: bundleParent.appendingPathComponent("open-skydive").path) {
            return bundleParent
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    }

    private func resolveAgentScriptURL() -> URL {
        let bundleParent = Bundle.main.bundleURL.deletingLastPathComponent()
        let direct = bundleParent.appendingPathComponent("mac_skydive_4t_voice_agent.py")
        if FileManager.default.fileExists(atPath: direct.path) {
            return direct
        }
        return resolveRepoRootDir().appendingPathComponent("mac_client/mac_skydive_4t_voice_agent.py")
    }

    func spawnLocalPythonAgentIfNeeded() {
        guard !isBootingAgent else { return }
        let ws = resolveRepoRootDir()
        let pyRoot = ws.appendingPathComponent(".venv/bin/python")
        let pyLocal = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent(".venv/bin/python")
        let pyBin = ProcessInfo.processInfo.environment["SKYDIVE_PYTHON"].map { URL(fileURLWithPath: $0) }
            ?? (FileManager.default.fileExists(atPath: pyRoot.path) ? pyRoot : pyLocal)
        let script = resolveAgentScriptURL()
        guard FileManager.default.fileExists(atPath: pyBin.path),
              FileManager.default.fileExists(atPath: script.path) else {
            self.state.current_action = "未找到本地 Agent 脚本: \(script.path)"
            return
        }
        isBootingAgent = true
        self.state.current_action = "正在自动拉起本地麦克风 Agent 并连接远端推理服务..."

        let isThink = (self.thinkingChoiceDraft != "non-thinking")
        let effEffort = isThink ? self.thinkingChoiceDraft : "low"
        let proc = Process()
        proc.executableURL = pyBin
        proc.currentDirectoryURL = ws
        var argsList: [String] = [
            script.path,
            "--mic",
            "--no-ui",
            "--ui-port", "\(self.uiPort)",
            "--temperature", String(format: "%.2f", self.tempDraft),
            "--thinking-mode", isThink ? "thinking" : "non-thinking",
            "--thinking-effort", effEffort,
            "--thinking-budget", "\(self.thinkingBudgetDraft)",
            "--image-max", "\(self.imageMaxDraft)",
            "--fold-size", "\(self.foldSizeDraft)"
        ]
        if self.continueAfterDoneDraft {
            argsList.append("--continue-after-done")
        }
        if self.enableReplyToolDraft {
            argsList.append("--enable-reply-tool")
        }
        if self.disableWaitToolDraft {
            argsList.append("--disable-wait-tool")
        }
        proc.arguments = argsList
        var env = ProcessInfo.processInfo.environment
        env["NO_PROXY"] = "*"
        env["no_proxy"] = "*"
        proc.environment = env
        if env["SKYDIVE_HUD_LOG"] == "1" {
            let logURL = ws.appendingPathComponent("runs/hud_autospawn_agent.log")
            try? FileManager.default.createDirectory(at: logURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
            if let fh = try? FileHandle(forWritingTo: logURL) {
                proc.standardOutput = fh
                proc.standardError = fh
            }
        } else {
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
        }
        do {
            try proc.run()
            self.spawnedAgentProc = proc
        } catch {
            self.isBootingAgent = false
            self.state.current_action = "自动启动 Agent 失败: \(error.localizedDescription)"
            return
        }
        Task { @MainActor in
            for _ in 0..<40 {
                try? await Task.sleep(nanoseconds: 200_000_000)
                if self.state.connected {
                    self.isBootingAgent = false
                    return
                }
            }
            self.isBootingAgent = false
        }
    }

    func startPolling() {
        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.11, repeats: true) { [weak self] _ in
            Task { @MainActor in
                await self?.fetchState()
            }
        }
    }

    func fetchState() async {
        let url = baseURL.appendingPathComponent("api/state")
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        do {
            let (data, resp) = try await session.data(for: req)
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                self.state.connected = false
                return
            }
            var decoded = try JSONDecoder().decode(AgentUIState.self, from: data)
            decoded.connected = true
            self.state = decoded
            if !isEditingTemp && Date().timeIntervalSince(lastLocalConfigEdit) > 0.9 {
                self.tempDraft = decoded.temperature
                self.imageMaxDraft = decoded.image_max
                self.foldSizeDraft = decoded.fold_size
                self.thinkingBudgetDraft = decoded.thinking_budget ?? 100
                self.continueAfterDoneDraft = decoded.continue_after_done ?? false
                self.enableReplyToolDraft = decoded.enable_reply_tool ?? false
                self.disableWaitToolDraft = decoded.disable_wait_tool ?? false
                let tm = (decoded.thinking_mode ?? "non-thinking").lowercased()
                let te = (decoded.thinking_effort ?? "low").lowercased()
                self.thinkingChoiceDraft = (tm == "thinking") ? te : "non-thinking"
            }
            let rSeq = decoded.reply_seq ?? 0
            let rTxt = (decoded.reply_text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let showPopup = (decoded.reply_visible ?? false) && !rTxt.isEmpty && (rSeq > self.dismissedReplySeq)
            self.onReplyPopupUpdate?(showPopup, rTxt)
        } catch {
            self.state.connected = false
        }
    }

    func sendControl(_ action: String) {
        if action == "start" {
            if selectedTaskFilter > 0 {
                selectedTaskFilter = 0 // Auto-follow newly started task
            }
            if !self.state.connected {
                spawnLocalPythonAgentIfNeeded()
                return
            }
        }
        let url = baseURL.appendingPathComponent("api/control")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["action": action])
        let s = self.session
        Task.detached {
            _ = try? await s.data(for: req)
        }
    }

    func dismissReplyPopup() {
        self.dismissedReplySeq = self.state.reply_seq ?? self.dismissedReplySeq
        self.state.reply_visible = false
        self.onReplyPopupUpdate?(false, "")
        sendControl("dismiss_reply")
    }

    func pushConfig(
        temp: Double? = nil,
        thinkingChoice: String? = nil,
        thinkingBudget: Int? = nil,
        continueAfterDone: Bool? = nil,
        enableReplyTool: Bool? = nil,
        disableWaitTool: Bool? = nil,
        imageMax: Int? = nil,
        foldSize: Int? = nil
    ) {
        lastLocalConfigEdit = Date()
        if let t = temp { self.tempDraft = max(0.0, min(1.5, (t * 20.0).rounded() / 20.0)) }
        if let tc = thinkingChoice { self.thinkingChoiceDraft = tc }
        if let tb = thinkingBudget { self.thinkingBudgetDraft = max(16, min(2048, tb)) }
        if let cad = continueAfterDone { self.continueAfterDoneDraft = cad }
        if let ert = enableReplyTool { self.enableReplyToolDraft = ert }
        if let dwt = disableWaitTool { self.disableWaitToolDraft = dwt }
        if let im = imageMax { self.imageMaxDraft = max(4, min(64, im)) }
        if let fs = foldSize { self.foldSizeDraft = max(1, min(64, fs)) }

        let isThink = (self.thinkingChoiceDraft != "non-thinking")
        let effEffort = isThink ? self.thinkingChoiceDraft : "low"
        let payload: [String: Any] = [
            "temperature": self.tempDraft,
            "thinking_mode": isThink ? "thinking" : "non-thinking",
            "thinking_effort": effEffort,
            "thinking_budget": self.thinkingBudgetDraft,
            "continue_after_done": self.continueAfterDoneDraft,
            "enable_reply_tool": self.enableReplyToolDraft,
            "disable_wait_tool": self.disableWaitToolDraft,
            "image_max": self.imageMaxDraft,
            "fold_size": self.foldSizeDraft,
        ]
        let url = baseURL.appendingPathComponent("api/config")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)
        let s = self.session
        Task.detached {
            _ = try? await s.data(for: req)
        }
    }

    func cycleMicDevice() {
        let devs = state.mic_devices ?? []
        guard devs.count > 1 else { return }
        let curId = state.mic_device_id ?? -1
        let idx = devs.firstIndex(where: { $0.id == curId }) ?? 0
        let nextDev = devs[(idx + 1) % devs.count]
        let url = baseURL.appendingPathComponent("api/config")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["mic_device_id": nextDev.id])
        let s = self.session
        Task.detached {
            _ = try? await s.data(for: req)
        }
    }

    func setEditingTemp(_ editing: Bool) {
        self.isEditingTemp = editing
        if !editing {
            pushConfig(temp: self.tempDraft)
        }
    }
}

final class HUDPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

struct DragHandleView: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView { WindowDragNSView() }
    func updateNSView(_ nsView: NSView, context: Context) {}
}

final class WindowDragNSView: NSView {
    override var mouseDownCanMoveWindow: Bool { true }
    override func mouseDown(with event: NSEvent) {
        window?.performDrag(with: event)
    }
}

struct VADWaveformCanvasView: View {
    let bars: [Double]
    let gated: [Int]
    let vadActive: Bool

    var body: some View {
        Canvas { ctx, size in
            let n = max(1, bars.count)
            let stepW = size.width / CGFloat(n)
            let barW = max(1.6, stepW * 0.68)
            let midY = size.height * 0.5

            // Center baseline
            var baseLine = Path()
            baseLine.move(to: CGPoint(x: 0, y: midY))
            baseLine.addLine(to: CGPoint(x: size.width, y: midY))
            ctx.stroke(baseLine, with: .color(Color.white.opacity(0.08)), lineWidth: 0.6)

            for i in 0..<n {
                let amp = CGFloat(min(1.0, max(0.04, bars[i])))
                let isGated = (i < gated.count && gated[i] > 0)
                let x = CGFloat(i) * stepW + (stepW - barW) * 0.5

                if isGated {
                    let bgRect = CGRect(x: CGFloat(i) * stepW, y: 0, width: stepW + 0.4, height: size.height)
                    ctx.fill(Path(bgRect), with: .color(Color(red: 0.14, green: 0.88, blue: 0.58).opacity(0.16)))
                    let topCap = CGRect(x: CGFloat(i) * stepW, y: 0, width: stepW + 0.4, height: 1.8)
                    ctx.fill(Path(topCap), with: .color(Color(red: 0.22, green: 0.96, blue: 0.66).opacity(0.85)))
                }

                let h = max(2.2, amp * (size.height - 4.0))
                let rect = CGRect(x: x, y: midY - h * 0.5, width: barW, height: h)
                let barColor = isGated
                    ? Color(red: 0.22, green: 0.96, blue: 0.66)
                    : Color.white.opacity(0.24)
                ctx.fill(Path(roundedRect: rect, cornerRadius: barW * 0.45), with: .color(barColor))
            }
        }
    }
}

struct MiniUtteranceBarsView: View {
    let bars: [Double]

    var body: some View {
        Canvas { ctx, size in
            guard !bars.isEmpty else { return }
            let n = bars.count
            let stepW = size.width / CGFloat(n)
            let barW = max(1.2, stepW * 0.66)
            let midY = size.height * 0.5
            for i in 0..<n {
                let amp = CGFloat(min(1.0, max(0.08, bars[i])))
                let h = max(2.0, amp * (size.height - 2.0))
                let x = CGFloat(i) * stepW + (stepW - barW) * 0.5
                let rect = CGRect(x: x, y: midY - h * 0.5, width: barW, height: h)
                ctx.fill(
                    Path(roundedRect: rect, cornerRadius: barW * 0.4),
                    with: .color(Color(red: 0.30, green: 0.92, blue: 0.70).opacity(0.9))
                )
            }
        }
    }
}

struct SkydiveHUDRootView: View {
    @ObservedObject var vm: HUDViewModel
    var onUpdateLayout: (Bool, Bool) -> Void   // (isCollapsed, isDetailed)

    private var modeLabelAndColor: (String, Color) {
        if !vm.state.connected {
            if vm.isBootingAgent {
                return ("启动 Agent 中...", Color(red: 0.98, green: 0.72, blue: 0.18))
            }
            return ("未连接 (点开始自启)", Color.gray)
        }
        switch vm.state.mode {
        case "LISTENING":
            return ("语音监听中", Color(red: 0.18, green: 0.86, blue: 0.52))
        case "SPEAKING":
            return ("正在接收语音", Color(red: 0.20, green: 0.80, blue: 0.98))
        case "ACTING":
            return ("ReAct 执行中", Color(red: 0.36, green: 0.62, blue: 1.00))
        case "PAUSED":
            return ("已暂停", Color(red: 0.98, green: 0.74, blue: 0.20))
        case "STOPPED":
            return ("已停止", Color(red: 0.96, green: 0.36, blue: 0.36))
        default:
            return ("待命 (点开始)", Color(red: 0.70, green: 0.74, blue: 0.82))
        }
    }

    private var ctxRatio: Double {
        let maxC = max(1, vm.state.max_context_tokens)
        return min(1.0, max(0.0, Double(vm.state.context_tokens) / Double(maxC)))
    }

    private var ctxBarColor: Color {
        if ctxRatio >= 0.80 {
            return Color(red: 0.98, green: 0.36, blue: 0.34)
        } else if ctxRatio >= 0.60 {
            return Color(red: 0.98, green: 0.74, blue: 0.22)
        }
        return Color(red: 0.22, green: 0.82, blue: 0.56)
    }

    private var micLevelNorm: Double {
        min(1.0, max(0.04, (vm.state.mic_db + 58.0) / 46.0))
    }

    private var allTasks: [TaskRecord] {
        let ts = vm.state.tasks ?? []
        if !ts.isEmpty { return ts }
        return [
            TaskRecord(
                task_id: vm.state.current_task_id ?? 1,
                title: "任务 #\(vm.state.current_task_id ?? 1)",
                status: "监听中",
                started_at: "-",
                session_id: vm.state.session_id,
                step_count: vm.state.trajectory.count,
                steps: vm.state.trajectory
            )
        ]
    }

    private var displayedTasks: [TaskRecord] {
        let tasks = allTasks
        if vm.selectedTaskFilter == -1 {
            return tasks
        } else if vm.selectedTaskFilter > 0, let match = tasks.first(where: { $0.task_id == vm.selectedTaskFilter }) {
            return [match]
        }
        return tasks.suffix(1)
    }

    var body: some View {
        VStack(spacing: 6) {
            // ---------------- Row 1: Top Header & Start / Pause / Stop / New Task ----------------
            HStack(spacing: 7) {
                ZStack {
                    DragHandleView()
                    HStack(spacing: 6) {
                        Circle()
                            .fill(modeLabelAndColor.1)
                            .frame(width: 8, height: 8)
                            .shadow(color: modeLabelAndColor.1.opacity(0.8), radius: 4)
                        Text("Skydive-4T")
                            .font(.system(size: 12, weight: .bold, design: .rounded))
                            .foregroundColor(.white)
                        Text(modeLabelAndColor.0)
                            .font(.system(size: 10.5, weight: .semibold))
                            .foregroundColor(modeLabelAndColor.1)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(modeLabelAndColor.1.opacity(0.16))
                            .clipShape(Capsule())

                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                Capsule().fill(Color.white.opacity(0.10))
                                Capsule()
                                    .fill(Color(red: 0.22, green: 0.86, blue: 0.62))
                                    .frame(width: geo.size.width * micLevelNorm)
                            }
                        }
                        .frame(width: 28, height: 6)
                    }
                }
                .frame(height: 24)

                Button(action: { vm.cycleMicDevice() }) {
                    Text("🎙 " + String((vm.state.mic_device_name ?? "默认").prefix(12)))
                        .font(.system(size: 9.5, weight: .medium))
                        .foregroundColor(Color.white.opacity(0.85))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(Color.white.opacity(0.09))
                        .clipShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("点击切换麦克风输入设备（蓝牙耳机 / 外置麦克风）")

                Spacer(minLength: 4)

                hudButton(
                    title: vm.state.mode == "PAUSED" ? "▶ 继续" : "▶ 开始",
                    tint: Color(red: 0.16, green: 0.82, blue: 0.48),
                    active: vm.state.mode == "LISTENING" || vm.state.mode == "ACTING" || vm.state.mode == "SPEAKING"
                ) {
                    vm.sendControl("start")
                }

                hudButton(
                    title: "⏸ 暂停",
                    tint: Color(red: 0.98, green: 0.72, blue: 0.18),
                    active: vm.state.mode == "PAUSED"
                ) {
                    vm.sendControl("pause")
                }

                hudButton(
                    title: "⏹ 停止",
                    tint: Color(red: 0.96, green: 0.34, blue: 0.34),
                    active: vm.state.mode == "STOPPED"
                ) {
                    vm.sendControl("stop")
                }

                hudButton(title: "↺ 新任务", tint: Color.white.opacity(0.80), active: false) {
                    vm.selectedTaskFilter = 0
                    vm.sendControl("new_task")
                }

                Button(action: {
                    let next = !vm.isCollapsed
                    vm.isCollapsed = next
                    onUpdateLayout(next, vm.isDetailedTrajectory)
                }) {
                    Text(vm.isCollapsed ? "▾" : "▴")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.white.opacity(0.85))
                        .frame(width: 22, height: 22)
                        .background(Color.white.opacity(0.10))
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)
            }

            if !vm.isCollapsed {
                // ---------------- Row 2: Context Length Bar (128K + 80% Rule Marker) ----------------
                VStack(spacing: 3) {
                    HStack(spacing: 6) {
                        Text(String(format: "Context: %d / %d (%.1f%%)", vm.state.context_tokens, vm.state.max_context_tokens, ctxRatio * 100.0))
                            .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                            .foregroundColor(.white.opacity(0.92))
                        Text("80%规则压缩")
                            .font(.system(size: 9.5, weight: .medium))
                            .foregroundColor(vm.state.total_rule_compressions > 0 ? Color(red: 1.0, green: 0.62, blue: 0.32) : .white.opacity(0.48))
                        Text("User \(vm.state.user_turn_count ?? 0)轮")
                            .font(.system(size: 9.5, weight: .bold, design: .rounded))
                            .foregroundColor((vm.state.user_turn_count ?? 0) > 0 ? Color(red: 0.34, green: 0.92, blue: 0.86) : .white.opacity(0.55))
                            .padding(.horizontal, 5.5)
                            .padding(.vertical, 1.5)
                            .background(Color.white.opacity((vm.state.user_turn_count ?? 0) > 0 ? 0.12 : 0.06))
                            .clipShape(Capsule())
                        Spacer()
                        Text("图 \(vm.state.active_images)/\(vm.imageMaxDraft) · 折\(vm.state.total_folded_images) · 压\(vm.state.total_rule_compressions)")
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundColor(.white.opacity(0.80))
                        if vm.state.last_latency_ms > 0 {
                            Text(String(format: "%.0fms", vm.state.last_latency_ms))
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundColor(Color(red: 0.38, green: 0.92, blue: 0.68))
                        }
                    }

                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            RoundedRectangle(cornerRadius: 3)
                                .fill(Color.white.opacity(0.10))
                            RoundedRectangle(cornerRadius: 3)
                                .fill(ctxBarColor)
                                .frame(width: max(3, geo.size.width * ctxRatio))
                            Rectangle()
                                .fill(Color(red: 1.0, green: 0.45, blue: 0.40).opacity(0.9))
                                .frame(width: 1.5, height: 8)
                                .offset(x: geo.size.width * 0.80)
                        }
                    }
                    .frame(height: 6)
                }

                // ---------------- Row 3A: Temp, image_max=24, fold_size=16 ----------------
                HStack(spacing: 9) {
                    HStack(spacing: 4) {
                        Text(String(format: "温度 %.2f", vm.tempDraft))
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundColor(.white.opacity(0.88))
                            .frame(width: 62, alignment: .leading)
                        Slider(
                            value: $vm.tempDraft,
                            in: 0.0...1.2,
                            step: 0.05,
                            onEditingChanged: { editing in vm.setEditingTemp(editing) }
                        )
                        .frame(width: 88)
                        Button("0") { vm.pushConfig(temp: 0.0) }
                            .buttonStyle(.plain)
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .foregroundColor(.white.opacity(0.8))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(Color.white.opacity(0.10))
                            .clipShape(RoundedRectangle(cornerRadius: 4))
                    }

                    Spacer(minLength: 2)

                    paramStepper(label: "image_max", value: vm.imageMaxDraft, step: 2, minV: 4, maxV: 48) { v in
                        vm.pushConfig(imageMax: v)
                    }

                    paramStepper(label: "fold_size", value: vm.foldSizeDraft, step: 2, minV: 2, maxV: 32) { v in
                        vm.pushConfig(foldSize: v)
                    }

                    // Optional Toggle: Remove `action=wait` & `time` from System Prompt `computer_use` tool
                    Button(action: {
                        vm.pushConfig(disableWaitTool: !vm.disableWaitToolDraft)
                    }) {
                        Text(vm.disableWaitToolDraft ? "🚫去掉Wait" : "⏳Wait:保留")
                            .font(.system(size: 9.5, weight: .bold, design: .rounded))
                            .foregroundColor(vm.disableWaitToolDraft ? .black : .white.opacity(0.84))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 3)
                            .background(
                                vm.disableWaitToolDraft
                                    ? Color(red: 1.0, green: 0.56, blue: 0.34)
                                    : Color.white.opacity(0.10)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 5)
                                    .stroke(
                                        vm.disableWaitToolDraft
                                            ? Color(red: 1.0, green: 0.56, blue: 0.34)
                                            : Color.white.opacity(0.22),
                                        lineWidth: 0.8
                                    )
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 5))
                    }
                    .buttonStyle(.plain)
                    .help("开启「🚫去掉Wait」后，从 System Prompt 的 computer_use 工具定义中彻底移除 wait 动作与 time 参数，避免模型主动输出 wait 2000~5000ms 等待")
                }

                // ---------------- Row 3B: Thinking Mode / Effort (Non-Think default, low, medium, xhigh) + Budget (100) ----------------
                HStack(spacing: 6) {
                    Text("思考:")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(.white.opacity(0.76))

                    ForEach([
                        ("non-thinking", "Non-Think"),
                        ("low", "Low"),
                        ("medium", "Medium"),
                        ("xhigh", "XHigh")
                    ], id: \.0) { key, title in
                        let selected = (vm.thinkingChoiceDraft == key)
                        Button(action: {
                            vm.pushConfig(thinkingChoice: key)
                        }) {
                            Text(title)
                                .font(.system(size: 9.5, weight: selected ? .bold : .medium, design: .rounded))
                                .foregroundColor(selected ? .black : .white.opacity(0.82))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2.5)
                                .background(
                                    selected
                                        ? (key == "non-thinking"
                                            ? Color(red: 0.36, green: 0.90, blue: 0.66)
                                            : Color(red: 0.48, green: 0.74, blue: 1.0))
                                        : Color.white.opacity(0.09)
                                )
                                .clipShape(RoundedRectangle(cornerRadius: 5))
                        }
                        .buttonStyle(.plain)
                    }

                    Spacer(minLength: 4)

                    HStack(spacing: 4) {
                        Text("Budget")
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundColor(.white.opacity(vm.thinkingChoiceDraft == "non-thinking" ? 0.45 : 0.85))
                        Button("-") {
                            vm.pushConfig(thinkingBudget: max(20, vm.thinkingBudgetDraft - 20))
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                        .frame(width: 18, height: 18)
                        .background(Color.white.opacity(0.11))
                        .clipShape(RoundedRectangle(cornerRadius: 4))

                        Text("\(vm.thinkingBudgetDraft)t")
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundColor(
                                vm.thinkingChoiceDraft == "non-thinking"
                                    ? .white.opacity(0.55)
                                    : Color(red: 0.56, green: 0.84, blue: 1.0)
                            )
                            .frame(width: 34)

                        Button("+") {
                            vm.pushConfig(thinkingBudget: min(1024, vm.thinkingBudgetDraft + 20))
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                        .frame(width: 18, height: 18)
                        .background(Color.white.opacity(0.11))
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                    }

                    Spacer(minLength: 3)

                    // Optional Mode: Continue After Done (`Done后续聊` vs `Done后清空`)
                    Button(action: {
                        vm.pushConfig(continueAfterDone: !vm.continueAfterDoneDraft)
                    }) {
                        let turnCnt = vm.state.user_turn_count ?? 0
                        let labelTxt = vm.continueAfterDoneDraft
                            ? (turnCnt > 0 ? "Done后:续聊(\(turnCnt)轮)" : "Done后:续聊")
                            : "Done后:清空"
                        Text(labelTxt)
                            .font(.system(size: 9.5, weight: .bold, design: .rounded))
                            .foregroundColor(vm.continueAfterDoneDraft ? .black : .white.opacity(0.84))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 3)
                            .background(
                                vm.continueAfterDoneDraft
                                    ? Color(red: 0.30, green: 0.92, blue: 0.84)
                                    : Color.white.opacity(0.10)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 5)
                                    .stroke(
                                        vm.continueAfterDoneDraft
                                            ? Color(red: 0.30, green: 0.92, blue: 0.84)
                                            : Color.white.opacity(0.22),
                                        lineWidth: 0.8
                                    )
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 5))
                    }
                    .buttonStyle(.plain)
                    .help("切换 Done 后行为：「Done后:续聊」= 任务完成后不清空上下文，继续开口直接新增一轮 User 对话；「Done后:清空」= 完成后自动清空开启新任务")

                    // Optional Feature: `reply` Dialogue Tool (`Reply对话:开` vs `Reply对话:关`)
                    Button(action: {
                        vm.pushConfig(enableReplyTool: !vm.enableReplyToolDraft)
                    }) {
                        Text(vm.enableReplyToolDraft ? "💬Reply:开" : "💬Reply:关")
                            .font(.system(size: 9.5, weight: .bold, design: .rounded))
                            .foregroundColor(vm.enableReplyToolDraft ? .black : .white.opacity(0.84))
                            .padding(.horizontal, 6.5)
                            .padding(.vertical, 3)
                            .background(
                                vm.enableReplyToolDraft
                                    ? Color(red: 0.98, green: 0.78, blue: 0.24)
                                    : Color.white.opacity(0.10)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 5)
                                    .stroke(
                                        vm.enableReplyToolDraft
                                            ? Color(red: 0.98, green: 0.78, blue: 0.24)
                                            : Color.white.opacity(0.22),
                                        lineWidth: 0.8
                                    )
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 5))
                    }
                    .buttonStyle(.plain)
                    .help("开启后在 System Prompt 注入 reply 对话工具：非指令性对话自动在下方大字弹窗回复；若有未做完的 GUI 操作，回复后立即继续做完")
                }

                // ---------------- Row 3C: Skydive Silero-VAD Waveform (Gated-In Audio Highlight) + Local Streaming ASR ----------------
                HStack(spacing: 7) {
                    // Left: Live 56-bar VAD Oscilloscope highlighting exact frames fed into Skydive-4T
                    VStack(alignment: .leading, spacing: 2.5) {
                        HStack(spacing: 4) {
                            Circle()
                                .fill((vm.state.vad_active ?? false) ? Color(red: 0.20, green: 0.96, blue: 0.64) : Color.white.opacity(0.28))
                                .frame(width: 6, height: 6)
                            Text((vm.state.vad_active ?? false) ? "VAD采集中(送入模型)" : "VAD波形(绿=送入模型)")
                                .font(.system(size: 9, weight: .bold))
                                .foregroundColor((vm.state.vad_active ?? false) ? Color(red: 0.26, green: 0.96, blue: 0.68) : .white.opacity(0.75))
                            Spacer(minLength: 2)
                            Text(String(format: "p=%.2f·%.1fx", vm.state.vad_prob ?? 0.0, vm.state.vad_gain ?? 2.8))
                                .font(.system(size: 8.5, weight: .medium, design: .monospaced))
                                .foregroundColor(.white.opacity(0.60))
                        }
                        VADWaveformCanvasView(
                            bars: vm.state.vad_wave_bars ?? Array(repeating: 0.03, count: 56),
                            gated: vm.state.vad_wave_gated ?? Array(repeating: 0, count: 56),
                            vadActive: vm.state.vad_active ?? false
                        )
                        .frame(height: 22)
                        .background(Color.black.opacity(0.34))
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                    }
                    .frame(width: 244)

                    // Right: Local Small Streaming Bilingual ASR (Sherpa-Zipformer int8) + Sent Utterance Mini-Wave
                    VStack(alignment: .leading, spacing: 2.5) {
                        HStack(spacing: 5) {
                            let isStreamingASR = (vm.state.asr_streaming ?? false)
                            Text(isStreamingASR ? "流式ASR ▋" : "本地流式ASR")
                                .font(.system(size: 9, weight: .bold))
                                .foregroundColor(isStreamingASR ? .black : Color(red: 0.54, green: 0.84, blue: 1.0))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(
                                    isStreamingASR
                                        ? Color(red: 0.28, green: 0.88, blue: 0.98)
                                        : Color(red: 0.36, green: 0.68, blue: 1.0).opacity(0.18)
                                )
                                .clipShape(RoundedRectangle(cornerRadius: 3.5))

                            if let dur = vm.state.last_utt_dur_s, dur > 0.05 {
                                Text(String(format: "已送入 %.2fs", dur))
                                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                                    .foregroundColor(Color(red: 0.34, green: 0.92, blue: 0.66))
                            }
                            if let uBars = vm.state.last_utt_bars, !uBars.isEmpty {
                                MiniUtteranceBarsView(bars: uBars)
                                    .frame(width: 56, height: 11)
                            }
                            Spacer(minLength: 0)
                        }

                        let asrTxt = (vm.state.asr_text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        let isStreamingNow = (vm.state.asr_streaming ?? false)
                        HStack(spacing: 4) {
                            Text(
                                !asrTxt.isEmpty
                                    ? (isStreamingNow ? "🗣️ \(asrTxt)▋" : "🗣️ \(asrTxt)")
                                    : ((vm.state.vad_active ?? false) ? "正在听取语音并流式转写..." : "等待语音输入 (Sherpa-Zipformer 本地实时流式识别)")
                            )
                            .font(.system(size: 10, weight: asrTxt.isEmpty ? .regular : .semibold))
                            .foregroundColor(asrTxt.isEmpty ? .white.opacity(0.42) : .white.opacity(0.96))
                            .lineLimit(1)
                            .truncationMode(.head)
                            Spacer(minLength: 0)
                        }
                        .frame(height: 20)
                        .padding(.horizontal, 6)
                        .background(Color.black.opacity(0.32))
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                    }
                }
                .padding(.horizontal, 6)
                .padding(.vertical, 4)
                .background(Color.white.opacity(0.05))
                .clipShape(RoundedRectangle(cornerRadius: 7))

                // ---------------- Row 4: Current Action + Multi-Task Selector + Brief/Detailed Trajectory ----------------
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text("当前:")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(Color(red: 0.46, green: 0.76, blue: 1.0))
                        Text(vm.state.current_action)
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundColor(.white.opacity(0.95))
                            .lineLimit(1)
                            .truncationMode(.tail)
                        Spacer()
                        Text("防截屏 ON")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundColor(Color(red: 0.30, green: 0.90, blue: 0.65).opacity(0.85))
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3.5)
                    .background(Color.white.opacity(0.07))
                    .clipShape(RoundedRectangle(cornerRadius: 6))

                    // Multi-Task History Selector + Brief (Default) / Detailed Toggle
                    HStack(spacing: 5) {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 4) {
                                taskChip(
                                    label: "当前 #\(vm.state.current_task_id ?? 1)",
                                    selected: vm.selectedTaskFilter == 0
                                ) {
                                    vm.selectedTaskFilter = 0
                                }
                                taskChip(
                                    label: "全部(\(allTasks.count))",
                                    selected: vm.selectedTaskFilter == -1
                                ) {
                                    vm.selectedTaskFilter = -1
                                }
                                ForEach(allTasks.reversed()) { t in
                                    let stepCnt = t.steps.count
                                    taskChip(
                                        label: "#\(t.task_id) \(t.status)(\(stepCnt))",
                                        selected: vm.selectedTaskFilter == t.task_id
                                    ) {
                                        vm.selectedTaskFilter = t.task_id
                                    }
                                }
                            }
                        }

                        Spacer(minLength: 4)

                        // Brief (默认简介显示) vs Detailed (完整详情显示)
                        HStack(spacing: 2) {
                            Button(action: {
                                if vm.isDetailedTrajectory {
                                    vm.isDetailedTrajectory = false
                                    onUpdateLayout(vm.isCollapsed, false)
                                }
                            }) {
                                Text("简洁")
                                    .font(.system(size: 9.5, weight: !vm.isDetailedTrajectory ? .bold : .medium))
                                    .foregroundColor(!vm.isDetailedTrajectory ? .black : .white.opacity(0.75))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(!vm.isDetailedTrajectory ? Color(red: 0.38, green: 0.88, blue: 0.66) : Color.clear)
                                    .clipShape(RoundedRectangle(cornerRadius: 4))
                            }
                            .buttonStyle(.plain)

                            Button(action: {
                                if !vm.isDetailedTrajectory {
                                    vm.isDetailedTrajectory = true
                                    onUpdateLayout(vm.isCollapsed, true)
                                }
                            }) {
                                Text("详细")
                                    .font(.system(size: 9.5, weight: vm.isDetailedTrajectory ? .bold : .medium))
                                    .foregroundColor(vm.isDetailedTrajectory ? .black : .white.opacity(0.75))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(vm.isDetailedTrajectory ? Color(red: 0.48, green: 0.76, blue: 1.0) : Color.clear)
                                    .clipShape(RoundedRectangle(cornerRadius: 4))
                            }
                            .buttonStyle(.plain)
                        }
                        .padding(1.5)
                        .background(Color.white.opacity(0.10))
                        .clipShape(RoundedRectangle(cornerRadius: 5))
                    }

                    // Trajectory Feed (Default Brief 1-line OR Expanded Multi-Task Detailed Cards)
                    ScrollViewReader { proxy in
                        ScrollView(.vertical, showsIndicators: true) {
                            LazyVStack(alignment: .leading, spacing: vm.isDetailedTrajectory ? 5 : 3) {
                                let groups = displayedTasks
                                let totalSteps = groups.reduce(0) { $0 + $1.steps.count }
                                if totalSteps == 0 {
                                    Text("当前任务暂无轨迹 — 点击「▶ 开始」后直接开口说话控制 Mac（停止后再开始将自动创建新任务）")
                                        .font(.system(size: 10))
                                        .foregroundColor(.white.opacity(0.45))
                                        .padding(.vertical, 6)
                                } else {
                                    ForEach(groups) { task in
                                        if groups.count > 1 || vm.isDetailedTrajectory {
                                            HStack(spacing: 6) {
                                                Text("━━ \(task.title) [\(task.status)]")
                                                    .font(.system(size: 9.5, weight: .bold, design: .rounded))
                                                    .foregroundColor(taskStatusColor(task.status))
                                                Text("开始于 \(task.started_at) · 共 \(task.steps.count) 步")
                                                    .font(.system(size: 9, design: .monospaced))
                                                    .foregroundColor(.white.opacity(0.50))
                                                Spacer()
                                            }
                                            .padding(.top, 2)
                                        }

                                        ForEach(task.steps) { item in
                                            if !vm.isDetailedTrajectory {
                                                briefStepRow(item: item, showTaskTag: groups.count > 1)
                                                    .id(item.id)
                                            } else {
                                                detailedStepCard(item: item)
                                                    .id(item.id)
                                            }
                                        }
                                    }
                                }
                            }
                            .padding(.horizontal, 6)
                            .padding(.vertical, 4)
                        }
                        .frame(height: vm.isDetailedTrajectory ? 210 : 76)
                        .background(Color.black.opacity(0.28))
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .onChange(of: vm.state.trajectory.count) { _, _ in
                            if vm.selectedTaskFilter == 0 || vm.selectedTaskFilter == -1 {
                                if let lastId = displayedTasks.last?.steps.last?.id {
                                    withAnimation(.easeOut(duration: 0.12)) {
                                        proxy.scrollTo(lastId, anchor: .bottom)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        .padding(.horizontal, 11)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(Color(red: 0.08, green: 0.09, blue: 0.13).opacity(0.91))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .stroke(Color.white.opacity(0.16), lineWidth: 1)
                )
        )
    }

    @ViewBuilder
    private func briefStepRow(item: TrajectoryItem, showTaskTag: Bool) -> some View {
        HStack(spacing: 5) {
            if showTaskTag {
                Text("T\(item.task_id ?? 1)")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(Color(red: 0.72, green: 0.78, blue: 1.0))
            }
            Text("#\(item.step)")
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .foregroundColor(.white.opacity(0.55))
                .frame(width: 24, alignment: .leading)
            Text(item.badge)
                .font(.system(size: 9, weight: .semibold))
                .foregroundColor((item.phase.contains("voice") || item.phase.contains("followup")) ? Color(red: 0.25, green: 0.92, blue: 0.68) : Color(red: 0.56, green: 0.78, blue: 1.0))
                .padding(.horizontal, 4)
                .padding(.vertical, 1)
                .background(Color.white.opacity(0.08))
                .clipShape(RoundedRectangle(cornerRadius: 3))
            if let thTok = item.thinking_tokens, thTok > 0 {
                Text("思\(thTok)t")
                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(Color(red: 0.72, green: 0.86, blue: 1.0))
            }
            Text(String(format: "%.0fms", item.latency_ms))
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .foregroundColor(item.latency_ms < 500.0 ? Color(red: 0.35, green: 0.94, blue: 0.62) : Color(red: 0.98, green: 0.82, blue: 0.35))
                .frame(width: 44, alignment: .trailing)
            Text(item.command)
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(.white.opacity(0.90))
                .lineLimit(1)
                .truncationMode(.tail)
            Spacer(minLength: 0)
        }
    }

    @ViewBuilder
    private func detailedStepCard(item: TrajectoryItem) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 5) {
                Text("任务#\(item.task_id ?? 1) · Step #\(item.step)")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.white.opacity(0.90))
                Text(item.badge)
                    .font(.system(size: 8.5, weight: .semibold))
                    .foregroundColor((item.phase.contains("voice") || item.phase.contains("followup")) ? Color(red: 0.25, green: 0.92, blue: 0.68) : Color(red: 0.56, green: 0.78, blue: 1.0))
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1)
                    .background(Color.white.opacity(0.09))
                    .clipShape(RoundedRectangle(cornerRadius: 3))
                if let tl = item.thinking_label, tl != "non-thinking" {
                    Text("Think:\(tl)")
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(Color(red: 0.62, green: 0.84, blue: 1.0))
                }
                Spacer()
                Text(String(
                    format: "Mac %.0fms | Srv %.0fms (PF %.0f/Dec %.0f) | MTP %.1fx | Ctx %d | %@",
                    item.latency_ms,
                    item.server_ms,
                    item.prefill_ms ?? 0.0,
                    item.decode_ms ?? 0.0,
                    item.mtp_tpv ?? 0.0,
                    item.context_tokens ?? 0,
                    item.ts_str
                ))
                .font(.system(size: 8.5, design: .monospaced))
                .foregroundColor(.white.opacity(0.62))
            }

            if let asr = item.asr_text, !asr.isEmpty {
                HStack(spacing: 6) {
                    Text(String(format: "🗣️ VAD语音(%.2fs): 「%@」", item.audio_dur_s ?? 0.0, asr))
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundColor(Color(red: 0.34, green: 0.95, blue: 0.72))
                    if let uBars = item.utt_bars, !uBars.isEmpty {
                        MiniUtteranceBarsView(bars: uBars)
                            .frame(width: 68, height: 12)
                    }
                    Spacer(minLength: 0)
                }
            }

            if let th = item.thinking_text, !th.isEmpty {
                Text("💭 Think: \(th)")
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundColor(Color(red: 0.68, green: 0.85, blue: 1.0).opacity(0.92))
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let act = item.action_text, !act.isEmpty {
                Text("🎯 \(act)")
                    .font(.system(size: 9.5))
                    .foregroundColor(.white.opacity(0.86))
                    .fixedSize(horizontal: false, vertical: true)
            }

            Text("⚡ 执行: \((item.exec_detail?.isEmpty == false) ? item.exec_detail! : item.command)")
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .foregroundColor(Color(red: 0.36, green: 0.94, blue: 0.66))

            if let tc = item.tool_call_raw, !tc.isEmpty {
                Text(tc)
                    .font(.system(size: 8.5, design: .monospaced))
                    .foregroundColor(.white.opacity(0.52))
                    .lineLimit(2)
            }
        }
        .padding(6)
        .background(Color.white.opacity(0.05))
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }

    private func taskStatusColor(_ st: String) -> Color {
        if st.contains("续聊") { return Color(red: 0.28, green: 0.92, blue: 0.84) }
        if st.contains("进行中") || st.contains("监听中") { return Color(red: 0.46, green: 0.78, blue: 1.0) }
        switch st {
        case "已完成": return Color(red: 0.25, green: 0.90, blue: 0.58)
        case "已停止": return Color(red: 0.96, green: 0.44, blue: 0.42)
        default: return Color.white.opacity(0.68)
        }
    }

    @ViewBuilder
    private func taskChip(label: String, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(label)
                .font(.system(size: 9, weight: selected ? .bold : .medium, design: .rounded))
                .foregroundColor(selected ? .black : .white.opacity(0.78))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(selected ? Color(red: 0.86, green: 0.90, blue: 0.98) : Color.white.opacity(0.08))
                .clipShape(Capsule())
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder
    private func hudButton(title: String, tint: Color, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 10.5, weight: .bold))
                .foregroundColor(active ? .black : tint)
                .padding(.horizontal, 7.5)
                .padding(.vertical, 4)
                .background(active ? tint : tint.opacity(0.15))
                .overlay(
                    RoundedRectangle(cornerRadius: 6)
                        .stroke(tint.opacity(0.45), lineWidth: 0.8)
                )
                .clipShape(RoundedRectangle(cornerRadius: 6))
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder
    private func paramStepper(label: String, value: Int, step: Int, minV: Int, maxV: Int, onChange: @escaping (Int) -> Void) -> some View {
        HStack(spacing: 3.5) {
            Text(label)
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundColor(.white.opacity(0.72))
            Button("-") { onChange(max(minV, value - step)) }
                .buttonStyle(.plain)
                .font(.system(size: 11, weight: .bold, design: .monospaced))
                .foregroundColor(.white)
                .frame(width: 17, height: 17)
                .background(Color.white.opacity(0.11))
                .clipShape(RoundedRectangle(cornerRadius: 4))

            Text("\(value)")
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundColor(.white)
                .frame(width: 20)

            Button("+") { onChange(min(maxV, value + step)) }
                .buttonStyle(.plain)
                .font(.system(size: 11, weight: .bold, design: .monospaced))
                .foregroundColor(.white)
                .frame(width: 17, height: 17)
                .background(Color.white.opacity(0.11))
                .clipShape(RoundedRectangle(cornerRadius: 4))
        }
    }
}

struct SkydiveReplyPopupView: View {
    @ObservedObject var vm: HUDViewModel

    var body: some View {
        let txt = (vm.state.reply_text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let continuing = (vm.state.reply_continuing_task ?? false)
        let ts = vm.state.reply_ts ?? ""

        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 8) {
                Text("💬 Skydive-4T 回复")
                    .font(.system(size: 13.5, weight: .heavy, design: .rounded))
                    .foregroundColor(Color(red: 0.30, green: 0.96, blue: 0.78))

                Text(continuing ? "⚡ 回复后继续执行未完成的操作" : "✓ 对话回复")
                    .font(.system(size: 11, weight: .bold, design: .rounded))
                    .foregroundColor(continuing ? .black : Color(red: 0.58, green: 0.86, blue: 1.0))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 2.5)
                    .background(
                        continuing
                            ? Color(red: 0.98, green: 0.78, blue: 0.24)
                            : Color(red: 0.32, green: 0.68, blue: 1.0).opacity(0.22)
                    )
                    .clipShape(Capsule())

                if !ts.isEmpty {
                    Text(ts)
                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        .foregroundColor(.white.opacity(0.55))
                }

                Spacer()

                Button(action: {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(txt, forType: .string)
                }) {
                    Text("复制")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(.white.opacity(0.85))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color.white.opacity(0.11))
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)

                Button(action: {
                    vm.dismissReplyPopup()
                }) {
                    Text("✕ 关闭")
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundColor(.white)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 3)
                        .background(Color(red: 0.94, green: 0.34, blue: 0.36).opacity(0.82))
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)
            }

            ScrollView(.vertical, showsIndicators: true) {
                Text(txt.isEmpty ? "…" : txt)
                    .font(.system(size: 17.5, weight: .semibold, design: .rounded))
                    .foregroundColor(.white)
                    .lineSpacing(5.5)
                    .multilineTextAlignment(.leading)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 2)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 13)
        .background(
            RoundedRectangle(cornerRadius: 15, style: .continuous)
                .fill(Color(red: 0.05, green: 0.08, blue: 0.14).opacity(0.96))
                .overlay(
                    RoundedRectangle(cornerRadius: 15, style: .continuous)
                        .stroke(
                            LinearGradient(
                                colors: [
                                    Color(red: 0.24, green: 0.96, blue: 0.76),
                                    Color(red: 0.38, green: 0.74, blue: 1.0)
                                ],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            ),
                            lineWidth: 2.0
                        )
                )
                .shadow(color: Color(red: 0.16, green: 0.86, blue: 0.72).opacity(0.32), radius: 12, x: 0, y: 6)
        )
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    var panel: HUDPanel!
    var replyPanel: HUDPanel!
    var vm: HUDViewModel!
    var isReplyPanelShown: Bool = false
    var currentReplyHeight: CGFloat = 128
    let panelWidth: CGFloat = 596
    let briefExpandedHeight: CGFloat = 326
    let detailedExpandedHeight: CGFloat = 466
    let collapsedHeight: CGFloat = 44

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        var port = 18099
        let args = CommandLine.arguments
        if let idx = args.firstIndex(of: "--port"), idx + 1 < args.count, let p = Int(args[idx + 1]) {
            port = p
        }
        vm = HUDViewModel(port: port)

        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let initX = screenFrame.midX - panelWidth / 2.0
        let initY = screenFrame.maxY - briefExpandedHeight - 8.0
        let rect = NSRect(x: initX, y: initY, width: panelWidth, height: briefExpandedHeight)

        panel = HUDPanel(
            contentRect: rect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .statusBar
        panel.hidesOnDeactivate = false
        panel.isFloatingPanel = true
        panel.becomesKeyOnlyIfNeeded = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]

        // CRITICAL: Hardware WindowServer exclusion — 100% invisible to ScreenCaptureKit & CGDisplayCreateImage!
        panel.sharingType = .none

        let root = SkydiveHUDRootView(vm: vm) { [weak self] collapsed, detailed in
            self?.resizePanel(collapsed: collapsed, detailed: detailed)
        }
        panel.contentView = NSHostingView(rootView: root)
        panel.orderFrontRegardless()
        vm.windowID = panel.windowNumber

        // Secondary Popup Reply Window anchored directly BELOW `panel` (also 100% screenshot-excluded!)
        let replyRect = NSRect(x: rect.origin.x, y: rect.minY - currentReplyHeight - 8.0, width: panelWidth, height: currentReplyHeight)
        replyPanel = HUDPanel(
            contentRect: replyRect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        replyPanel.isOpaque = false
        replyPanel.backgroundColor = .clear
        replyPanel.hasShadow = true
        replyPanel.level = .statusBar
        replyPanel.hidesOnDeactivate = false
        replyPanel.isFloatingPanel = true
        replyPanel.becomesKeyOnlyIfNeeded = true
        replyPanel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        replyPanel.sharingType = .none
        replyPanel.contentView = NSHostingView(rootView: SkydiveReplyPopupView(vm: vm))

        NotificationCenter.default.addObserver(
            forName: NSWindow.didMoveNotification,
            object: panel,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.repositionReplyPanel(animate: false)
            }
        }

        vm.onReplyPopupUpdate = { [weak self] shouldShow, text in
            self?.updateReplyPopup(show: shouldShow, text: text)
        }

        let bundleParent = Bundle.main.bundleURL.deletingLastPathComponent()
        let repoBase = FileManager.default.fileExists(atPath: bundleParent.deletingLastPathComponent().appendingPathComponent("open-skydive").path)
            ? bundleParent.deletingLastPathComponent()
            : bundleParent
        let metaPath = repoBase.appendingPathComponent("runs/hud_window_meta.json")
        try? FileManager.default.createDirectory(at: metaPath.deletingLastPathComponent(), withIntermediateDirectories: true)
        let meta: [String: Any] = [
            "pid": ProcessInfo.processInfo.processIdentifier,
            "window_number": panel.windowNumber,
            "bundle_id": Bundle.main.bundleIdentifier ?? "org.skydive-neo.hud",
            "sharing_type_none": (panel.sharingType == .none),
            "frame_x": Double(panel.frame.origin.x),
            "frame_y": Double(panel.frame.origin.y),
            "frame_w": Double(panel.frame.size.width),
            "frame_h": Double(panel.frame.size.height),
        ]
        if let d = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted]) {
            try? d.write(to: metaPath)
        }
    }

    private func estimateReplyPopupHeight(for text: String) -> CGFloat {
        let lines = text.components(separatedBy: .newlines).reduce(0) { acc, line in
            acc + max(1, Int(ceil(Double(max(1, line.count)) / 27.0)))
        }
        let bodyH = CGFloat(max(1, lines)) * 26.0
        return min(240.0, max(112.0, 62.0 + bodyH))
    }

    private func repositionReplyPanel(animate: Bool) {
        guard let panel = panel, let replyPanel = replyPanel else { return }
        let mainFrame = panel.frame
        let targetY = max(12.0, mainFrame.minY - currentReplyHeight - 8.0)
        let rFrame = NSRect(x: mainFrame.origin.x, y: targetY, width: panelWidth, height: currentReplyHeight)
        replyPanel.setFrame(rFrame, display: true, animate: animate)
    }

    private func updateReplyPopup(show: Bool, text: String) {
        guard let replyPanel = replyPanel else { return }
        if show {
            let nextH = estimateReplyPopupHeight(for: text)
            let heightChanged = abs(nextH - currentReplyHeight) > 2.0
            currentReplyHeight = nextH
            if !isReplyPanelShown || heightChanged {
                repositionReplyPanel(animate: isReplyPanelShown)
            }
            if !isReplyPanelShown {
                isReplyPanelShown = true
                replyPanel.orderFrontRegardless()
            }
        } else if isReplyPanelShown {
            isReplyPanelShown = false
            replyPanel.orderOut(nil)
        }
    }

    private func resizePanel(collapsed: Bool, detailed: Bool) {
        guard let panel = panel else { return }
        let oldFrame = panel.frame
        let newH = collapsed ? collapsedHeight : (detailed ? detailedExpandedHeight : briefExpandedHeight)
        let newY = oldFrame.maxY - newH
        let newFrame = NSRect(x: oldFrame.origin.x, y: newY, width: panelWidth, height: newH)
        panel.setFrame(newFrame, display: true, animate: true)
        if isReplyPanelShown {
            let targetY = max(12.0, newFrame.minY - currentReplyHeight - 8.0)
            replyPanel.setFrame(NSRect(x: newFrame.origin.x, y: targetY, width: panelWidth, height: currentReplyHeight), display: true, animate: true)
        }
    }
}

@main
struct SkydiveHUDMain {
    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.run()
    }
}
