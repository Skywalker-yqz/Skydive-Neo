import SwiftUI
import SkydiveMacPlatform

/// In-memory summaries of this app session. Nothing is saved by this view.
struct SessionHistoryView: View {
    @ObservedObject var orchestrator: SkydiveNeoOrchestrator
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Session history · 会话历史").font(.title2.bold())
            Text("仅保留本次运行期间的操作摘要。").foregroundStyle(.secondary)
            List {
                ForEach(orchestrator.tasks) { item in
                    Section {
                        ForEach(item.steps) { step in
                            VStack(alignment: .leading, spacing: 4) {
                                Text("\(step.timestampStr)   \(step.badge)   \(Int(step.latencyMs)) ms")
                                    .font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary)
                                Text(step.summary).textSelection(.enabled)
                            }.padding(.vertical, 4)
                        }
                    } header: {
                        Text("\(item.title)  ·  \(item.status)")
                    }
                }
            }
        }.padding().frame(minWidth: 520, minHeight: 360)
    }
}
