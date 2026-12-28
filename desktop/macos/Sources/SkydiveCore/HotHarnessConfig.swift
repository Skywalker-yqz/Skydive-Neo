import CryptoKit
import Foundation

/// Watches `Config/hot_harness.json` (or `~/.skydiveneo/hot_harness.json`) by `mtime` + SHA-256 digest
/// so System Prompt, user-turn wrappers, and harness continuation/reply rules can be edited live on disk
/// and pushed to the remote GPU inference server (`/v1/duplex/hot_reload`) in ~10ms with ZERO restarts!
public final class HotHarnessFileWatcher: @unchecked Sendable {
    public static let shared = HotHarnessFileWatcher()

    private let lock = NSLock()
    private var cachedDict: [String: Any]?
    private var cachedHash: String = ""
    private var lastSyncedToServerHash: String = ""
    private var lastCheckUptime: TimeInterval = 0
    private var cachedMTime: Date?
    private var resolvedPath: String = ""

    private init() {
        _ = reloadIfNeededLocked(force: true)
    }

    public static func candidatePaths() -> [URL] {
        var urls: [URL] = []
        if let envPath = ProcessInfo.processInfo.environment["SKYDIVE_HOT_HARNESS_JSON"],
           !envPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            urls.append(URL(fileURLWithPath: envPath))
        }
        let homeOverride = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".skydiveneo/hot_harness.json")
        urls.append(homeOverride)
        let repoConfig = HyperparameterConfig.defaultRepoBaseDir()
            .appendingPathComponent("Config/hot_harness.json")
        urls.append(repoConfig)
        if let bundled = Bundle.main.url(forResource: "hot_harness", withExtension: "json") {
            urls.append(bundled)
        }
        return urls
    }

    private func reloadIfNeededLocked(force: Bool = false) -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        if !force && (now - lastCheckUptime) < 0.35 {
            return false
        }
        lastCheckUptime = now

        let fm = FileManager.default
        guard let activeURL = Self.candidatePaths().first(where: { fm.fileExists(atPath: $0.path) }) else {
            return false
        }
        let attrs = try? fm.attributesOfItem(atPath: activeURL.path)
        let mtime = attrs?[.modificationDate] as? Date
        if !force, activeURL.path == resolvedPath, let mtime, let prevM = cachedMTime, mtime == prevM {
            return false
        }
        guard let rawData = try? Data(contentsOf: activeURL),
              let obj = try? JSONSerialization.jsonObject(with: rawData) as? [String: Any] else {
            return false
        }
        let digest = SHA256.hash(data: rawData).prefix(6).map { String(format: "%02x", $0) }.joined()
        let changed = (digest != cachedHash)
        resolvedPath = activeURL.path
        cachedMTime = mtime
        cachedDict = obj
        cachedHash = digest
        return changed
    }

    public func currentSnapshot() -> (dict: [String: Any]?, hash: String, path: String) {
        lock.lock()
        defer { lock.unlock() }
        _ = reloadIfNeededLocked(force: false)
        return (cachedDict, cachedHash, resolvedPath)
    }

    /// Marks `hash` as synced with the remote server (e.g. after `/v1/duplex/reset`, `/config`, or `/hot_reload`).
    public func markSynced(hash: String) {
        lock.lock()
        defer { lock.unlock() }
        if !hash.isEmpty {
            lastSyncedToServerHash = hash
        }
    }

    /// If `hot_harness.json` changed on disk since the last push to the remote server, returns `(dict, hash)`.
    public func pendingUnsyncedOverride() -> (dict: [String: Any], hash: String)? {
        lock.lock()
        defer { lock.unlock() }
        _ = reloadIfNeededLocked(force: false)
        guard let dict = cachedDict, !cachedHash.isEmpty, cachedHash != lastSyncedToServerHash else {
            return nil
        }
        return (dict, cachedHash)
    }

    public func matchesAutonomousContinuation(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return false }
        let snap = currentSnapshot().dict
        let rules = snap?["harness_rules"] as? [String: Any]
        if let enabled = rules?["auto_continue_autonomous_self_talk"] as? Bool, !enabled {
            return false
        }
        let patterns = (rules?["autonomous_continuation_patterns"] as? [String]) ?? [
            "让我", "我先", "我来", "我现在", "接下来", "换一种", "换个", "试试", "尝试", "重新", "继续", "正在", "先把", "let me", "i will", "i'll"
        ]
        return patterns.contains { !$0.isEmpty && trimmed.contains($0.lowercased()) }
    }
}
