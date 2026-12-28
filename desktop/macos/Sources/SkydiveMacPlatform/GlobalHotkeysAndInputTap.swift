import AppKit
import Carbon
import CoreGraphics
import Foundation
import SkydiveCore

/// Global hotkey manager (Option+Space Push-to-Talk, Option+Command+K Toggle Composer)
/// plus dual-redundant `CGEventTap` + `NSEvent` global/local monitors for `Esc × 2` pause/emergency stop.
public final class GlobalHotkeysAndInputTap: @unchecked Sendable {
    public let killSwitch = DoubleEscapeKillSwitch(windowSeconds: 0.65)

    private var eventHandlerRef: EventHandlerRef?
    private var talkHotKeyRef: EventHotKeyRef?
    private var composerHotKeyRef: EventHotKeyRef?
    private var tap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var globalKeyMonitor: Any?
    private var localKeyMonitor: Any?
    private var escKeyPollTimer: DispatchSourceTimer?
    private let escDedupLock = NSLock()
    private var lastRawEscMono: TimeInterval = -10.0
    private var prevPolledEscDown: Bool = false

    public var onPushToTalkDown: (() -> Void)?
    public var onPushToTalkUp: (() -> Void)?
    public var onToggleComposer: (() -> Void)?
    public var onEmergencyStop: (() -> Void)?
    public var onSingleEscape: (() -> Void)?
    public var onHumanMouseMoved: ((CGPoint) -> Void)?

    public var isEventTapInstalled: Bool {
        tap != nil
    }

    public init() {}

    deinit {
        stop()
    }

    @MainActor
    public func start() {
        installCarbonHotkeys()
        installInputTap()
        installAppKitEscapeMonitors()
        installEscapeKeyStatePoller()
    }

    public func stop() {
        if let r = talkHotKeyRef { UnregisterEventHotKey(r); talkHotKeyRef = nil }
        if let r = composerHotKeyRef { UnregisterEventHotKey(r); composerHotKeyRef = nil }
        if let h = eventHandlerRef { RemoveEventHandler(h); eventHandlerRef = nil }
        if let t = tap { CGEvent.tapEnable(tap: t, enable: false) }
        if let s = runLoopSource { CFRunLoopRemoveSource(CFRunLoopGetMain(), s, .commonModes) }
        tap = nil
        runLoopSource = nil
        if let gm = globalKeyMonitor {
            NSEvent.removeMonitor(gm)
            globalKeyMonitor = nil
        }
        if let lm = localKeyMonitor {
            NSEvent.removeMonitor(lm)
            localKeyMonitor = nil
        }
        if let tm = escKeyPollTimer {
            tm.cancel()
            escKeyPollTimer = nil
        }
        prevPolledEscDown = false
    }

    fileprivate func handleHumanEscapeKeyDown(isRepeat: Bool) {
        if isRepeat { return }
        let now = ProcessInfo.processInfo.systemUptime
        if (now - MacOSActionExecutor.lastSyntheticEscapeMono) < 0.080 {
            return
        }
        escDedupLock.lock()
        // Deduplicate identical physical Esc keyDown seen by keyState poller, CGEventTap, and NSEvent monitor
        if now - lastRawEscMono < 0.035 {
            escDedupLock.unlock()
            return
        }
        lastRawEscMono = now
        escDedupLock.unlock()

        onSingleEscape?()
        if killSwitch.registerEscapePress(at: now) {
            onEmergencyStop?()
        }
    }

    private func installEscapeKeyStatePoller() {
        guard escKeyPollTimer == nil else { return }
        prevPolledEscDown = CGEventSource.keyState(.combinedSessionState, key: 53)
            || CGEventSource.keyState(.hidSystemState, key: 53)
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .userInteractive))
        timer.schedule(deadline: .now() + .milliseconds(10), repeating: .milliseconds(10), leeway: .milliseconds(2))
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            let downNow = CGEventSource.keyState(.combinedSessionState, key: 53)
                || CGEventSource.keyState(.hidSystemState, key: 53)
            if downNow && !self.prevPolledEscDown {
                self.prevPolledEscDown = true
                self.handleHumanEscapeKeyDown(isRepeat: false)
            } else if !downNow && self.prevPolledEscDown {
                self.prevPolledEscDown = false
            }
        }
        timer.resume()
        escKeyPollTimer = timer
    }

    private func installCarbonHotkeys() {
        guard eventHandlerRef == nil else { return }
        var specs = [
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed)),
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyReleased)),
        ]
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        let handler: EventHandlerUPP = { _, eventRef, userData in
            guard let eventRef, let userData else { return noErr }
            let me = Unmanaged<GlobalHotkeysAndInputTap>.fromOpaque(userData).takeUnretainedValue()
            var hkID = EventHotKeyID()
            let status = GetEventParameter(
                eventRef,
                EventParamName(kEventParamDirectObject),
                EventParamType(typeEventHotKeyID),
                nil,
                MemoryLayout<EventHotKeyID>.size,
                nil,
                &hkID
            )
            guard status == noErr else { return noErr }
            let kind = GetEventKind(eventRef)
            if hkID.id == 1 {
                if kind == UInt32(kEventHotKeyPressed) {
                    me.onPushToTalkDown?()
                } else if kind == UInt32(kEventHotKeyReleased) {
                    me.onPushToTalkUp?()
                }
            } else if hkID.id == 2 && kind == UInt32(kEventHotKeyPressed) {
                me.onToggleComposer?()
            }
            return noErr
        }

        InstallEventHandler(GetApplicationEventTarget(), handler, specs.count, &specs, selfPtr, &eventHandlerRef)

        let sig: OSType = 0x534B4E4F // 'SKNO'
        // ID 1: Option + Space (Push-to-Talk)
        let id1 = EventHotKeyID(signature: sig, id: 1)
        RegisterEventHotKey(UInt32(kVK_Space), UInt32(optionKey), id1, GetApplicationEventTarget(), 0, &talkHotKeyRef)

        // ID 2: Option + Command + K (Open/Toggle SkydiveNeo Glass Composer)
        let id2 = EventHotKeyID(signature: sig, id: 2)
        RegisterEventHotKey(UInt32(kVK_ANSI_K), UInt32(optionKey | cmdKey), id2, GetApplicationEventTarget(), 0, &composerHotKeyRef)
    }

    @MainActor
    private func installInputTap() {
        guard tap == nil else { return }
        let types: [CGEventType] = [.keyDown, .mouseMoved]
        let mask = types.reduce(CGEventMask(0)) { $0 | (CGEventMask(1) << $1.rawValue) }
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()

        let cb: CGEventTapCallBack = { _, type, event, userInfo in
            guard let userInfo else { return Unmanaged.passUnretained(event) }
            let me = Unmanaged<GlobalHotkeysAndInputTap>.fromOpaque(userInfo).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                if let t = me.tap { CGEvent.tapEnable(tap: t, enable: true) }
                return Unmanaged.passUnretained(event)
            }
            if event.getIntegerValueField(.eventSourceUserData) == SkydiveInputTag.value {
                return Unmanaged.passUnretained(event)
            }
            if type == .keyDown {
                let code = UInt16(event.getIntegerValueField(.keyboardEventKeycode))
                if code == 53 { // Escape
                    let isRep = event.getIntegerValueField(.keyboardEventAutorepeat) != 0
                    me.handleHumanEscapeKeyDown(isRepeat: isRep)
                }
            } else if type == .mouseMoved {
                me.onHumanMouseMoved?(event.location)
            }
            return Unmanaged.passUnretained(event)
        }

        // Prefer `.defaultTap` first (authorized directly by Accessibility `AXIsProcessTrusted()`, whereas
        // `.listenOnly` on newer macOS can drop `.keyDown` without separate Input Monitoring TCC entry),
        // falling back to `.listenOnly` if `.defaultTap` is unavailable.
        let created = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .defaultTap,
            eventsOfInterest: mask,
            callback: cb,
            userInfo: selfPtr
        ) ?? CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: cb,
            userInfo: selfPtr
        )
        guard let created else { return }

        let src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, created, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), src, .commonModes)
        CGEvent.tapEnable(tap: created, enable: true)
        self.tap = created
        self.runLoopSource = src
    }

    @MainActor
    private func installAppKitEscapeMonitors() {
        if globalKeyMonitor == nil {
            globalKeyMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] ev in
                guard let self, ev.keyCode == 53 else { return }
                if ev.cgEvent?.getIntegerValueField(.eventSourceUserData) == SkydiveInputTag.value {
                    return
                }
                self.handleHumanEscapeKeyDown(isRepeat: ev.isARepeat)
            }
        }
        if localKeyMonitor == nil {
            localKeyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] ev in
                if let self, ev.keyCode == 53 {
                    if ev.cgEvent?.getIntegerValueField(.eventSourceUserData) != SkydiveInputTag.value {
                        self.handleHumanEscapeKeyDown(isRepeat: ev.isARepeat)
                    }
                }
                return ev
            }
        }
    }
}
