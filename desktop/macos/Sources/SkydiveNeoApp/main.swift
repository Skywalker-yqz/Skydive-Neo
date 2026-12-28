import AppKit
import Combine
import SwiftUI
import SkydiveCore
import SkydiveHarness
import SkydiveMacPlatform

/// Completely transparent NSHostingView subclass so AppKit never paints an opaque backing layer or shadow rect.
final class TransparentPillHostingView<Content: View>: NSHostingView<Content> {
    override var isOpaque: Bool { false }
    override var mouseDownCanMoveWindow: Bool { true }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        wantsLayer = true
        layer?.backgroundColor = NSColor.clear.cgColor
        window?.isOpaque = false
        window?.backgroundColor = .clear
        window?.hasShadow = false
        window?.invalidateShadow()
    }
}

/// Borderless, transparent, desktop-floating frosted-glass pill panel.
/// - Intercepts `.leftMouseDown` with a 4pt drag threshold so dragging ANYWHERE on the pill (including over `"Control computer"`
///   TextField, VAD bars, or frosted glass) always moves the panel smoothly, while taps (<4pt) click buttons or focus TextField!
/// - `level = .statusBar` floats cleanly above standard & floating application windows across all Spaces.
/// - `sharingType = .none` excludes this UI from macOS screenshots & screen captures at the WindowServer level.
final class FloatingPillPanel: NSPanel {
    private var isReplayingTap = false

    init<Content: View>(rootView: Content) {
        let hostView = TransparentPillHostingView(rootView: rootView)
        let size = NSSize(width: 520, height: 184)
        super.init(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        self.isOpaque = false
        self.backgroundColor = .clear
        self.hasShadow = false
        self.isMovableByWindowBackground = false
        self.level = .statusBar
        self.hidesOnDeactivate = false
        self.isReleasedWhenClosed = false
        self.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        self.sharingType = .none
        self.contentView = hostView
        self.invalidateShadow()
    }

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    override func sendEvent(_ event: NSEvent) {
        if event.cgEvent?.getIntegerValueField(.eventSourceUserData) == SkydiveInputTag.value {
            // Never allow synthetic AI pointer clicks to hit the screenshot-invisible pill or steal key focus from games!
            return
        }
        if event.type == .leftMouseDown && !isReplayingTap {
            let startMouse = NSEvent.mouseLocation
            let startOrigin = self.frame.origin
            var becameDrag = false

            while let next = self.nextEvent(
                matching: [.leftMouseDragged, .leftMouseUp],
                until: .distantFuture,
                inMode: .eventTracking,
                dequeue: true
            ) {
                let curMouse = NSEvent.mouseLocation
                let dx = curMouse.x - startMouse.x
                let dy = curMouse.y - startMouse.y

                if next.type == .leftMouseDragged {
                    if !becameDrag && hypot(dx, dy) >= 4.0 {
                        becameDrag = true
                    }
                    if becameDrag {
                        self.setFrameOrigin(NSPoint(x: startOrigin.x + dx, y: startOrigin.y + dy))
                    }
                } else if next.type == .leftMouseUp {
                    if !becameDrag {
                        // Genuine click (< 4pt): activate app + make key so Chinese IME & Return onSubmit work reliably!
                        NSApp.activate(ignoringOtherApps: true)
                        if !self.isKeyWindow {
                            self.makeKeyAndOrderFront(nil)
                        }
                        isReplayingTap = true
                        NSApp.postEvent(next, atStart: true)
                        super.sendEvent(event)
                        isReplayingTap = false
                    }
                    break
                }
            }
            return
        }
        super.sendEvent(event)
    }
}

@MainActor
final class SkydiveNeoAppDelegate: NSObject, NSApplicationDelegate, NSPopoverDelegate {
    let orchestrator = SkydiveNeoOrchestrator.shared
    var statusItem: NSStatusItem?
    let popover = NSPopover()
    var floatingComposerPanel: NSPanel?
    var settingsWindow: NSWindow?
    var historyWindow: NSWindow?
    let settingsUIState = SettingsUIState()
    let pillUIState = FloatingPillUIState()
    private var cancellables = Set<AnyCancellable>()

    func applicationDidFinishLaunching(_ notification: Notification) {
        installStandardEditMenu()
        setupMenuBarStatusItem()
        setupObservers()

        orchestrator.onToggleComposerRequested = { [weak self] in
            self?.toggleFloatingComposer()
        }
        orchestrator.onShowComposerRequested = { [weak self] in
            self?.showFloatingComposer()
        }
        orchestrator.onSetSyntheticInputPassThrough = { [weak self] passThrough in
            self?.floatingComposerPanel?.ignoresMouseEvents = passThrough
        }
        orchestrator.bootstrap()

        if CommandLine.arguments.contains("--open-settings") {
            openSettingsWindow()
        } else if CommandLine.arguments.contains("--open-history") {
            openHistoryWindow()
        } else {
            // Show the sleek floating Glass Composer right away on launch (just like Skydive's command panel)
            showFloatingComposer()
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showFloatingComposer()
        return false
    }

    func applicationWillTerminate(_ notification: Notification) {
        orchestrator.shutdown()
    }

    // MARK: - Menu Bar & Edit Shortcuts

    private func installStandardEditMenu() {
        let mainMenu = NSMenu()
        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Settings & Hyperparameters…", action: #selector(openSettingsAction), keyEquivalent: ",")
        appMenu.addItem(withTitle: "Session History…", action: #selector(openHistoryAction), keyEquivalent: "h")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit SkydiveNeo", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        NSApp.mainMenu = mainMenu
    }

    private func setupMenuBarStatusItem() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        item.button?.image = NeoStatusIcon.makeImage(active: false, recording: false)
        item.button?.imagePosition = .imageLeading
        item.button?.target = self
        item.button?.action = #selector(handleStatusItemClick)
        item.button?.sendAction(on: [.leftMouseUp, .rightMouseUp])
        item.button?.setAccessibilityLabel("SkydiveNeo")
        self.statusItem = item

        popover.behavior = .transient
        popover.delegate = self
        popover.contentViewController = NSHostingController(
            rootView: ComposerView(
                orchestrator: orchestrator,
                isFloatingPanel: false,
                onOpenSettings: { [weak self] in self?.openSettingsWindow() },
                onOpenHistory: { [weak self] in self?.openHistoryWindow() },
                onToggleFloating: { [weak self] in
                    self?.popover.performClose(nil)
                    self?.showFloatingComposer()
                }
            )
        )
    }

    private func setupObservers() {
        orchestrator.$activity
            .combineLatest(orchestrator.$connectionState)
            .receive(on: DispatchQueue.main)
            .sink { [weak self] activity, conn in
                guard let self, let btn = self.statusItem?.button else { return }
                let active = (activity == .listening || activity == .thinking || activity == .acting)
                btn.image = NeoStatusIcon.makeImage(active: active, recording: false)
                if active {
                    btn.title = " \(activity.rawValue)"
                } else if conn == .connected {
                    btn.title = ""
                } else {
                    btn.title = ""
                }
            }
            .store(in: &cancellables)

        pillUIState.$isExpanded
            .receive(on: DispatchQueue.main)
            .sink { [weak self] expanded in
                self?.resizeFloatingPillPanel(expanded: expanded)
            }
            .store(in: &cancellables)
    }

    private func resizeFloatingPillPanel(expanded: Bool) {
        guard let panel = floatingComposerPanel else { return }
        let targetW: CGFloat = 520
        let baseCollapsedH: CGFloat = 184
        let targetH: CGFloat = expanded ? 468 : baseCollapsedH
        let oldFrame = panel.frame
        let newOriginY = max(4, oldFrame.maxY - targetH)
        let newFrame = NSRect(x: oldFrame.origin.x, y: newOriginY, width: targetW, height: targetH)
        if abs(oldFrame.height - targetH) > 0.5 || abs(oldFrame.width - targetW) > 0.5 {
            panel.setFrame(newFrame, display: true, animate: false)
            panel.hasShadow = false
            panel.invalidateShadow()
        }
        // Re-check exact fittingSize on next runloop tick after SwiftUI mounts/unmounts detail drawer
        DispatchQueue.main.async { [weak self] in
            guard let self, let p = self.floatingComposerPanel else { return }
            p.contentView?.layoutSubtreeIfNeeded()
            if let fitH = p.contentView?.fittingSize.height, fitH >= 176, abs(p.frame.height - fitH) > 2 {
                let f = p.frame
                let ny = max(4, f.maxY - fitH)
                p.setFrame(NSRect(x: f.origin.x, y: ny, width: targetW, height: fitH), display: true, animate: false)
                p.hasShadow = false
                p.invalidateShadow()
            }
        }
    }

    @objc private func handleStatusItemClick() {
        guard let btn = statusItem?.button else { return }
        if let event = NSApp.currentEvent, event.type == .rightMouseUp || event.modifierFlags.contains(.control) {
            let menu = NSMenu()
            menu.addItem(withTitle: "显示/隐藏悬浮对话框 (⌥⌘K)", action: #selector(toggleComposerAction), keyEquivalent: "")
            menu.addItem(withTitle: "展开详细状态面板", action: #selector(openDetailPopoverAction), keyEquivalent: "")
            menu.addItem(.separator())
            menu.addItem(withTitle: "超参数与 Harness 设置…", action: #selector(openSettingsAction), keyEquivalent: ",")
            menu.addItem(withTitle: "会话历史…", action: #selector(openHistoryAction), keyEquivalent: "")
            menu.addItem(.separator())
            menu.addItem(withTitle: "退出 SkydiveNeo", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
            statusItem?.menu = menu
            btn.performClick(nil)
            statusItem?.menu = nil
            return
        }

        // Left-clicking menu-bar icon cleanly toggles the floating frosted-glass pill dialog
        toggleFloatingComposer()
    }

    func popoverDidShow(_ notification: Notification) {
        popover.contentViewController?.view.window?.sharingType = .none
    }

    // MARK: - Floating Glass Composer Panel & Windows

    @objc private func showComposerAction() { showFloatingComposer() }
    @objc private func toggleComposerAction() { toggleFloatingComposer() }
    @objc private func openDetailPopoverAction() {
        guard let btn = statusItem?.button else { return }
        if popover.isShown {
            popover.performClose(nil)
        } else {
            popover.show(relativeTo: btn.bounds, of: btn, preferredEdge: .minY)
            popover.contentViewController?.view.window?.sharingType = .none
        }
    }
    @objc private func openSettingsAction() { openSettingsWindow() }
    @objc private func openHistoryAction() { openHistoryWindow() }

    func toggleFloatingComposer() {
        if let p = floatingComposerPanel, p.isVisible {
            p.orderOut(nil)
        } else {
            showFloatingComposer()
        }
    }

    func showFloatingComposer() {
        popover.performClose(nil)
        if let p = floatingComposerPanel {
            p.sharingType = .none
            p.hasShadow = false
            p.invalidateShadow()
            p.orderFrontRegardless()
            return
        }
        let pillView = ComposerView(
            orchestrator: orchestrator,
            pillUIState: pillUIState,
            isFloatingPanel: true,
            onOpenSettings: { [weak self] in self?.openSettingsWindow() },
            onOpenHistory: { [weak self] in self?.openHistoryWindow() },
            onToggleFloating: { [weak self] in self?.floatingComposerPanel?.orderOut(nil) }
        )

        let panel = FloatingPillPanel(rootView: pillView)
        if let screen = NSScreen.main {
            let vf = screen.visibleFrame
            let pw = panel.frame.width
            let origin = NSPoint(
                x: vf.midX - pw * 0.5,
                y: vf.minY + 96
            )
            panel.setFrameOrigin(origin)
        }
        self.floatingComposerPanel = panel
        resizeFloatingPillPanel(expanded: pillUIState.isExpanded)
        panel.orderFrontRegardless()
    }

    func openSettingsWindow() {
        popover.performClose(nil)
        if let w = settingsWindow {
            w.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        let host = NSHostingController(rootView: SettingsWindowView(orchestrator: orchestrator, uiState: settingsUIState))
        let win = NSWindow(contentViewController: host)
        win.title = "SkydiveNeo 设置与超参数"
        win.styleMask = [.titled, .closable, .miniaturizable]
        win.isReleasedWhenClosed = false
        win.sharingType = .none
        win.center()
        self.settingsWindow = win
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func openHistoryWindow() {
        popover.performClose(nil)
        if let w = historyWindow {
            w.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        let host = NSHostingController(rootView: SessionHistoryView(orchestrator: orchestrator))
        let win = NSWindow(contentViewController: host)
        win.title = "SkydiveNeo 会话历史"
        win.styleMask = [.titled, .closable, .miniaturizable, .resizable]
        win.isReleasedWhenClosed = false
        win.sharingType = .none
        win.center()
        self.historyWindow = win
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }
}

MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let delegate = SkydiveNeoAppDelegate()
    app.delegate = delegate
    app.run()
}
