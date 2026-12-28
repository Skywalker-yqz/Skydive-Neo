import AppKit
import SwiftUI
import SkydiveCore

public enum CompanionVisualState: Equatable, Sendable {
    case idle
    case listening
    case thinking
    case working
    case paused
    case done
}

public struct GuideInkAnnotation: Identifiable, Equatable, Sendable {
    public let id = UUID()
    public let pointQuartz: CGPoint
    public let endPointQuartz: CGPoint?
    public let label: String
    public let createdAt: TimeInterval
}

@MainActor
public final class CompanionOverlayModel: ObservableObject {
    @Published public var visible: Bool = true
    @Published public var state: CompanionVisualState = .idle
    @Published public var pointerQuartz: CGPoint = CGPoint(x: 540, y: 380)
    @Published public var micLevel: Double = 0.0
    @Published public var pillText: String = ""
    @Published public var replyBubbleTitle: String = "💬 SkydiveNeo 回复"
    @Published public var replyBubbleSubtitle: String = ""
    @Published public var replyBubbleText: String = ""
    @Published public var replyBubbleExpiresMono: TimeInterval = 0
    @Published public var rippleAt: (point: CGPoint, time: TimeInterval)? = nil
    @Published public var guideInks: [GuideInkAnnotation] = []
    public var onStopTapped: (() -> Void)?

    public init() {}
}

final class NonActivatingOverlayPanel: NSPanel {
    init(screen: NSScreen) {
        super.init(
            contentRect: screen.frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        level = .screenSaver
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        ignoresMouseEvents = true
        isReleasedWhenClosed = false
        hidesOnDeactivate = false
        collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary, .ignoresCycle]
        // Excluded from ScreenCaptureKit automatically!
        sharingType = .none
        setFrame(screen.frame, display: false)
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

/// Manages the Skydive-inspired floating Blossom/Drop companion cursor, click ripples, Guide ink annotations & live activity pill.
@MainActor
public final class CompanionOverlayController {
    public let model = CompanionOverlayModel()
    private var panel: NonActivatingOverlayPanel?

    public init() {}

    public func show() {
        guard panel == nil, let screen = NSScreen.main else {
            panel?.orderFrontRegardless()
            return
        }
        let p = NonActivatingOverlayPanel(screen: screen)
        let host = NSHostingView(rootView: CompanionOverlayRootView(model: model, screenFrame: screen.frame))
        p.contentView = host
        p.orderFrontRegardless()
        self.panel = p
    }

    public func hide() {
        panel?.orderOut(nil)
    }

    public func clearInk() {
        model.guideInks.removeAll()
        model.replyBubbleText = ""
        model.replyBubbleExpiresMono = 0
    }

    /// Show a floating on-screen bubble for `duration` seconds (default 15.0s).
    /// Any new call immediately displaces & clears the previous bubble content and resets the 15s countdown.
    public func showFloatingBubble(
        _ text: String,
        title: String = "💬 SkydiveNeo 应答",
        subtitle: String = "",
        duration: TimeInterval = 15.0
    ) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        show()
        model.replyBubbleTitle = title
        model.replyBubbleSubtitle = subtitle
        model.replyBubbleText = trimmed
        model.replyBubbleExpiresMono = ProcessInfo.processInfo.systemUptime + duration
    }

    public func moveCursor(to quartzPt: CGPoint, ripple: Bool) {
        model.pointerQuartz = quartzPt
        if ripple {
            model.rippleAt = (quartzPt, ProcessInfo.processInfo.systemUptime)
        }
    }

    public func addGuideAnnotation(command: DesktopActionCommand, mapper: ScreenCoordinateMapper) {
        let now = ProcessInfo.processInfo.systemUptime
        model.guideInks.removeAll { now - $0.createdAt > 5.5 }
        switch command {
        case let .drag(s, e, _):
            let p1 = s.flatMap { $0.count >= 2 ? mapper.normalized1000ToQuartzPoint(nx: $0[0], ny: $0[1]) : nil } ?? model.pointerQuartz
            let p2 = mapper.normalized1000ToQuartzPoint(nx: e[0], ny: e[1])
            model.guideInks.append(GuideInkAnnotation(pointQuartz: p1, endPointQuartz: p2, label: command.summaryDSL, createdAt: now))
        default:
            if let (nx, ny) = command.targetNormalizedPoint {
                let pt = mapper.normalized1000ToQuartzPoint(nx: nx, ny: ny)
                model.guideInks.append(GuideInkAnnotation(pointQuartz: pt, endPointQuartz: nil, label: command.summaryDSL, createdAt: now))
            }
        }
    }
}

final class MaskedOverlayBlurNSView: NSVisualEffectView {
    var cornerRadius: CGFloat = 20
    private var lastMaskSize: NSSize = .zero

    override var isOpaque: Bool { false }

    override func layout() {
        super.layout()
        let size = bounds.size
        guard size.width > 1, size.height > 1, size != lastMaskSize else { return }
        lastMaskSize = size
        let r = min(cornerRadius, min(size.width, size.height) * 0.5)
        wantsLayer = true
        layer?.cornerRadius = r
        layer?.cornerCurve = .continuous
        layer?.masksToBounds = true
        let img = NSImage(size: size, flipped: false) { rect in
            rect.fill(using: .clear)
            NSColor.black.setFill()
            NSBezierPath(roundedRect: rect, xRadius: r, yRadius: r).fill()
            return true
        }
        self.maskImage = img
    }
}

struct OverlayFrostedBlurView: NSViewRepresentable {
    var cornerRadius: CGFloat = 20

    func makeNSView(context: Context) -> MaskedOverlayBlurNSView {
        let v = MaskedOverlayBlurNSView()
        v.cornerRadius = cornerRadius
        v.material = .hudWindow
        v.blendingMode = .behindWindow
        v.state = .active
        v.appearance = NSAppearance(named: .vibrantDark)
        return v
    }

    func updateNSView(_ nsView: MaskedOverlayBlurNSView, context: Context) {
        nsView.cornerRadius = cornerRadius
        nsView.material = .hudWindow
        nsView.blendingMode = .behindWindow
        nsView.state = .active
    }
}

struct CompanionOverlayRootView: View {
    @ObservedObject var model: CompanionOverlayModel
    let screenFrame: CGRect

    private func quartzToView(_ pt: CGPoint) -> CGPoint {
        // Quartz global points have (0,0) at top-left of primary screen; SwiftUI view also uses top-left (0,0)
        CGPoint(x: pt.x - screenFrame.origin.x, y: pt.y - screenFrame.origin.y)
    }

    private var accentColor: Color {
        switch model.state {
        case .idle: return Color(red: 0.12, green: 0.68, blue: 0.60)
        case .listening: return Color(red: 0.10, green: 0.78, blue: 0.56)
        case .thinking: return Color(red: 0.22, green: 0.58, blue: 0.96)
        case .working: return Color(red: 0.14, green: 0.72, blue: 0.65)
        case .paused: return Color.orange
        case .done: return Color.green
        }
    }

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { _ in
            let now = ProcessInfo.processInfo.systemUptime

            ZStack(alignment: .topLeading) {
                Color.clear

                // Guide Mode Ink Annotations (only used when executionMode == .guide)
                ForEach(model.guideInks) { ink in
                    let p = quartzToView(ink.pointQuartz)
                    ZStack {
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(accentColor, lineWidth: 2.5)
                            .background(RoundedRectangle(cornerRadius: 8).fill(accentColor.opacity(0.14)))
                            .frame(width: 48, height: 48)
                            .position(p)
                        Text(ink.label)
                            .font(.system(size: 11, weight: .semibold, design: .rounded))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Capsule().fill(Color.black.opacity(0.78)))
                            .position(x: p.x, y: max(20, p.y - 34))
                    }
                }

                // 15-Second Auto-Replacing Floating Text-Reply Bubble (Strictly for conversational text replies ONLY; screenshot-excluded!)
                if !model.replyBubbleText.isEmpty && now < model.replyBubbleExpiresMono {
                    let remSec = max(1, Int(ceil(model.replyBubbleExpiresMono - now)))
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 7) {
                            Circle()
                                .fill(Color(red: 0.36, green: 0.74, blue: 1.0))
                                .frame(width: 6, height: 6)

                            Text(model.replyBubbleTitle.isEmpty ? "SkydiveNeo" : model.replyBubbleTitle)
                                .font(.system(size: 11.5, weight: .semibold, design: .rounded))
                                .foregroundStyle(Color.white.opacity(0.76))

                            if !model.replyBubbleSubtitle.isEmpty {
                                Text(model.replyBubbleSubtitle)
                                    .font(.system(size: 10, weight: .medium, design: .rounded))
                                    .foregroundStyle(Color(red: 0.64, green: 0.86, blue: 1.0))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1.5)
                                    .background(Capsule().fill(Color(red: 0.28, green: 0.66, blue: 0.98).opacity(0.18)))
                            }

                            Spacer(minLength: 8)

                            Text("\(remSec)s")
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .foregroundStyle(Color.white.opacity(0.45))
                        }

                        Text(model.replyBubbleText)
                            .font(.system(size: 14.5, weight: .medium))
                            .foregroundStyle(Color.white.opacity(0.95))
                            .lineSpacing(3.5)
                            .lineLimit(8)
                            .multilineTextAlignment(.leading)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.horizontal, 18)
                    .padding(.vertical, 13)
                    .frame(width: min(436, max(310, screenFrame.width * 0.28)))
                    .background(
                        ZStack {
                            OverlayFrostedBlurView(cornerRadius: 20)
                            RoundedRectangle(cornerRadius: 20, style: .continuous)
                                .fill(
                                    LinearGradient(
                                        colors: [
                                            Color(red: 0.16, green: 0.18, blue: 0.22).opacity(0.44),
                                            Color(red: 0.11, green: 0.13, blue: 0.16).opacity(0.52)
                                        ],
                                        startPoint: .top,
                                        endPoint: .bottom
                                    )
                                )
                                .shadow(color: Color.black.opacity(0.26), radius: 12, x: 0, y: 6)
                                .shadow(color: Color.black.opacity(0.14), radius: 3.5, x: 0, y: 1.5)
                        }
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 20, style: .continuous)
                            .strokeBorder(
                                LinearGradient(
                                    colors: [
                                        Color(red: 0.30, green: 0.70, blue: 1.0).opacity(0.76),
                                        Color(red: 0.22, green: 0.56, blue: 0.94).opacity(0.50)
                                    ],
                                    startPoint: .top,
                                    endPoint: .bottom
                                ),
                                lineWidth: 1.4
                            )
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 19, style: .continuous)
                            .inset(by: 1.2)
                            .strokeBorder(Color.white.opacity(0.18), lineWidth: 0.6)
                    )
                    .frame(maxWidth: .infinity, alignment: .top)
                    .padding(.top, 48)
                }
            }
            .frame(width: screenFrame.width, height: screenFrame.height)
            .allowsHitTesting(false)
        }
    }
}
