import AppKit
import SwiftUI
import SkydiveCore

public enum NeoPalette {
    public static let canopy = Color(red: 0.11, green: 0.69, blue: 0.61)
    public static let sky = Color(red: 0.22, green: 0.56, blue: 0.96)
    public static let landed = Color(red: 0.18, green: 0.75, blue: 0.44)
    public static let hold = Color(red: 0.95, green: 0.62, blue: 0.16)
    public static let recordRed = Color(red: 0.93, green: 0.25, blue: 0.33)
    public static let surface = Color(nsColor: .windowBackgroundColor)
    public static let card = Color(nsColor: .controlBackgroundColor)
    public static let hairline = Color.primary.opacity(0.10)
    public static let pillRimTop = Color(red: 0.29, green: 0.69, blue: 1.0)
    public static let pillRimBottom = Color(red: 0.20, green: 0.56, blue: 0.94)
}

/// AppKit `NSVisualEffectView` subclass that applies an exact `maskImage` matching the rounded/capsule geometry.
/// Without `maskImage`, macOS WindowServer's `.behindWindow` `CABackdropLayer` renders an unclipped rectangular shadow/blur box!
public final class MaskedFrostedEffectView: NSVisualEffectView {
    /// If `nil`, uses full stadium/capsule radius (`min(width, height) * 0.5`).
    public var explicitCornerRadius: CGFloat? = nil {
        didSet {
            if oldValue != explicitCornerRadius {
                lastMaskSize = .zero
                needsLayout = true
            }
        }
    }

    private var lastMaskSize: NSSize = .zero

    public override var isOpaque: Bool { false }
    public override var mouseDownCanMoveWindow: Bool { true }

    public override func layout() {
        super.layout()
        updateBackdropMaskIfNeeded()
    }

    private func updateBackdropMaskIfNeeded() {
        let size = bounds.size
        guard size.width > 1, size.height > 1 else { return }
        guard size != lastMaskSize else { return }
        lastMaskSize = size

        let maxR = min(size.width, size.height) * 0.5
        let r = min(maxR, explicitCornerRadius ?? maxR)

        wantsLayer = true
        layer?.backgroundColor = NSColor.clear.cgColor
        layer?.cornerRadius = r
        layer?.cornerCurve = .continuous
        layer?.masksToBounds = true

        let img = NSImage(size: size, flipped: false) { rect in
            rect.fill(using: .clear)
            NSColor.black.setFill()
            let path = NSBezierPath(roundedRect: rect, xRadius: r, yRadius: r)
            path.fill()
            return true
        }
        img.capInsets = NSEdgeInsets(top: 0, left: 0, bottom: 0, right: 0)
        img.resizingMode = .stretch
        self.maskImage = img
    }
}

/// Authentic AppKit behind-window frosted glass (`MaskedFrostedEffectView`) masked cleanly to capsule/rounded bounds
/// with ZERO rectangular WindowServer shadow or backdrop halo around the corners.
public struct FrostedGlassBlurView: NSViewRepresentable {
    public var material: NSVisualEffectView.Material = .hudWindow
    public var blendingMode: NSVisualEffectView.BlendingMode = .behindWindow
    public var cornerRadius: CGFloat? = nil

    public init(
        material: NSVisualEffectView.Material = .hudWindow,
        blendingMode: NSVisualEffectView.BlendingMode = .behindWindow,
        cornerRadius: CGFloat? = nil
    ) {
        self.material = material
        self.blendingMode = blendingMode
        self.cornerRadius = cornerRadius
    }

    public func makeNSView(context: Context) -> MaskedFrostedEffectView {
        let view = MaskedFrostedEffectView()
        view.material = material
        view.blendingMode = blendingMode
        view.state = .active
        view.isEmphasized = false
        view.explicitCornerRadius = cornerRadius
        view.appearance = NSAppearance(named: .vibrantDark)
        return view
    }

    public func updateNSView(_ nsView: MaskedFrostedEffectView, context: Context) {
        nsView.material = material
        nsView.blendingMode = blendingMode
        nsView.state = .active
        nsView.explicitCornerRadius = cornerRadius
    }
}

public struct MinimalistInlineVADView: View {
    public let bars: [Float]
    public let gated: [Int]
    public let vadActive: Bool
    public let listeningEnabled: Bool

    public init(bars: [Float], gated: [Int], vadActive: Bool, listeningEnabled: Bool) {
        self.bars = bars
        self.gated = gated
        self.vadActive = vadActive
        self.listeningEnabled = listeningEnabled
    }

    public var body: some View {
        Canvas { ctx, size in
            let targetCount = 15
            let srcN = bars.count
            let stepW = size.width / CGFloat(targetCount)
            let barW: CGFloat = 2.0
            let midY = size.height * 0.5

            for k in 0..<targetCount {
                let amp: CGFloat
                let isGated: Bool
                if srcN > 0 {
                    // Sample the most recent tail of the 64-bar Silero VAD ring buffer
                    let tailStart = max(0, srcN - targetCount)
                    let idx = min(srcN - 1, tailStart + k)
                    amp = CGFloat(min(1.0, max(0.08, bars[idx])))
                    isGated = (idx < gated.count && gated[idx] > 0)
                } else {
                    amp = 0.12
                    isGated = false
                }

                let h = isGated
                    ? max(4.0, amp * (size.height - 2.0))
                    : max(2.6, amp * (size.height - 6.0))
                let x = CGFloat(k) * stepW + (stepW - barW) * 0.5
                let rect = CGRect(x: x, y: midY - h * 0.5, width: barW, height: h)

                let color: Color
                if isGated || vadActive {
                    color = Color(red: 0.48, green: 0.88, blue: 1.0).opacity(isGated ? 0.96 : 0.62)
                } else if listeningEnabled {
                    color = Color.white.opacity(0.28)
                } else {
                    color = Color.white.opacity(0.14)
                }
                ctx.fill(Path(roundedRect: rect, cornerRadius: 1.0), with: .color(color))
            }
        }
    }
}

public enum NeoStatusIcon {
    public static func makeImage(active: Bool, recording: Bool) -> NSImage {
        let size = NSSize(width: 18, height: 18)
        let img = NSImage(size: size, flipped: false) { rect in
            let path = NSBezierPath()
            path.move(to: NSPoint(x: 3.0, y: 15.0))
            path.line(to: NSPoint(x: 11.8, y: 13.2))
            path.appendArc(
                withCenter: NSPoint(x: 10.2, y: 7.8),
                radius: 5.4,
                startAngle: 72,
                endAngle: 198,
                clockwise: true
            )
            path.close()

            if recording {
                NSColor.systemRed.setFill()
            } else if active {
                NSColor(calibratedRed: 0.11, green: 0.69, blue: 0.61, alpha: 1.0).setFill()
            } else {
                NSColor.labelColor.setFill()
            }
            path.fill()

            if recording || active {
                let dotRect = NSRect(x: 12.8, y: 12.2, width: 4.2, height: 4.2)
                (recording ? NSColor.systemRed : NSColor.systemGreen).setFill()
                NSBezierPath(ovalIn: dotRect).fill()
            }
            return true
        }
        img.isTemplate = (!active && !recording)
        return img
    }
}

public struct NeoDropMark: View {
    public var size: CGFloat = 18
    public var recording: Bool = false

    public var body: some View {
        ZStack {
            Circle()
                .fill(
                    LinearGradient(
                        colors: recording
                            ? [NeoPalette.recordRed, Color.orange]
                            : [NeoPalette.canopy, NeoPalette.sky],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
            Image(systemName: recording ? "record.circle.fill" : "waveform")
                .font(.system(size: size * 0.54, weight: .bold))
                .foregroundStyle(.white)
        }
        .frame(width: size, height: size)
        .shadow(color: (recording ? NeoPalette.recordRed : NeoPalette.canopy).opacity(0.35), radius: 4, y: 1)
    }
}

public struct KeycapBadge: View {
    public let text: String
    public var body: some View {
        Text(text)
            .font(.system(size: 10.5, weight: .medium, design: .rounded))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(
                RoundedRectangle(cornerRadius: 4.5)
                    .fill(Color.primary.opacity(0.06))
                    .overlay(RoundedRectangle(cornerRadius: 4.5).stroke(NeoPalette.hairline, lineWidth: 0.8))
            )
    }
}

public struct LiveWaveformStrip: View {
    public let bars: [Float]
    public let gated: [Int]
    public let active: Bool

    public var body: some View {
        Canvas { ctx, size in
            let n = max(1, bars.count)
            let stepW = size.width / CGFloat(n)
            let barW = max(1.6, stepW * 0.68)
            let midY = size.height * 0.5

            var baseLine = Path()
            baseLine.move(to: CGPoint(x: 0, y: midY))
            baseLine.addLine(to: CGPoint(x: size.width, y: midY))
            ctx.stroke(baseLine, with: .color(Color.white.opacity(0.10)), lineWidth: 0.6)

            for i in 0..<n {
                let amp = CGFloat(min(1.0, max(0.04, bars[i])))
                let isGated = (i < gated.count && gated[i] > 0)
                let x = CGFloat(i) * stepW + (stepW - barW) * 0.5

                if isGated {
                    let bgRect = CGRect(x: CGFloat(i) * stepW, y: 0, width: stepW + 0.4, height: size.height)
                    ctx.fill(Path(bgRect), with: .color(Color(red: 0.14, green: 0.88, blue: 0.58).opacity(0.18)))
                    let topCap = CGRect(x: CGFloat(i) * stepW, y: 0, width: stepW + 0.4, height: 1.8)
                    ctx.fill(Path(topCap), with: .color(Color(red: 0.22, green: 0.96, blue: 0.66).opacity(0.90)))
                }

                let h = max(2.2, amp * (size.height - 4.0))
                let rect = CGRect(x: x, y: midY - h * 0.5, width: barW, height: h)
                let barColor = isGated
                    ? Color(red: 0.22, green: 0.96, blue: 0.66)
                    : (active ? Color.white.opacity(0.30) : Color.white.opacity(0.18))
                ctx.fill(Path(roundedRect: rect, cornerRadius: barW * 0.45), with: .color(barColor))
            }
        }
    }
}

public struct MiniUtteranceBarsView: View {
    public let bars: [Float]

    public init(bars: [Float]) {
        self.bars = bars
    }

    public var body: some View {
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
                    with: .color(Color(red: 0.30, green: 0.92, blue: 0.70).opacity(0.92))
                )
            }
        }
    }
}

public struct ModeSegmentedControl: View {
    @Binding public var selection: AgentExecutionMode

    public var body: some View {
        HStack(spacing: 4) {
            ForEach(AgentExecutionMode.allCases) { m in
                let isSel = (selection == m)
                Button {
                    withAnimation(.snappy(duration: 0.18)) {
                        selection = m
                    }
                } label: {
                    Text(m.rawValue)
                        .font(.system(size: 12, weight: isSel ? .semibold : .regular))
                        .foregroundStyle(isSel ? .white : .primary)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 5)
                        .background(
                            RoundedRectangle(cornerRadius: 7)
                                .fill(isSel ? NeoPalette.canopy : Color.clear)
                        )
                }
                .buttonStyle(.plain)
            }
        }
        .padding(3)
        .background(
            RoundedRectangle(cornerRadius: 9)
                .fill(Color.primary.opacity(0.06))
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(NeoPalette.hairline, lineWidth: 0.8))
        )
    }
}
