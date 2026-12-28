import CoreGraphics
import Foundation

public struct DisplayGeometry: Codable, Equatable, Sendable {
    public var displayID: UInt32
    public var originXPt: Double
    public var originYPt: Double
    public var widthPt: Double
    public var heightPt: Double
    public var scaleFactor: Double

    public init(
        displayID: UInt32 = 1,
        originXPt: Double = 0,
        originYPt: Double = 0,
        widthPt: Double = 1920,
        heightPt: Double = 1080,
        scaleFactor: Double = 2.0
    ) {
        self.displayID = displayID
        self.originXPt = originXPt
        self.originYPt = originYPt
        self.widthPt = max(1, widthPt)
        self.heightPt = max(1, heightPt)
        self.scaleFactor = max(1.0, scaleFactor)
    }

    public var pixelWidth: Int { Int((widthPt * scaleFactor).rounded()) }
    public var pixelHeight: Int { Int((heightPt * scaleFactor).rounded()) }
}

/// Exact bidirectional coordinate mapping between:
/// 1) Model normalized `[0 .. 1000]` coordinates (`Qwen / Skydive-Neo computer_use`)
/// 2) Encoded screenshot pixel coordinates (`shotW x shotH`, e.g. `1280 x 720`)
/// 3) macOS Quartz global screen point coordinates (`originPt + widthPt x heightPt`)
public struct ScreenCoordinateMapper: Codable, Equatable, Sendable {
    public var shotWidth: Int
    public var shotHeight: Int
    public var display: DisplayGeometry

    public init(shotWidth: Int, shotHeight: Int, display: DisplayGeometry) {
        self.shotWidth = max(1, shotWidth)
        self.shotHeight = max(1, shotHeight)
        self.display = display
    }

    /// `[0..1000]` normalized coordinate -> Quartz global screen point
    /// Automatically detects and maps screenshot-pixel coordinates (`> 1000` on ultrawide / 1080p / 2K screenshots)
    /// via `shotWidth x shotHeight` instead of clamping out-of-range X/Y coordinates to the screen edge.
    public func normalized1000ToQuartzPoint(nx: Double, ny: Double) -> CGPoint {
        if nx > 1000.5 || ny > 1000.5 {
            return screenshotPixelToQuartzPoint(px: nx, py: ny)
        }
        let clampedX = min(1000.0, max(0.0, nx))
        let clampedY = min(1000.0, max(0.0, ny))
        let xPt = display.originXPt + (clampedX / 1000.0) * display.widthPt
        let yPt = display.originYPt + (clampedY / 1000.0) * display.heightPt
        return CGPoint(x: xPt, y: yPt)
    }

    /// Screenshot pixel `(px, py)` -> Quartz global screen point
    public func screenshotPixelToQuartzPoint(px: Double, py: Double) -> CGPoint {
        let rx = min(1.0, max(0.0, px / Double(shotWidth)))
        let ry = min(1.0, max(0.0, py / Double(shotHeight)))
        return CGPoint(
            x: display.originXPt + rx * display.widthPt,
            y: display.originYPt + ry * display.heightPt
        )
    }

    /// Quartz global screen point -> `[0..1000]` integer normalized pair
    public func quartzPointToNormalized1000(_ pt: CGPoint) -> [Int] {
        let rx = min(1.0, max(0.0, (Double(pt.x) - display.originXPt) / display.widthPt))
        let ry = min(1.0, max(0.0, (Double(pt.y) - display.originYPt) / display.heightPt))
        return [Int((rx * 1000.0).rounded()), Int((ry * 1000.0).rounded())]
    }

    /// Quartz global screen point -> screenshot pixel pair
    public func quartzPointToScreenshotPixel(_ pt: CGPoint) -> (Int, Int) {
        let rx = min(1.0, max(0.0, (Double(pt.x) - display.originXPt) / display.widthPt))
        let ry = min(1.0, max(0.0, (Double(pt.y) - display.originYPt) / display.heightPt))
        return (
            Int((rx * Double(shotWidth)).rounded()),
            Int((ry * Double(shotHeight)).rounded())
        )
    }
}

public enum CurveResampler {
    /// Centripetal Catmull-Rom spline resampling for smooth drawing & drag curves (5.5pt display step).
    public static func resampleQuartzWaypoints(_ waypoints: [CGPoint], stepPt: Double = 5.5) -> [CGPoint] {
        guard waypoints.count >= 2 else { return waypoints }
        var dedup: [CGPoint] = [waypoints[0]]
        for p in waypoints.dropFirst() {
            let dx = Double(p.x - dedup.last!.x)
            let dy = Double(p.y - dedup.last!.y)
            if hypot(dx, dy) >= 0.5 {
                dedup.append(p)
            }
        }
        guard dedup.count >= 2 else { return waypoints }
        if dedup.count == 2 {
            let p0 = dedup[0], p1 = dedup[1]
            let dist = hypot(Double(p1.x - p0.x), Double(p1.y - p0.y))
            let n = max(14, min(80, Int((dist / max(2.0, stepPt)).rounded())))
            return (0...n).map { i in
                let t = CGFloat(i) / CGFloat(n)
                return CGPoint(x: p0.x + (p1.x - p0.x) * t, y: p0.y + (p1.y - p0.y) * t)
            }
        }

        let p0Ext = CGPoint(x: 2 * dedup[0].x - dedup[1].x, y: 2 * dedup[0].y - dedup[1].y)
        let pnExt = CGPoint(
            x: 2 * dedup[dedup.count - 1].x - dedup[dedup.count - 2].x,
            y: 2 * dedup[dedup.count - 1].y - dedup[dedup.count - 2].y
        )
        let ctrl = [p0Ext] + dedup + [pnExt]
        var out: [CGPoint] = [dedup[0]]

        func tj(_ ti: Double, _ a: CGPoint, _ b: CGPoint) -> Double {
            let d = hypot(Double(b.x - a.x), Double(b.y - a.y))
            return ti + max(1e-3, sqrt(d))
        }

        for idx in 1..<(ctrl.count - 2) {
            let p0 = ctrl[idx - 1], p1 = ctrl[idx], p2 = ctrl[idx + 1], p3 = ctrl[idx + 2]
            let segLen = hypot(Double(p2.x - p1.x), Double(p2.y - p1.y))
            let nSub = max(4, min(32, Int((segLen / max(2.0, stepPt)).rounded())))
            let t0 = 0.0
            let t1 = tj(t0, p0, p1)
            let t2 = tj(t1, p1, p2)
            let t3 = tj(t2, p2, p3)

            for s in 1...nSub {
                let t = t1 + (t2 - t1) * (Double(s) / Double(nSub))
                let a1x = (t1 - t) / (t1 - t0) * Double(p0.x) + (t - t0) / (t1 - t0) * Double(p1.x)
                let a1y = (t1 - t) / (t1 - t0) * Double(p0.y) + (t - t0) / (t1 - t0) * Double(p1.y)
                let a2x = (t2 - t) / (t2 - t1) * Double(p1.x) + (t - t1) / (t2 - t1) * Double(p2.x)
                let a2y = (t2 - t) / (t2 - t1) * Double(p1.y) + (t - t1) / (t2 - t1) * Double(p2.y)
                let a3x = (t3 - t) / (t3 - t2) * Double(p2.x) + (t - t2) / (t3 - t2) * Double(p3.x)
                let a3y = (t3 - t) / (t3 - t2) * Double(p2.y) + (t - t2) / (t3 - t2) * Double(p3.y)
                let b1x = (t2 - t) / (t2 - t0) * a1x + (t - t0) / (t2 - t0) * a2x
                let b1y = (t2 - t) / (t2 - t0) * a1y + (t - t0) / (t2 - t0) * a2y
                let b2x = (t3 - t) / (t3 - t1) * a2x + (t - t1) / (t3 - t1) * a3x
                let b2y = (t3 - t) / (t3 - t1) * a2y + (t - t1) / (t3 - t1) * a3y
                let cx = (t2 - t) / (t2 - t1) * b1x + (t - t1) / (t2 - t1) * b2x
                let cy = (t2 - t) / (t2 - t1) * b1y + (t - t1) / (t2 - t1) * b2y
                out.append(CGPoint(x: cx, y: cy))
            }
        }
        return out
    }
}
