// swift-tools-version: 6.0
import Foundation
import PackageDescription

let swiftV5: [SwiftSetting] = [.swiftLanguageMode(.v5)]

let cltFrameworks = "/Library/Developer/CommandLineTools/Library/Developer/Frameworks"
let cltUsrLib = "/Library/Developer/CommandLineTools/Library/Developer/usr/lib"
let cltTestingPlugin = "/Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing"
func selectedDeveloperDir() -> String? {
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/xcode-select")
    task.arguments = ["-p"]
    let pipe = Pipe()
    task.standardOutput = pipe
    task.standardError = FileHandle.nullDevice
    do { try task.run() } catch { return nil }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    task.waitUntilExit()
    guard task.terminationStatus == 0, let path = String(data: data, encoding: .utf8) else { return nil }
    return URL(fileURLWithPath: path.trimmingCharacters(in: .whitespacesAndNewlines)).resolvingSymlinksInPath().path
}
let cltDeveloperDir = URL(fileURLWithPath: "/Library/Developer/CommandLineTools").resolvingSymlinksInPath().path
let hasCLTTesting = selectedDeveloperDir() == cltDeveloperDir
    && FileManager.default.fileExists(atPath: cltFrameworks + "/Testing.framework")
let testSwift: [SwiftSetting] = swiftV5 + (hasCLTTesting
    ? [.unsafeFlags(["-F", cltFrameworks, "-plugin-path", cltTestingPlugin, "-Xfrontend", "-disable-cross-import-overlays"])] : [])
let testLink: [LinkerSetting] = hasCLTTesting
    ? [.unsafeFlags(["-F", cltFrameworks, "-Xlinker", "-rpath", "-Xlinker", cltFrameworks, "-Xlinker", "-rpath", "-Xlinker", cltUsrLib])] : []

let package = Package(
    name: "SkydiveNeo",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "SkydiveCore", targets: ["SkydiveCore"]),
        .library(name: "SkydiveHarness", targets: ["SkydiveHarness"]),
        .library(name: "SkydiveMacPlatform", targets: ["SkydiveMacPlatform"]),
        .executable(name: "SkydiveNeo", targets: ["SkydiveNeoApp"]),
        .executable(name: "skydiveneo-cli", targets: ["skydiveneo-cli"]),
    ],
    targets: [
        // High-performance C++20 Audio/Video DSP + Triple-Lane Keep-Alive Transport
        .target(
            name: "CSkydiveMediaTransport",
            exclude: ["README.md"],
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("include"),
                .unsafeFlags(["-std=c++20", "-O3"]),
            ],
            linkerSettings: [
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreFoundation"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("ImageIO"),
                .linkedFramework("Accelerate"),
            ]
        ),
        // Core types, hyperparameters, coordinate mapping, command DSL & safety gate
        .target(
            name: "SkydiveCore",
            dependencies: ["CSkydiveMediaTransport"],
            exclude: ["README.md"],
            swiftSettings: swiftV5
        ),
        // Easily replaceable / hot-swappable Agent Harness layer
        .target(
            name: "SkydiveHarness",
            dependencies: ["SkydiveCore", "CSkydiveMediaTransport"],
            exclude: ["README.md"],

            swiftSettings: swiftV5
        ),
        // macOS ScreenCaptureKit, CoreAudio/AVAudioEngine, CGEvent executor, global shortcuts, companion overlay & session orchestrator
        .target(
            name: "SkydiveMacPlatform",
            dependencies: ["SkydiveCore", "SkydiveHarness", "CSkydiveMediaTransport"],
            exclude: ["README.md"],
            swiftSettings: swiftV5,
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("ScreenCaptureKit"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreAudio"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("Carbon"),
                .linkedFramework("CoreMedia"),
            ]
        ),
        // Native macOS GUI Application (Menu-bar + Floating Glass Composer + Settings + Session History + Companion Overlay)
        .executableTarget(
            name: "SkydiveNeoApp",
            dependencies: ["SkydiveCore", "SkydiveHarness", "SkydiveMacPlatform"],
            exclude: ["README.md"],
            swiftSettings: swiftV5,
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("Carbon"),
            ]
        ),
        // CLI utility for health checks, media diagnostics and synthetic benchmarks
        .executableTarget(
            name: "skydiveneo-cli",
            dependencies: ["SkydiveCore", "SkydiveHarness", "SkydiveMacPlatform"],
            exclude: ["README.md"],
            swiftSettings: swiftV5
        ),
        .testTarget(
            name: "SkydiveNeoTests",
            dependencies: ["SkydiveCore", "SkydiveHarness", "SkydiveMacPlatform", "CSkydiveMediaTransport"],
            exclude: ["README.md"],
            swiftSettings: testSwift,
            linkerSettings: testLink
        ),
    ],
    cxxLanguageStandard: .cxx20
)
