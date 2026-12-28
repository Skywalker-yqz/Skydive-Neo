#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="${ROOT_DIR}/SkydiveHUD.app"
mkdir -p "${APP_DIR}/Contents/MacOS" "${APP_DIR}/Contents/Resources"

cat > "${APP_DIR}/Contents/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>SkydiveHUD</string>
    <key>CFBundleIdentifier</key>
    <string>org.skydive-neo.hud</string>
    <key>CFBundleName</key>
    <string>Skydive-4T HUD</string>
    <key>CFBundleDisplayName</key>
    <string>Skydive-4T HUD</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

echo "[Build] Compiling native SkydiveHUD.app (-O)..."
swiftc -O -parse-as-library \
    -framework AppKit -framework SwiftUI -framework Foundation \
    "${ROOT_DIR}/skydive_hud.swift" \
    -o "${APP_DIR}/Contents/MacOS/SkydiveHUD"
codesign --force --sign - "${APP_DIR}"
echo "[Build] Built ${APP_DIR} successfully!"
