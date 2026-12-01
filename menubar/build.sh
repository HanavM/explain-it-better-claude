#!/bin/sh
# Builds the menu bar app into menubar/build/Explain Knobs.app.
set -e
cd "$(dirname "$0")"
APP="build/Explain Knobs.app"
mkdir -p "$APP/Contents/MacOS"
swiftc -O Knobs.swift -o "$APP/Contents/MacOS/ExplainKnobs"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>com.hanav.explainer-rl.knobs</string>
  <key>CFBundleName</key><string>Explain Knobs</string>
  <key>CFBundleExecutable</key><string>ExplainKnobs</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSUIElement</key><true/>
</dict></plist>
PLIST
echo "built $APP"
