#!/usr/bin/env bash
# Build locally with the current Xcode toolchain. The script never opens the app.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
model=${SKYDIVE_MODEL:-"$root/../../../Model"}
arch="$(uname -m)"
libs=""
sign=-
check=0
run_tests=0
usage() {
    echo "Usage: bash scripts/bundle.sh [--model-dir DIR] [--lib-dir DIR] [--sign IDENTITY] [--arch arm64|x86_64] [--check] [--test]"
}
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --check) check=1; shift ;;
        --test) run_tests=1; shift ;;
        --lib-dir|--model-dir|--sign|--arch)
            [[ $# -gt 1 && -n "$2" ]] || { usage >&2; exit 2; }
            case "$1" in
                --lib-dir) libs="$2" ;;
                --model-dir) model="$2" ;;
                --sign) sign="$2" ;;
                --arch) arch="$2" ;;
            esac
            shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
case "$arch" in arm64|x86_64) ;; *) usage >&2; exit 2 ;; esac
libs=${libs:-"$root/../runtime/macos-$arch"}
python3 "$root/../runtime.py" --target "macos-$arch" --out "$libs" --check
libs="$(cd -- "$libs" && pwd -P)"
asr="$(cd -- "$model/desktop/asr/sherpa_zh_en_int8" && pwd -P)"
vad="$root/../Resources/models/silero_vad.onnx"
policy="$root/../../oss/Config/hot_harness.json"
asr_names=(encoder-epoch-99-avg-1.int8.onnx decoder-epoch-99-avg-1.onnx joiner-epoch-99-avg-1.int8.onnx tokens.txt)
for item in "${asr_names[@]}"; do
    [[ -s "$asr/$item" ]] || { echo "Missing $asr/$item" >&2; exit 1; }
done
for path in "$vad" "$policy" "$root/Resources/AppIcon.icns" "$root/Resources/SkydiveNeo-Info.plist" "$root/Resources/SkydiveNeo.entitlements"; do
    [[ -s "$path" ]] || { echo "Missing $path" >&2; exit 1; }
done
echo "Resources ready for macOS $arch"
if ((check)); then exit 0; fi
[[ "$(uname -s)" == Darwin && "$(uname -m)" == "$arch" ]] || { echo "Build natively on macOS $arch" >&2; exit 1; }
cd "$root"
export SKYDIVE_SILERO_MODEL="$vad" SKYDIVE_ASR_DIR="$asr"
export SKYDIVE_ORT_DYLIB="$libs/libonnxruntime.dylib" SKYDIVE_SHERPA_DYLIB="$libs/libsherpa-onnx-c-api.dylib"
if ((run_tests)); then swift test; fi
swift build -c release
bin="$(swift build -c release --show-bin-path)"
out="$root/build"
mkdir -p "$out"
stage="$(mktemp -d "$out/.stage.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
app="$stage/SkydiveNeo.app"
content="$app/Contents"
res="$content/Resources"
mkdir -p "$content/MacOS" "$content/Frameworks" "$res/models/sherpa_zh_en_int8"
cp Resources/SkydiveNeo-Info.plist "$content/Info.plist"
cp Resources/AppIcon.icns "$policy" "$res/"
cp "$vad" "$root/../Resources/models/LICENSE-SILERO" "$res/models/"
for item in "${asr_names[@]}"; do cp "$asr/$item" "$res/models/sherpa_zh_en_int8/"; done
cp "$bin/SkydiveNeo" "$content/MacOS/"
cp "$bin/skydiveneo-cli" "$stage/"
for lib in libonnxruntime.dylib libsherpa-onnx-c-api.dylib; do
    cp "$libs/$lib" "$content/Frameworks/"
    chmod 755 "$content/Frameworks/$lib"
    codesign --force --sign "$sign" "$content/Frameworks/$lib"
done
for artifact in "$app" "$stage/skydiveneo-cli"; do
    codesign --force --options runtime --entitlements Resources/SkydiveNeo.entitlements --sign "$sign" "$artifact"
    codesign --verify --strict "$artifact"
done
# Keep the last successful build until both new artifacts have been signed.
prev="$out/previous"
mkdir -p "$prev"
for artifact in SkydiveNeo.app skydiveneo-cli; do
    if [[ -e "$out/$artifact" ]]; then
        rm -rf -- "$prev/$artifact"
        mv "$out/$artifact" "$prev/"
    fi
    mv "$stage/$artifact" "$out/"
done
echo "Built $out/SkydiveNeo.app and $out/skydiveneo-cli"
