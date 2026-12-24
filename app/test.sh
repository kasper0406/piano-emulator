#!/bin/sh
# test.sh — the Swift side's tests, with `swiftc` and no Xcode project: the
# regression tests of `app/Tests`, the parity harness against a render the C
# harness makes in the same run, and `build.sh`'s own handling of a failed build.
#
#   ./app/test.sh            everything
#   ./app/test.sh NAME       one test of app/Tests/main.swift
#
# SPDX-License-Identifier: MIT

set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/.." && pwd)
lib="$root/target/dist"
out="$here/build/tests"

cd "$root"
cargo build --quiet --locked --profile dist -p piano-emulator-ffi
mkdir -p "$out"
cp "$root"/presets/*.toml "$root/ATTRIBUTION.md" "$out/"
cp "$here/AUv3/Info.plist" "$out/AUv3-Info.plist"
cp "$here/project.yml" "$out/"

swift() {
    swiftc -swift-version 5 -target arm64-apple-macos14.0 -I "$here/Support/CPianoEmulator" "$@"
}
compile() {
    binary=$1
    shift
    swift -O "$@" "$lib/libpiano_emulator_ffi.a" \
        -framework AVFoundation -framework AudioToolbox -framework CoreAudio \
        -framework CoreMIDI -framework SwiftUI -o "$out/$binary"
}
compile app-tests "$here"/Tests/main.swift "$here"/Shared/*.swift \
    "$here"/App/Sources/AudioHost.swift "$here"/App/Sources/MIDIInput.swift \
    "$here"/AUv3/Sources/*.swift
"$out/app-tests" "$@"
[ $# -eq 0 ] || exit 0

# The two bundles' own sources, as far as they go without a project.
swift -typecheck -parse-as-library "$here"/App/Sources/*.swift "$here"/Shared/*.swift
swift -typecheck -parse-as-library "$here"/AUv3/Sources/*.swift "$here"/Shared/*.swift

# Not beside the presets: `-` has to mean the library's built-in instrument.
mkdir -p "$out/parity"
compile parity/parity-harness "$here"/ParityHarness/*.swift "$here"/Shared/*.swift
"$here/parity.sh" "$out/parity/parity-harness"
if "$out/parity/parity-harness" - "$root/ffi/harness/phrase.mid" --reference >/dev/null; then
    echo "  FAIL  --reference without a render passes"
    exit 1
fi
echo "  ok    --reference without a render is refused"

# `build.sh` with a compiler that fails, beside the products of a build that
# worked: it must fail too, and not pass the old app off as the new one.
echo "build.sh, when xcodebuild fails"
fake=$(mktemp -d)
trap 'rm -rf "$fake"' EXIT
mkdir -p "$fake/bin" "$fake/target/dist" "$fake/app"
products="$fake/app/.build/Build/Products/Release"
mkdir -p "$products/Piano Emulator.app/Contents/PlugIns/PianoEmulatorAU.appex/Contents/Resources" \
    "$products/Piano Emulator.app/Contents/Resources"
for bundle in "$products/Piano Emulator.app" \
    "$products/Piano Emulator.app/Contents/PlugIns/PianoEmulatorAU.appex"; do
    cp "$root"/presets/*.toml "$root/ATTRIBUTION.md" "$bundle/Contents/Resources/"
done
touch "$products/parity-harness" "$fake/target/dist/libpiano_emulator_ffi.a"
ln -s "$root/presets" "$root/ffi" "$fake/"
for item in build.sh project.yml Shared AUv3; do ln -s "$here/$item" "$fake/app/"; done
# The link would be followed back to this tree.
rm "$fake/app/build.sh"
cp "$here/build.sh" "$fake/app/"
for tool in cargo xcodegen codesign xcodebuild; do
    printf '#!/bin/sh\n[ "$(basename "$0")" != xcodebuild ] || { echo "error: broken"; exit "${XCODEBUILD_STATUS}"; }\n' \
        >"$fake/bin/$tool"
    chmod +x "$fake/bin/$tool"
done
for status in 0 65; do
    if PATH="$fake/bin:$PATH" XCODEBUILD_STATUS=$status \
        sh "$fake/app/build.sh" --no-harness >"$fake/log" 2>&1; then got=0; else got=$?; fi
    if { [ "$status" -eq 0 ] && [ "$got" -eq 0 ]; } ||
        { [ "$status" -ne 0 ] && [ "$got" -ne 0 ] && [ ! -e "$fake/app/build" ]; }; then
        echo "  ok    xcodebuild exits $status, build.sh exits $got"
    else
        cat "$fake/log"
        echo "  FAIL  xcodebuild exits $status, build.sh exits $got"
        exit 1
    fi
    rm -rf "$fake/app/build"
done
