#!/bin/sh
# typecheck.sh — type-check the three Swift targets of project.yml, without
# XcodeGen, Xcode or the Rust library. `build.sh` is what builds them.
#
# SPDX-License-Identifier: MIT

set -eu
cd "$(dirname -- "$0")"

check() {
    module=$1
    shift
    echo "==> $module"
    xcrun swiftc -typecheck -swift-version 5 -target arm64-apple-macos14.0 \
        -module-name "$module" -suppress-warnings \
        -I Support/CPianoEmulator -Xcc -I../ffi/include "$@" Shared/*.swift
}

check PianoEmulatorAU AUv3/Sources/*.swift
check PianoEmulator App/Sources/*.swift
check ParityHarness ParityHarness/*.swift
