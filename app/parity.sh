#!/bin/sh
# parity.sh — runs a built parity harness against the C harness's render of the
# same preset and phrase, made here from the same library build. No recorded
# hash: a change of the sound changes both sides.
#
#   app/parity.sh <parity-harness> [--component] [preset.toml|-]...
#
# --component renders through the registered audio unit, i.e. the appex, and
# compares this build's in-process render with the C harness's as well.
#
# SPDX-License-Identifier: MIT

set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/.." && pwd)
harness=$1
shift
component=
if [ "${1:-}" = --component ]; then
    component=$1
    shift
fi
[ $# -gt 0 ] || set -- - "$root/presets/default.toml" "$root/presets/salamander-c5.toml"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sh "$root/ffi/harness/build.sh" "$root/target/dist" "$work/render"
for preset in "$@"; do
    "$work/render" "$preset" "$root/ffi/harness/phrase.mid" "$work/reference.wav"
    "$harness" "$preset" "$root/ffi/harness/phrase.mid" --reference "$work/reference.wav" $component
done
