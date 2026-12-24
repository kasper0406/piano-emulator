#!/bin/sh
# relevel.sh — puts the per-key level of the three measured presets back where
# their recordings have it. Run it after any change to the engine that moves the
# level of a key; it fits against whatever the engine now plays.
#
#   tuner/relevel.sh [out-dir]        # default: presets/, in place
#
# Needs data/salamander and data/vcsl-knight-upright. concert-grand-d is levelled
# on data/bitklavier-piano-bar when that is here (2.6 GB, so it rarely is), and
# evened against its own neighbours when it is not.
#
# Then, from the root of the repository:
#   1. Empty the known gaps of salamander-c5, concert-grand-d and upright-parlour
#      in SHIPPED, tuner/tests/level.rs. A key that is still over its bar goes
#      back in, with its number.
#   2. cargo test --release -p piano-tuner --test level --test register --test melody --test segments
#
# Not a stage here, and not to be added after it: `fit --stage presence`. Run on
# the shipped salamander-c5 it puts C4 over the melody board's `hf` bar.
#
# SPDX-License-Identifier: MIT

set -eu

cd "$(dirname -- "$0")/.."
out=${1:-presets}
mkdir -p "$out"
cargo build --release -p piano-tuner
tuner=${CARGO_TARGET_DIR:-target}/release/piano-tuner

# Twice: a run moves a recorded key by at most the level stage's cap (6.4 dB),
# and C8 has needed more. The second finds nothing to do where the first closed.
"$tuner" level data/salamander presets/salamander-c5.toml --passes 3 --out "$out/salamander-c5.toml"
"$tuner" level data/salamander "$out/salamander-c5.toml" --passes 3 --out "$out/salamander-c5.toml"
# Last on this preset: the strike's velocity law is read against the note.
"$tuner" noise data/salamander "$out/salamander-c5.toml" --stage law --out "$out/salamander-c5.toml"

# No velocity law: `noise` refuses this library (DECISIONS.md 528).
"$tuner" level data/vcsl-knight-upright presets/upright-parlour.toml --passes 3 --out "$out/upright-parlour.toml"

if [ -f data/bitklavier-piano-bar/bitklavier-piano-bar.sfz ]; then
    "$tuner" level data/bitklavier-piano-bar presets/concert-grand-d.toml --passes 3 --out "$out/concert-grand-d.toml"
else
    "$tuner" level --neighbours presets/concert-grand-d.toml --out "$out/concert-grand-d.toml"
fi
