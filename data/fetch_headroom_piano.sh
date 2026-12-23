#!/bin/sh
# Fetch the Headroom Piano, the medium grand of the shipped range and the source
# of presets/small-grand.toml.
#
#   Yamaha C3 grand, sampled in 2002 at Headroom Recordings, Karlstad, in a
#   room of 120 m2 (http://www.bengtnilsson.com/samplelibraries.html). 30 keys
#   at minor thirds from A0 to C8, 5 velocity layers, two microphone positions
#   (close, Decca tree), 44.1 kHz / 16 bit, FLAC. Nothing else: no key-off, no
#   release and no pedal recordings.
#
#   Author:  Bengt Nilsson; SFZ version by kinwie, "with the author's permission
#            as long keeping the original instrument name" (its README)
#   Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
#            https://creativecommons.org/licenses/by/4.0/
#            "This work is licensed under a Creative Commons Attribution 4.0
#            International License." (README), and LICENSE is its legal code.
#            The author's own page calls the library a "FREEBIE" and names no
#            licence, so the grant rests on that repository.
#   Source:  https://github.com/sfzinstruments/BengtNilsson.HeadroomPiano
#   Pinned:  commit 2a7df3f7252227a3484202c1d61bc1bfe352a971 (2022-01-03), about
#            140 MB as GitHub packs it. A packed archive is not the same bytes
#            for ever, so the sha256 pinned here is of the 300 recordings: the
#            digest of their `shasum -a 256` list in C order. Not published
#            upstream; taken at this repository's own first fetch.
#
# WHAT SHIPS AND WHAT DOES NOT. The recordings are never redistributed by this
# repository. This script downloads them into the gitignored data/; what ships
# is the parameters estimated from them. ATTRIBUTION.md and the preset credit
# the author, as the licence asks.
#
# Only the close pair is unpacked. In the Decca recordings the loudest layer has
# been turned down (0.7 dB over the fourth, against 4.0 on the close pair), the
# floor is 7 dB higher and the room is in them.
#
# `piano-tuner adapt headroom-piano --resample` then takes the tree to 48 kHz,
# once, as float WAV, and writes the map (tuner/src/adapter.rs says why the
# library's own is not read).

set -eu

commit='2a7df3f7252227a3484202c1d61bc1bfe352a971'
url="https://codeload.github.com/sfzinstruments/BengtNilsson.HeadroomPiano/tar.gz/$commit"
archive="headroom-piano-$commit.tar.gz"
sha256='2f27817c5dec9b1d2bdb607408772d56af20ae230436feaf64edd166b83747c0'
tree='headroom-piano'
marker="$tree/$tree.sfz"

cd "$(dirname "$0")"

if command -v shasum >/dev/null 2>&1; then sum='shasum -a 256'; else sum=sha256sum; fi

if [ ! -d "$tree/Samples" ]; then
    if [ ! -f "$archive" ]; then
        echo "fetching $archive (140 MB)"
        curl -fSL --progress-bar --retry 8 --retry-delay 5 --retry-all-errors \
             -o "$archive.part" "$url"
        mv "$archive.part" "$archive"
    fi
    echo "unpacking and verifying"
    rm -rf "$tree.part"
    mkdir "$tree.part"
    tar -xzf "$archive" -C "$tree.part" --strip-components 1
    got=$(cd "$tree.part/Samples" && export LC_ALL=C && $sum -- *.flac | $sum | cut -d' ' -f1)
    if [ "$got" != "$sha256" ]; then
        echo "the recordings are not the ones this repository was fitted to: $got" >&2
        exit 1
    fi
    rm "$tree.part/Samples/"*DECCA*
    rm -rf "$tree"
    mv "$tree.part" "$tree"
fi

if [ ! -f "$marker" ]; then
    echo "resampling to 48 kHz and writing the measurement map"
    if command -v cargo >/dev/null 2>&1 && [ -f ../Cargo.toml ]; then
        (cd .. && cargo run --release --quiet -p piano-tuner -- \
            adapt headroom-piano --root "data/$tree" --resample --out "data/$marker")
    else
        echo "  no cargo here; run this from the repo root when you have one:" >&2
        echo "    cargo run --release -p piano-tuner -- adapt headroom-piano \\" >&2
        echo "      --root data/$tree --resample --out data/$marker" >&2
    fi
fi

echo "ready: $(pwd)/$tree"
echo "  $(find "$tree/Samples" -name '*.wav' | wc -l | tr -d ' ') struck recordings at 48 kHz,"
echo "  licence CC BY 4.0, Bengt Nilsson."
