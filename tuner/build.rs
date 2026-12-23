//! Tells the tests which sample libraries are in this checkout.
//!
//! A test that needs one carries `#[cfg_attr(not(salamander), ignore = ...)]`,
//! so `cargo test` lists it as ignored, and counts it, instead of passing it
//! without having looked at anything. `PIANO_REQUIRE_DATA=1` turns that off:
//! every test runs, and one whose library is missing fails. A list such as
//! `PIANO_REQUIRE_DATA=salamander,vcsl` does so for the libraries it names.
//!
//! `vcsl` says the instrument map is there; `vcsl_tree` only that the directory
//! is, which is what the completeness census reads.

use std::path::Path;

/// The cfg each library sets, its directory under `data/`, and its map.
const LIBRARIES: [(&str, &str, &str); 4] = [
    ("salamander", "salamander", "SalamanderGrandPiano-V3+20200602.sfz"),
    ("bitklavier", "bitklavier-piano-bar", "bitklavier-piano-bar.sfz"),
    ("vcsl", "vcsl-knight-upright", "vcsl-knight-upright.sfz"),
    ("headroom", "headroom-piano", "headroom-piano.sfz"),
];

fn main() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data");
    let required = std::env::var("PIANO_REQUIRE_DATA").unwrap_or_default();
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=PIANO_REQUIRE_DATA");
    for (name, directory, map) in LIBRARIES {
        let required = required == "1" || required.split(',').any(|n| n == name);
        let tree = data.join(directory);
        let map = tree.join(map);
        // A path that is not there cannot be watched (cargo would rebuild on
        // every run), so all of `data/` is until it is. The caches the tests
        // write are in there too: a run that adds to them costs the next one a
        // rebuild of this crate.
        let watched = if map.exists() { &map } else { &data };
        println!("cargo::rerun-if-changed={}", watched.display());
        for (cfg, path) in [(name.to_string(), &map), (format!("{name}_tree"), &tree)] {
            println!("cargo::rustc-check-cfg=cfg({cfg})");
            if required || path.exists() {
                println!("cargo::rustc-cfg={cfg}");
            }
        }
    }
}
