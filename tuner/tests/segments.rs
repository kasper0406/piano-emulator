//! **No ringing segment louder than the piano has it** (`DECISIONS.md` 672).
//!
//! `notes.duplex` is fitted off the release recordings, and a table that is
//! right about what is left after a release can still put tones between the
//! partials of a held note that its recording does not contain. This holds
//! every segment of every measured preset against the struck recording of its
//! own key. Before `fit --stage segments` nearly all of them were 20 to 55 dB
//! over. Skips itself without the library.

use std::path::PathBuf;

use piano_tuner::estimate::duplex::segment_excess_db;
use piano_tuner::estimate::presence::VELOCITIES;
use piano_tuner::preset::{HIGHEST_KEY, LOWEST_KEY};
use piano_tuner::{audio, SampleLibrary, SAMPLE_RATE};
use rayon::prelude::*;

/// What a later stage may move a note's own level by, dB, without this having
/// to be run again.
const BAR_DB: f64 = 3.0;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// Every segment over the bar: key, frequency, velocity, dB over.
fn over(name: &str, sfz: &str) -> Option<Vec<(u8, f32, u8, f64)>> {
    let sfz = repo().join("data").join(sfz);
    if !sfz.exists() {
        eprintln!("skipping {name}: {} is not here", sfz.display());
        return None;
    }
    let library = SampleLibrary::from_sfz(&sfz).expect("the library loads");
    let text = std::fs::read_to_string(repo().join(format!("presets/{name}.toml"))).unwrap();
    let preset = piano_emulator::preset::Preset::from_toml(&text).expect("a shipped preset loads");
    let keys: Vec<u8> = (LOWEST_KEY..=HIGHEST_KEY).collect();
    Some(
        keys.par_iter()
            .flat_map_iter(|&key| {
                let row = &preset.notes.duplex[usize::from(key - LOWEST_KEY)];
                let mut found = Vec::new();
                for v in VELOCITIES.into_iter().filter(|_| !row.is_empty()) {
                    let Some(sample) = library
                        .layers(key)
                        .iter()
                        .find(|s| (s.lovel..=s.hivel).contains(&v))
                    else {
                        continue;
                    };
                    let recording = audio::load_at(&sample.path, SAMPLE_RATE).unwrap().channels;
                    let excess = segment_excess_db(&preset, key, v, &recording);
                    found.extend(
                        row.iter()
                            .zip(excess)
                            .filter(|(_, x)| *x > BAR_DB)
                            .map(|(m, x)| (key, m.hz, v, x)),
                    );
                }
                found
            })
            .collect(),
    )
}

#[test]
fn no_segment_is_louder_than_the_recording_has_it() {
    for (name, sfz) in [
        (
            "salamander-c5",
            "salamander/SalamanderGrandPiano-V3+20200602.sfz",
        ),
        (
            "upright-parlour",
            "vcsl-knight-upright/vcsl-knight-upright.sfz",
        ),
    ] {
        if let Some(over) = over(name, sfz) {
            assert!(
                over.is_empty(),
                "{name}: (key, Hz, velocity, dB over) {over:?}"
            );
        }
    }
}
