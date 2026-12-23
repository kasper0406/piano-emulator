//! **No ringing segment louder than the piano has it** (`DECISIONS.md` 672).
//!
//! `notes.duplex` is fitted off the release recordings, and a table that is
//! right about what is left after a release can still put tones between the
//! partials of a held note that its recording does not contain. This holds
//! every segment of every measured preset against the struck recording of its
//! own key. Before `fit --stage segments` nearly all of them were 20 to 55 dB
//! over.

use std::path::PathBuf;

use piano_tuner::estimate::duplex::segment_excess_db;
use piano_tuner::preset::{HIGHEST_KEY, LOWEST_KEY};
use piano_tuner::{audio, SampleLibrary, SAMPLE_RATE};
use rayon::prelude::*;

/// What a later stage may move a note's own level by, dB, without this having
/// to be run again.
const BAR_DB: f64 = 3.0;

/// Not the velocities the stage closes on, which are the ends of each library's
/// own layers.
const VELOCITIES: [u8; 8] = [20, 40, 60, 75, 90, 105, 120, 127];

fn no_segment_is_over(name: &str, sfz: &str) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let library = SampleLibrary::from_sfz(root.join("data").join(sfz)).expect("the library loads");
    let text = std::fs::read_to_string(root.join(format!("presets/{name}.toml"))).unwrap();
    let preset = piano_emulator::preset::Preset::from_toml(&text).expect("a shipped preset loads");
    let cells: Vec<(u8, u8)> = (LOWEST_KEY..=HIGHEST_KEY)
        .filter(|&key| !preset.notes.duplex[usize::from(key - LOWEST_KEY)].is_empty())
        .flat_map(|key| VELOCITIES.map(|v| (key, v)))
        .collect();
    assert!(!cells.is_empty(), "{name} has no segments to look at");
    let over: Vec<String> = cells
        .par_iter()
        .flat_map_iter(|&(key, v)| {
            let sample = library
                .layers(key)
                .iter()
                .find(|s| (s.lovel..=s.hivel).contains(&v))
                .unwrap_or_else(|| panic!("{name}: no recording of key {key} at {v}"));
            let recording = audio::load_at(&sample.path, SAMPLE_RATE).unwrap().channels;
            let row = &preset.notes.duplex[usize::from(key - LOWEST_KEY)];
            let excess = segment_excess_db(&preset, key, v, &recording);
            assert_eq!(excess.len(), row.len());
            let mut over = Vec::new();
            for (m, x) in row.iter().zip(excess) {
                assert!(!x.is_nan(), "{name}: key {key} at {v} did not read");
                if x > BAR_DB {
                    over.push(format!(
                        "key {key}, {:.0} Hz, velocity {v}: {x:+.1} dB",
                        m.hz
                    ));
                }
            }
            over
        })
        .collect();
    assert!(
        over.is_empty(),
        "{name}, over the recording:\n{}",
        over.join("\n")
    );
}

#[test]
#[cfg_attr(not(salamander), ignore = "needs data/salamander")]
fn no_segment_of_salamander_is_louder_than_its_recording_has_it() {
    no_segment_is_over(
        "salamander-c5",
        "salamander/SalamanderGrandPiano-V3+20200602.sfz",
    );
}

#[test]
#[cfg_attr(not(vcsl), ignore = "needs data/vcsl-knight-upright")]
fn no_segment_of_the_upright_is_louder_than_its_recording_has_it() {
    no_segment_is_over(
        "upright-parlour",
        "vcsl-knight-upright/vcsl-knight-upright.sfz",
    );
}

#[test]
#[cfg_attr(not(bitklavier), ignore = "needs data/bitklavier-piano-bar")]
fn no_segment_of_the_grand_is_louder_than_its_recording_has_it() {
    no_segment_is_over(
        "concert-grand-d",
        "bitklavier-piano-bar/bitklavier-piano-bar.sfz",
    );
}
