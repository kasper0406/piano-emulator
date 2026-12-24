//! **No ringing segment louder than the piano has it** (`DECISIONS.md` 672).
//!
//! `notes.duplex` is fitted off the release recordings, and a table that is
//! right about what is left after a release can still put tones between the
//! partials of a held note that its recording does not contain. This holds
//! every segment of a measured preset against the struck recording of its own
//! key. Before `fit --stage segments` nearly all of them were 20 to 55 dB over.

use piano_emulator::preset::Preset;
use rayon::prelude::*;

use crate::estimate::duplex::segment_excess_db;
use crate::preset::{HIGHEST_KEY, LOWEST_KEY};
use crate::{audio, SampleLibrary, SAMPLE_RATE};

/// What a later stage may move a note's own level by, dB, without this having
/// to be run again.
const BAR_DB: f64 = 3.0;

/// Not the velocities the stage closes on, which are the ends of each library's
/// own layers.
const VELOCITIES: [u8; 8] = [20, 40, 60, 75, 90, 105, 120, 127];

pub fn faults(name: &str, preset: &Preset, library: &SampleLibrary) -> Vec<String> {
    let cells: Vec<(u8, u8)> = (LOWEST_KEY..=HIGHEST_KEY)
        .filter(|&key| {
            preset.notes.duplex.get(usize::from(key - LOWEST_KEY)).is_some_and(|r| !r.is_empty())
        })
        .flat_map(|key| VELOCITIES.map(|v| (key, v)))
        .collect();
    if cells.is_empty() {
        return vec![format!("{name} has no segments to look at")];
    }
    cells
        .par_iter()
        .flat_map_iter(|&(key, v)| {
            let recording = library
                .layers(key)
                .iter()
                .find(|s| (s.lovel..=s.hivel).contains(&v))
                .and_then(|s| audio::load_at(&s.path, SAMPLE_RATE).ok());
            let Some(recording) = recording else {
                return vec![format!("{name}: no recording of key {key} at {v}")];
            };
            let row = &preset.notes.duplex[usize::from(key - LOWEST_KEY)];
            let excess = segment_excess_db(preset, key, v, &recording.channels);
            assert_eq!(excess.len(), row.len());
            let mut over = Vec::new();
            for (m, x) in row.iter().zip(excess) {
                if x > BAR_DB || x.is_nan() {
                    over.push(format!(
                        "{name}: key {key}, {:.0} Hz, velocity {v}: {x:+.1} dB over its \
                         recording, bar {BAR_DB}",
                        m.hz
                    ));
                }
            }
            over
        })
        .collect()
}
