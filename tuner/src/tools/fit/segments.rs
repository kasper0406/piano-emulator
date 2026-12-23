//! Stage 8 of `fit`, last: **no segment louder than the piano has it**.
//!
//! `piano-tuner sympathetic` reads `notes.duplex` off the *release* recordings,
//! and nothing there hears what a segment then does to a note being held. Here
//! every segment of a recorded key is weighed against the struck recording of
//! that key at the segment's own frequency
//! (`piano_tuner::estimate::duplex::segment_excess_db`) and brought down by what
//! it is over, at whichever of [`VELOCITIES`] it is most over; one that would
//! have to go under the schema's floor is taken out (`DECISIONS.md` 672).
//!
//! It only ever lowers, so on its own output it finds nothing to do. Run it
//! after whatever moves the note itself (`presence`, `level`), because the
//! measurement is against the note's own level. A key with segments and no
//! recording is named and left alone.

use rayon::prelude::*;

use piano_tuner::estimate::duplex::{capped_row, segment_excess_db};
use piano_tuner::estimate::presence::VELOCITIES;
use piano_tuner::preset::{key_index, Preset, HIGHEST_KEY, LOWEST_KEY};
use piano_tuner::{audio, SampleLibrary, SAMPLE_RATE};

/// The gain is linear in the render, so the second pass is the check on the
/// first, and picks up what the first moved in the note's own total.
const PASSES: usize = 2;

/// Runs the stage on `preset` in place. `only`, if not empty, restricts it to
/// those keys.
pub fn cap_segments(preset: &mut Preset, library: &SampleLibrary, only: &[u8]) {
    println!("\n== notes.duplex, no louder than the struck recording ==");
    let keys: Vec<(u8, usize)> = (LOWEST_KEY..=HIGHEST_KEY)
        .filter(|key| only.is_empty() || only.contains(key))
        .filter_map(|key| Some((key, key_index(key)?)))
        .filter(|&(_, i)| {
            preset
                .notes
                .duplex
                .get(i)
                .is_some_and(|row| !row.is_empty())
        })
        .collect();
    let recordings: Vec<Vec<(u8, Vec<Vec<f32>>)>> = keys
        .par_iter()
        .map(|&(key, _)| {
            VELOCITIES
                .iter()
                .filter_map(|&v| {
                    let sample = library
                        .layers(key)
                        .iter()
                        .find(|s| (s.lovel..=s.hivel).contains(&v))?;
                    let audio = audio::load_at(&sample.path, SAMPLE_RATE).ok()?;
                    Some((v, audio.channels))
                })
                .collect()
        })
        .collect();

    for pass in 1..=PASSES {
        let engine = super::presence::engine_of(preset);
        let rows: Vec<_> = keys
            .par_iter()
            .zip(&recordings)
            .map(|(&(key, i), layers)| {
                let row = &preset.notes.duplex[i];
                let excess = layers
                    .iter()
                    .map(|(v, recording)| segment_excess_db(&engine, key, *v, recording))
                    .fold(vec![f64::NAN; row.len()], |worst, at| {
                        worst.iter().zip(at).map(|(w, x)| w.max(x)).collect()
                    });
                (capped_row(row, &excess), excess)
            })
            .collect();
        println!("pass {pass}:\n  key  segments, Hz: gain dB (dB over the recording)");
        for (&(key, i), (capped, excess)) in keys.iter().zip(rows) {
            if excess.is_empty() {
                continue; // emptied by the pass before
            }
            if excess.iter().all(|x| x.is_nan()) {
                println!("{key:>5}  no recording read: left as it is");
                continue;
            }
            let was = std::mem::replace(&mut preset.notes.duplex[i], capped);
            let cells: Vec<String> = was
                .iter()
                .zip(&excess)
                .map(|(m, x)| format!("{:.0}: {:.1} ({x:+.1})", m.hz, m.gain_db))
                .collect();
            println!(
                "{key:>5}  {}   kept {} of {}",
                cells.join("  "),
                preset.notes.duplex[i].len(),
                was.len()
            );
        }
    }
}
