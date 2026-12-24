//! The last stage of `fit`: **no segment louder than the piano has it**.
//!
//! `piano-tuner sympathetic` reads `notes.duplex` off the *release* recordings,
//! and nothing there hears what a segment then does to a note being held. Here
//! every segment of a recorded key is weighed against the struck recording of
//! that key at the segment's own frequency
//! (`piano_tuner::estimate::duplex::segment_excess_db`) and brought down by what
//! it is over; one that would have to go under the schema's floor is taken out
//! (`DECISIONS.md` 672). It is weighed at the softest and the hardest velocity
//! of every layer, and the most it is over counts: one recording stands for a
//! whole layer, and the knock that launches a segment grows faster than the note.
//!
//! It only ever lowers, and closes in [`PASSES`] to a few tenths of a dB. Two
//! segments a few hertz apart are read together and each is charged with both,
//! so every further run takes a little more off such a pair, and can take one
//! out: start from the table `sympathetic` wrote, not from this stage's own
//! output. Run it after whatever moves the note itself
//! (`presence`, `level`), because the measurement is against the note's own
//! level. A key with segments and no recording is named and left alone; a
//! recording that is declared and does not read is an error.

use rayon::prelude::*;

use piano_tuner::estimate::duplex::{capped_row, power_onset, segment_excess_db, CAP_WINDOWS_S};
use piano_tuner::preset::{key_index, Preset, HIGHEST_KEY, LOWEST_KEY};
use piano_tuner::{audio, SampleLibrary, SAMPLE_RATE};

/// One key's recordings: each layer's velocities to read it at, and its channels.
type Layers = Vec<([u8; 2], Vec<Vec<f32>>)>;

/// The gain is linear in the render, so the second pass is the check on the
/// first, and picks up what the first moved in the note's own total.
const PASSES: usize = 2;

/// Where the last window read ends, samples.
fn read_from_onset(channels: &[Vec<f32>]) -> usize {
    let rate = f64::from(SAMPLE_RATE);
    power_onset(channels, rate) + (CAP_WINDOWS_S[1].1 * rate) as usize
}

/// Runs the stage on `preset` in place. `only`, if not empty, restricts it to
/// those keys.
pub fn cap_segments(
    preset: &mut Preset,
    library: &SampleLibrary,
    only: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n== notes.duplex, no louder than the struck recording ==");
    let keys: Vec<(u8, usize)> = (LOWEST_KEY..=HIGHEST_KEY)
        .filter(|key| only.is_empty() || only.contains(key))
        .filter_map(|key| Some((key, key_index(key)?)))
        .filter(|&(_, i)| preset.notes.duplex.get(i).is_some_and(|r| !r.is_empty()))
        .collect();
    let recordings: Vec<Layers> = keys
        .par_iter()
        .map(|&(key, _)| {
            library
                .layers(key)
                .iter()
                .map(|s| {
                    let audio = audio::load_at(&s.path, SAMPLE_RATE)
                        .map_err(|e| format!("key {key}: {}: {e}", s.path.display()))?;
                    // No more than is read, and a tenth of a second.
                    let end = read_from_onset(&audio.channels) + SAMPLE_RATE as usize / 10;
                    let mut channels = audio.channels;
                    for channel in &mut channels {
                        channel.truncate(end);
                        channel.shrink_to_fit();
                    }
                    Ok(([s.lovel.max(1), s.hivel], channels))
                })
                .collect::<Result<Layers, String>>()
        })
        .collect::<Result<_, String>>()?;
    for (&(key, _), layers) in keys.iter().zip(&recordings) {
        let missing: Vec<u8> = (1..=127)
            .filter(|v| !layers.iter().any(|([lo, hi], _)| (lo..=hi).contains(&v)))
            .collect();
        if let (Some(first), Some(last)) = (missing.first(), missing.last()) {
            println!(
                "key {key}: no recording for {} velocities, {first} to {last}",
                missing.len()
            );
        }
    }

    for pass in 1..=PASSES {
        let engine = super::presence::engine_of(preset);
        let rows = keys
            .par_iter()
            .zip(&recordings)
            .map(|(&(key, i), layers)| {
                let row = &preset.notes.duplex[i];
                let mut worst = vec![f64::NAN; row.len()];
                for (velocities, recording) in layers {
                    for &v in velocities {
                        let excess = segment_excess_db(&engine, key, v, recording);
                        if excess.iter().any(|x| x.is_nan()) {
                            let why = if recording[0].len() < read_from_onset(recording) {
                                "too short"
                            } else {
                                "silent where the segments are read"
                            };
                            return Err(format!("key {key}, velocity {v}: the recording is {why}"));
                        }
                        for (w, x) in worst.iter_mut().zip(excess) {
                            *w = w.max(x);
                        }
                    }
                }
                Ok((capped_row(row, &worst), worst))
            })
            .collect::<Result<Vec<_>, String>>()?;
        println!("pass {pass}:\n  key  segments, Hz: gain dB (dB over the recording)");
        for (&(key, i), (capped, excess)) in keys.iter().zip(rows) {
            let was = std::mem::replace(&mut preset.notes.duplex[i], capped);
            if was.is_empty() {
                continue; // emptied by the pass before
            }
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
    Ok(())
}
