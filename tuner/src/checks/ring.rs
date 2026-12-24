//! **A held note rings on neither longer than the piano's nor much shorter**
//! (`DECISIONS.md` 683).
//!
//! What is left of the partials 2 to 4 s and 4 to 8 s after the strike, against
//! the strike, per channel, render minus recording. `fit --stage presence` reads
//! the first 2 s, and used to leave a few low keys of `concert-grand-d` 10 dB and
//! more over in the later window, and D#6 15 dB under in the earlier.

use piano_emulator::preset::Preset;
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::Event;
use rayon::prelude::*;

use crate::error::Result;
use crate::estimate::duplex::power_onset;
use crate::estimate::presence::{
    ring_powers_db, HOLD_WINDOW_S, LOWEST_CLOSED_KEY, RING_WINDOW_S,
};
use crate::{audio, SampleLibrary, SAMPLE_RATE};

/// One key, the mean over [`VELOCITIES`] and the hardest layer by itself. Two
/// takes of one key differ by up to 5.
const BAR_DB: f64 = 6.0;

/// Above C6 only the earlier window is read: in the later one the recordings are
/// down to their noise, and some have ended.
const HIGHEST_RING_KEY: u8 = 84;

/// From one key to the next, 2 to 4 s after the strike.
const STEP_BAR_DB: f64 = 12.0;

/// Between the ones the stage closes on, and the hardest.
const VELOCITIES: [u8; 4] = [45, 65, 85, 105];
const HARDEST: u8 = 127;

/// How far up a piano's ring is fitted and read, and its bars.
pub struct Ring {
    /// The highest key `fit --stage ring` is run on.
    pub fitted_to: u8,
    /// The highest recorded key held to its recording, and how many keys that is
    /// at least.
    pub recorded_to: u8,
    pub fewest: usize,
    /// The highest key held to its neighbour.
    pub even_to: u8,
    /// More under than over is allowed: one row serves every velocity, and the
    /// hardest layer holds some down.
    pub under_db: f64,
}

/// All the partials together, 2 to 4 s and 4 to 8 s, dB re their strike.
fn left_db(channels: &[Vec<f32>], hz: &[f64]) -> Option<[f64; 2]> {
    let rate = f64::from(SAMPLE_RATE);
    let onset = power_onset(channels, rate);
    // A recording that ends before 8 s is silent from there.
    let whole = onset + (RING_WINDOW_S.1 * rate) as usize;
    if channels.iter().any(|c| c.len() < onset + (HOLD_WINDOW_S.1 * rate) as usize) {
        return None;
    }
    let padded: Vec<Vec<f32>> = channels
        .iter()
        .map(|c| c.iter().copied().chain(std::iter::repeat(0.0)).take(whole).collect())
        .collect();
    let cut: Vec<&[f32]> = padded.iter().map(|c| &c[onset..]).collect();
    let sum = |row: &Vec<f64>| -> f64 { row.iter().map(|db| 10f64.powf(db / 10.0)).sum() };
    let [strike, hold, ring] = ring_powers_db(&cut, hz, hz[0], rate)?;
    Some([hold, ring].map(|w| 10.0 * (sum(&w) / sum(&strike)).log10()))
}

/// The recorded keys from A1 up against their recordings.
pub fn faults(
    name: &str,
    preset: &Preset,
    library: &SampleLibrary,
    ring: &Ring,
) -> Result<Vec<String>> {
    let keys: Vec<u8> =
        library.keys().filter(|k| (LOWEST_CLOSED_KEY..=ring.recorded_to).contains(k)).collect();
    // Per key: under at 2 to 4 s, over at 4 to 8 s, and that at the hardest;
    // none for a recording that ends before 4 s.
    let read = keys
        .par_iter()
        .map(|&key| {
            let params = preset.string_params(key);
            let hz: Vec<f64> = (1..=params.partial_count())
                .map(|k| f64::from(params.partial_freq(k)))
                .take_while(|&f| f < 8_000.0)
                .collect();
            let mut off = Vec::new();
            for &v in VELOCITIES.iter().chain([&HARDEST]) {
                let layers = library.layers(key);
                let Some(sample) = layers.iter().find(|s| (s.lovel..=s.hivel).contains(&v)) else {
                    return Ok(None);
                };
                let recording = audio::load_at(&sample.path, SAMPLE_RATE)?.channels;
                let on = [RenderEvent::new(0.05, Event::NoteOn { key, vel: v.into() })];
                let (l, r) = render_to_buffer(preset, &on, RING_WINDOW_S.1 as f32 + 0.2);
                let (Some(engine), Some(piano)) = (left_db(&[l, r], &hz), left_db(&recording, &hz))
                else {
                    return Ok(None);
                };
                off.push([engine[0] - piano[0], engine[1] - piano[1]]);
            }
            let hardest = off.pop().expect("the hardest layer")[1];
            let mean = |w: usize| off.iter().map(|o| o[w]).sum::<f64>() / off.len() as f64;
            Ok(Some((key, -mean(0), mean(1), hardest)))
        })
        .collect::<Result<Vec<_>>>()?;
    let read: Vec<(u8, f64, f64, f64)> = read.into_iter().flatten().collect();
    println!("{name}: key, dB under at 2-4 s, over at 4-8 s, over at {HARDEST}: {read:.1?}");
    Ok(complaints(name, ring, &read))
}

/// `read` is, per key, dB under at 2 to 4 s, over at 4 to 8 s, and over at the
/// hardest. A number that is none is a fault.
fn complaints(name: &str, ring: &Ring, read: &[(u8, f64, f64, f64)]) -> Vec<String> {
    let mut faults = Vec::new();
    if read.len() < ring.fewest {
        faults.push(format!(
            "{name}: the ring was read on {} keys, of {} at least",
            read.len(),
            ring.fewest
        ));
    }
    for &(key, under, mean, hardest) in read {
        if !(under <= ring.under_db) {
            faults.push(format!(
                "{name} key {key}: {under:.1} dB under its recording at 2-4 s, bar {}",
                ring.under_db
            ));
        }
        let over = mean.max(hardest);
        // `max` drops a NaN, so each is asked.
        if key <= HIGHEST_RING_KEY && !(mean <= BAR_DB && hardest <= BAR_DB) {
            faults.push(format!(
                "{name} key {key}: {over:.1} dB over its recording at 4-8 s, bar {BAR_DB}"
            ));
        }
    }
    faults
}

/// Unsampled keys too: nothing recorded says what they should be, but a key
/// that dies away next to one that sings is heard in any chromatic line.
pub fn step_faults(name: &str, preset: &Preset, ring: &Ring) -> Vec<String> {
    let left: Vec<f64> = (LOWEST_CLOSED_KEY..=ring.even_to)
        .into_par_iter()
        .map(|key| {
            let on = [RenderEvent::new(0.0, Event::NoteOn { key, vel: 80 })];
            let (l, r) = render_to_buffer(preset, &on, HOLD_WINDOW_S.1 as f32);
            let power = |from: f64, to: f64| -> f64 {
                let at = |s: f64| (s * f64::from(SAMPLE_RATE)) as usize;
                let sum = |c: &[f32]| c.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
                (sum(&l[at(from)..at(to)]) + sum(&r[at(from)..at(to)])) / (to - from)
            };
            10.0 * (power(HOLD_WINDOW_S.0, HOLD_WINDOW_S.1) / power(0.0, 0.1)).log10()
        })
        .collect();
    let steps: Vec<(u8, f64)> =
        (LOWEST_CLOSED_KEY..).zip(left.windows(2).map(|w| w[1] - w[0])).collect();
    if let Some(worst) = steps.iter().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())) {
        println!("{name}: a held note steps {:+.1} dB from key {} to the next", worst.1, worst.0);
    }
    steps
        .into_iter()
        .filter(|(_, step)| !(step.abs() < STEP_BAR_DB))
        .map(|(key, step)| {
            format!("{name}: {step:+.1} dB from key {key} to the next at 2-4 s, bar {STEP_BAR_DB}")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reading_that_is_not_a_number_is_a_fault() {
        let ring = Ring { fitted_to: 69, recorded_to: 69, fewest: 1, even_to: 69, under_db: 8.0 };
        let faults = |read| complaints("x", &ring, &[read]).len();
        assert_eq!(faults((60, 8.0, 6.0, 6.0)), 0);
        assert_eq!(faults((60, f64::NAN, 0.0, 0.0)), 1);
        assert_eq!(faults((60, 0.0, f64::NAN, 0.0)), 1);
        assert_eq!(faults((60, 0.0, 0.0, f64::NAN)), 1);
    }
}
