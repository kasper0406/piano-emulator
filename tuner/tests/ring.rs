//! **A held note rings on neither longer than the piano's nor much shorter**
//! (`DECISIONS.md` 683).
//!
//! What is left of the partials 2 to 4 s and 4 to 8 s after the strike, against
//! the strike, per channel, render minus recording. `fit --stage presence` reads
//! the first 2 s, and used to leave a few low keys of `concert-grand-d` 10 dB and
//! more over in the later window, and D#6 15 dB under in the earlier.

use std::path::PathBuf;

use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::Event;
use piano_tuner::estimate::duplex::power_onset;
use piano_tuner::estimate::presence::{ring_powers_db, HOLD_WINDOW_S, RING_WINDOW_S};
use piano_tuner::{audio, SampleLibrary, SAMPLE_RATE};
use rayon::prelude::*;

/// One key, the mean over [`VELOCITIES`] and the hardest layer by itself. Two
/// takes of one key differ by up to 5.
const BAR_DB: f64 = 6.0;

/// More under than over is allowed: one row serves every velocity, and the
/// hardest layer holds some down.
const UNDER_BAR_DB: f64 = 8.0;

/// The keys read. Above D6 only the earlier window is: in the later one the
/// recordings are down to their noise, and some have ended.
const KEYS: std::ops::RangeInclusive<u8> = 33..=93;
const HIGHEST_RING_KEY: u8 = 84;

/// Between the ones the stage closes on, and the hardest.
const VELOCITIES: [u8; 4] = [45, 65, 85, 105];
const HARDEST: u8 = 127;

/// All the partials together, 2 to 4 s and 4 to 8 s, dB re their strike.
fn left_db(channels: &[Vec<f32>], hz: &[f64]) -> Option<[f64; 2]> {
    let rate = f64::from(SAMPLE_RATE);
    let onset = power_onset(channels, rate);
    // A recording that ends before 8 s is silent from there.
    let whole = onset + (RING_WINDOW_S.1 * rate) as usize;
    let padded: Vec<Vec<f32>> = channels
        .iter()
        .map(|c| c.iter().copied().chain(std::iter::repeat(0.0)).take(whole).collect())
        .collect();
    if channels.iter().any(|c| c.len() < onset + (HOLD_WINDOW_S.1 * rate) as usize) {
        return None;
    }
    let cut: Vec<&[f32]> = padded.iter().map(|c| &c[onset..]).collect();
    let sum = |row: &Vec<f64>| -> f64 { row.iter().map(|db| 10f64.powf(db / 10.0)).sum() };
    let [strike, hold, ring] = ring_powers_db(&cut, hz, hz[0], rate)?;
    Some([hold, ring].map(|w| 10.0 * (sum(&w) / sum(&strike)).log10()))
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(bitklavier), not(debug_assertions)),
    ignore = "needs data/bitklavier-piano-bar"
)]
fn what_is_left_of_a_held_note_on_the_grand_is_what_its_recording_has() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let library = SampleLibrary::from_sfz(
        root.join("data/bitklavier-piano-bar/bitklavier-piano-bar.sfz"),
    )
    .expect("the library loads");
    let text = std::fs::read_to_string(root.join("presets/concert-grand-d.toml")).unwrap();
    let preset = piano_emulator::preset::Preset::from_toml(&text).expect("a shipped preset loads");
    let keys: Vec<u8> = library.keys().filter(|k| KEYS.contains(k)).collect();
    // Per key: under at 2 to 4 s, over at 4 to 8 s, and that at the hardest.
    let read: Vec<(u8, f64, f64, f64)> = keys
        .par_iter()
        .filter_map(|&key| {
            let params = preset.string_params(key);
            let hz: Vec<f64> = (1..=params.partial_count())
                .map(|k| f64::from(params.partial_freq(k)))
                .take_while(|&f| f < 8_000.0)
                .collect();
            let off: Option<Vec<[f64; 2]>> = VELOCITIES
                .iter()
                .chain([&HARDEST])
                .map(|&v| {
                    let layers = library.layers(key);
                    let sample = layers.iter().find(|s| (s.lovel..=s.hivel).contains(&v))?;
                    let recording = audio::load_at(&sample.path, SAMPLE_RATE).unwrap().channels;
                    let on = [RenderEvent::new(0.05, Event::NoteOn { key, vel: v.into() })];
                    let (l, r) = render_to_buffer(&preset, &on, RING_WINDOW_S.1 as f32 + 0.2);
                    let (engine, piano) = (left_db(&[l, r], &hz)?, left_db(&recording, &hz)?);
                    Some([engine[0] - piano[0], engine[1] - piano[1]])
                })
                .collect();
            let off = off?; // a recording that ends before 4 s
            let (hardest, off) = off.split_last()?;
            let mean = |w: usize| off.iter().map(|o| o[w]).sum::<f64>() / off.len() as f64;
            Some((key, -mean(0), mean(1), hardest[1]))
        })
        .collect();
    println!("{read:.1?}");
    assert!(read.len() >= 20, "only {} keys read", read.len());
    let off: Vec<_> = read
        .iter()
        .filter(|&&(key, under, mean, hardest)| {
            under > UNDER_BAR_DB || (key <= HIGHEST_RING_KEY && mean.max(hardest) > BAR_DB)
        })
        .collect();
    assert!(off.is_empty(), "key, dB under, over, over at 127: {off:.1?}");
}
