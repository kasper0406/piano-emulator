//! **A held note does not ring on longer than the piano's** (`DECISIONS.md` 683).
//!
//! What is left of the partials 4 to 8 s after the strike, against the strike,
//! per channel, render minus recording. `fit --stage presence` reads the first
//! 2 s, and used to leave a few low keys of `concert-grand-d` 10 dB and more over.

use std::path::PathBuf;

use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::Event;
use piano_tuner::estimate::duplex::power_onset;
use piano_tuner::estimate::presence::{ring_powers_db, RING_WINDOW_S};
use piano_tuner::{audio, SampleLibrary, SAMPLE_RATE};
use rayon::prelude::*;

/// One key, the mean over [`VELOCITIES`] and the hardest layer by itself. Two
/// takes of one key differ by up to 5.
const BAR_DB: f64 = 6.0;

/// Between the ones the stage closes on, and the hardest.
const VELOCITIES: [u8; 4] = [45, 65, 85, 105];
const HARDEST: u8 = 127;

/// All the partials together, 4 to 8 s, dB re their strike.
fn ring_db(channels: &[Vec<f32>], hz: &[f64]) -> Option<f64> {
    let rate = f64::from(SAMPLE_RATE);
    let onset = power_onset(channels, rate);
    let cut: Vec<&[f32]> = channels.iter().map(|c| &c[onset..]).collect();
    let sum = |row: &Vec<f64>| -> f64 { row.iter().map(|db| 10f64.powf(db / 10.0)).sum() };
    let [strike, ring] = ring_powers_db(&cut, hz, hz[0], rate)?;
    Some(10.0 * (sum(&ring) / sum(&strike)).log10())
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(bitklavier), not(debug_assertions)),
    ignore = "needs data/bitklavier-piano-bar"
)]
fn no_key_of_the_grand_rings_on_over_its_recording() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let library = SampleLibrary::from_sfz(
        root.join("data/bitklavier-piano-bar/bitklavier-piano-bar.sfz"),
    )
    .expect("the library loads");
    let text = std::fs::read_to_string(root.join("presets/concert-grand-d.toml")).unwrap();
    let preset = piano_emulator::preset::Preset::from_toml(&text).expect("a shipped preset loads");
    let keys: Vec<u8> = library.keys().filter(|k| (33..=84).contains(k)).collect();
    let read: Vec<(u8, f64, f64)> = keys
        .par_iter()
        .filter_map(|&key| {
            let params = preset.string_params(key);
            let hz: Vec<f64> = (1..=params.partial_count())
                .map(|k| f64::from(params.partial_freq(k)))
                .take_while(|&f| f < 8_000.0)
                .collect();
            let over: Option<Vec<f64>> = VELOCITIES
                .iter()
                .chain([&HARDEST])
                .map(|&v| {
                    let layers = library.layers(key);
                    let sample = layers.iter().find(|s| (s.lovel..=s.hivel).contains(&v))?;
                    let recording = audio::load_at(&sample.path, SAMPLE_RATE).unwrap().channels;
                    let on = [RenderEvent::new(0.05, Event::NoteOn { key, vel: v.into() })];
                    let (l, r) = render_to_buffer(&preset, &on, RING_WINDOW_S.1 as f32 + 0.2);
                    Some(ring_db(&[l, r], &hz)? - ring_db(&recording, &hz)?)
                })
                .collect();
            let over = over?; // a recording that ends before 8 s
            let (hardest, over) = over.split_last()?;
            Some((key, over.iter().sum::<f64>() / over.len() as f64, *hardest))
        })
        .collect();
    println!("{read:.1?}");
    assert!(read.len() >= 14, "only {} keys read", read.len());
    let over: Vec<_> = read.iter().filter(|(_, mean, hardest)| mean.max(*hardest) > BAR_DB).collect();
    assert!(over.is_empty(), "dB over the recording, by key: {over:.1?}");
}
