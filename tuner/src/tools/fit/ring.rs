//! Stage `ring` of `fit`: **no partial rings on longer than the piano has it**.
//!
//! `presence` closes each partial's decay rate on the first two seconds. A low
//! partial that beats can be at the bottom of its beat there, or at the top, and
//! the rate that fits it then leaves the partial far over the recording a few
//! seconds on (`DECISIONS.md` 683). Here every key from A1 up is held for eight
//! seconds, and a partial that is still over its recording from 4 s to 8 s, per
//! channel and against its own strike, gets a faster decay
//! (`piano_tuner::estimate::presence::shortened_row`).
//!
//! It is over by the mean of `presence`'s four velocities or at the hardest
//! layer, whichever is more: the harder a key is struck, the faster the piano's
//! partials fall, and one row serves every velocity.
//!
//! It only ever shortens. Run it after `presence`, which would undo it, and
//! before `segments`. An unsampled key is held against the two recorded keys
//! either side, as in `presence`; a recorded one with a layer that ends before
//! the window does is named and left alone. From C7 up nothing is left by then.

use rayon::prelude::*;

use super::presence::{engine_of, partials};
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::Event;
use piano_tuner::estimate::colour::bracketing;
use piano_tuner::estimate::duplex::power_onset;
use piano_tuner::estimate::presence::{
    interpolated, mean_rows, ring_powers_db, shortened_row, LOWEST_CLOSED_KEY, RING_WINDOW_S,
    VELOCITIES,
};
use piano_tuner::preset::{key_index, Preset, MAX_PARTIAL_SIGMA_SCALE, NUM_KEYS};
use piano_tuner::{audio, SampleLibrary, SAMPLE_RATE};

const SR: f64 = SAMPLE_RATE as f64;
const HIGHEST_RING_KEY: u8 = 95;
const PASSES: usize = 6;
const HARDEST: u8 = 127;

type Powers = [Vec<f64>; 2];

fn read(channels: &[Vec<f32>], partial_hz: &[f64], f0: f64) -> Option<Powers> {
    let start = power_onset(channels, SR);
    let cut: Vec<&[f32]> = channels.iter().map(|c| &c[start.min(c.len())..]).collect();
    ring_powers_db(&cut, partial_hz, f0, SR)
}

/// Runs the stage on `preset` in place. `only`, if not empty, restricts it to
/// those keys.
pub fn shorten_ring(
    preset: &mut Preset,
    library: &SampleLibrary,
    only: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n== notes.partial_sigma_scale, no partial ringing on over the recording ==");
    let engine = engine_of(preset);
    let velocities: Vec<u8> = VELOCITIES.into_iter().chain([HARDEST]).collect();
    let declared: Vec<u8> = library.keys().collect();
    // Per recorded key, at each velocity's own layer.
    let recorded: Vec<(u8, Vec<Powers>)> = declared
        .par_iter()
        .filter(|&&key| (LOWEST_CLOSED_KEY..=HIGHEST_RING_KEY).contains(&key))
        .map(|&key| {
            let Some((f0, hz)) = partials(preset, &engine, key) else {
                return Ok(None);
            };
            let mut powers = Vec::new();
            for &v in &velocities {
                let layers = library.layers(key);
                let Some(s) = layers.iter().find(|s| (s.lovel..=s.hivel).contains(&v)) else {
                    return Ok(None);
                };
                let audio = audio::load_at(&s.path, SAMPLE_RATE)
                    .map_err(|e| format!("key {key}: {}: {e}", s.path.display()))?;
                match read(&audio.channels, &hz, f0) {
                    Some(p) => powers.push(p),
                    None => return Ok(None),
                }
            }
            Ok(Some((key, powers)))
        })
        .collect::<Result<Vec<_>, String>>()?
        .into_iter()
        .flatten()
        .collect();
    let keys: Vec<u8> = recorded.iter().map(|r| r.0).collect();
    let short: Vec<u8> = declared
        .iter()
        .copied()
        .filter(|k| (LOWEST_CLOSED_KEY..=HIGHEST_RING_KEY).contains(k) && !keys.contains(k))
        .collect();
    println!(
        "{} recorded keys last {} s; left alone, for a layer that does not: {short:?}",
        keys.len(),
        RING_WINDOW_S.1
    );
    let of = |key: u8| &recorded.iter().find(|r| r.0 == key).expect("recorded").1;
    preset.notes.partial_sigma_scale.resize(NUM_KEYS, Vec::new());
    let before = preset.notes.partial_sigma_scale.clone();

    for pass in 1..=PASSES {
        let engine = engine_of(preset);
        let rows: Vec<(u8, usize, Vec<f32>, f64)> = (LOWEST_CLOSED_KEY..=HIGHEST_RING_KEY)
            .into_par_iter()
            .filter(|key| only.is_empty() || only.contains(key))
            .filter(|key| !short.contains(key))
            .filter_map(|key| {
                let index = key_index(key)?;
                let (lo, hi) = if keys.contains(&key) {
                    (key, key)
                } else {
                    bracketing(&keys, key)?
                };
                let (f0, hz) = partials(preset, &engine, key)?;
                let (mut over, mut drop) = (Vec::new(), Vec::new());
                for (i, &v) in velocities.iter().enumerate() {
                    let on = [RenderEvent::new(0.05, Event::NoteOn { key, vel: u16::from(v) })];
                    let (l, r) = render_to_buffer(&engine, &on, RING_WINDOW_S.1 as f32 + 0.2);
                    let [strike, ring] = read(&[l, r], &hz, f0)?;
                    let [_, target] =
                        interpolated(key, (lo, &of(lo)[i]), (hi, &of(hi)[i]), hz.len());
                    over.push(ring.iter().zip(&target).map(|(r, t)| r - t).collect::<Vec<f64>>());
                    drop.push(strike.iter().zip(&ring).map(|(s, r)| s - r).collect());
                }
                let hardest = over.pop()?;
                let over: Vec<f64> = mean_rows(&over)
                    .into_iter()
                    .zip(hardest)
                    .map(|(mean, hardest)| mean.max(hardest))
                    .collect();
                let drop = mean_rows(&drop);
                let row = shortened_row(&preset.notes.partial_sigma_scale[index], &over, &drop);
                let worst = over.iter().copied().fold(f64::MIN, f64::max);
                Some((key, index, row, worst))
            })
            .collect();
        let worst = rows.iter().max_by(|a, b| a.3.total_cmp(&b.3));
        if let Some((key, _, _, db)) = worst {
            println!("pass {pass}: the partial most over is {db:+.1} dB, on key {key}");
        }
        for (_, index, mut row, _) in rows {
            for s in &mut row {
                *s = s.min(MAX_PARTIAL_SIGMA_SCALE);
            }
            while row.last() == Some(&1.0) {
                row.pop();
            }
            preset.notes.partial_sigma_scale[index] = row;
        }
    }
    for (key, (was, is)) in (piano_tuner::preset::LOWEST_KEY..)
        .zip(before.iter().zip(&preset.notes.partial_sigma_scale))
    {
        let moved: Vec<String> = is
            .iter()
            .enumerate()
            .map(|(k, &s)| (k, was.get(k).copied().unwrap_or(1.0), s))
            .filter(|(_, a, b)| b / a > 1.02)
            .map(|(k, a, b)| format!("p{} {a:.2} to {b:.2}", k + 1))
            .collect();
        if !moved.is_empty() {
            println!("{key:>5}  {}", moved.join(", "));
        }
    }
    Ok(())
}
