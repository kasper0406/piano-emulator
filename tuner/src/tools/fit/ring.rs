//! Stage `ring` of `fit`: **what is left of a held note is what the piano has
//! left of it**.
//!
//! `presence` closes each partial's decay rate on the first two seconds. A low
//! partial that beats can be at the bottom of its beat there, or at the top, and
//! a treble one falls fast at first and slowly after; the rate that fits those
//! two seconds then leaves the partial far over the recording a few seconds on,
//! or gone (`DECISIONS.md` 683). Here every key from A1 up is held for eight
//! seconds, per channel and against its own strike. A partial still over its
//! recording from 4 s to 8 s gets a faster decay, and one that is well under it
//! from 2 s to 4 s a slower one, as long as that does not put it over later
//! (`piano_tuner::estimate::presence::ring_row`). None is left slower than
//! `MIN_RING_SCALE`.
//!
//! It is over by the mean of `presence`'s four velocities or at the hardest
//! layer, whichever is more: the harder a key is struck, the faster the piano's
//! partials fall, and one row serves every velocity. It is under by the mean.
//!
//! Run it after `presence`, which would undo it, and before `segments`. An
//! unsampled key is held against the two recorded keys either side, as in
//! `presence`. A layer that ends before the window does is not read, and a
//! recorded key with no other is named and left alone. From C7 up nothing is left
//! by then.

use rayon::prelude::*;

use super::presence::{engine_of, partials};
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::Event;
use piano_tuner::estimate::colour::bracketing;
use piano_tuner::estimate::duplex::power_onset;
use piano_tuner::estimate::presence::{
    hold_error, interpolated, mean_rows, ring_powers_db, ring_row, LOWEST_CLOSED_KEY,
    MIN_RING_SCALE, RING_WINDOW_S, VELOCITIES,
};
use piano_tuner::preset::{
    key_index, Preset, LOWEST_KEY, MAX_PARTIAL_SIGMA_SCALE, NUM_KEYS,
};
use piano_tuner::{audio, SampleLibrary, SAMPLE_RATE};

const SR: f64 = SAMPLE_RATE as f64;
const HIGHEST_RING_KEY: u8 = 95;
const PASSES: usize = 6;
const HARDEST: u8 = 127;

type Powers = [Vec<f64>; 3];

fn read(channels: &[Vec<f32>], partial_hz: &[f64], f0: f64) -> Option<Powers> {
    let start = power_onset(channels, SR);
    let cut: Vec<&[f32]> = channels.iter().map(|c| &c[start.min(c.len())..]).collect();
    ring_powers_db(&cut, partial_hz, f0, SR)
}

/// Runs the stage on `preset` in place. `only`, if not empty, restricts it to
/// those keys.
pub fn close_ring(
    preset: &mut Preset,
    library: &SampleLibrary,
    only: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n== notes.partial_sigma_scale, what is left of a held note ==");
    let engine = engine_of(preset);
    let velocities: Vec<u8> = VELOCITIES.into_iter().chain([HARDEST]).collect();
    let declared: Vec<u8> = library.keys().collect();
    // Per recorded key, at each velocity's own layer; `None` is one that ends.
    let recorded: Vec<(u8, Vec<Option<Powers>>)> = declared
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
                    powers.push(None);
                    continue;
                };
                let audio = audio::load_at(&s.path, SAMPLE_RATE)
                    .map_err(|e| format!("key {key}: {}: {e}", s.path.display()))?;
                powers.push(read(&audio.channels, &hz, f0));
            }
            Ok(powers.iter().any(Option::is_some).then_some((key, powers)))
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
        "{} recorded keys last {} s, not in every layer on {:?}; left alone, for none that does: {short:?}",
        keys.len(),
        RING_WINDOW_S.1,
        recorded.iter().filter(|r| r.1.iter().any(Option::is_none)).map(|r| r.0).collect::<Vec<_>>()
    );
    let of = |key: u8| &recorded.iter().find(|r| r.0 == key).expect("recorded").1;
    // An unsampled key goes, at each velocity, by the nearest keys read there.
    let read_at: Vec<Vec<u8>> = (0..velocities.len())
        .map(|i| recorded.iter().filter(|r| r.1[i].is_some()).map(|r| r.0).collect())
        .collect();
    preset.notes.partial_sigma_scale.resize(NUM_KEYS, Vec::new());
    let before = preset.notes.partial_sigma_scale.clone();

    for pass in 1..=PASSES {
        let engine = engine_of(preset);
        // Per key: its row, and the partials most over and most under.
        let rows: Vec<(u8, usize, Vec<f32>, [f64; 2])> = (LOWEST_CLOSED_KEY..=HIGHEST_RING_KEY)
            .into_par_iter()
            .filter(|key| only.is_empty() || only.contains(key))
            .filter(|key| !short.contains(key))
            .filter_map(|key| {
                let index = key_index(key)?;
                let (f0, hz) = partials(preset, &engine, key)?;
                let (mut under, mut over) = (Vec::new(), Vec::new());
                let mut drops = [Vec::new(), Vec::new()];
                let mut hardest = vec![f64::NAN; hz.len()];
                for (i, &v) in velocities.iter().enumerate() {
                    let either_side = if keys.contains(&key) {
                        Some((key, key))
                    } else {
                        bracketing(&read_at[i], key)
                    };
                    let Some((lo, hi)) = either_side else { continue };
                    let (Some(below), Some(above)) = (&of(lo)[i], &of(hi)[i]) else {
                        continue;
                    };
                    let on = [RenderEvent::new(0.05, Event::NoteOn { key, vel: u16::from(v) })];
                    let (l, r) = render_to_buffer(&engine, &on, RING_WINDOW_S.1 as f32 + 0.2);
                    let [strike, hold, ring] = read(&[l, r], &hz, f0)?;
                    let [_, held, rung] =
                        interpolated(key, (lo, below), (hi, above), hz.len());
                    let less = |a: &[f64], b: &[f64]| -> Vec<f64> {
                        a.iter().zip(b).map(|(a, b)| a - b).collect()
                    };
                    if v == HARDEST {
                        hardest = less(&ring, &rung);
                    } else {
                        under.push(hold_error(&hold, &held, &rung));
                        over.push(less(&ring, &rung));
                    }
                    drops[0].push(less(&strike, &hold));
                    drops[1].push(less(&strike, &ring));
                }
                if drops[0].is_empty() {
                    return None;
                }
                // The hardest layer alone can last: it still says what is over.
                over.push(vec![f64::NAN; hz.len()]);
                under.push(vec![f64::NAN; hz.len()]);
                let over: Vec<f64> = mean_rows(&over)
                    .into_iter()
                    .zip(hardest)
                    .map(|(mean, hardest)| mean.max(hardest))
                    .collect();
                let under = mean_rows(&under);
                let drop = drops.map(|d| mean_rows(&d));
                let row = ring_row(&preset.notes.partial_sigma_scale[index], &under, &over, &drop);
                let worst = [
                    over.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    -under.iter().copied().fold(f64::INFINITY, f64::min),
                ];
                Some((key, index, row, worst))
            })
            .collect();
        for (i, side) in ["over", "under"].into_iter().enumerate() {
            let read = rows.iter().filter(|r| r.3[i].is_finite());
            if let Some(r) = read.max_by(|a, b| a.3[i].total_cmp(&b.3[i])) {
                println!("pass {pass}: the partial most {side} is {:.1} dB, on key {}", r.3[i], r.0);
            }
        }
        for (_, index, mut row, _) in rows {
            for s in &mut row {
                *s = s.clamp(MIN_RING_SCALE, MAX_PARTIAL_SIGMA_SCALE);
            }
            while row.last() == Some(&1.0) {
                row.pop();
            }
            preset.notes.partial_sigma_scale[index] = row;
        }
    }
    for (key, (was, is)) in
        (LOWEST_KEY..).zip(before.iter().zip(&preset.notes.partial_sigma_scale))
    {
        if was == is {
            continue;
        }
        // As in `presence`: a recorded key's row is now a measurement, and an
        // unsampled one's is not.
        let drawn = &mut preset.notes.synthesized_decay;
        drawn.retain(|&k| k != key);
        if !keys.contains(&key) {
            drawn.push(key);
            drawn.sort_unstable();
        }
        let moved: Vec<String> = is
            .iter()
            .enumerate()
            .map(|(k, &s)| (k, was.get(k).copied().unwrap_or(1.0), s))
            .filter(|(_, a, b)| (b / a).ln().abs() > 0.02)
            .map(|(k, a, b)| format!("p{} {a:.2} to {b:.2}", k + 1))
            .collect();
        if !moved.is_empty() {
            println!("{key:>5}  {}", moved.join(", "));
        }
    }
    Ok(())
}
