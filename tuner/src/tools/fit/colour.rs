//! Stage 6 of `fit`, after `texture`: **the unsampled keys' colour, closed on
//! the render** against the recorded keys either side of each one
//! (`DECISIONS.md` 544). `piano_tuner::estimate::colour` holds the measurement
//! and the argument; this is the loop.
//!
//! ```text
//! cargo run --release -p piano-tuner -- fit data/salamander/SalamanderGrandPiano-V3+20200602.sfz \
//!     --preset presets/salamander-c5.toml --stage colour --out presets/salamander-c5.toml
//! ```
//!
//! Every key from [`LOWEST_CLOSED_KEY`] up that the library did not record at
//! the reference velocity, and that has a recorded key on both sides, is
//! rendered at velocity 90; its partials' groups are read over the first
//! 100 ms and compared with the same partial numbers on the two recordings
//! that bracket it; the error is taken out of the row, damped; and the key's
//! **level is put back** where it was before the stage ran, read the way the
//! level stage reads it (A-weighted, the first 0.45 s of the mono fold-down,
//! at the melody's velocity), so `notes.partial_gains`' per-key level
//! (`DECISIONS.md` 457) is not this stage's to move. [`PASSES`] closures.
//!
//! **What it leaves alone.** Recorded keys: their rows are measurements of
//! themselves. Keys under C5. Everything under `ANCHOR_HZ` (500 Hz) in every
//! row except the one scalar the level pin multiplies by; between 500 Hz and
//! the first group's centre the correction ramps up from zero.
//!
//! **Order, and opt-in.** It runs only when `--stage colour` names it (a
//! per-preset decision, `DECISIONS.md` 546). After `texture`, because the
//! texture stage clears and redraws every row named in
//! `notes.synthesized_texture` — this stage's corrections to those rows
//! included. In the README's sequence it runs last, on the finished preset,
//! after `level`: it pins each key's level the way that stage reads it.
//! Re-running it on its own output is **not** a no-op: it continues the
//! closure, and a key whose groups had not converged moves further (a second
//! run on the shipped preset moves D7's partial 3 by 5.5 dB). The shipped
//! preset is one run on the parent's finished preset. `--stage texture
//! --stage colour` redraws the texture first and so lands on a different
//! closure (G5 reads +6.1 / +4.5 dB at 1-2 / 8-16 kHz that way, against the
//! shipped +2.1 / +2.5).
//!
//! **Which keys.** A key is protected if the library declares it at all, at
//! any velocity, whether or not its recording could be read: a measured row is
//! never overwritten because its sample failed to decode. Only keys whose
//! velocity-90 recording was read bracket a closure.
//!
//! **Provenance.** Every key this stage changes the row of is named in
//! `notes.synthesized_texture` — a key the texture draw left without a row
//! (its draw was refused, or came out shorter than a roughness can live in)
//! included: the row is not a measurement of the key, and the texture stage
//! has to clear it on a re-fit or it would read it as one. On a preset the
//! texture stage built, every other closed key is named there already.
//!
//! **Not under `--draw-over-measured`**: that control leaves the unsampled
//! keys bare on purpose (`DECISIONS.md` 290), and `motion.rs` does not run
//! this stage with it.

use rayon::prelude::*;

use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::Event;
use piano_tuner::estimate::colour::{
    bracketing, corrected_row, group_errors, interpolated_target, partial_groups,
    partial_shares_db, BANDS, DAMPING, LOWEST_CLOSED_KEY, PASSES, WINDOW_S,
};
use piano_tuner::estimate::melody::a_weighted_db;
use piano_tuner::estimate::shaping::MAX_ROW_CELLS;
use piano_tuner::preset::{key_index, Preset, HIGHEST_KEY, MAX_PARTIAL_GAIN, MIN_PARTIAL_GAIN};
use piano_tuner::{audio, detect_onset, SampleLibrary, SAMPLE_RATE};

const SR: f64 = SAMPLE_RATE as f64;

/// The velocity the colour is read at: the reference velocity every other
/// per-key table of the preset was measured at.
const COLOUR_VELOCITY: u8 = 90;

/// The level stage's own velocity, window and fold-down, so that the level
/// this stage pins is the number that stage wrote.
const LEVEL_VELOCITY: u8 = piano_tuner::realism::ODE_MELODY_VEL;
const LEVEL_HEAD_S: f64 = 0.45;

/// Silence before the strike in every render; and how long a render for the
/// colour is — the onset search plus the window, with room.
const PREROLL_S: f64 = 0.05;
const COLOUR_RENDER_S: f64 = 0.4;

/// One unsampled key's closure, as the loop carries it.
struct Closure {
    key: u8,
    index: usize,
    f0: f64,
    partial_hz: Vec<f64>,
    groups: [Vec<usize>; BANDS],
    target: [Option<f64>; BANDS],
    level_db: f64,
    /// The row as the stage found it.
    before: Vec<f32>,
}

/// Runs the stage on `preset` in place. `only`, if not empty, restricts it to
/// those keys.
pub fn close_colour(preset: &mut Preset, library: &SampleLibrary, only: &[u8]) {
    println!("\n== notes.partial_gains, the unsampled keys' colour ==");
    let engine = engine_of(preset);

    // The recorded keys, measured once: each partial's share of its own first
    // 100 ms, read at the preset's own partial frequencies for that key.
    let recorded: Vec<(u8, Vec<f64>)> = library
        .keys()
        .collect::<Vec<_>>()
        .par_iter()
        .filter_map(|&key| {
            let sample = library
                .layers(key)
                .iter()
                .find(|s| (s.lovel..=s.hivel).contains(&COLOUR_VELOCITY))?;
            let mono = audio::load_at(&sample.path, SAMPLE_RATE).ok()?.mono();
            let start = (detect_onset(&mono, SR) * SR).round() as usize;
            let (f0, partial_hz) = partials(preset, &engine, key)?;
            let shares = partial_shares_db(mono.get(start..)?, &partial_hz, f0, SR);
            (!shares.is_empty()).then_some((key, shares))
        })
        .collect();
    let recorded_keys: Vec<u8> = recorded.iter().map(|r| r.0).collect();
    let declared: Vec<u8> = library.keys().collect();
    let shares_of = |key: u8| -> &[f64] {
        &recorded
            .iter()
            .find(|r| r.0 == key)
            .expect("a bracketing key is a recorded key")
            .1
    };

    let mut closures: Vec<Closure> = (LOWEST_CLOSED_KEY..=HIGHEST_KEY)
        .filter(|key| only.is_empty() || only.contains(key))
        .filter(|key| !declared.contains(key))
        .filter_map(|key| {
            let index = key_index(key)?;
            let (lo, hi) = bracketing(&recorded_keys, key)?;
            let (f0, partial_hz) = partials(preset, &engine, key)?;
            let groups = partial_groups(&partial_hz);
            let target =
                interpolated_target(key, (lo, shares_of(lo)), (hi, shares_of(hi)), &groups);
            let before = preset.notes.partial_gains[index].clone();
            Some(Closure {
                key,
                index,
                f0,
                partial_hz,
                groups,
                target,
                level_db: f64::NAN,
                before,
            })
        })
        .collect();
    println!(
        "{} of the library's {} keys read at velocity {COLOUR_VELOCITY}; \
         closing {} unsampled keys from {} up",
        recorded.len(),
        declared.len(),
        closures.len(),
        LOWEST_CLOSED_KEY
    );
    if closures.is_empty() {
        return;
    }

    let levels = levels_of(&engine, &closures);
    for (closure, level) in closures.iter_mut().zip(levels) {
        closure.level_db = level;
    }

    for pass in 0..=PASSES {
        let engine = engine_of(preset);
        let errors: Vec<[Option<f64>; BANDS]> = closures
            .par_iter()
            .map(|c| {
                let rendered = colour_render(&engine, c.key);
                let shares = partial_shares_db(&rendered, &c.partial_hz, c.f0, SR);
                if shares.is_empty() {
                    [None; BANDS]
                } else {
                    group_errors(&shares, &c.target, &c.groups)
                }
            })
            .collect();
        let moved = levels_of(&engine, &closures);
        println!(
            "pass {pass}: key   error dB at 1-2k   2-4k   4-8k  8-16k   level moved dB   cells"
        );
        for ((c, e), level) in closures.iter().zip(&errors).zip(&moved) {
            println!(
                "{:>11}  {}   {:>+6.2}   {:>5}",
                c.key,
                e.iter()
                    .map(|x| x.map_or("     .".to_string(), |v| format!("{v:>+6.1}")))
                    .collect::<Vec<_>>()
                    .join(" "),
                level - c.level_db,
                preset.notes.partial_gains[c.index].len()
            );
        }
        if pass == PASSES {
            break;
        }
        // The correction, then the level put back on the render.
        let bank = |c: &Closure| c.partial_hz.len().min(MAX_ROW_CELLS);
        for (c, e) in closures.iter().zip(&errors) {
            let row = &preset.notes.partial_gains[c.index];
            preset.notes.partial_gains[c.index] = clamped(corrected_row(
                row,
                &c.partial_hz,
                &c.groups,
                e,
                DAMPING,
                bank(c),
            ));
        }
        let after = levels_of(&engine_of(preset), &closures);
        for (c, level) in closures.iter().zip(after) {
            if !level.is_finite() {
                continue;
            }
            let scale = 10f64.powf(-(level - c.level_db) / 20.0) as f32;
            let row = preset.notes.partial_gains[c.index]
                .iter()
                .map(|g| g * scale)
                .collect();
            preset.notes.partial_gains[c.index] = clamped(row);
        }
    }

    let mut drawn = std::mem::take(&mut preset.notes.synthesized_texture);
    let added: Vec<u8> = closures
        .iter()
        .filter(|c| preset.notes.partial_gains[c.index] != c.before)
        .map(|c| c.key)
        .filter(|key| !drawn.contains(key))
        .collect();
    drawn.extend(&added);
    drawn.sort_unstable();
    drawn.dedup();
    preset.notes.synthesized_texture = drawn;
    println!(
        "closed {} keys; {} of them were not named in notes.synthesized_texture \
         and now are: {added:?}",
        closures.len(),
        added.len()
    );
}

fn clamped(row: Vec<f32>) -> Vec<f32> {
    row.into_iter()
        .map(|g| g.clamp(MIN_PARTIAL_GAIN, MAX_PARTIAL_GAIN))
        .collect()
}

fn engine_of(preset: &Preset) -> piano_emulator::preset::Preset {
    piano_emulator::preset::Preset::from_toml(&preset.to_toml())
        .expect("the tuner's preset is the engine's")
}

/// The key's fundamental and its partials' frequencies as the engine builds
/// them, up to its bank or [`MAX_ROW_CELLS`], whichever is fewer.
fn partials(
    preset: &Preset,
    engine: &piano_emulator::preset::Preset,
    key: u8,
) -> Option<(f64, Vec<f64>)> {
    let index = key_index(key)?;
    let params = engine.string_params(key);
    let count = params.partial_count().min(MAX_ROW_CELLS);
    let hz = (1..=count)
        .map(|k| f64::from(params.partial_freq(k)))
        .collect();
    Some((f64::from(preset.notes.f0_hz[index]), hz))
}

/// Mono fold-down of one strike at `PREROLL_S`, from `skip_s` into the render.
fn strike(
    engine: &piano_emulator::preset::Preset,
    key: u8,
    vel: u8,
    seconds: f64,
    skip_s: f64,
) -> Vec<f32> {
    let events = [RenderEvent::new(
        PREROLL_S as f32,
        Event::NoteOn {
            key,
            vel: u16::from(vel),
        },
    )];
    let (left, right) = render_to_buffer(engine, &events, (PREROLL_S + seconds) as f32);
    let skip = (skip_s * SR) as usize;
    left.iter()
        .zip(&right)
        .skip(skip)
        .map(|(&l, &r)| 0.5 * (l + r))
        .collect()
}

/// The colour render, cut at its own onset the way the recording is. The
/// whole render, preroll included, goes to the detector: the renderer starts a
/// note at the top of the block its event falls in, up to a block before
/// `PREROLL_S`, and cutting at `PREROLL_S` first would cut off the attack this
/// window is aligned on.
fn colour_render(engine: &piano_emulator::preset::Preset, key: u8) -> Vec<f32> {
    let mono = strike(engine, key, COLOUR_VELOCITY, COLOUR_RENDER_S, 0.0);
    let start = (detect_onset(&mono, SR) * SR).round() as usize;
    let mut cut = mono[start.min(mono.len())..].to_vec();
    cut.truncate((WINDOW_S * SR) as usize + 1);
    cut
}

/// Each key's level as the level stage reads it.
fn levels_of(engine: &piano_emulator::preset::Preset, closures: &[Closure]) -> Vec<f64> {
    closures
        .par_iter()
        .map(|c| {
            // The level tool's own convention: cut at `PREROLL_S`.
            let mono = strike(engine, c.key, LEVEL_VELOCITY, LEVEL_HEAD_S + 0.05, PREROLL_S);
            let n = ((LEVEL_HEAD_S * SR) as usize).min(mono.len());
            a_weighted_db(&mono[..n], SR)
        })
        .collect()
}
