//! Stage 7 of `fit`, last: **every key's presence, closed on the render**
//! against the recording of the same key, read per channel, over the strike,
//! the sustain and the tail, at four velocities (`DECISIONS.md` 560-563).
//! `piano_tuner::estimate::presence` holds the measurement and the argument;
//! this is the loop.
//!
//! ```text
//! cargo run --release -p piano-tuner -- fit data/salamander/SalamanderGrandPiano-V3+20200602.sfz \
//!     --preset presets/salamander-c5.toml --stage presence --out presets/salamander-c5.toml
//! ```
//!
//! Every key from [`LOWEST_CLOSED_KEY`] up is rendered at each of
//! [`VELOCITIES`], cut at its own onset, and read per channel; a recorded key
//! against its own recording at the same velocity (the layer that velocity
//! plays), an unsampled one against the two recorded keys either side,
//! interpolated in key by partial number. `notes.partial_gains` closes the
//! strike window and `notes.partial_sigma_scale` what is left of each partial
//! in the sustain and the tail; then each key's **level is put back** where it
//! was before the stage ran, read the way the level stage reads it, so the
//! per-key level (`DECISIONS.md` 457) is not this stage's to move. [`PASSES`]
//! closures.
//!
//! **Order, and opt-in.** It runs only when `--stage presence` names it, last,
//! on the finished preset: after `level` (whose reading it pins), and in
//! place of `colour` (whose rows it closes again on more windows and more
//! velocities; running `colour` after it would put the 100 ms mono reading
//! back). It is not a no-op on its own output: it continues the closure.
//!
//! **Provenance.** An unsampled key whose gain row changes is named in
//! `notes.synthesized_texture`, and one whose decay row changes in
//! `notes.synthesized_decay`, because the texture and tail stages clear and
//! redraw exactly those lists' rows. A recorded key's rows are a closure on its
//! own recording: a row of one that this stage moves is taken off either list,
//! so a library that newly records a key does not leave a stale name that the
//! next texture or tail run would read as a draw.
//!
//! **Not under `--draw-over-measured`** (`DECISIONS.md` 290), like `colour`.

use rayon::prelude::*;

use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::Event;
use piano_tuner::estimate::colour::bracketing;
use piano_tuner::estimate::melody::a_weighted_channels_db;
use piano_tuner::estimate::presence::{
    corrected_rows_screened, decay_residuals_screened, drops, errors_screened,
    interpolated_screened, mean_rows, partial_powers_db, partial_powers_screened_db,
    ScreenedPowers, LOWEST_CLOSED_KEY, MAX_PARTIAL_HZ, PASSES, VELOCITIES, WINDOWS, WINDOWS_S,
};
use piano_tuner::estimate::shaping::MAX_ROW_CELLS;
use piano_tuner::preset::{
    key_index, Preset, HIGHEST_KEY, MAX_PARTIAL_GAIN, MAX_PARTIAL_SIGMA_SCALE, MIN_PARTIAL_GAIN,
    MIN_PARTIAL_SIGMA_SCALE,
};
use piano_tuner::{audio, detect_onset, SampleLibrary, SAMPLE_RATE};

const SR: f64 = SAMPLE_RATE as f64;

/// The level stage's own velocity, window and per-channel reading, so that the
/// level this stage pins is the number that stage wrote.
const LEVEL_VELOCITY: u8 = piano_tuner::realism::ODE_MELODY_VEL;
const LEVEL_HEAD_S: f64 = 0.45;

/// Silence before the strike in every render, and its length past the last
/// window, with room for the onset search.
const PREROLL_S: f64 = 0.05;
const RENDER_S: f64 = 2.25;

type Powers = [Vec<f64>; WINDOWS];

/// One key's closure, as the loop carries it.
struct Closure {
    key: u8,
    index: usize,
    recorded: bool,
    f0: f64,
    partial_hz: Vec<f64>,
    /// Per velocity of [`VELOCITIES`], the SNR-screened target powers.
    target: Vec<ScreenedPowers>,
    level_db: f64,
    before: (Vec<f32>, Vec<f32>),
}

/// Runs the stage on `preset` in place. `only`, if not empty, restricts it to
/// those keys.
pub fn close_presence(preset: &mut Preset, library: &SampleLibrary, only: &[u8]) {
    println!("\n== notes.partial_gains / notes.partial_sigma_scale, every key's presence ==");
    grow(preset);
    let engine = engine_of(preset);

    // The recordings, read once: per channel, at each velocity's own layer.
    let declared: Vec<u8> = library.keys().collect();
    let recorded: Vec<(u8, Vec<ScreenedPowers>)> = declared
        .par_iter()
        .filter_map(|&key| {
            let (f0, partial_hz) = partials(preset, &engine, key)?;
            let per_velocity: Option<Vec<ScreenedPowers>> = VELOCITIES
                .iter()
                .map(|&v| {
                    let sample = library
                        .layers(key)
                        .iter()
                        .find(|s| (s.lovel..=s.hivel).contains(&v))?;
                    let audio = audio::load_at(&sample.path, SAMPLE_RATE).ok()?;
                    read_screened(&audio.channels, &partial_hz, f0)
                })
                .collect();
            Some((key, per_velocity?))
        })
        .collect();
    let recorded_keys: Vec<u8> = recorded.iter().map(|r| r.0).collect();
    let powers_of = |key: u8| -> &Vec<ScreenedPowers> {
        &recorded
            .iter()
            .find(|r| r.0 == key)
            .expect("a bracketing key is a recorded key")
            .1
    };

    let mut closures: Vec<Closure> = (LOWEST_CLOSED_KEY..=HIGHEST_KEY)
        .filter(|key| only.is_empty() || only.contains(key))
        .filter_map(|key| {
            let index = key_index(key)?;
            let (f0, partial_hz) = partials(preset, &engine, key)?;
            let cells = partial_hz.len();
            let recorded = declared.contains(&key);
            let target: Vec<ScreenedPowers> = if recorded {
                // A declared key whose recording did not read is left alone:
                // its rows are never overwritten from a neighbour.
                if !recorded_keys.contains(&key) {
                    return None;
                }
                powers_of(key)
                    .iter()
                    .map(|p| ScreenedPowers {
                        powers_db: std::array::from_fn(|w| {
                            p.powers_db[w].iter().copied().take(cells).collect()
                        }),
                        resolved: std::array::from_fn(|w| {
                            p.resolved[w].iter().copied().take(cells).collect()
                        }),
                    })
                    .collect()
            } else {
                let (lo, hi) = bracketing(&recorded_keys, key)?;
                VELOCITIES
                    .iter()
                    .enumerate()
                    .map(|(v, _)| {
                        interpolated_screened(
                            key,
                            (lo, &powers_of(lo)[v]),
                            (hi, &powers_of(hi)[v]),
                            cells,
                        )
                    })
                    .collect()
            };
            Some(Closure {
                key,
                index,
                recorded,
                f0,
                partial_hz,
                target,
                level_db: f64::NAN,
                before: (
                    preset.notes.partial_gains[index].clone(),
                    preset.notes.partial_sigma_scale[index].clone(),
                ),
            })
        })
        .collect();
    println!(
        "{} of the library's {} keys read at velocities {VELOCITIES:?}; closing {} keys from {} up \
         ({} recorded, {} between recordings)",
        recorded.len(),
        declared.len(),
        closures.len(),
        LOWEST_CLOSED_KEY,
        closures.iter().filter(|c| c.recorded).count(),
        closures.iter().filter(|c| !c.recorded).count(),
    );
    if closures.is_empty() {
        return;
    }
    let levels = levels_of(&engine, &closures);
    for (c, level) in closures.iter_mut().zip(levels) {
        c.level_db = level;
    }

    for pass in 0..=PASSES {
        let engine = engine_of(preset);
        // (mean error per window, mean screened late decay residual, mean drop per later window) per key
        let measured: Vec<Option<(Powers, [Vec<f64>; 2], [Vec<f64>; 2])>> = closures
            .par_iter()
            .map(|c| {
                let mut errs: Vec<Powers> = Vec::new();
                let mut decay_resids: Vec<[Vec<f64>; 2]> = Vec::new();
                let mut drop_rows: Vec<[Vec<f64>; 2]> = Vec::new();
                for (v, &vel) in VELOCITIES.iter().enumerate() {
                    let rendered = render(&engine, c.key, vel);
                    let channels: Vec<&[f32]> = rendered.iter().map(Vec::as_slice).collect();
                    let Some(p) = partial_powers_db(&channels, &c.partial_hz, c.f0, SR) else {
                        continue;
                    };
                    errs.push(errors_screened(&p, &c.target[v]));
                    decay_resids.push(decay_residuals_screened(&p, &c.target[v]));
                    drop_rows.push(drops(&p));
                }
                if errs.is_empty() {
                    return None;
                }
                let error: Powers = std::array::from_fn(|w| {
                    mean_rows(&errs.iter().map(|e| e[w].clone()).collect::<Vec<_>>())
                });
                let decay_residual: [Vec<f64>; 2] = std::array::from_fn(|w| {
                    mean_rows(
                        &decay_resids
                            .iter()
                            .map(|d| d[w].clone())
                            .collect::<Vec<_>>(),
                    )
                });
                let drop: [Vec<f64>; 2] = std::array::from_fn(|w| {
                    mean_rows(&drop_rows.iter().map(|d| d[w].clone()).collect::<Vec<_>>())
                });
                Some((error, decay_residual, drop))
            })
            .collect();
        // Mean over keys of the mean, over partials 1-6 that read, of
        // |the velocities' mean error|: what one row can still close (a
        // partial +6 dB at one velocity and -6 at another reads 0 here).
        let summary = |w: usize| -> f64 {
            let v: Vec<f64> = measured
                .iter()
                .flatten()
                .filter_map(|(e, _, _)| {
                    let read: Vec<f64> = e[w]
                        .iter()
                        .take(6)
                        .copied()
                        .filter(|x| x.is_finite())
                        .collect();
                    (!read.is_empty())
                        .then(|| read.iter().map(|x| x.abs()).sum::<f64>() / read.len() as f64)
                })
                .collect();
            v.iter().sum::<f64>() / v.len().max(1) as f64
        };
        let moved = levels_of(&engine, &closures);
        let worst_level = closures
            .iter()
            .zip(&moved)
            .map(|(c, l)| (l - c.level_db).abs())
            .fold(0.0f64, f64::max);
        println!(
            "pass {pass}: mean |velocity-mean render - recording| over partials 1-6, dB, by window {}: {}; \
             level moved at most {worst_level:.2} dB",
            WINDOWS_S
                .iter()
                .map(|(a, b)| format!("{:.0}-{:.0}", a * 1000.0, b * 1000.0))
                .collect::<Vec<_>>()
                .join("/"),
            (0..WINDOWS)
                .map(|w| format!("{:.2}", summary(w)))
                .collect::<Vec<_>>()
                .join(" ")
        );
        if pass == PASSES {
            let report_rows: Vec<Option<(Powers, [Vec<f64>; 2])>> = measured
                .iter()
                .map(|m| m.as_ref().map(|(e, _, d)| (e.clone(), d.clone())))
                .collect();
            report(&closures, &report_rows);
            break;
        }
        for (c, m) in closures.iter().zip(&measured) {
            let Some((error, decay_residual, drop)) = m else {
                continue;
            };
            let (g, s) = corrected_rows_screened(
                &preset.notes.partial_gains[c.index],
                &preset.notes.partial_sigma_scale[c.index],
                &error[0],
                decay_residual,
                drop,
                c.partial_hz.len(),
            );
            preset.notes.partial_gains[c.index] = clamp(g, MIN_PARTIAL_GAIN, MAX_PARTIAL_GAIN);
            let mut clamped_s = clamp(s, MIN_PARTIAL_SIGMA_SCALE, MAX_PARTIAL_SIGMA_SCALE);
            // Guard top-octave fundamentals (C7..C8) against crossing IDLE_ENERGY
            // before 3 s (`DECISIONS.md` 574): capping the engine's actual
            // fundamental decay rate `partial_sigma(1) * ps[0] <= 4.9` preserves
            // a smooth horizontal aftersound while leaving upper partials
            // (p2..p4, 8-16 kHz) free to decay rapidly.
            const MAX_TOP_OCTAVE_P1_SIGMA: f32 = 4.9;
            if c.key >= 96 {
                let p1_sigma = engine.string_params(c.key).partial_sigma(1);
                if let Some(ps0) = clamped_s.first_mut() {
                    if p1_sigma > 0.0 {
                        let ceiling = (MAX_TOP_OCTAVE_P1_SIGMA / p1_sigma)
                            .clamp(MIN_PARTIAL_SIGMA_SCALE, MAX_PARTIAL_SIGMA_SCALE);
                        *ps0 = (*ps0).min(ceiling);
                    }
                }
            }
            preset.notes.partial_sigma_scale[c.index] = clamped_s;
        }
        // The level put back on the render, the level stage's way.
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
            preset.notes.partial_gains[c.index] = clamp(row, MIN_PARTIAL_GAIN, MAX_PARTIAL_GAIN);
        }
    }

    let mut texture = std::mem::take(&mut preset.notes.synthesized_texture);
    let mut decay = std::mem::take(&mut preset.notes.synthesized_decay);
    for c in &closures {
        let gains_moved = preset.notes.partial_gains[c.index] != c.before.0;
        let decay_moved = preset.notes.partial_sigma_scale[c.index] != c.before.1;
        if c.recorded {
            // Closed on the key's own recording: a measurement, whatever a
            // stage before it drew there. A stale name would make the next
            // texture or tail run clear the row as a draw.
            if gains_moved {
                texture.retain(|&k| k != c.key);
            }
            if decay_moved {
                decay.retain(|&k| k != c.key);
            }
        } else {
            if gains_moved {
                texture.push(c.key);
            }
            if decay_moved {
                decay.push(c.key);
            }
        }
    }
    for list in [&mut texture, &mut decay] {
        list.sort_unstable();
        list.dedup();
    }
    println!(
        "closed {} keys; notes.synthesized_texture now names {} keys, notes.synthesized_decay {}",
        closures.len(),
        texture.len(),
        decay.len()
    );
    preset.notes.synthesized_texture = texture;
    preset.notes.synthesized_decay = decay;
}

/// The per-key table after the last pass: partials 1-4 by window.
fn report(closures: &[Closure], measured: &[Option<(Powers, [Vec<f64>; 2])>]) {
    println!(
        "  key  rec   render - recording, partials 1-4, dB, by window ({})",
        WINDOWS_S
            .iter()
            .map(|(a, b)| format!("{:.0}-{:.0} ms", a * 1000.0, b * 1000.0))
            .collect::<Vec<_>>()
            .join(" | ")
    );
    for (c, m) in closures.iter().zip(measured) {
        let Some((e, _)) = m else {
            println!(
                "{:>5}  {}   not read",
                c.key,
                if c.recorded { "yes" } else { " - " }
            );
            continue;
        };
        let cells = |w: usize| -> String {
            (0..4)
                .map(|k| match e[w].get(k) {
                    Some(x) if x.is_finite() => format!("{x:>+5.1}"),
                    _ => "    .".into(),
                })
                .collect::<Vec<_>>()
                .join("")
        };
        println!(
            "{:>5}  {}   {}",
            c.key,
            if c.recorded { "yes" } else { " - " },
            (0..WINDOWS).map(cells).collect::<Vec<_>>().join(" |")
        );
    }
}

/// Every per-key table this stage writes has a row slot for every key.
fn grow(preset: &mut Preset) {
    let n = piano_tuner::preset::NUM_KEYS;
    if preset.notes.partial_gains.len() != n {
        preset.notes.partial_gains.resize(n, Vec::new());
    }
    if preset.notes.partial_sigma_scale.len() != n {
        preset.notes.partial_sigma_scale.resize(n, Vec::new());
    }
}

fn clamp(row: Vec<f32>, lo: f32, hi: f32) -> Vec<f32> {
    row.into_iter().map(|g| g.clamp(lo, hi)).collect()
}

fn engine_of(preset: &Preset) -> piano_emulator::preset::Preset {
    piano_emulator::preset::Preset::from_toml(&preset.to_toml())
        .expect("the tuner's preset is the engine's")
}

/// The key's fundamental and its partials' frequencies as the engine builds
/// them, up to [`MAX_PARTIAL_HZ`], its bank, or [`MAX_ROW_CELLS`].
fn partials(
    preset: &Preset,
    engine: &piano_emulator::preset::Preset,
    key: u8,
) -> Option<(f64, Vec<f64>)> {
    let index = key_index(key)?;
    let params = engine.string_params(key);
    let count = params.partial_count().min(MAX_ROW_CELLS);
    let hz: Vec<f64> = (1..=count)
        .map(|k| f64::from(params.partial_freq(k)))
        .take_while(|&f| f < MAX_PARTIAL_HZ)
        .collect();
    (!hz.is_empty()).then_some((f64::from(preset.notes.f0_hz[index]), hz))
}

/// A note's channels read from their own onset with local non-modal noise SNR screening.
fn read_screened(channels: &[Vec<f32>], partial_hz: &[f64], f0: f64) -> Option<ScreenedPowers> {
    let n = channels.iter().map(Vec::len).min()?;
    let power: Vec<f32> = (0..n)
        .map(|i| {
            let e: f32 = channels.iter().map(|c| c[i] * c[i]).sum::<f32>() / channels.len() as f32;
            e.sqrt()
        })
        .collect();
    let start = (detect_onset(&power, SR) * SR).round() as usize;
    let cut: Vec<&[f32]> = channels.iter().map(|c| &c[start.min(c.len())..]).collect();
    partial_powers_screened_db(&cut, partial_hz, f0, SR)
}

/// One strike at `PREROLL_S`, both channels, the whole render (the detector
/// finds the onset: the renderer starts a note at the top of its block).
fn render(engine: &piano_emulator::preset::Preset, key: u8, vel: u8) -> Vec<Vec<f32>> {
    let events = [RenderEvent::new(
        PREROLL_S as f32,
        Event::NoteOn {
            key,
            vel: u16::from(vel),
        },
    )];
    let seconds = PREROLL_S + WINDOWS_S[WINDOWS - 1].1 + (RENDER_S - 2.0);
    let (left, right) = render_to_buffer(engine, &events, seconds as f32);
    let power: Vec<f32> = left
        .iter()
        .zip(&right)
        .map(|(&l, &r)| (0.5 * (l * l + r * r)).sqrt())
        .collect();
    let start = (detect_onset(&power, SR) * SR).round() as usize;
    vec![
        left[start.min(left.len())..].to_vec(),
        right[start.min(right.len())..].to_vec(),
    ]
}

/// Each key's level as the level stage reads it: A-weighted, per channel.
fn levels_of(engine: &piano_emulator::preset::Preset, closures: &[Closure]) -> Vec<f64> {
    closures
        .par_iter()
        .map(|c| {
            let events = [RenderEvent::new(
                PREROLL_S as f32,
                Event::NoteOn {
                    key: c.key,
                    vel: u16::from(LEVEL_VELOCITY),
                },
            )];
            let (left, right) =
                render_to_buffer(engine, &events, (PREROLL_S + LEVEL_HEAD_S + 0.05) as f32);
            let skip = (PREROLL_S * SR) as usize;
            let cut = |c: &[f32]| -> Vec<f32> {
                let c = &c[skip.min(c.len())..];
                c[..((LEVEL_HEAD_S * SR) as usize).min(c.len())].to_vec()
            };
            let (l, r) = (cut(&left), cut(&right));
            a_weighted_channels_db(&[&l, &r], SR)
        })
        .collect()
}
