//! What a host's master output level (`DECISIONS.md` 533) does to the music,
//! and the highest level at which the safety limiter stays out of it.
//!
//! `types::OUTPUT_GAIN` is calibrated on one clause — ten fortissimo notes
//! struck together arrive at the limiter's -1 dBFS threshold — so everything a
//! pianist plays at ordinary velocities sits well under full scale. A host
//! playing *transcribed* performances (MIDI velocities mostly 30-100, median
//! near 65) hears that as "too quiet", and the engine's level control is the
//! answer: a gain on the finished signal, ahead of `soundboard::soft_clip`.
//! This instrument measures what each candidate level costs.
//!
//! **Moderate material** is every piece of music in the repository — the
//! built-in demo and halo phrase, the C harness's `ffi/harness/phrase.mid` and the six
//! benchmark phrases of `realism::phrase_set` — with its note-on velocities
//! scaled so the piece's median is **65**, the median of a transcription (the
//! scaling is exact and continuous, through the velocity's fine lane). **Loud
//! material** is played as written: the demo's own fortissimo crescendo, the
//! `arpeggio_dynamics` phrase, thirty seconds of the acceptance suite's dense
//! random playing, the calibration chord itself and the same chord an octave
//! up, and a pedalled fortissimo chord passage written here — and the chords
//! and passage with their loudest velocity at 100, the top of a
//! transcription's usual range.
//!
//! **How hard the limiter works is read exactly, not estimated.** Everything
//! between the voices and `soft_clip` is linear and the level is a scalar on
//! it, so a render at -24 dB that never reaches the threshold *is* the
//! pre-limiter signal, scaled: multiplying it back up gives the drive at any
//! level, sample for sample, and the gain reduction is the drive over what the
//! render at that level actually wrote. The renders at each level are taken
//! too, and the instrument checks that they are `soft_clip` of that drive —
//! which is the claim "the level scales the finished signal into the limiter
//! and nothing else", measured on the music.
//!
//! ```text
//! cargo run --release -p forensics --bin output_level -- [preset.toml ...]
//! ```
//!
//! With no arguments it measures `presets/default.toml` and
//! `presets/salamander-c5.toml`.

use std::path::{Path, PathBuf};

use piano_emulator::preset::Preset;
use piano_emulator::render::{
    demo_sequence, halo_sequence, render_to_buffer_at_level, RenderEvent, DEMO_DURATION_S,
    HALO_DURATION_S,
};
use piano_emulator::repl::RenderSource;
use piano_emulator::soundboard::LIMIT_THRESHOLD;
use piano_emulator::types::{hires_velocity, velocity_from_midi, Event, PedalEvent, SAMPLE_RATE};
use piano_tuner::realism;
use piano_tuner::sampler::engine_events;
use rayon::prelude::*;

/// The levels a host might choose, in dB over the calibrated instrument.
const LEVELS_DB: [f32; 6] = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0];

/// The level the pre-limiter reference is rendered at: low enough that no
/// material here reaches the threshold, checked rather than assumed.
const REFERENCE_DB: f32 = -24.0;

/// The median velocity of a transcribed performance.
const TARGET_MEDIAN: f32 = 65.0;

/// "Essentially idle": the limiter shapes at most this fraction of the samples
/// and takes at most this much off the worst of them.
const IDLE_FRACTION: f64 = 1.0e-4;
const IDLE_REDUCTION_DB: f64 = 0.5;

/// Windows the engagement count is read over: 10 ms.
const WINDOW: usize = 480;

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-30).log10()
}

fn amp(db: f32) -> f64 {
    10f64.powf(f64::from(db) / 20.0)
}

/// `soundboard::soft_clip`, restated so the renders can be checked against it.
fn soft_clip(x: f64) -> f64 {
    let t = f64::from(LIMIT_THRESHOLD);
    let a = x.abs();
    if a <= t {
        x
    } else {
        let head = 1.0 - t;
        x.signum() * (t + head * ((a - t) / head).tanh())
    }
}

struct Material {
    name: String,
    moderate: bool,
    /// Median note-on velocity as written, before any scaling.
    written_median: f32,
    events: Vec<RenderEvent>,
    seconds: f32,
}

fn note_on_velocities(events: &[RenderEvent]) -> Vec<f32> {
    events
        .iter()
        .filter_map(|e| match e.event {
            Event::NoteOn { vel, .. } if vel > 0 => Some(velocity_from_midi(vel)),
            _ => None,
        })
        .collect()
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    if v.is_empty() {
        return 0.0;
    }
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Every note-on scaled by one factor so the median lands on `TARGET_MEDIAN`.
fn scaled_to_median(events: &[RenderEvent], written_median: f32) -> Vec<RenderEvent> {
    let k = TARGET_MEDIAN / written_median;
    events
        .iter()
        .map(|e| match e.event {
            Event::NoteOn { key, vel } if vel > 0 => RenderEvent::new(
                e.time_s,
                Event::NoteOn {
                    key,
                    vel: hires_velocity((velocity_from_midi(vel) * k).min(127.0)),
                },
            ),
            _ => *e,
        })
        .collect()
}

fn material(name: &str, moderate: bool, events: Vec<RenderEvent>, seconds: f32) -> Material {
    let written_median = median(note_on_velocities(&events));
    let events = if moderate {
        scaled_to_median(&events, written_median)
    } else {
        events
    };
    Material {
        name: name.to_string(),
        moderate,
        written_median,
        events,
        seconds,
    }
}

/// The ten notes of `DECISIONS.md` 42's chord.
const CHORD: [u8; 10] = [36, 43, 48, 52, 55, 60, 64, 67, 72, 76];

/// Thirty seconds of dense pseudo-random playing with the pedal pumped — the
/// acceptance suite's `thirty_seconds_of_dense_playing_stays_safe` material,
/// as `output_gain.rs` builds it.
fn dense_playing() -> Vec<RenderEvent> {
    let mut events = vec![RenderEvent::new(
        0.0,
        Event::Pedal(PedalEvent::Sustain(1.0)),
    )];
    let mut state = 0x9e37_79b9u32;
    for i in 0..1200 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let key = 21 + (state >> 16) as u8 % 88;
        let vel = 20 + (state >> 8) as u16 % 107;
        let t = i as f32 * 0.024;
        events.push(RenderEvent::new(t, Event::NoteOn { key, vel }));
        events.push(RenderEvent::new(t + 0.35, Event::NoteOff { key, vel: 64 }));
        if i % 100 == 0 {
            let pedal = if (i / 100) % 2 == 0 { 1.0 } else { 0.0 };
            events.push(RenderEvent::new(
                t,
                Event::Pedal(PedalEvent::Sustain(pedal)),
            ));
        }
    }
    events
}

/// A pedalled fortissimo passage: eight two-handed chords of eight to ten
/// notes at velocities 112-127, half a second apart, over a held pedal, then
/// a final ten-note chord left to ring. The loudest thing a transcription of a
/// romantic climax would ask for. `top` rescales the velocities so the loudest
/// is `top` (127 plays it as written).
fn fortissimo_chords(top: u16) -> Vec<RenderEvent> {
    let voicings: [&[u8]; 4] = [
        &[33, 45, 52, 57, 60, 64, 69, 72, 76, 81],
        &[29, 41, 48, 53, 57, 60, 65, 69, 72],
        &[31, 43, 50, 55, 59, 62, 67, 71, 74, 79],
        &[28, 40, 47, 52, 56, 59, 64, 68],
    ];
    let mut events = vec![RenderEvent::new(
        0.0,
        Event::Pedal(PedalEvent::Sustain(1.0)),
    )];
    for i in 0..8usize {
        let t = 0.05 + i as f32 * 0.5;
        let vel = [118u16, 112, 120, 116, 122, 114, 124, 127][i] * top / 127;
        for &key in voicings[i % 4] {
            events.push(RenderEvent::new(t, Event::NoteOn { key, vel }));
            events.push(RenderEvent::new(t + 0.45, Event::NoteOff { key, vel: 64 }));
        }
    }
    for &key in &CHORD {
        events.push(RenderEvent::new(4.1, Event::NoteOn { key, vel: top }));
    }
    events
}

fn materials(root: &Path) -> Vec<Material> {
    let mut out = Vec::new();
    out.push(material("demo", true, demo_sequence(), DEMO_DURATION_S));
    out.push(material("halo", true, halo_sequence(), HALO_DURATION_S));
    let (phrase, seconds) = RenderSource::Midi(root.join("ffi/harness/phrase.mid"))
        .resolve()
        .expect("ffi/harness/phrase.mid");
    // `resolve` already counts the CLI's release tail in `seconds`.
    out.push(material("phrase.mid", true, phrase, seconds));
    for p in realism::phrase_set() {
        out.push(material(
            p.name,
            true,
            engine_events::to_render_events(&p.events),
            p.duration_s as f32,
        ));
    }
    out.push(material(
        "demo (as written)",
        false,
        demo_sequence(),
        DEMO_DURATION_S,
    ));
    let arpeggio = realism::arpeggio_dynamics();
    out.push(material(
        "arpeggio_dynamics (as written)",
        false,
        engine_events::to_render_events(&arpeggio.events),
        arpeggio.duration_s as f32,
    ));
    out.push(material("dense random, 30 s", false, dense_playing(), 30.0));
    // The loud end of a transcription (velocities "mostly 30-100") and the
    // loud end of a pianist, on the same two gestures.
    // The same chord an octave up as well: the treble's brighter, less damped
    // attack reaches the threshold sooner, so one voicing does not speak for
    // every chord at a velocity.
    for (vel, octave, name) in [
        (100u16, 0u8, "ten-note chord, vel 100"),
        (127, 0, "ten-note ff chord"),
        (100, 12, "ten-note chord 8va, vel 100"),
        (127, 12, "ten-note ff chord 8va"),
    ] {
        let chord = CHORD
            .iter()
            .map(|&key| {
                RenderEvent::new(
                    0.0,
                    Event::NoteOn {
                        key: key + octave,
                        vel,
                    },
                )
            })
            .collect();
        out.push(material(name, false, chord, 3.0));
    }
    out.push(material(
        "f chord passage, vel 88-100",
        false,
        fortissimo_chords(100),
        7.0,
    ));
    out.push(material(
        "ff chord passage",
        false,
        fortissimo_chords(127),
        7.0,
    ));
    out
}

/// One material at one level.
#[derive(Clone, Copy, Default)]
struct Reading {
    peak_db: f64,
    rms_db: f64,
    /// Samples (both channels) over the threshold.
    over: usize,
    /// 10 ms windows with any sample over the threshold.
    windows: usize,
    /// How far past the threshold the drive went, dB (negative: headroom).
    drive_db: f64,
    /// Largest gain reduction the limiter applied, dB.
    reduction_db: f64,
    /// Largest |render - soft_clip(drive)|, relative to full scale.
    model_error: f64,
}

fn read(left: &[f32], right: &[f32], reference: &(Vec<f32>, Vec<f32>), level_db: f32) -> Reading {
    let scale = amp(level_db) / amp(REFERENCE_DB);
    let t = f64::from(LIMIT_THRESHOLD);
    let mut r = Reading {
        drive_db: f64::NEG_INFINITY,
        ..Reading::default()
    };
    let mut peak = 0.0f64;
    let mut energy = 0.0f64;
    let mut drive_peak = 0.0f64;
    let mut over_windows = vec![false; left.len().div_ceil(WINDOW)];
    for (out, refc) in [(left, &reference.0), (right, &reference.1)] {
        for (i, (&y, &x0)) in out.iter().zip(refc.iter()).enumerate() {
            let y = f64::from(y);
            let drive = f64::from(x0) * scale;
            peak = peak.max(y.abs());
            energy += y * y;
            drive_peak = drive_peak.max(drive.abs());
            if y.abs() > t {
                r.over += 1;
                over_windows[i / WINDOW] = true;
                r.reduction_db = r.reduction_db.max(db(drive.abs()) - db(y.abs()));
            }
            r.model_error = r.model_error.max((y - soft_clip(drive)).abs());
        }
    }
    r.peak_db = db(peak);
    r.rms_db = db((energy / (2 * left.len()) as f64).sqrt());
    r.drive_db = db(drive_peak) - db(t);
    r.windows = over_windows.iter().filter(|&&w| w).count();
    r
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut presets: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    if presets.is_empty() {
        presets = vec![
            root.join("presets/default.toml"),
            root.join("presets/salamander-c5.toml"),
        ];
    }
    let materials = materials(&root);
    println!(
        "limiter threshold {:.2} dBFS per channel; moderate material scaled to median velocity {TARGET_MEDIAN}",
        db(f64::from(LIMIT_THRESHOLD))
    );
    for m in &materials {
        println!(
            "  {:<32} {:5.1} s  written median vel {:5.1}{}",
            m.name,
            m.seconds,
            m.written_median,
            if m.moderate {
                "  -> 65"
            } else {
                "  (as written)"
            }
        );
    }

    for path in &presets {
        let preset = Preset::load(path)?;
        println!("\n== {} ==", path.file_name().unwrap().to_string_lossy());
        // Every (material, level) render is independent; the reference first.
        let jobs: Vec<(usize, Option<usize>)> = (0..materials.len())
            .flat_map(|m| {
                std::iter::once((m, None)).chain((0..LEVELS_DB.len()).map(move |l| (m, Some(l))))
            })
            .collect();
        let renders: Vec<(Vec<f32>, Vec<f32>)> = jobs
            .par_iter()
            .map(|&(m, l)| {
                let level = l.map_or(REFERENCE_DB, |l| LEVELS_DB[l]);
                let m = &materials[m];
                render_to_buffer_at_level(&preset, &m.events, m.seconds, level)
            })
            .collect();

        let mut readings = vec![vec![Reading::default(); LEVELS_DB.len()]; materials.len()];
        let mut cursor = 0;
        for (mi, m) in materials.iter().enumerate() {
            let reference = &renders[cursor];
            let ref_over = reference
                .0
                .iter()
                .chain(&reference.1)
                .filter(|x| x.abs() > LIMIT_THRESHOLD)
                .count();
            assert_eq!(
                ref_over, 0,
                "{}: the {REFERENCE_DB} dB reference reached the limiter",
                m.name
            );
            for (li, &level) in LEVELS_DB.iter().enumerate() {
                let (l, r) = &renders[cursor + 1 + li];
                readings[mi][li] = read(l, r, reference, level);
            }
            cursor += 1 + LEVELS_DB.len();
        }

        println!(
            "{:<32} {:>6} {:>8} {:>8} {:>9} {:>8} {:>8} {:>8}",
            "material", "level", "peak", "RMS", "over", "10ms win", "drive", "GR max"
        );
        let mut worst_model = 0.0f64;
        for (mi, m) in materials.iter().enumerate() {
            for (li, &level) in LEVELS_DB.iter().enumerate() {
                let r = readings[mi][li];
                worst_model = worst_model.max(r.model_error);
                let total = 2 * (m.seconds * SAMPLE_RATE) as usize;
                println!(
                    "{:<32} {:>+5.0}  {:>7.2}  {:>7.2}  {:>8}  {:>7}  {:>+7.2}  {:>7.2}{}",
                    if li == 0 { m.name.as_str() } else { "" },
                    level,
                    r.peak_db,
                    r.rms_db,
                    if r.over == 0 {
                        "0".to_string()
                    } else {
                        format!("{:.3}%", 100.0 * r.over as f64 / total as f64)
                    },
                    r.windows,
                    r.drive_db,
                    r.reduction_db,
                    if r.over == 0 { "" } else { "  *" }
                );
            }
        }

        // The highest level at which every moderate piece leaves the limiter
        // essentially idle, and the exact clean ceiling the 0 dB renders imply.
        let clean_ceiling = materials
            .iter()
            .enumerate()
            .filter(|(_, m)| m.moderate)
            .map(|(mi, _)| -readings[mi][0].drive_db)
            .fold(f64::INFINITY, f64::min);
        let idle = LEVELS_DB
            .iter()
            .enumerate()
            .filter(|&(li, _)| {
                materials
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.moderate)
                    .all(|(mi, m)| {
                        let r = readings[mi][li];
                        let total = 2.0 * f64::from(m.seconds) * f64::from(SAMPLE_RATE);
                        (r.over as f64) / total <= IDLE_FRACTION
                            && r.reduction_db <= IDLE_REDUCTION_DB
                    })
            })
            .map(|(_, &l)| l)
            .fold(f32::NEG_INFINITY, f32::max);
        println!(
            "\nmoderate material: limiter untouched up to +{clean_ceiling:.2} dB exactly; \
             essentially idle (<= {:.2}% of samples, <= {IDLE_REDUCTION_DB} dB GR) up to {idle:+.0} dB",
            100.0 * IDLE_FRACTION
        );
        println!("largest |render - soft_clip(drive)| over every reading: {worst_model:.2e}");
    }
    Ok(())
}
