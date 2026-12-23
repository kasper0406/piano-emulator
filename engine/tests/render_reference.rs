//! The sounding path, pinned on any platform.
//!
//! Two eight-second renders are held to a committed description of themselves:
//! octave-band levels over time for left, right and their difference, and a few
//! short excerpts of the samples. A hash of the samples cannot do this job: the
//! construction evaluates `exp`, `sin` and `powf` through the platform's libm,
//! which is not the same function to the last bit on macOS and on Linux, so a
//! hash is only ever right on the machine it was taken on (`DECISIONS.md` 601).
//!
//! **A failure means a change reached the sound.** Decide whether it was meant.
//! If it was, regenerate both files in the same commit and say what moved:
//!
//! ```sh
//! PIANO_REGENERATE_REFERENCE=1 cargo test --release -p piano-emulator --test render_reference
//! ```
//!
//! Determinism within one build is a different claim and stays bit-exact, in
//! `tests/preset.rs`, `tests/variation.rs` and `ffi/tests/harness.rs`.

use piano_emulator::preset::Preset;
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::{Event, SAMPLE_RATE};
use rustfft::{num_complex::Complex64, FftPlanner};
use std::fmt::Write;
use std::path::PathBuf;

/// Level windows: half a second, half overlapping, Hann. The first is centred on
/// the first frame and the last on the last, so that a click at either end is
/// weighed in full.
const WINDOW: usize = 24_000;
const HOP: usize = WINDOW / 2;
/// Octave bands split at `63 * sqrt(2) * 2^n` Hz; the first and last are open.
const BANDS: usize = 9;
/// Levels under this are compared as this, dBFS.
const FLOOR_DB: f64 = -110.0;
/// Largest allowed move of any band in any window, dB, for a band above and
/// below [`QUIET_DB`]. Moving every libm result by a random -1, 0 or +1 ulp, which
/// is worse than any two platforms differ, moves them by up to 0.09 and 0.35.
const LEVEL_TOLERANCE_DB: f64 = 0.1;
const QUIET_TOLERANCE_DB: f64 = 0.5;
const QUIET_DB: f64 = -60.0;

/// First frames of the sample excerpts, and their length.
const EXCERPTS: [usize; 3] = [4_800, 36_000, 72_000];
const EXCERPT_LEN: usize = 32;
/// Largest allowed RMS difference of an excerpt, relative to its own RMS, dB.
/// The same shaking of the libm reaches -45; later excerpts drift further, as
/// an ulp of a pole's angle accumulates.
const EXCERPT_TOLERANCE_DB: f64 = -40.0;

/// What a render is reduced to.
struct Description {
    /// `(signal, window, dBFS per band)`.
    levels: Vec<(String, usize, Vec<f64>)>,
    /// `(channel, first frame, samples)`.
    excerpts: Vec<(String, usize, Vec<f64>)>,
}

impl Description {
    fn of(left: &[f32], right: &[f32]) -> Self {
        assert!(
            left.iter().chain(right).all(|v| v.is_finite()),
            "the render is not finite"
        );
        let wide = |x: &[f32]| x.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        let (left, right) = (wide(left), wide(right));
        let side: Vec<f64> = left.iter().zip(&right).map(|(l, r)| l - r).collect();

        let fft = FftPlanner::<f64>::new().plan_fft_forward(WINDOW);
        let hann: Vec<f64> = (0..WINDOW)
            .map(|i| 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / WINDOW as f64).cos()))
            .collect();
        let mut levels = Vec::new();
        for (name, signal) in [("left", &left), ("right", &right), ("side", &side)] {
            assert_eq!(signal.len() % HOP, 0, "a whole number of hops");
            let pad = [0.0f64; WINDOW / 2];
            let padded = [&pad[..], signal, &pad[..]].concat();
            for (w, frame) in padded.windows(WINDOW).step_by(HOP).enumerate() {
                let mut x: Vec<Complex64> = frame
                    .iter()
                    .zip(&hann)
                    .map(|(v, h)| Complex64::new(v * h, 0.0))
                    .collect();
                fft.process(&mut x);
                let mut power = [0.0f64; BANDS];
                for (k, bin) in x.iter().enumerate().take(WINDOW / 2).skip(1) {
                    let hz = k as f64 * f64::from(SAMPLE_RATE) / WINDOW as f64;
                    let band = (hz / 63.0).log2().round().clamp(0.0, (BANDS - 1) as f64);
                    power[band as usize] += bin.norm_sqr();
                }
                // One-sided, and the Hann window's own mean square is 3/8.
                let scale = 2.0 / (0.375 * (WINDOW * WINDOW) as f64);
                let db = power.map(|p| (10.0 * (p * scale).log10()).max(FLOOR_DB));
                levels.push((name.to_string(), w, db.to_vec()));
            }
        }
        let mut excerpts = Vec::new();
        for at in EXCERPTS {
            for (name, signal) in [("left", &left), ("right", &right)] {
                excerpts.push((name.to_string(), at, signal[at..at + EXCERPT_LEN].to_vec()));
            }
        }
        Description { levels, excerpts }
    }

    fn write(&self) -> String {
        let mut out = String::from(
            "# Written by engine/tests/render_reference.rs; see there before regenerating.\n",
        );
        for (name, w, db) in &self.levels {
            write!(out, "level {name} {w}").unwrap();
            db.iter().for_each(|v| write!(out, " {v:.3}").unwrap());
            out.push('\n');
        }
        for (name, at, samples) in &self.excerpts {
            write!(out, "samples {name} {at}").unwrap();
            samples.iter().for_each(|v| write!(out, " {v:.5e}").unwrap());
            out.push('\n');
        }
        out
    }

    fn read(text: &str) -> Self {
        let (mut levels, mut excerpts) = (Vec::new(), Vec::new());
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let mut words = line.split_whitespace();
            let kind = words.next().expect("a row kind");
            let name = words.next().expect("a signal").to_string();
            let index = words.next().expect("an index").parse().expect("an index");
            let values = words.map(|v| v.parse().expect("a number")).collect();
            match kind {
                "level" => levels.push((name, index, values)),
                "samples" => excerpts.push((name, index, values)),
                other => panic!("unknown row {other}"),
            }
        }
        Description { levels, excerpts }
    }

    /// Everything about `self` that is not what `reference` says, largest first.
    fn differences(&self, reference: &Description) -> Vec<String> {
        let shape = |rows: &[(String, usize, Vec<f64>)]| -> Vec<(String, usize, usize)> {
            rows.iter().map(|(n, i, v)| (n.clone(), *i, v.len())).collect()
        };
        if shape(&self.levels) != shape(&reference.levels)
            || shape(&self.excerpts) != shape(&reference.excerpts)
        {
            return vec!["the reference file has a different shape".to_string()];
        }
        let mut found: Vec<(f64, String)> = Vec::new();
        for ((name, w, now), (_, _, was)) in self.levels.iter().zip(&reference.levels) {
            for (band, (now, was)) in now.iter().zip(was).enumerate() {
                let tolerance = if *was > QUIET_DB {
                    LEVEL_TOLERANCE_DB
                } else {
                    QUIET_TOLERANCE_DB
                };
                // Written so that a NaN is a difference.
                if !((now - was).abs() <= tolerance) {
                    let hz = 63 << band;
                    let t = (w * HOP) as f32 / SAMPLE_RATE;
                    found.push((
                        (now - was).abs() / tolerance,
                        format!("{name}, {hz} Hz band, at {t:.2} s: {was:.3} -> {now:.3} dBFS"),
                    ));
                }
            }
        }
        for ((name, at, now), (_, _, was)) in self.excerpts.iter().zip(&reference.excerpts) {
            let error: f64 = now.iter().zip(was).map(|(a, b)| (a - b).powi(2)).sum();
            let power: f64 = was.iter().map(|v| v * v).sum();
            let db = 10.0 * (error / power).log10();
            if !(db <= EXCERPT_TOLERANCE_DB) {
                found.push((
                    10f64.powf((db - EXCERPT_TOLERANCE_DB) / 20.0),
                    format!("{name}, samples from frame {at}: {db:.1} dB re the reference"),
                ));
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        found.into_iter().map(|(_, line)| line).collect()
    }
}

/// Ten strikes across the compass with no release and no pedal move, so that no
/// damper is ever between its two seats: hammer, strings, unisons, resonance
/// bus, soundboard and master chain, and nothing else.
///
/// The velocities climb to 104 at C6, and C7 is struck at 88 because the
/// hammer's contact integration amplifies rounding on hard treble strikes: from
/// about `v100` at C7 a relative change of 1e-6 in hammer speed moves the force
/// pulse by up to 18 % of its peak, so no two platforms agree on those strikes
/// (`DECISIONS.md` 601).
fn probe(preset: &Preset) -> (Vec<f32>, Vec<f32>) {
    let events: Vec<RenderEvent> = [21u8, 33, 45, 57, 60, 64, 67, 72, 84, 96]
        .into_iter()
        .enumerate()
        .map(|(i, key)| {
            let vel = if key == 96 { 88 } else { 40 + 8 * i as u16 };
            RenderEvent::new(0.35 * i as f32, Event::NoteOn { key, vel })
        })
        .collect();
    let (l, r) = render_to_buffer(preset, &events, 8.0);
    assert!(l.iter().any(|v| v.abs() > 0.02), "the probe made no sound");
    (l, r)
}

fn describe(preset: &Preset) -> Description {
    let (l, r) = probe(preset);
    Description::of(&l, &r)
}

fn reference_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/reference")
        .join(name)
}

fn read_reference(name: &str) -> Description {
    let path = reference_path(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Description::read(&text)
}

fn check(name: &str, now: &Description) {
    if std::env::var("PIANO_REGENERATE_REFERENCE").is_ok_and(|v| v == "1") {
        std::fs::write(reference_path(name), now.write()).expect("the reference is writable");
        return;
    }
    let differences = now.differences(&read_reference(name));
    assert!(
        differences.is_empty(),
        "the render is not what {name} describes, in {} places; the largest:\n  {}\n\
         If the change was meant, see the top of this file.",
        differences.len(),
        differences[..differences.len().min(8)].join("\n  ")
    );
}

/// The default instrument. Its history up to the last hash, `e936844f6a51f011`,
/// is in `DECISIONS.md` 103, 223-230, 259, 275, 277 and 601.
#[test]
fn the_sounding_path_is_what_it_was() {
    check("sounding.txt", &describe(&Preset::default()));
}

/// Clearing `[soundboard.open_plate]` selects the FDN, body-mode and
/// early-reflection chain, which must go on rendering what it did at `0f86fc5`,
/// with that commit's damper anchors.
#[test]
fn the_legacy_soundboard_path_is_what_it_was() {
    let mut legacy = Preset::default();
    legacy.soundboard.open_plate = None;
    legacy.soundboard.board_mix = 0.35;
    let anchors = [
        (0.0f32, 0.82f32),
        ((60.0 - 21.0) / 87.0, 0.52),
        ((84.0 - 21.0) / 87.0, 0.36),
        (1.0, 0.26),
    ];
    for (idx, slot) in legacy.notes.damper_sigma.iter_mut().enumerate() {
        let p = idx as f32 / 87.0;
        let t60 = anchors
            .windows(2)
            .find_map(|w| {
                let ((x0, y0), (x1, y1)) = (w[0], w[1]);
                (p >= x0 && p <= x1).then(|| y0 + (p - x0) / (x1 - x0) * (y1 - y0))
            })
            .unwrap_or(0.26);
        *slot = 6.91 / t60;
    }
    check("legacy.txt", &describe(&legacy));
}

/// ... and the description is fine enough to see changes nobody would hear.
#[test]
fn a_small_change_to_the_instrument_does_not_match_the_reference() {
    let reference = describe(&Preset::default());
    let changed = |change: &dyn Fn(&mut Preset)| {
        let mut preset = Preset::default();
        change(&mut preset);
        describe(&preset)
    };
    let scale = |table: &mut Vec<f32>, by: f32| table.iter_mut().for_each(|v| *v *= by);
    for (what, now) in [
        ("0.1 dB of level", changed(&|p| p.voicing.excitation_scale *= 1.0116)),
        ("0.1 cent of pitch", changed(&|p| scale(&mut p.notes.f0_hz, 1.0 + 5.8e-5))),
        ("2 % of decay", changed(&|p| scale(&mut p.notes.sigma0, 1.02))),
        ("10 % of felt hysteresis", changed(&|p| p.hammer.felt_hysteresis *= 1.1)),
        (
            "2 % of stereo width",
            changed(&|p| p.soundboard.open_plate.as_mut().unwrap().stereo_width *= 1.02),
        ),
    ] {
        let differences = now.differences(&reference);
        assert!(!differences.is_empty(), "{what} went unnoticed");
        println!("{what}: {} differences, largest: {}", differences.len(), differences[0]);
    }
}

/// ... or a click, wherever it falls: one frame, at the ends, between them and
/// under the loudest strike, 40 dB under full scale.
#[test]
fn a_click_does_not_match_the_reference() {
    let (l, r) = probe(&Preset::default());
    let reference = Description::of(&l, &r);
    let last = l.len() - 1;
    for at in [0, last, HOP / 2, 3 * HOP + 7, 160_000, last / 2] {
        for side in [1.0f32, -1.0] {
            let (mut l, mut r) = (l.clone(), r.clone());
            l[at] += 0.01;
            r[at] += 0.01 * side;
            assert!(
                !Description::of(&l, &r).differences(&reference).is_empty(),
                "a click at frame {at} went unnoticed"
            );
        }
    }
}
