//! A partial's late pitch, and its beat, against the piano's own recordings
//! (`DECISIONS.md` 625). The half that needs none is [`super::modes`].

use piano_emulator::preset::Preset;
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::Event;
use rayon::prelude::*;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

use crate::motion::{partial_motion, Motion, Spectrum};
use crate::{audio, detect_onset, SampleLibrary, SAMPLE_RATE};

const SR: f64 = SAMPLE_RATE as f64;
const VELOCITY: u8 = 90;
const PARTIALS: usize = 6;
/// Highest key read: above it a partial is gone before the second window.
const HIGHEST: u8 = 72;
/// Starts of the one-second windows the pitch is read in.
const WINDOWS_S: [f64; 5] = [0.2, 1.0, 2.0, 3.0, 4.0];
const NOTE_S: f64 = 5.0;
/// Bins of 0.046 Hz, three cents of A0.
const FFT_N: usize = 1 << 20;
/// How far under its first window a partial still counts as audible.
const FLOOR_DB: f64 = -40.0;
/// Furthest a rendered partial may move from its pitch in the first window: the
/// 10 cents a companion may sound over it, and as much again for a beat biasing
/// a one-second reading the other way. The recordings' own p95 is 4 and 10.
const BAR_CENTS: f64 = 20.0;

/// Log magnitude spectra of the note's one-second windows, zero-padded to
/// [`FFT_N`].
fn spectra(note: &[f64]) -> Vec<Vec<f64>> {
    let fft = FftPlanner::new().plan_fft_forward(FFT_N);
    let len = SR as usize;
    WINDOWS_S
        .iter()
        .map(|t| {
            let from = (t * SR) as usize;
            let mut bins = vec![Complex64::new(0.0, 0.0); FFT_N];
            for (n, bin) in bins[..len].iter_mut().enumerate() {
                let hann = 0.5 * (1.0 - (std::f64::consts::TAU * n as f64 / SR).cos());
                bin.re = hann * note[from + n];
            }
            fft.process(&mut bins);
            bins[..FFT_N / 2].iter().map(|z| 20.0 * z.norm().max(1e-30).log10()).collect()
        })
        .collect()
}

/// The strongest line within 1.5 semitones of `nominal`, as (cents, dB).
fn line(spectrum: &[f64], nominal: f64) -> (f64, f64) {
    let bin = |hz: f64| (hz * FFT_N as f64 / SR).round() as usize;
    let reach = 2f64.powf(1.5 / 12.0);
    let top = (bin(nominal / reach)..=bin(nominal * reach))
        .max_by(|&a, &b| spectrum[a].total_cmp(&spectrum[b]))
        .expect("a band");
    let hz = top as f64 * SR / FFT_N as f64;
    (1200.0 * (hz / nominal).log2(), spectrum[top])
}

/// How far one partial moves from its pitch in the first window while it is
/// audible, in cents.
fn drift(spectra: &[Vec<f64>], nominal: f64) -> f64 {
    let lines: Vec<(f64, f64)> = spectra.iter().map(|s| line(s, nominal)).collect();
    lines[1..]
        .iter()
        .filter(|l| l.1 - lines[0].1 > FLOOR_DB)
        .map(|l| (l.0 - lines[0].0).abs())
        .fold(0.0, f64::max)
}

struct Cell {
    key: u8,
    k: usize,
    engine: f64,
    piano: f64,
    /// The motion over 0.3-3.0 s, engine and piano.
    beats: Option<(Motion, Motion)>,
    /// Whether the preset carries a split here.
    split: bool,
}

fn measure(library: &SampleLibrary, preset: &Preset) -> Result<Vec<Cell>, String> {
    let mut keys: Vec<u8> = library.samples().map(|s| s.key).filter(|&k| k <= HIGHEST).collect();
    keys.dedup();
    let frames = (NOTE_S * SR) as usize;
    let cells = keys
        .par_iter()
        .map(|&key| {
            let sample = library
                .layers(key)
                .iter()
                .find(|s| s.lovel <= VELOCITY && VELOCITY <= s.hivel)
                .ok_or_else(|| format!("key {key} has no recording at velocity {VELOCITY}"))?;
            let mono = audio::load_at(&sample.path, SAMPLE_RATE)
                .map_err(|e| format!("key {key}: {}: {e}", sample.path.display()))?
                .fold_down();
            let onset = (detect_onset(&mono, SR) * SR).round() as usize;
            let piano: Vec<f64> = (0..frames)
                .map(|n| f64::from(mono.get(onset + n).copied().unwrap_or(0.0)))
                .collect();
            let strike = Event::NoteOn { key, vel: u16::from(VELOCITY) };
            let (l, r) = render_to_buffer(preset, &[RenderEvent::new(0.0, strike)], NOTE_S as f32);
            let engine: Vec<f64> =
                l.iter().zip(&r).map(|(a, b)| 0.5 * f64::from(a + b)).collect();
            let params = preset.string_params(key);
            let (mut a, mut b) = (Spectrum::new(&engine), Spectrum::new(&piano));
            let mut depth_of = |k: usize| {
                let (hz, half) = (f64::from(params.partial_freq(k)), 0.35 * f64::from(params.f0));
                Some((partial_motion(&mut a, hz, half)?, partial_motion(&mut b, hz, half)?))
            };
            let beats: Vec<_> = (1..=PARTIALS).map(&mut depth_of).collect();
            let (engine, piano) = (spectra(&engine), spectra(&piano));
            Ok((1..=PARTIALS.min(params.partial_count()))
                .map(|k| {
                    let nominal = f64::from(params.partial_freq(k));
                    Cell {
                        key,
                        k,
                        engine: drift(&engine, nominal),
                        piano: drift(&piano, nominal),
                        beats: beats[k - 1],
                        split: preset.partial_shaping(key).false_beat_at(k).is_some(),
                    }
                })
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(cells.into_iter().flatten().collect())
}

fn quantile(mut x: Vec<f64>, q: f64) -> f64 {
    x.sort_by(f64::total_cmp);
    x[((x.len() - 1) as f64 * q).round() as usize]
}

/// No rendered partial leaves its pitch, and the partials with a false beat beat about as
/// deep as the piano's.
pub fn faults(name: &str, preset: &Preset, library: &SampleLibrary) -> Vec<String> {
    let cells = match measure(library, preset) {
        Ok(cells) => cells,
        Err(why) => return vec![format!("{name}: pitch not read: {why}")],
    };
    if cells.is_empty() {
        return vec![format!("{name}: no partial was read")];
    }
    let of = |f: fn(&Cell) -> f64, q| quantile(cells.iter().map(f).collect(), q);
    println!(
        "{name}: {} partials, drift p50/p90/p95/max, cents: engine {:.1}/{:.1}/{:.1}/{:.1}, \
         piano {:.1}/{:.1}/{:.1}/{:.1}",
        cells.len(),
        of(|c| c.engine, 0.5),
        of(|c| c.engine, 0.9),
        of(|c| c.engine, 0.95),
        of(|c| c.engine, 1.0),
        of(|c| c.piano, 0.5),
        of(|c| c.piano, 0.9),
        of(|c| c.piano, 0.95),
        of(|c| c.piano, 1.0),
    );
    let mut faults: Vec<String> = cells
        .iter()
        .filter(|c| c.engine > BAR_CENTS)
        .map(|c| format!("{name}: key {} partial {}: {:.1} cents, bar {BAR_CENTS}", c.key, c.k, c.engine))
        .collect();
    let beats: Vec<(f64, f64)> = cells
        .iter()
        .filter(|c| c.split)
        .filter_map(|c| c.beats.as_ref())
        .map(|(engine, piano)| (engine.beat_depth_db, piano.beat_depth_db))
        .collect();
    if beats.is_empty() {
        faults.push(format!("{name}: no split partial's beat was read"));
        return faults;
    }
    let engine = quantile(beats.iter().map(|b| b.0).collect(), 0.5);
    let piano = quantile(beats.iter().map(|b| b.1).collect(), 0.5);
    println!("{name}: {} split partials beat {engine:.1} dB, the piano's {piano:.1}", beats.len());
    if !(0.5..=2.0).contains(&(engine / piano)) {
        faults.push(format!(
            "{name}: the split partials beat {engine:.2} dB deep, the piano's {piano:.2}: {:.2} of \
             it, bars 0.5 and 2",
            engine / piano
        ));
    }
    faults
}

#[cfg(test)]
mod tests {
    /// Named, like any other fault, and not a panic.
    #[test]
    fn a_key_without_the_velocitys_recording_is_a_fault() {
        let dir = std::env::temp_dir().join(format!("pitch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let note = crate::Audio::new(crate::SAMPLE_RATE, vec![vec![0.1; 480]]).expect("a channel");
        note.write_wav(dir.join("soft.wav")).expect("writes");
        let region = "<region> sample=soft.wav lokey=60 hikey=60 pitch_keycenter=60 lovel=1";
        let faults = |hivel: u8| {
            let sfz = dir.join("one.sfz");
            std::fs::write(&sfz, format!("{region} hivel={hivel}\n")).expect("writes");
            let library = crate::SampleLibrary::from_sfz(&sfz).expect("reads");
            std::fs::remove_file(dir.join("soft.wav")).ok();
            super::faults("one", &crate::checks::shipped("default"), &library)
        };
        let said = faults(60);
        assert!(said[0].contains("key 60 has no recording at velocity 90"), "{said:?}");
        let said = faults(127);
        assert!(said[0].contains("soft.wav"), "{said:?}");
        std::fs::remove_dir_all(&dir).expect("removes the scratch directory");
    }
}
