//! Every reader behind a stage that writes a preset takes a recording's channels
//! by their powers, so what a spaced microphone pair hears out of phase is read
//! at the level it has. Folded down to `(L + R) / 2`, the partial this note has
//! in antiphase is not there at all (`DECISIONS.md` 560, 571, 671, 674).

use piano_tuner::audio::Signal;
use piano_tuner::estimate::attack::{noise_to_tone_db, residual_density_db};
use piano_tuner::estimate::colour::partial_shares_db;
use piano_tuner::estimate::damper::{band_release, tail_decay_s, DamperConfig};
use piano_tuner::estimate::duplex::{residual_modes, strongest_peak, DuplexConfig};
use piano_tuner::estimate::level::head_level_db;
use piano_tuner::estimate::melody::note_onset;
use piano_tuner::estimate::tail::partial_envelopes;
use piano_tuner::motion::{partial_motion, Spectrum};
use piano_tuner::residual::transient_metrics;
use piano_tuner::series::Series;
use piano_tuner::survey::{load_signal, SurveyConfig};
use piano_tuner::{analyze_note, detect_onset, Audio, InharmonicModel, SAMPLE_RATE};

const SR: f64 = SAMPLE_RATE as f64;
const F0: f64 = 700.0;
/// Amplitude and decay rate (1/s) of partials 1 to 4. The second is the
/// loudest and the one that dies last, so every reading leans on it.
const PARTIALS: [(f64, f64); 4] = [(0.05, 4.0), (0.3, 1.5), (0.03, 4.0), (0.02, 4.0)];

/// Four seconds of the note, partial 2 reaching the right channel times `sign`.
fn note(sign: f64) -> Audio {
    let channel = |second: f64| -> Vec<f32> {
        (0..4 * SAMPLE_RATE as usize)
            .map(|n| {
                let t = n as f64 / SR - 0.05;
                if t < 0.0 {
                    return 0.0;
                }
                PARTIALS
                    .iter()
                    .enumerate()
                    .map(|(i, &(a, sigma))| {
                        let k = (i + 1) as f64;
                        let a = if i == 1 { a * second } else { a };
                        a * (-sigma * t).exp() * (std::f64::consts::TAU * k * F0 * t).sin()
                    })
                    .sum::<f64>() as f32
            })
            .collect()
    };
    Audio::new(SAMPLE_RATE, vec![channel(1.0), channel(sign)]).expect("two equal channels")
}

fn db(amplitude: f64) -> f64 {
    20.0 * amplitude.log10()
}

fn partial_hz() -> Vec<f64> {
    (1..=PARTIALS.len()).map(|k| k as f64 * F0).collect()
}

fn from_strike(note: &Audio) -> Vec<&[f32]> {
    note.span((0.05 * SR) as usize, note.frames())
}

/// What one reader makes of partial 2, dB (or, for the damper, the time the
/// note takes to fall, as a ratio in dB).
type Reader = (&'static str, fn(&Audio) -> f64);

const READERS: [Reader; 14] = [
    ("survey, partials, track, estimate: the tracked partial", |note| {
        let config = SurveyConfig::default().note_config(F0).expect("a geometry");
        let seed = InharmonicModel::harmonic(F0);
        let analysis = analyze_note(note, SR, seed, &config).expect("a note");
        let second = analysis.decays.partials.iter().find(|p| p.k == 2);
        db(second.map_or(0.0, |p| p.initial_amplitude()))
    }),
    ("survey: a loaded recording", |note| {
        let path = std::env::temp_dir().join(format!("per-channel-{}.wav", std::process::id()));
        note.write_wav(&path).expect("a scratch file");
        let loaded = load_signal(&path, &SurveyConfig::default()).expect("a recording");
        std::fs::remove_file(&path).expect("the scratch file");
        db(strongest_peak(&loaded, SR, &DuplexConfig::default()).unwrap_or(0.0))
    }),
    ("a transient's peak", |note| {
        db(transient_metrics(note, SR).expect("a sound").peak)
    }),
    ("sympathetic: the strike", |note| {
        db(strongest_peak(note, SR, &DuplexConfig::default()).unwrap_or(0.0))
    }),
    ("sympathetic: a segment", |note| {
        let modes = residual_modes(note, SR, &[], &DuplexConfig::default()).expect("modes");
        let near = modes.iter().find(|m| (m.hz - 2.0 * F0).abs() < 5.0);
        db(near.map_or(0.0, |m| m.amplitude))
    }),
    ("tail: a partial's envelope", |note| partial_envelopes(note, &partial_hz(), F0, SR)[1][20]),
    ("colour: a partial's share", |note| {
        partial_shares_db(&from_strike(note), &partial_hz(), F0, SR)[1]
    }),
    ("motion: the series", |note| Series::measure(&from_strike(note), &partial_hz(), SR).levels_db[1]),
    ("motion: the partial's own track", |note| {
        let from = from_strike(note);
        let channels: Vec<Vec<f64>> =
            from.iter().map(|c| c.iter().map(|&x| f64::from(x)).collect()).collect();
        partial_motion(&mut Spectrum::of_channels(&channels), 2.0 * F0, 0.35 * F0)
            .map_or(f64::NEG_INFINITY, |m| m.peak_db)
    }),
    ("partials: the strike's residual", |note| {
        // With partial 2 left out of the subtraction, it is the residual.
        let rest = [F0, 3.0 * F0, 4.0 * F0];
        let bands = residual_density_db(note, SR, &rest, 0.05, 0.15).expect("a spectrum");
        let at = |hz: f64| {
            bands.iter().min_by(|a, b| (a.0 - hz).abs().total_cmp(&(b.0 - hz).abs())).unwrap().1
        };
        at(2.0 * F0)
    }),
    ("partials: the damper's tail", |note| {
        db(tail_decay_s(note, SR, &DamperConfig::default()).expect("a decay"))
    }),
    ("partials: the damper's bands", |note| {
        db(band_release(note, SR, F0 / 4.0, &DamperConfig::default()).expect("a decay").1)
    }),
    ("noise: the balance", |note| noise_to_tone_db(note, 0.05, SR)),
    ("level: the head", |note| head_level_db(&from_strike(note), SR)),
];

#[test]
fn a_partial_in_antiphase_is_read_at_its_true_level() {
    let (together, opposed) = (note(1.0), note(-1.0));
    let alone = Audio::new(SAMPLE_RATE, vec![together.channels[0].clone()]).expect("one channel");
    let mut wrong = Vec::new();
    for (name, read) in READERS {
        let truth = read(&alone);
        assert!(truth.is_finite(), "{name}: nothing read");
        for (pair, note) in [("in phase", &together), ("in antiphase", &opposed)] {
            let heard = read(note);
            // A peak is where the partials line up, which moves with their signs.
            let slack = if name.ends_with("peak") { 2.0 } else { 0.1 };
            if !((heard - truth).abs() < slack) {
                wrong.push(format!("{name}: {heard:.2} dB {pair} against {truth:.2}"));
            }
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// All of it in antiphase, high enough for the band the noise stage looks for a strike in.
#[test]
fn a_strike_in_antiphase_is_found_where_it_is() {
    let left: Vec<f32> = (0..SAMPLE_RATE as usize)
        .map(|n| n as f64 / SR - 0.05)
        .map(|t| if t < 0.0 { 0.0 } else { 0.3 * (std::f64::consts::TAU * 4_000.0 * t).sin() as f32 })
        .collect();
    let right = left.iter().map(|x| -x).collect();
    let note = Audio::new(SAMPLE_RATE, vec![left, right]).expect("two equal channels");
    for (what, onset) in
        [("detect_onset", detect_onset(&note, SR)), ("note_onset", note_onset(&note, SR, 0.05))]
    {
        // `note_onset` gives the start of the three 2 ms blocks that rose the most.
        assert!((onset - 0.05).abs() < 0.0065, "{what}: {onset}");
    }
}
