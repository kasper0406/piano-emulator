//! Where each note sits between the ears, over the compass of every shipped preset.
//!
//! Three cues are read where the ear uses them: the lag of the fine structure at
//! 300-1400 Hz, the lag of the envelope at 2-8 kHz, and level. The yardsticks are
//! Salamander's own 30 recorded keys (layer `v8`), read the same way
//! (`DECISIONS.md` 620).

use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::{Event, SAMPLE_RATE};
use piano_emulator::Preset;
use rustfft::{num_complex::Complex64, FftPlanner};
use std::path::PathBuf;

/// The first half second of each note is read, zero-padded.
const READ: usize = SAMPLE_RATE as usize / 2;
const N: usize = 65_536;
/// Longest lag looked for, frames (1 ms).
const REACH: usize = 48;
const FIRST_KEY: u8 = 28;
/// Sixth-octave bands from 300 Hz, where the phase between the ears is read.
const PHASE_BANDS: usize = 13;

struct Note {
    lag_us: f64,
    envelope_lag_us: f64,
    side_db: f64,
    /// Side over mid, power, in the bands of the two lags.
    fine_side: f64,
    treble_side: f64,
    treble_ild_db: f64,
    /// Left times conjugate right, summed over each of `PHASE_BANDS`.
    cross: [Complex64; PHASE_BANDS],
}

fn fft(x: &mut [Complex64], inverse: bool) {
    let mut planner = FftPlanner::new();
    let plan = if inverse {
        planner.plan_fft_inverse(N)
    } else {
        planner.plan_fft_forward(N)
    };
    plan.process(x);
}

/// The positive frequencies of `x` between `lo` and `hi`.
fn band(x: impl Iterator<Item = f64>, lo: f64, hi: f64) -> Vec<Complex64> {
    let mut spec: Vec<Complex64> = x.map(|v| Complex64::new(v, 0.0)).collect();
    spec.resize(N, Complex64::default());
    fft(&mut spec, false);
    for (k, v) in spec.iter_mut().enumerate() {
        let hz = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
        if k > N / 2 || hz < lo || hz >= hi {
            *v = Complex64::default();
        }
    }
    spec
}

/// Lag of `a` behind `b` at the peak of their cross-correlation, us.
fn lag_us(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut c: Vec<Complex64> = a.iter().zip(b).map(|(a, b)| a * b.conj()).collect();
    fft(&mut c, true);
    let at = |i: usize| c[(N + i - REACH) % N].re;
    let peak = (0..=2 * REACH)
        .max_by(|&i, &j| at(i).total_cmp(&at(j)))
        .unwrap();
    (peak as f64 - REACH as f64) * 1.0e6 / f64::from(SAMPLE_RATE)
}

fn power(x: &[Complex64]) -> f64 {
    x.iter().map(Complex64::norm_sqr).sum()
}

fn side_over_mid(l: &[Complex64], r: &[Complex64]) -> f64 {
    let sum = |sign: f64| -> f64 {
        l.iter()
            .zip(r)
            .map(|(l, r)| (l + r * sign).norm_sqr())
            .sum()
    };
    sum(-1.0) / sum(1.0)
}

fn cross(l: &[Complex64], r: &[Complex64]) -> [Complex64; PHASE_BANDS] {
    let mut bands = [Complex64::default(); PHASE_BANDS];
    for (k, (l, r)) in l.iter().zip(r).enumerate().skip(1) {
        let hz = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
        let at = (6.0 * (hz / 300.0).log2()).floor();
        if at >= 0.0 && at < PHASE_BANDS as f64 {
            bands[at as usize] += l * r.conj();
        }
    }
    bands
}

fn read(l: &[f32], r: &[f32]) -> Note {
    let ears = [l, r].map(|x| x.iter().map(|&v| f64::from(v)));
    let [fine_l, fine_r] = ears.clone().map(|x| band(x, 300.0, 1_400.0));
    let [treble_l, treble_r] = ears.map(|x| band(x, 2_000.0, 8_000.0));
    let treble_side = side_over_mid(&treble_l, &treble_r);
    let treble_ild_db = 10.0 * (power(&treble_l) / power(&treble_r)).log10();
    let [env_l, env_r] = [treble_l, treble_r].map(|mut x| {
        fft(&mut x, true);
        band(x.iter().take(READ).map(|v| v.norm()), 20.0, 400.0)
    });
    let sum = |sign: f32| -> f64 {
        l.iter()
            .zip(r)
            .map(|(a, b)| f64::from(a + sign * b).powi(2))
            .sum()
    };
    Note {
        lag_us: lag_us(&fine_l, &fine_r),
        envelope_lag_us: lag_us(&env_l, &env_r),
        side_db: 10.0 * (sum(-1.0) / sum(1.0)).log10(),
        fine_side: side_over_mid(&fine_l, &fine_r),
        treble_side,
        treble_ild_db,
        cross: cross(&fine_l, &fine_r),
    }
}

/// Every key from E1 to C8 on its own, one second apart.
fn compass(preset: &Preset) -> Vec<Note> {
    line(preset, FIRST_KEY..=108, 80)
        .iter()
        .map(|[l, r]| read(l, r))
        .collect()
}

/// The first half second of each of `keys`, struck one second apart.
fn line(preset: &Preset, keys: std::ops::RangeInclusive<u8>, vel: u16) -> Vec<[Vec<f32>; 2]> {
    let mut events = Vec::new();
    for (i, key) in keys.clone().enumerate() {
        let t = i as f32;
        // The top octave has no dampers: what still rings goes with the board.
        events.push(RenderEvent::new(t, Event::AllSoundOff));
        events.push(RenderEvent::new(t, Event::NoteOn { key, vel }));
        events.push(RenderEvent::new(t + 0.6, Event::NoteOff { key, vel: 64 }));
    }
    let (l, r) = render_to_buffer(preset, &events, keys.len() as f32);
    (0..keys.len())
        .map(|i| i * SAMPLE_RATE as usize)
        .map(|a| [&l, &r].map(|x| x[a..a + READ].to_vec()))
        .collect()
}

fn percentile(vals: impl IntoIterator<Item = f64>, pct: usize) -> f64 {
    let mut v: Vec<f64> = vals.into_iter().collect();
    v.sort_by(f64::total_cmp);
    v[(v.len() - 1) * pct / 100]
}

/// 90th percentile of the change between keys `semitones` apart. The recorded keys are a
/// minor third apart.
fn step(vals: &[f64], semitones: usize) -> f64 {
    percentile(
        vals.iter()
            .zip(&vals[semitones..])
            .map(|(a, b)| (b - a).abs()),
        90,
    )
}

/// Least-squares slope per octave.
fn trend(vals: &[f64]) -> f64 {
    let mid = (vals.len() - 1) as f64 / 2.0;
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let (mut xy, mut xx) = (0.0, 0.0);
    for (i, v) in vals.iter().enumerate() {
        xy += (i as f64 - mid) * (v - mean);
        xx += (i as f64 - mid).powi(2);
    }
    12.0 * xy / xx
}

#[test]
fn neither_ear_leads_over_the_compass_on_any_shipped_preset() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets");
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .expect("presets directory")
        .map(|e| e.expect("directory entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    paths.sort();
    assert_eq!(paths.len(), 7, "shipped preset count changed");

    let faults: Vec<String> = std::thread::scope(|scope| {
        let jobs: Vec<_> = paths
            .iter()
            .map(|path| scope.spawn(|| faults(path)))
            .collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// A melody stays in one place: a minor third moves the balance of the ears by no more than
/// 2 dB rms and 6 dB, G3 to C6. The three presets it was agreed on are read together; each
/// one's own figure is printed (`DECISIONS.md` 485, 620).
#[test]
fn a_tune_does_not_move_between_the_ears() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets");
    let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    let steps: Vec<f64> = ["default", "salamander-c5", "concert-grand-d"]
        .iter()
        .flat_map(|name| {
            let preset = Preset::load(&dir.join(format!("{name}.toml"))).expect("shipped preset");
            let level: Vec<f64> = line(&preset, 55..=84, 70)
                .iter()
                .map(|ears| {
                    let [l, r] = ears
                        .each_ref()
                        .map(|x| x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>());
                    10.0 * (l / r).log10()
                })
                .collect();
            let steps: Vec<f64> = level.windows(4).map(|w| w[3] - w[0]).collect();
            println!("{name:18} {:.2} dB rms", rms(&steps));
            steps
        })
        .collect();
    let rms = rms(&steps);
    let worst = steps.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    println!("a minor third moves the balance by {rms:.2} dB rms, {worst:.1} at most");
    assert!(rms <= 2.0, "{rms:.2} dB rms");
    assert!(worst <= 6.0, "{worst:.1} dB");
}

fn faults(path: &std::path::Path) -> Vec<String> {
    let preset = Preset::load(path).expect("shipped preset loads");
    let notes = compass(&preset);
    // The same instrument with no side in the plate: the pair and the pan law alone.
    let mut narrow = preset.clone();
    narrow
        .soundboard
        .open_plate
        .as_mut()
        .expect("open plate")
        .stereo_width = 0.0;
    let narrow = compass(&narrow);

    let from = |key: u8| usize::from(key - FIRST_KEY);
    // Above E6 no partial is left in the band the lag is read in.
    let lags: Vec<f64> = notes[..=from(88)].iter().map(|n| n.lag_us).collect();
    let widths: Vec<f64> = notes[from(52)..].iter().map(|n| n.side_db).collect();
    let treble = from(72)..;
    let envelope = percentile(notes[treble.clone()].iter().map(|n| n.envelope_lag_us), 50);
    let ild = |notes: &[Note]| percentile(notes.iter().map(|n| n.treble_ild_db), 50).abs();
    let past_the_pan = (ild(&notes[treble.clone()]) - ild(&narrow[treble])).max(0.0);
    // The side the plate itself adds, as a share of what its `stereo_width` stands for.
    let width = f64::from(
        preset
            .soundboard
            .open_plate
            .as_ref()
            .expect("open plate")
            .stereo_width,
    );
    let added = |keys: std::ops::RangeInclusive<usize>, side: fn(&Note) -> f64| {
        let median = |notes: &[Note]| percentile(notes[keys.clone()].iter().map(side), 50);
        (median(&notes) - median(&narrow)) / width.powi(2)
    };
    let fine_side = added(0..=from(88), |n| n.fine_side);
    let treble_side = added(from(72)..=from(108), |n| n.treble_side);
    let worst = lags.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    // Phase of the left ear against the right in each band, all keys together, degrees.
    let phases: Vec<f64> = (0..PHASE_BANDS)
        .map(|b| notes.iter().map(|n| n.cross[b]).sum::<Complex64>())
        .map(|c| c.arg().to_degrees())
        .collect();
    let most = |sign: f64| phases.iter().map(|p| sign * p).fold(f64::MIN, f64::max);

    let name = path.file_stem().unwrap().to_string_lossy();
    let mut faults = Vec::new();
    let mut check = |what: &str, value: f64, bar: f64| {
        println!("{name:18} {what:50} {value:+7.2} (bar {bar})");
        if value.abs() > bar {
            faults.push(format!("{name}: {what} {value:+.2}, bar {bar}"));
        }
    };
    check(
        "median lag of the left ear, us",
        percentile(lags.iter().copied(), 50),
        50.0,
    );
    check("lag against pitch, us per octave", trend(&lags), 50.0);
    // Ear to ear around a head. The recordings read past it.
    check("worst key's lag, us", worst, 660.0);
    // The recordings: median 610, 90th percentile 1370.
    check("lag step over a minor third, us", step(&lags, 3), 610.0);
    check("median envelope lag, C5 up, us", envelope, 50.0);
    check(
        "treble level lean past the pan law's, dB",
        past_the_pan,
        0.5,
    );
    // The recordings: 7.3.
    check(
        "side-over-mid step over a minor third, dB",
        step(&widths, 3),
        7.3,
    );
    check(
        "side-over-mid step over a semitone, dB",
        step(&widths, 1),
        7.3,
    );
    // Taking the side away centres every key too. The old plate added 0.6-0.9 and
    // 0.9-1.0; its one-signed side, cut until the median lag passes, falls short.
    check(
        "side the plate adds at 300-1400 Hz, short of 0.08",
        (0.08 - fine_side).max(0.0),
        0.0,
    );
    check(
        "side the plate adds at 2-8 kHz, short of 0.5",
        (0.5 - treble_side).max(0.0),
        0.0,
    );
    // A side of one sign can be shaped to pass all of the above on a narrow preset. The
    // pair's own scatter is worth 5 degrees there; the shipped presets reach 21 each way.
    for (what, sign) in [("leads", 1.0), ("lags", -1.0)] {
        check(
            &format!("best band where the left ear {what}, short of 10 deg"),
            (10.0 - most(sign)).max(0.0),
            0.0,
        );
    }
    println!("{name:18} phase by band, deg {phases:.0?}");
    faults
}
