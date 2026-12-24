//! Where each note sits between the ears, over the compass of a preset.
//!
//! Three cues are read where the ear uses them: the lag of the fine structure at
//! 300-1400 Hz, the lag of the envelope at 2-8 kHz, and level. The yardsticks are
//! Salamander's own 30 recorded keys (layer `v8`), read the same way
//! (`DECISIONS.md` 620).

use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::{Event, PedalEvent, SAMPLE_RATE};
use piano_emulator::Preset;
use rustfft::{num_complex::Complex64, FftPlanner};

/// The first half second of each note is read, zero-padded.
pub const READ: usize = SAMPLE_RATE as usize / 2;
const N: usize = 65_536;
/// Longest lag looked for, frames (1 ms).
const REACH: usize = 48;
const FIRST_KEY: u8 = 28;
/// Above E6 no partial is left in the band the lag is read in.
const LAST_LAG_KEY: u8 = 88;
/// The furthest one key's fine structure may lag, us: ear to ear around a head.
/// The recordings read past it.
const LAG_BAR_US: f64 = 660.0;
/// How far side over mid may step between keys, dB: the recordings' own.
const SIDE_STEP_DB: f64 = 7.3;
/// The keys it is read on.
pub const SIDE_KEYS: std::ops::RangeInclusive<u8> = 52..=108;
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

/// The band in which the ears compare the wave itself.
fn fine(x: &[f32]) -> Vec<Complex64> {
    band(x.iter().map(|&v| f64::from(v)), 300.0, 1_400.0)
}

fn read(l: &[f32], r: &[f32]) -> Note {
    let ears = [l, r].map(|x| x.iter().map(|&v| f64::from(v)));
    let [fine_l, fine_r] = [l, r].map(fine);
    let [treble_l, treble_r] = ears.map(|x| band(x, 2_000.0, 8_000.0));
    let treble_side = side_over_mid(&treble_l, &treble_r);
    let treble_ild_db = 10.0 * (power(&treble_l) / power(&treble_r)).log10();
    let [env_l, env_r] = [treble_l, treble_r].map(|mut x| {
        fft(&mut x, true);
        band(x.iter().take(READ).map(|v| v.norm()), 20.0, 400.0)
    });
    Note {
        lag_us: lag_us(&fine_l, &fine_r),
        envelope_lag_us: lag_us(&env_l, &env_r),
        side_db: side_db(l, r),
        fine_side: side_over_mid(&fine_l, &fine_r),
        treble_side,
        treble_ild_db,
        cross: cross(&fine_l, &fine_r),
    }
}

/// Side over mid of the whole of a note's first half second.
pub fn side_db(l: &[f32], r: &[f32]) -> f64 {
    let sum = |sign: f32| -> f64 {
        l.iter()
            .zip(r)
            .map(|(a, b)| f64::from(a + sign * b).powi(2))
            .sum()
    };
    10.0 * (sum(-1.0) / sum(1.0)).log10()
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

/// The balance of the ears over a tune's keys and what a minor third moves it by,
/// dB, G3 to C6.
pub fn tune_steps_db(preset: &Preset) -> Vec<f64> {
    let level: Vec<f64> = line(preset, 55..=84, 70)
        .iter()
        .map(|ears| {
            let [l, r] = ears
                .each_ref()
                .map(|x| x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>());
            10.0 * (l / r).log10()
        })
        .collect();
    level.windows(4).map(|w| w[3] - w[0]).collect()
}

/// The three presets a tune's steps were agreed on, read together.
pub const TUNE_TRIO: [&str; 3] = ["default", "salamander-c5", "concert-grand-d"];

/// A melody stays in one place: a minor third moves the balance of the ears by no more than
/// 2 dB rms and 6 dB (`DECISIONS.md` 485, 620). `steps` are [`TUNE_TRIO`]'s, together.
pub fn tune_faults(steps: &[f64]) -> Vec<String> {
    let rms = rms(steps);
    let worst = steps.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut faults = Vec::new();
    if !(rms <= 2.0) {
        faults.push(format!("a minor third moves the balance by {rms:.2} dB rms, bar 2.0"));
    }
    if !(worst <= 6.0) {
        faults.push(format!("a minor third moves the balance by {worst:.1} dB, bar 6.0"));
    }
    faults
}

pub fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

/// Side over mid of every key from E3 to C8, dB, in key order.
pub fn sides_db(preset: &Preset) -> Vec<f64> {
    line(preset, SIDE_KEYS, 80).iter().map(|[l, r]| side_db(l, r)).collect()
}

fn furthest(lags: &[f64]) -> f64 {
    lags.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// No key's fine structure lags by more than [`LAG_BAR_US`].
pub fn lag_faults(preset: &Preset) -> Vec<String> {
    let notes = line(preset, FIRST_KEY..=LAST_LAG_KEY, 80);
    let lags: Vec<f64> = notes.iter().map(|[l, r]| lag_us(&fine(l), &fine(r))).collect();
    let worst = furthest(&lags);
    if worst <= LAG_BAR_US {
        return Vec::new();
    }
    vec![format!("a key lags by {worst:.0} us, bar {LAG_BAR_US}")]
}

/// Side over mid steps by no more than the bar over a minor third and over a semitone.
pub fn side_step_faults(sides_db: &[f64]) -> Vec<String> {
    [(3, "a minor third"), (1, "a semitone")]
        .into_iter()
        .map(|(semitones, what)| (step(sides_db, semitones), what))
        .filter(|(db, _)| !(*db <= SIDE_STEP_DB))
        .map(|(db, what)| format!("side over mid steps {db:.1} dB over {what}, bar {SIDE_STEP_DB}"))
        .collect()
}

pub fn faults(name: &str, preset: &Preset) -> Vec<String> {
    let notes = compass(preset);
    // The same instrument with no side in the plate: the pair and the pan law alone.
    let mut narrow = preset.clone();
    narrow.soundboard.open_plate.stereo_width = 0.0;
    let narrow = compass(&narrow);

    let from = |key: u8| usize::from(key - FIRST_KEY);
    let lags: Vec<f64> = notes[..=from(LAST_LAG_KEY)].iter().map(|n| n.lag_us).collect();
    let widths: Vec<f64> = notes[from(*SIDE_KEYS.start())..].iter().map(|n| n.side_db).collect();
    let treble = from(72)..;
    let envelope = percentile(notes[treble.clone()].iter().map(|n| n.envelope_lag_us), 50);
    let ild = |notes: &[Note]| percentile(notes.iter().map(|n| n.treble_ild_db), 50).abs();
    let past_the_pan = (ild(&notes[treble.clone()]) - ild(&narrow[treble])).max(0.0);
    // The side the plate itself adds, as a share of what its `stereo_width` stands for.
    let width = f64::from(preset.soundboard.open_plate.stereo_width);
    let added = |keys: std::ops::RangeInclusive<usize>, side: fn(&Note) -> f64| {
        let median = |notes: &[Note]| percentile(notes[keys.clone()].iter().map(side), 50);
        (median(&notes) - median(&narrow)) / width.powi(2)
    };
    let fine_side = added(0..=from(88), |n| n.fine_side);
    let treble_side = added(from(72)..=from(108), |n| n.treble_side);
    let worst = furthest(&lags);
    // Phase of the left ear against the right in each band, all keys together, degrees.
    let phases: Vec<f64> = (0..PHASE_BANDS)
        .map(|b| notes.iter().map(|n| n.cross[b]).sum::<Complex64>())
        .map(|c| c.arg().to_degrees())
        .collect();
    let most = |sign: f64| phases.iter().map(|p| sign * p).fold(f64::MIN, f64::max);

    let mut faults = Vec::new();
    let mut check = |what: &str, value: f64, bar: f64| {
        println!("{name:18} {what:50} {value:+7.2} (bar {bar})");
        if !(value.abs() <= bar) {
            faults.push(format!("{name}: {what} {value:+.2}, bar {bar}"));
        }
    };
    check(
        "median lag of the left ear, us",
        percentile(lags.iter().copied(), 50),
        50.0,
    );
    check("lag against pitch, us per octave", trend(&lags), 50.0);
    check("worst key's lag, us", worst, LAG_BAR_US);
    // The recordings: median 610, 90th percentile 1370.
    check("lag step over a minor third, us", step(&lags, 3), 610.0);
    check("median envelope lag, C5 up, us", envelope, 50.0);
    check(
        "treble level lean past the pan law's, dB",
        past_the_pan,
        0.5,
    );
    check(
        "side-over-mid step over a minor third, dB",
        step(&widths, 3),
        SIDE_STEP_DB,
    );
    check(
        "side-over-mid step over a semitone, dB",
        step(&widths, 1),
        SIDE_STEP_DB,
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

/// Which preset is to read wider than which.
pub const WIDER: [(&str, &str); 6] = [
    ("bright-stage", "upright-parlour"),
    ("bright-stage", "felt-intimate"),
    ("bright-stage", "vintage-honkytonk"),
    ("concert-grand-d", "upright-parlour"),
    ("concert-grand-d", "vintage-honkytonk"),
    ("default", "felt-intimate"),
];

/// What a pedalled chord reads: how wide it is, how coherent its bass, how bright.
#[derive(Clone, Copy)]
pub struct Chord {
    pub side_db: f64,
    bass_r0: f64,
    bright_db: f64,
}

/// Hann-windowed Welch cross-power analysis of the chord.
pub fn chord(preset: &Preset) -> Chord {
    let probe: Vec<RenderEvent> = [
        RenderEvent::new(0.0, Event::Pedal(PedalEvent::Sustain(1.0))),
        RenderEvent::new(0.02, Event::NoteOn { key: 36, vel: 88 }),
        RenderEvent::new(0.02, Event::NoteOn { key: 48, vel: 84 }),
        RenderEvent::new(0.10, Event::NoteOn { key: 55, vel: 82 }),
        RenderEvent::new(0.18, Event::NoteOn { key: 60, vel: 86 }),
        RenderEvent::new(0.26, Event::NoteOn { key: 64, vel: 84 }),
        RenderEvent::new(0.34, Event::NoteOn { key: 67, vel: 86 }),
        RenderEvent::new(0.42, Event::NoteOn { key: 72, vel: 88 }),
        RenderEvent::new(0.50, Event::NoteOn { key: 79, vel: 90 }),
        RenderEvent::new(1.10, Event::Pedal(PedalEvent::Sustain(0.0))),
    ]
    .into_iter()
    .collect();

    const N: usize = 4096;
    const HOP: usize = 2048;
    let hann: Vec<f64> = (0..N)
        .map(|i| 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / N as f64).cos()))
        .collect();
    let fft = FftPlanner::<f64>::new().plan_fft_forward(N);

    let (l, r) = render_to_buffer(preset, &probe, 1.4);
    let mut m_e = 0.0f64;
    let mut s_e = 0.0f64;
    for (&lv, &rv) in l.iter().zip(&r) {
        let m = 0.5 * (f64::from(lv) + f64::from(rv));
        let s = 0.5 * (f64::from(lv) - f64::from(rv));
        m_e += m * m;
        s_e += s * s;
    }
    let sm_db = 10.0 * (s_e / m_e.max(1.0e-30)).log10();

    let (mut bass_ll, mut bass_rr, mut bass_lr) = (0.0f64, 0.0f64, 0.0f64);
    let (mut mid_e, mut hi_e) = (0.0f64, 0.0f64);
    let mut buf_l = vec![Complex64::new(0.0, 0.0); N];
    let mut buf_r = vec![Complex64::new(0.0, 0.0); N];
    let mut start = 0;
    while start + N <= l.len() {
        for i in 0..N {
            buf_l[i] = Complex64::new(f64::from(l[start + i]) * hann[i], 0.0);
            buf_r[i] = Complex64::new(f64::from(r[start + i]) * hann[i], 0.0);
        }
        fft.process(&mut buf_l);
        fft.process(&mut buf_r);
        for k in 1..N / 2 {
            let f = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
            let pl = buf_l[k].norm_sqr();
            let pr = buf_r[k].norm_sqr();
            if (63.0..125.0).contains(&f) {
                bass_ll += pl;
                bass_rr += pr;
                bass_lr += (buf_l[k] * buf_r[k].conj()).re;
            } else if (250.0..1000.0).contains(&f) {
                mid_e += 0.5 * (pl + pr);
            } else if (2000.0..4000.0).contains(&f) {
                hi_e += 0.5 * (pl + pr);
            }
        }
        start += HOP;
    }
    let bass_r0 = bass_lr / (bass_ll * bass_rr).sqrt().max(1.0e-30);
    let hi_rel_db = 10.0 * (hi_e / mid_e.max(1.0e-30)).log10();
    Chord { side_db: sm_db, bass_r0, bright_db: hi_rel_db }
}

/// Built-in presets preserve mono-coherent bass (`r0(63-125 Hz) > 0.90`),
/// physically ordered stereo width (open-lid stage/concert grands wider than
/// parlour uprights and close felt), and distinct spectral brightness (`bright > default > felt`).
pub fn order_faults(chord_of: impl Fn(&str) -> Chord) -> Vec<String> {
    let mut faults = Vec::new();
    let of = super::SHIPPED.map(|name| (name, chord_of(name)));
    for (name, chord) in of {
        let r0 = chord.bass_r0;
        if !(r0 > 0.90) {
            faults.push(format!("{name}: 63-125 Hz bass correlation r0={r0:+.3} <= 0.90"));
        }
    }
    let at = |name: &str| of.iter().find(|c| c.0 == name).expect("a shipped preset").1;
    for (wide, narrow) in WIDER {
        let (a, b) = (at(wide).side_db, at(narrow).side_db);
        if !(a > b) {
            faults.push(format!(
                "{wide} ({a:+.2} dB side over mid) should be wider than {narrow} ({b:+.2})"
            ));
        }
    }
    for (bright, dull) in [("bright-stage", "default"), ("default", "felt-intimate")] {
        let (a, b) = (at(bright).bright_db, at(dull).bright_db);
        if !(a > b) {
            faults.push(format!(
                "{bright} ({a:+.2} dB at 2-4 kHz) should be brighter than {dull} ({b:+.2})"
            ));
        }
    }
    faults
}
