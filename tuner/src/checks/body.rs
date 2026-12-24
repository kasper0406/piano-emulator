//! What the body does after the blow: 50-250 Hz under a treble note, where none of its own
//! partials are (`DECISIONS.md` 660).

use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::{Event, SAMPLE_RATE};
use piano_emulator::Preset;
use rustfft::{num_complex::Complex64, FftPlanner};

pub fn strike(preset: &Preset, key: u8, vel: u16) -> [Vec<f32>; 2] {
    let on = [RenderEvent::new(0.0, Event::NoteOn { key, vel })];
    render_to_buffer(preset, &on, 2.5).into()
}

/// Mean power of 50-250 Hz between two times (s), both ears, dB.
pub fn low_db(ears: &[Vec<f32>], from: f32, to: f32) -> f64 {
    band_db(ears, from, to, 50..250)
}

pub fn band_db(ears: &[Vec<f32>], from: f32, to: f32, hz: std::ops::Range<usize>) -> f64 {
    let at = |t: f32| (t * SAMPLE_RATE) as usize;
    let len = at(to) - at(from);
    let fft = FftPlanner::new().plan_fft_forward(SAMPLE_RATE as usize);
    let power: f64 = ears
        .iter()
        .map(|x| {
            let mut spec: Vec<Complex64> = x[at(from)..at(to)]
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let w = (std::f64::consts::PI * i as f64 / len as f64).sin();
                    Complex64::new(f64::from(v) * w * w, 0.0)
                })
                .collect();
            spec.resize(SAMPLE_RATE as usize, Complex64::default());
            fft.process(&mut spec);
            spec[hz.clone()]
                .iter()
                .map(Complex64::norm_sqr)
                .sum::<f64>()
        })
        .sum();
    10.0 * (power / len as f64 + 1.0e-30).log10()
}

/// How far the ring, 100-200 ms after the strike, is under the note's first half second, dB.
pub fn held_db(ears: &[Vec<f32>]) -> f64 {
    low_db(ears, 0.1, 0.2) - band_db(ears, 0.0, 0.5, 50..20_000)
}

/// 100-200 ms after the strike the recorded low band is 14, 21 and 26 dB under the note, on
/// an upright and two grands. The plate alone leaves it 66 and more under.
pub fn ring_faults(name: &str, preset: &Preset) -> Vec<String> {
    let mut faults = Vec::new();
    for key in [72, 84, 96] {
        let ears = strike(preset, key, 80);
        let held = held_db(&ears);
        let fell = low_db(&ears, 0.1, 0.2) - low_db(&ears, 0.4, 0.5);
        println!("{name:18} {key} 100-200 ms {held:+.1} dB re the note, then {fell:.1} in 0.3 s");
        if !(-36.0..-6.0).contains(&held) {
            faults.push(format!("{name} {key}: ring {held:+.1} dB re the note, bars -36 and -6"));
        }
        // T60 0.5 to 1.4 s.
        if !(13.0..36.0).contains(&fell) {
            faults.push(format!("{name} {key}: ring fell {fell:.1} dB, bars 13 and 36"));
        }
    }
    faults
}

/// The recorded grand's ring at 200-500 ms, re the note's fundamental, dB: `salamander-c5`'s
/// own source, layers 9-11, floor removed, less 2 dB for the room (`DECISIONS.md` 660).
/// C6 is left out: two recorded grands differ by 17 dB there.
pub fn salamanders_ring_faults(name: &str, preset: &Preset) -> Vec<String> {
    let mut faults = Vec::new();
    for (key, hz, recorded) in [(60, 261.6, -37.9), (72, 523.3, -43.6), (96, 2093.0, -26.0)] {
        let ears = strike(preset, key, 80);
        let low = band_db(&ears, 0.2, 0.5, 50..250.min((0.8 * hz) as usize));
        let note = band_db(&ears, 0.0, 0.5, (0.9 * hz) as usize..(1.1 * hz) as usize);
        let off = low - note - recorded;
        println!("{name:18} {key} 200-500 ms {off:+.1} dB re the recording's ring");
        if !(off.abs() < 4.0) {
            faults.push(format!("{name} {key}: ring {off:+.1} dB re its recording, bar 4"));
        }
    }
    faults
}

/// The ring comes in after the strike, stays under 300 Hz, and does not move the action's
/// level, which is quoted against a strike.
pub fn spill_faults(name: &str, preset: &Preset) -> Vec<String> {
    let mut faults = Vec::new();
    let mut still = preset.clone();
    still.soundboard.body_mix = 0.0;
    for (key, vel) in [(24, 30), (24, 80), (60, 80), (107, 30), (108, 15), (108, 80)] {
        let (with, without) = (strike(preset, key, vel), strike(&still, key, vel));
        let attack = |x: &[Vec<f32>; 2]| -> f32 {
            let power: f32 = x.iter().flat_map(|x| &x[..2400]).map(|v| v * v).sum();
            10.0 * power.log10()
        };
        let attack = f64::from(attack(&with) - attack(&without));
        let treble =
            band_db(&with, 0.0, 0.45, 300..20_000) - band_db(&without, 0.0, 0.45, 300..20_000);
        println!("{name:18} {key}/{vel} attack {attack:+.2} dB, over 300 Hz {treble:+.2}");
        for (what, moved) in [("the attack", attack), ("over 300 Hz", treble)] {
            if !(moved.abs() < 0.3) {
                faults.push(format!("{name} {key}/{vel}: the ring moves {what} {moved:+.2} dB, bar 0.3"));
            }
        }
    }
    let press = |p: &Preset| {
        render_to_buffer(p, &[RenderEvent::new(0.0, Event::KeyDown { key: 21 })], 0.5)
    };
    if press(preset) != press(&still) {
        faults.push(format!("{name}: the action moved"));
    }
    faults
}

/// `open_plate.sub_fundamental_hpf` takes the 63 Hz thump out from under C4 to G4. The
/// body's ring is not behind it, so a louder one leaves less of the cut.
pub fn thump_faults(name: &str, preset: &Preset) -> Vec<String> {
    if !preset.soundboard.open_plate.sub_fundamental_hpf {
        return vec![format!("{name}: open_plate.sub_fundamental_hpf is off")];
    }
    let mut unfiltered = preset.clone();
    unfiltered.soundboard.open_plate.sub_fundamental_hpf = false;

    let notes = [60u8, 62, 64, 65, 67];
    let mut events = Vec::new();
    for (i, &key) in notes.iter().enumerate() {
        let t = 0.05 + i as f32 * 0.5;
        events.push(RenderEvent::new(t, Event::NoteOn { key, vel: 76 }));
        events.push(RenderEvent::new(t + 0.45, Event::NoteOff { key, vel: 64 }));
    }

    let share_63_db = |preset: &Preset| -> f64 {
        let (l, r) = render_to_buffer(preset, &events, 2.8);
        let n = l.len().next_power_of_two();
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n);
        let mut band = 0.0f64;
        let mut total = 0.0f64;
        let df = f64::from(SAMPLE_RATE) / n as f64;
        for ch in [&l, &r] {
            let mut buf = vec![Complex64::new(0.0, 0.0); n];
            let len = ch.len();
            for i in 0..len {
                let w = 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / len as f64).cos());
                buf[i].re = f64::from(ch[i]) * w;
            }
            fft.process(&mut buf);
            for k in 1..=n / 2 {
                let f = k as f64 * df;
                if !(20.0..=20_000.0).contains(&f) {
                    continue;
                }
                let p = buf[k].norm_sqr();
                total += p;
                if (56.1..=70.7).contains(&f) {
                    band += p;
                }
            }
        }
        10.0 * (band / total.max(1e-30)).log10()
    };

    let cut = share_63_db(&unfiltered) - share_63_db(preset);
    println!("{name:18} the high-pass takes {cut:.2} dB off 63 Hz under C4 to G4");
    if cut > 12.0 {
        return Vec::new();
    }
    vec![format!("{name}: sub_fundamental_hpf cuts C4-G4's 63 Hz band by {cut:.2} dB, bar 12")]
}
