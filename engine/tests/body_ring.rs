//! What the body does after the blow: 50-250 Hz under a treble note, where none of its own
//! partials are (`DECISIONS.md` 660).

use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::{Event, SAMPLE_RATE};
use piano_emulator::Preset;
use rustfft::{num_complex::Complex64, FftPlanner};
use std::path::PathBuf;

const PRESETS: [&str; 7] = [
    "bright-stage",
    "concert-grand-d",
    "default",
    "felt-intimate",
    "salamander-c5",
    "upright-parlour",
    "vintage-honkytonk",
];

fn load(name: &str) -> Preset {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets");
    Preset::load(&dir.join(format!("{name}.toml"))).expect("shipped preset")
}

fn strike(preset: &Preset, key: u8, vel: u16) -> [Vec<f32>; 2] {
    let on = [RenderEvent::new(0.0, Event::NoteOn { key, vel })];
    render_to_buffer(preset, &on, 2.5).into()
}

/// Mean power of 50-250 Hz between two times (s), both ears, dB.
fn low_db(ears: &[Vec<f32>; 2], from: f32, to: f32) -> f64 {
    band_db(ears, from, to, 50..250)
}

fn band_db(ears: &[Vec<f32>; 2], from: f32, to: f32, hz: std::ops::Range<usize>) -> f64 {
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

/// 100-200 ms after the strike the recorded low band is 14, 21 and 26 dB under the note, on
/// an upright and two grands. The plate alone leaves it 66 and more under.
#[test]
fn the_body_rings_on_after_the_blow_on_every_shipped_preset() {
    for name in PRESETS {
        let preset = load(name);
        for key in [72, 84, 96] {
            let ears = strike(&preset, key, 80);
            let ring = low_db(&ears, 0.1, 0.2);
            let held = ring - band_db(&ears, 0.0, 0.5, 50..20_000);
            let fell = ring - low_db(&ears, 0.4, 0.5);
            println!(
                "{name:18} {key} 100-200 ms {held:+.1} dB re the note, then {fell:.1} in 0.3 s"
            );
            assert!((-36.0..-6.0).contains(&held), "{name} {key}: {held:+.1} dB");
            // T60 0.5 to 1.4 s.
            assert!(
                (13.0..36.0).contains(&fell),
                "{name} {key}: fell {fell:.1} dB"
            );
        }
    }
}

/// The recorded grand's ring at 200-500 ms, re the note's fundamental, dB: `salamander-c5`'s
/// own source, layers 9-11, floor removed, less 2 dB for the room (`DECISIONS.md` 660).
/// C6 is left out: two recorded grands differ by 17 dB there.
#[test]
fn the_grands_ring_is_within_4_db_of_its_recording() {
    let preset = load("salamander-c5");
    for (key, hz, recorded) in [(60, 261.6, -37.9), (72, 523.3, -43.6), (96, 2093.0, -26.0)] {
        let ears = strike(&preset, key, 80);
        let low = band_db(&ears, 0.2, 0.5, 50..250.min((0.8 * hz) as usize));
        let note = band_db(&ears, 0.0, 0.5, (0.9 * hz) as usize..(1.1 * hz) as usize);
        let off = low - note - recorded;
        println!("{key} {:.1} dB, {off:+.1} re the recording", low - note);
        assert!(off.abs() < 4.0, "{key}: {off:+.1} dB");
    }
}

/// The ring comes in after the strike, stays under 300 Hz, and does not move the action's
/// level, which is quoted against a strike.
#[test]
fn the_ring_leaves_the_attack_the_treble_and_the_action_alone() {
    for name in PRESETS {
        let preset = load(name);
        let mut still = preset.clone();
        still.soundboard.body_mix = 0.0;
        for (key, vel) in [
            (24, 30),
            (24, 80),
            (60, 80),
            (107, 30),
            (108, 15),
            (108, 80),
        ] {
            let (with, without) = (strike(&preset, key, vel), strike(&still, key, vel));
            let attack = |x: &[Vec<f32>; 2]| -> f32 {
                let power: f32 = x.iter().flat_map(|x| &x[..2400]).map(|v| v * v).sum();
                10.0 * power.log10()
            };
            let attack = attack(&with) - attack(&without);
            let treble =
                band_db(&with, 0.0, 0.45, 300..20_000) - band_db(&without, 0.0, 0.45, 300..20_000);
            println!("{name:18} {key}/{vel} attack {attack:+.2} dB, over 300 Hz {treble:+.2}");
            assert!(attack.abs() < 0.3, "{name} {key}/{vel}: {attack:+.2} dB");
            assert!(treble.abs() < 0.3, "{name} {key}/{vel}: {treble:+.2} dB");
        }
        let press = |p: &Preset| {
            render_to_buffer(p, &[RenderEvent::new(0.0, Event::KeyDown { key: 21 })], 0.5)
        };
        assert!(press(&preset) == press(&still), "{name}: the action moved");
    }
}

/// It is the blow the body answers, not the note: the same in both ears, about as loud under
/// a treble key as under a middle one, and gone from a note that is still held.
#[test]
fn the_ring_follows_the_blow_and_not_the_note() {
    let preset = load("default");
    let mut still = preset.clone();
    still.soundboard.body_mix = 0.0;
    let ring = |key: u8, vel: u16| -> [Vec<f32>; 2] {
        let (with, without) = (strike(&preset, key, vel), strike(&still, key, vel));
        [0, 1].map(|c| {
            with[c]
                .iter()
                .zip(&without[c])
                .map(|(a, b)| a - b)
                .collect()
        })
    };
    let level = |key, vel| low_db(&ring(key, vel), 0.1, 0.2);

    let middle = ring(60, 80);
    let apart = middle[0].iter().zip(&middle[1]);
    let apart = apart.fold(0.0f32, |m, (l, r)| m.max((l - r).abs()));
    let loud = middle[0].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(loud > 1.0e-4 && apart < loud * 1.0e-3, "{apart} of {loud}");
    assert!(low_db(&middle, 0.1, 0.2) - low_db(&middle, 2.0, 2.5) > 60.0);

    let keys = level(60, 80) - level(96, 80);
    assert!((0.0..6.0).contains(&keys), "C4 over C7: {keys:.1} dB");
    let blow = level(84, 115) - level(84, 40);
    let struck =
        low_db(&strike(&still, 84, 115), 0.0, 0.05) - low_db(&strike(&still, 84, 40), 0.0, 0.05);
    assert!((blow - struck).abs() < 1.5, "{blow:.1} dB for {struck:.1}");
}
