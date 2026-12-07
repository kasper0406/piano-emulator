//! The strings' own side (`[voicing.mics.unison_field]`, `DECISIONS.md` 548)
//! under the two gestures that change a held note without a new blow: the
//! damper landing and the una corda (`DECISIONS.md` 590-592).
//!
//! Both read the **field's own side** — the shipped preset's difference
//! channel minus the same render's without the section. The mid, the board
//! and the polarization image are the same in the two renders (the mono to
//! `f32` rounding, `render.rs`), so what is left is exactly what the field
//! adds, with nothing of the parent's image in it.

use piano_emulator::preset::Preset;
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::{Event, PedalEvent, SAMPLE_RATE};
use std::path::PathBuf;

fn shipped() -> Preset {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets/salamander-c5.toml");
    let preset = Preset::load(&path).expect("presets/salamander-c5.toml loads");
    assert!(
        preset
            .voicing
            .mics
            .as_ref()
            .is_some_and(|m| m.unison_field.is_some()),
        "the shipped preset no longer carries a unison field"
    );
    preset
}

fn without_field(preset: &Preset) -> Preset {
    let mut p = preset.clone();
    p.voicing.mics.as_mut().expect("a pair").unison_field = None;
    p
}

/// The mid of one render and the field's own side, the difference of two.
struct Reading {
    mid: Vec<f32>,
    field_side: Vec<f32>,
}

fn read(preset: &Preset, events: &[RenderEvent], seconds: f32) -> Reading {
    let (l, r) = render_to_buffer(preset, events, seconds);
    let (l0, r0) = render_to_buffer(&without_field(preset), events, seconds);
    Reading {
        mid: l0.iter().zip(&r0).map(|(a, b)| 0.5 * (a + b)).collect(),
        field_side: (0..l.len())
            .map(|i| 0.5 * ((l[i] - r[i]) - (l0[i] - r0[i])))
            .collect(),
    }
}

fn energy(x: &[f32], from_s: f32, to_s: f32) -> f64 {
    let (a, b) = (
        (from_s * SAMPLE_RATE) as usize,
        (to_s * SAMPLE_RATE) as usize,
    );
    x[a..b].iter().map(|&v| f64::from(v) * f64::from(v)).sum()
}

fn db(ratio: f64) -> f64 {
    10.0 * ratio.log10()
}

/// Keys of two and three strings across the compass the field reads, struck
/// one after another two seconds apart so that one render carries them all.
const RELEASE_KEYS: [u8; 4] = [36, 48, 60, 72];
const SPACING_S: f32 = 2.0;
const RELEASE_AT_S: f32 = 0.3;

/// The damper reaches every string of the group through the same felt, and
/// it reaches the field's side through the same states it reaches the mid
/// through: so whatever a release does to the mid it does to the side. Read
/// per key, as a release against the same note held: the field's side falls
/// as far as the mid does — no less, which would be the side outliving the
/// damper, and no more, which would be the side cut off with it.
///
/// The bar is ±1.5 dB because the side and the mid weight the partials
/// differently and the damper's grip does not weigh them all alike
/// (`voicing.damper_weight`), so a broadband ratio of ratios moves by the
/// spectral share alone. Measured, the eight readings run from **−1.05 to
/// +0.23 dB**, on `347d574` and after item 590 alike: the release defect the
/// review of PR 11 reported is not this (`DECISIONS.md` 591).
#[test]
fn the_damper_damps_the_strings_side_as_it_damps_their_sum() {
    let preset = shipped();
    for key in RELEASE_KEYS {
        assert!(
            preset.string_params(key).unison >= 2,
            "key {key} has one string"
        );
    }
    let strikes = |release: f32| -> Vec<RenderEvent> {
        let mut ev = Vec::new();
        for (i, &key) in RELEASE_KEYS.iter().enumerate() {
            let t = i as f32 * SPACING_S;
            ev.push(RenderEvent::new(t, Event::NoteOn { key, vel: 100 }));
            ev.push(RenderEvent::new(
                t + release,
                Event::NoteOff { key, vel: 64 },
            ));
        }
        ev
    };
    let seconds = RELEASE_KEYS.len() as f32 * SPACING_S;
    let held = read(&preset, &strikes(1.0), seconds);
    let released = read(&preset, &strikes(RELEASE_AT_S), seconds);
    let mut range = (f64::INFINITY, f64::NEG_INFINITY);
    for (i, &key) in RELEASE_KEYS.iter().enumerate() {
        let off = i as f32 * SPACING_S + RELEASE_AT_S;
        for (from, to) in [(0.05f32, 0.15f32), (0.30, 0.40)] {
            let (a, b) = (off + from, off + to);
            let side_held = energy(&held.field_side, a, b);
            assert!(
                side_held > 1.0e-3 * energy(&held.mid, a, b),
                "key {key} +{from} s: the field's side is too quiet to read"
            );
            let mid_fall = db(energy(&released.mid, a, b) / energy(&held.mid, a, b));
            let side_fall = db(energy(&released.field_side, a, b) / side_held);
            assert!(
                mid_fall < -1.0,
                "key {key} +{from} s: the damper did not land"
            );
            let excess = side_fall - mid_fall;
            range = (range.0.min(excess), range.1.max(excess));
            assert!(
                excess.abs() < 1.5,
                "key {key} +{:.0} ms: the mid fell {mid_fall:.1} dB and the field's side \
                 {side_fall:.1}",
                from * 1000.0
            );
        }
    }
    eprintln!(
        "the field's side fell {:+.2} to {:+.2} dB more slowly than the mid",
        range.0, range.1
    );
}

/// **A bound, not a fit, and a known gap** (`DECISIONS.md` 591): the review
/// of PR 11 asked that pressing the una corda — two strings struck of three,
/// one of two — not by itself widen the image the field puts on a held note.
/// No recording in `data/` has the una corda down, so the bound is the
/// pedal-up note's own: the field's side over the mid, 0.5-2 s, may not rise.
///
/// It does, by **+9.9 / +4.7 / +2.2 dB** at C3 / C4 / C5 (`v75`, measured on
/// `347d574` and unchanged by item 590), and by as much at the two depths
/// measured: the struck vector's asymmetry puts about 20 dB more into the
/// group's antisymmetric modes — the una corda's longer aftersound — and
/// those are the modes whose side the departures read at up to `|h|` times
/// their mid (the rise at `depth` 0.13 and 0.53 agrees to 0.01 dB; other
/// depths were not measured). That is what the field says a piano with
/// per-string transfers does; whether a real one does is what the bound
/// cannot say. Held here with its numbers until an una corda recording or a
/// decision on the field's construction settles which. The 0.5 dB is room
/// for the reading, not for the effect, which is four to twenty times it.
#[test]
#[ignore = "known gap: una corda lifts the field's side 2-10 dB (DECISIONS.md 591)"]
fn una_corda_does_not_widen_the_strings_image() {
    let preset = shipped();
    for key in [48u8, 60, 72] {
        let plain = [RenderEvent::new(0.0, Event::NoteOn { key, vel: 75 })];
        let una = [
            RenderEvent::new(0.0, Event::Pedal(PedalEvent::UnaCorda(true))),
            RenderEvent::new(0.0, Event::NoteOn { key, vel: 75 }),
        ];
        let p = read(&preset, &plain, 2.0);
        let u = read(&preset, &una, 2.0);
        let up = db(energy(&p.field_side, 0.5, 2.0) / energy(&p.mid, 0.5, 2.0));
        let down = db(energy(&u.field_side, 0.5, 2.0) / energy(&u.mid, 0.5, 2.0));
        assert!(
            down <= up + 0.5,
            "key {key}: the field's side over the mid {up:.2} dB pedal up, {down:.2} dB \
             under the una corda"
        );
    }
}
