//! The key and the pedals: what a damper does to the string at every position
//! of the pedal, what the hammer does when it is asked for twice, and which
//! gestures make a mechanical noise (`DECISIONS.md` 610-614).

use piano_emulator::calibrate::MechanismCalibration;
use piano_emulator::engine::Engine;
use piano_emulator::noise::NoiseShapes;
use piano_emulator::pedal::PedalState;
use piano_emulator::preset::Preset;
use piano_emulator::resonance::ResonanceBus;
use piano_emulator::soundboard::Soundboard;
use piano_emulator::types::{
    key_index, Event, PedalEvent, BLOCK, FIRST_UNDAMPED_KEY, HIGHEST_KEY, LOWEST_KEY, SAMPLE_RATE,
};
use piano_emulator::voice::Voice;

fn shipped(name: &str) -> Preset {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../presets/{name}.toml"));
    Preset::load(&path).expect("the shipped preset loads")
}

fn salamander() -> Preset {
    shipped("salamander-c5")
}

fn db(amplitude: f64) -> f64 {
    20.0 * amplitude.max(1.0e-15).log10()
}

fn rms(y: &[f32]) -> f64 {
    (y.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / y.len() as f64).sqrt()
}

fn peak(y: &[f32]) -> f64 {
    y.iter().fold(0.0f64, |m, &x| m.max(f64::from(x.abs())))
}

fn blocks(seconds: f32) -> usize {
    (seconds * SAMPLE_RATE / BLOCK as f32) as usize
}

/// The strings of some keys, their dampers and the sympathetic bus, with no
/// mechanism noise and no board to read them through.
struct Strings {
    voices: Vec<Voice>,
    bus: ResonanceBus,
    board: Soundboard,
    pedals: PedalState,
}

impl Strings {
    fn new(preset: &Preset, keys: impl Iterator<Item = u8>) -> Strings {
        let shapes = NoiseShapes::new(&preset.noise);
        let silent = MechanismCalibration::silent();
        Strings {
            voices: keys.map(|k| Voice::new(k, preset, &shapes, &silent)).collect(),
            bus: ResonanceBus::from_preset(preset),
            board: Soundboard::new(&preset.soundboard),
            pedals: PedalState::new(),
        }
    }

    fn voice(&mut self, key: u8) -> &mut Voice {
        self.voices.iter_mut().find(|v| v.key() == key).expect("a key of the rig")
    }

    fn on(&mut self, key: u8, vel: u16) {
        let pedals = std::mem::take(&mut self.pedals);
        self.voice(key).note_on(vel, &pedals, 0);
        self.pedals = pedals;
    }

    fn off(&mut self, key: u8, vel: u16) {
        let pedals = std::mem::take(&mut self.pedals);
        self.voice(key).note_off(vel, &pedals, 0);
        self.pedals = pedals;
    }

    fn sustain(&mut self, value: f32) {
        self.pedals.set_sustain(value);
        for v in &mut self.voices {
            v.update_dampers(&self.pedals);
        }
    }

    /// Renders `n` blocks. Returns `key`'s own output, and the energy of every
    /// other damped key's.
    fn render(&mut self, key: u8, n: usize) -> (Vec<f32>, f64) {
        let (mut own, mut halo) = (Vec::with_capacity(n * BLOCK), 0.0f64);
        for _ in 0..n {
            self.bus.begin_block();
            self.board.begin_block();
            let mut block = [0.0f32; BLOCK];
            for v in &mut self.voices {
                let mut out = [0.0f32; BLOCK];
                if v.process(&mut out, &self.bus, &mut self.board) {
                    self.bus.contribute(&out);
                    if v.key() == key {
                        block = out;
                    } else if v.key() < FIRST_UNDAMPED_KEY {
                        halo += out.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
                    }
                }
            }
            own.extend_from_slice(&block);
        }
        (own, halo)
    }
}

/// One key held for `hold` blocks, then its release over a pedal at `sustain`.
fn release(
    preset: &Preset,
    key: u8,
    vel: u16,
    hold: usize,
    release_vel: u16,
    sustain: f32,
) -> Vec<f32> {
    let mut s = Strings::new(preset, key..=key);
    s.sustain(sustain);
    s.on(key, vel);
    s.render(key, hold);
    s.off(key, release_vel);
    s.render(key, blocks(2.1)).0
}

/// More pedal never makes a released note quieter, whenever it is listened to,
/// and the two ends of the travel are where the travel leads: a pedal barely
/// touched releases like no pedal, one barely short of the floor holds like a
/// full one.
///
/// The felt's limit used to stand at a fixed fraction of the pre-release level
/// for as long as the damper rested anywhere but on its seat: -29 dB at a tenth
/// of a second for a C3 released over CC 64 = 1, against -6 with no pedal.
#[test]
fn more_pedal_never_makes_a_released_note_quieter() {
    const TOUCH: f32 = 1.0e-6;
    const PEDALS: [f32; 14] = [
        0.0,
        TOUCH,
        0.008,
        0.05,
        0.1,
        0.2,
        0.315,
        0.5,
        0.65,
        0.8,
        0.9,
        0.992,
        1.0 - TOUCH,
        1.0,
    ];
    const AT: [f32; 9] = [0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.5, 1.0, 1.9];
    for (preset, key, vel, hold, release_vel) in [
        (salamander(), 48u8, 90u16, 375, 64u16),
        (salamander(), 60, 120, 375, 1),
        (salamander(), 78, 90, 75, 1),
        (Preset::default(), 24, 90, 10, 30),
        // The worst of a scan over the compass: soft, low, a half pedal.
        (Preset::default(), 24, 20, 75, 64),
        (Preset::default(), 36, 100, 375, 64),
        (Preset::default(), 48, 60, 375, 1),
        (Preset::default(), 72, 100, 375, 127),
    ] {
        // Whole periods, or a bass note's level is a matter of its phase.
        let period = 1.0 / preset.string_params(key).f0;
        let window = (period * (0.02 / period).ceil() * SAMPLE_RATE) as usize;
        let rows: Vec<Vec<f64>> = PEDALS
            .iter()
            .map(|&p| {
                let y = release(&preset, key, vel, hold, release_vel, p);
                AT.iter()
                    .map(|&t| {
                        let from = ((t * SAMPLE_RATE) as usize).saturating_sub(window / 2);
                        db(rms(&y[from..from + window]))
                    })
                    .collect()
            })
            .collect();
        for (i, &t) in AT.iter().enumerate() {
            let level = |p: usize| rows[p][i];
            if level(0) < -110.0 {
                continue;
            }
            for p in 1..PEDALS.len() {
                let loudest = (0..p).map(level).fold(f64::MIN, f64::max);
                assert!(
                    level(p) > loudest - 1.5,
                    "key {key} vel {vel}/{release_vel}, {t} s after the note-off: {:.1} dB at \
                     pedal {} against {loudest:.1} with less",
                    level(p),
                    PEDALS[p]
                );
            }
            let (low, high) = (level(2) - level(0), level(13) - level(11));
            assert!(
                low < 1.5 && high < 1.5,
                "key {key} vel {vel}/{release_vel}, {t} s: the last step of the pedal is \
                 {low:.1} dB at the bottom and {high:.1} at the top"
            );
            let (low, high) = (level(1) - level(0), level(13) - level(12));
            assert!(
                low.abs() < 0.1 && high.abs() < 0.1,
                "key {key} vel {vel}/{release_vel}, {t} s: a pedal off its stop by nothing \
                 changes the level by {low:.2} dB at the bottom and {high:.2} at the top"
            );
        }
    }
}

/// A pedal lifted over a third of a second, moving in every block, damps less at
/// every instant than one lifted at once — and is never quieter for it: the felt
/// follows the string, and not the level it had when the movement began.
#[test]
fn a_slowly_lifted_pedal_never_leaves_less_than_a_quick_one() {
    let preset = salamander();
    let lift = |seconds: f32| {
        let mut s = Strings::new(&preset, 48..=48);
        s.sustain(1.0);
        s.on(48, 100);
        s.render(48, blocks(0.5));
        s.off(48, 64);
        let steps = blocks(seconds).max(1) as f32;
        let mut y = Vec::new();
        for b in 0..blocks(0.6) {
            s.sustain(1.0 - (b + 1) as f32 / steps);
            y.extend(s.render(48, 1).0);
        }
        let window = (0.02 * SAMPLE_RATE) as usize;
        y.chunks_exact(window).map(|c| db(rms(c))).collect::<Vec<f64>>()
    };
    for (i, (slow, quick)) in lift(0.33).iter().zip(lift(0.0)).enumerate() {
        assert!(
            *slow > quick - 1.0,
            "{} ms into the lift: {slow:.1} dB against {quick:.1} with the pedal let go",
            20 * i
        );
    }
}

/// The halo is as loud one controller step from a full pedal as the extra
/// damping makes it, and it does not remember what was played before.
///
/// An unstruck string's first faint answer used to become the level the felt
/// limited it to: 8 to 9 dB between CC 64 = 127 and 126.
#[test]
fn the_halo_is_continuous_at_full_pedal_and_has_no_memory() {
    const STRUCK: u8 = 48;
    let preset = salamander();
    let halo = |sustain: f32, played: bool| {
        let mut s = Strings::new(&preset, LOWEST_KEY..=HIGHEST_KEY);
        let others = (LOWEST_KEY..FIRST_UNDAMPED_KEY).filter(|&k| k != STRUCK);
        if played {
            for k in others.clone() {
                s.on(k, 80);
            }
            s.render(STRUCK, 40);
            for k in others {
                s.off(k, 64);
            }
            // Every damped string has long gone idle; the top octaves have not.
            s.render(STRUCK, blocks(12.0));
        }
        s.sustain(sustain);
        s.render(STRUCK, 20);
        s.on(STRUCK, 100);
        10.0 * s.render(STRUCK, blocks(2.0)).1.log10()
    };
    let full = halo(1.0, false);
    let near = halo(126.0 / 127.0, false);
    assert!(
        (0.0..1.0).contains(&(full - near)),
        "the halo reads {full:.1} dB at a full pedal and {near:.1} one step from it"
    );
    let after = halo(126.0 / 127.0, true);
    assert!(
        (after - near).abs() < 0.5,
        "the halo reads {near:.1} dB on a fresh instrument and {after:.1} on a played one"
    );
}

/// A string that has gone silent answers its neighbours the same however it was
/// last struck: with the una corda or without, softly or hard.
#[test]
fn the_halo_does_not_remember_the_last_blow() {
    let answer = |vel: u16, una: bool| {
        let mut s = Strings::new(&Preset::default(), [36u8, 48].into_iter());
        s.pedals.set_una_corda(una);
        s.on(48, vel);
        s.render(36, 40);
        s.off(48, 64);
        s.pedals.set_una_corda(false);
        s.render(36, blocks(8.0));
        s.sustain(126.0 / 127.0);
        s.render(36, 20);
        s.on(36, 100);
        10.0 * s.render(36, blocks(2.0)).1.log10()
    };
    let nominal = answer(64, false);
    for (vel, una) in [(80, true), (1, false), (127, false)] {
        let after = answer(vel, una);
        assert!(
            (nominal - after).abs() < 0.05,
            "C3 answers C2 at {nominal:.2} dB, and at {after:.2} after velocity {vel}, una corda {una}"
        );
    }
}

/// The settling of the felt ends, whatever the position it settles at: every
/// neighbouring pedal lets a released string answer the next note alike.
#[test]
fn a_released_string_goes_on_answering_at_every_pedal() {
    let answer = |cc: f32| {
        let mut s = Strings::new(&Preset::default(), [36u8, 48].into_iter());
        s.sustain(cc / 127.0);
        let pedals = std::mem::take(&mut s.pedals);
        s.voice(48).key_down(1, &pedals, 0);
        s.pedals = pedals;
        s.on(36, 5);
        s.render(36, 24);
        s.off(48, 1);
        s.render(36, 80);
        s.on(36, 127);
        10.0 * s.render(36, 100).1.log10()
    };
    let levels: Vec<f64> = (40..=72).map(|cc| answer(cc as f32)).collect();
    for (cc, pair) in (40..).zip(levels.windows(2)) {
        assert!(
            (pair[1] - pair[0]).abs() < 1.0,
            "C3 answers at {:.1} dB over CC 64 = {cc} and at {:.1} one step on",
            pair[0],
            pair[1]
        );
    }
}

/// Una corda's hammer misses a string, not that string's share of the blow: a
/// key with a string more than its neighbour is no quieter for it, as it was by
/// 3 dB from B1 to C2 — and the pedal is still softer and darker.
#[test]
fn una_corda_is_softer_without_a_step_at_the_string_breaks() {
    let strike = |preset: &Preset, key: u8, vel: u16, una: bool| {
        let mut s = Strings::new(preset, key..=key);
        s.pedals.set_una_corda(una);
        s.on(key, vel);
        let (y, _) = s.render(key, blocks(0.2));
        let slope: Vec<f32> = y.windows(2).map(|w| w[1] - w[0]).collect();
        (db(rms(&y)), db(rms(&slope)) - db(rms(&y)))
    };
    for (name, preset) in [
        ("default", Preset::default()),
        ("salamander-c5", salamander()),
        ("upright-parlour", shipped("upright-parlour")),
    ] {
        let strings = |k: u8| preset.string_params(k).unison;
        let breaks: Vec<u8> = (LOWEST_KEY + 1..=HIGHEST_KEY)
            .filter(|&k| strings(k) != strings(k - 1))
            .collect();
        assert!(breaks.len() >= 2, "{name} has no string-count breaks to look at");
        for vel in [30, 80, 120] {
            for &key in &breaks {
                let step = |una| strike(&preset, key, vel, una).0 - strike(&preset, key - 1, vel, una).0;
                let (full, una) = (step(false), step(true));
                println!("{name} key {key} vel {vel}: a string more {full:+.2} dB, una corda {una:+.2}");
                // The hammer under the pedal goes from one string met to two where
                // the normal one goes from two to three, by at most 6.0 - 3.5 dB
                // more, strings in phase: that is the margin over its own normal
                // strike. It may be no quieter for a string gained; from one
                // string to two it gains none, the one it meets being on either
                // side, and falls short of the normal strike by 3 dB at most,
                // strings adding as power (5.2 when the missed string's share of
                // the blow was lost).
                let no_quieter = if strings(key - 1) == 1 {
                    una - full > -3.0
                } else {
                    una > -1.0
                };
                assert!(
                    no_quieter && una - full < 2.5,
                    "{name}, vel {vel}: at key {key} the unison gains a string: {full:+.1} dB, \
                     and {una:+.1} under una corda"
                );
            }
        }
    }
    let preset = Preset::default();
    let keys = (LOWEST_KEY..=HIGHEST_KEY).step_by(3);
    let n = keys.clone().count() as f64;
    let (level, colour) = keys.fold((0.0, 0.0), |(level, colour), k| {
        let (full, una) = (strike(&preset, k, 80, false), strike(&preset, k, 80, true));
        (level + (una.0 - full.0) / n, colour + (una.1 - full.1) / n)
    });
    println!("una corda: {level:+.2} dB, brightness {colour:+.2} dB");
    assert!(level < -0.2, "una corda changes the level by {level:+.2} dB");
    assert!(colour < -0.2, "una corda changes the brightness by {colour:+.2} dB");
}

/// A second blow a block into the first one's contact, softer or harder, leaves
/// the louder of the two what it is: exactly, when that came first, and to the
/// interference of two blows on one string when it did not.
#[test]
fn both_orders_of_two_blows_in_one_contact_keep_the_louder() {
    let preset = salamander();
    let level = |key: u8, blows: &[u16]| {
        let mut s = Strings::new(&preset, key..=key);
        let mut y = Vec::new();
        for &vel in blows {
            s.on(key, vel);
            y.extend(s.render(key, 1).0);
        }
        y.extend(s.render(key, 100 - blows.len()).0);
        db(rms(&y))
    };
    for key in (24..=60).step_by(4) {
        for (soft, loud) in [(20, 60), (30, 100), (60, 110)] {
            let alone = level(key, &[loud]);
            // Contacts are shorter than a block from the tenor up.
            let mut hammer = piano_emulator::hammer::Hammer::new(preset.hammer_params(key));
            hammer.strike_midi(loud);
            if hammer.pulse().len() > BLOCK {
                assert_eq!(level(key, &[loud, soft]), alone, "key {key}: {loud}, then {soft}");
            }
            let harder = level(key, &[soft, loud]) - alone;
            println!("key {key}: {soft} then {loud} is {harder:+.2} dB");
            assert!(
                (-2.0..4.0).contains(&harder),
                "key {key}: {soft}, then {loud}, is {harder:+.1} dB from {loud} alone"
            );
        }
    }
}

/// The una corda's strings are the ones its blow reaches from the first sample
/// of the contact to the last, also when the contact is shorter than a block.
#[test]
fn una_corda_shapes_the_whole_blow() {
    use piano_emulator::{hammer::Hammer, string::PianoString};
    let mut preset = Preset::default();
    preset.voicing.longitudinal_gain = 0.0;
    for key in [28u8, 60, 84] {
        let mut s = Strings::new(&preset, key..=key);
        s.sustain(1.0);
        s.render(key, 10);
        s.pedals.set_una_corda(true);
        s.on(key, 80);
        let (y, _) = s.render(key, 3);

        let mut string = PianoString::new(
            preset.string_params(key),
            &preset.voicing,
            preset.partial_shaping(key),
        );
        string.set_strike(true, 80);
        let mut hammer = Hammer::new(preset.hammer_params(key));
        hammer.set_una_corda(true);
        hammer.strike_midi(80);
        let mut want = [0.0f32; 3 * BLOCK];
        for block in want.chunks_exact_mut(BLOCK) {
            hammer.add_pulse(string.excitation_mut(), 0, 1.0);
            hammer.advance(BLOCK);
            string.process(block);
        }
        let error: Vec<f32> = y.iter().zip(&want).map(|(a, b)| a - b).collect();
        assert!(
            db(rms(&error)) < db(rms(&want)) - 100.0,
            "key {key}: the voice is {:.0} dB from its own una corda strike",
            db(rms(&error)) - db(rms(&want))
        );
    }
}

/// Plays `events` (block, event) and returns the left and right channels in one.
fn play(preset: &Preset, events: &[(usize, Event)], n: usize) -> Vec<f32> {
    let (mut engine, _tx) = Engine::new(preset);
    let mut y = Vec::with_capacity(2 * n * BLOCK);
    for b in 0..n {
        for (_, event) in events.iter().filter(|(at, _)| *at == b) {
            engine.handle_event(*event);
        }
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        engine.process(&mut l, &mut r);
        y.extend(l.iter().chain(&r));
    }
    y
}

/// Letting go of a key that is not down is not a gesture and makes no sound:
/// a sequencer's all-keys-off, or the host's own note-offs after a panic.
#[test]
fn a_note_off_for_a_key_that_is_up_is_silent() {
    let preset = Preset::default();
    let stray: Vec<(usize, Event)> = (0..128u8)
        .map(|key| (0, Event::NoteOff { key, vel: 64 }))
        .collect();
    assert_eq!(peak(&play(&preset, &stray, 40)), 0.0);

    // One release is one thump, however often it is sent.
    let once = [
        (0, Event::KeyDown { key: 60 }),
        (4, Event::NoteOff { key: 60, vel: 64 }),
    ];
    let mut twice = once.to_vec();
    twice.push((10, Event::NoteOff { key: 60, vel: 64 }));
    assert_eq!(play(&preset, &once, 60), play(&preset, &twice, 60));
}

/// Two note-ons for one key inside one hammer contact are one blow, the harder
/// one: in whichever order they come in one block, and when the softer comes
/// while the hammer is still on the string.
#[test]
fn a_second_note_on_during_contact_never_weakens_the_blow() {
    let preset = salamander();
    let on = |vel| Event::NoteOn { key: 28, vel };
    let alone = play(&preset, &[(0, on(100))], 100);
    assert_eq!(alone, play(&preset, &[(0, on(100)), (0, on(20))], 100));
    assert_eq!(alone, play(&preset, &[(0, on(20)), (0, on(100))], 100));
    // This key's contact is four milliseconds, a block and a half.
    assert_eq!(alone, play(&preset, &[(0, on(100)), (1, on(20))], 100));

    // ... and hammering a key every block is bounded by the hardest blow.
    let storm: Vec<(usize, Event)> = (0..300).map(|b| (b, on(127))).collect();
    let y = play(&preset, &storm, 400);
    let one = peak(&play(&preset, &[(0, on(127))], 100));
    assert!(
        y.iter().all(|x| x.is_finite()) && peak(&y) < 8.0 * one,
        "three hundred note-ons peak at {} against {one} for one",
        peak(&y)
    );
}

/// A damper the pedal moves takes the pedal's time over it, not the time the
/// key's release velocity would have given it when the key came up.
#[test]
fn the_pedal_drops_the_dampers_at_its_own_rate() {
    let landing = |release_vel: u16| {
        let mut s = Strings::new(&Preset::default(), 60..=60);
        s.sustain(1.0);
        s.on(60, 90);
        s.render(60, 40);
        s.off(60, release_vel);
        s.render(60, 40);
        s.sustain(0.0);
        (1..100)
            .find(|_| {
                s.render(60, 1);
                s.voice(60).string().damper() >= 1.0
            })
            .expect("the damper never landed")
    };
    let nominal = landing(64);
    assert_eq!((landing(1), landing(127)), (nominal, nominal));

    // A key's own slow release is still slow, also when the pedal stirs.
    let mut s = Strings::new(&Preset::default(), 60..=60);
    s.on(60, 90);
    s.render(60, 40);
    s.off(60, 1);
    s.render(60, 2);
    s.sustain(0.05);
    s.render(60, nominal + 2);
    assert!(
        s.voice(60).string().damper() < 0.8,
        "a touch of the pedal hurried a slow release"
    );
}

/// ... and one the pedal is still lifting when its key comes up goes on at the
/// pedal's rate: the key has nothing to let fall.
#[test]
fn a_release_under_a_rising_pedal_does_not_hurry_or_hold_the_damper() {
    let lift = |release_vel: u16| {
        let mut s = Strings::new(&Preset::default(), 60..=60);
        s.sustain(1.0);
        s.on(60, 90);
        s.render(60, 1);
        s.off(60, release_vel);
        (0..5)
            .map(|_| {
                s.render(60, 1);
                s.voice(60).string().damper()
            })
            .collect::<Vec<f32>>()
    };
    let nominal = lift(64);
    assert_eq!((lift(1), lift(127)), (nominal.clone(), nominal));
}

/// The pedal coming up on a key's slow release takes the damper with it from
/// wherever the key has let it get to, and does not ask whether it had landed on
/// the half pedal yet. It did, and a 128th of pedal was 10 dB for 20 ms.
#[test]
fn the_pedal_coming_up_meets_a_slow_release_without_a_step() {
    let preset = salamander();
    for (release_vel, cc, wait) in [(1, 79, 7), (1, 45, 12), (20, 82, 3)] {
        let level = |cc: u8| {
            let mut s = Strings::new(&preset, 78..=78);
            s.sustain(f32::from(cc) / 127.0);
            s.on(78, 90);
            s.render(78, 100);
            s.off(78, release_vel);
            s.render(78, wait);
            s.sustain(0.0);
            let y = s.render(78, 20).0;
            [576, 1152].map(|from| db(rms(&y[from..from + 1008])))
        };
        for (a, b) in level(cc).into_iter().zip(level(cc + 1)) {
            assert!((a - b).abs() < 1.5, "release {release_vel}, CC 64 = {cc}: {a:.2}, then {b:.2} dB");
        }
    }
}

/// The six-second rumble of a pedal going down is the undamped strings', and
/// goes when their dampers come back; and a pedal resting where the tray goes
/// over does not rattle it.
#[test]
fn the_pedals_rumble_ends_with_the_pedal_and_does_not_chatter() {
    let sustain = |cc: f32| Event::Pedal(PedalEvent::Sustain(cc / 127.0));
    for preset in [Preset::default(), salamander()] {
        let n = 750;
        let late = |events: &[(usize, Event)]| rms(&play(&preset, events, n)[2 * BLOCK * 600..]);
        let held = late(&[(0, sustain(127.0))]);
        let lifted = late(&[(0, sustain(127.0)), (190, sustain(0.0))]);
        assert!(held > 0.0, "the pedal made no sound");
        assert!(
            db(lifted) < db(held) - 40.0,
            "1.1 s after pedal-up the rumble is at {:.1} dB, {:.1} with the pedal held",
            db(lifted),
            db(held)
        );

        // Sostenuto holds up what the sustain pedal raised, until it goes too.
        let sostenuto = |on: bool| Event::Pedal(PedalEvent::Sostenuto(on));
        let caught = [(0, sustain(127.0)), (100, sostenuto(true)), (190, sustain(0.0))];
        assert!((db(late(&caught)) - db(held)).abs() < 1.0, "no damper came back");
        let dropped = [caught[0], caught[1], caught[2], (191, sostenuto(false))];
        assert!(db(late(&dropped)) < db(held) - 40.0, "every damper came back");

        let once = play(&preset, &[(0, sustain(64.0))], 200);
        let flicker: Vec<(usize, Event)> = (0..100)
            .map(|b| (b, sustain(if b % 2 == 0 { 64.0 } else { 63.0 })))
            .collect();
        assert_eq!(once, play(&preset, &flicker, 200), "the tray chattered");
    }
}

/// Sostenuto's rail catches the dampers that are up when it comes, whoever
/// raised them: where they are, and not where the sustain pedal is sending them.
#[test]
fn sostenuto_catches_the_dampers_that_are_up() {
    let sustain = |x: f32| Event::Pedal(PedalEvent::Sustain(x));
    let sostenuto = |on: bool| Event::Pedal(PedalEvent::Sostenuto(on));
    let (mut engine, _tx) = Engine::new(&Preset::default());
    let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
    let c4 = key_index(60).unwrap();

    // A sounding key and one that has never been touched.
    engine.handle_event(sustain(1.0));
    engine.handle_event(Event::NoteOn { key: 60, vel: 90 });
    engine.handle_event(Event::NoteOff { key: 60, vel: 64 });
    for _ in 0..10 {
        engine.process(&mut l, &mut r);
    }
    engine.handle_event(sostenuto(true));
    engine.handle_event(sustain(0.0));
    assert_eq!(engine.pedals().damper_amount(c4, false), 0.0);
    assert_eq!(engine.pedals().damper_amount(0, false), 0.0);
    engine.handle_event(sostenuto(false));
    assert_eq!(engine.pedals().damper_amount(c4, false), 1.0);

    // On their way down, a quarter of it gone: still up.
    engine.process(&mut l, &mut r);
    engine.handle_event(sostenuto(true));
    assert_eq!(engine.pedals().damper_amount(c4, false), 0.0);
    engine.handle_event(sostenuto(false));

    // Seated, and only told to rise: not up yet.
    for _ in 0..10 {
        engine.process(&mut l, &mut r);
    }
    engine.handle_event(sustain(1.0));
    engine.handle_event(sostenuto(true));
    engine.handle_event(sustain(0.0));
    assert_eq!(engine.pedals().damper_amount(c4, false), 1.0);

    // Restoring both pedals to a fresh engine is not the gesture.
    engine.handle_event(Event::AllOff);
    engine.set_pedals_silent(1.0, true, false);
    engine.handle_event(sustain(0.0));
    assert_eq!(engine.pedals().damper_amount(c4, false), 1.0);
}
