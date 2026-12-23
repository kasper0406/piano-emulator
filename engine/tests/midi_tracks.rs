//! Several tracks of one file playing the same key of the one piano.

use piano_emulator::midi::{parse, MidiPerformance};
use piano_emulator::preset::Preset;
use piano_emulator::render::render_to_buffer;
use piano_emulator::types::{Event, PedalEvent, SAMPLE_RATE};

/// 480 ticks are half a second at the default tempo.
const DIVISION: u16 = 480;

/// One track: `(tick, status, data 1, data 2)`, in order.
type Track<'a> = &'a [(u32, u8, u8, u8)];

fn file(tracks: &[Track]) -> MidiPerformance {
    let mut file = b"MThd\0\0\0\x06\0\x01".to_vec();
    file.extend_from_slice(&(tracks.len() as u16).to_be_bytes());
    file.extend_from_slice(&DIVISION.to_be_bytes());
    for track in tracks {
        let mut body = Vec::new();
        let mut now = 0;
        for &(tick, status, d1, d2) in *track {
            let delta = tick - now;
            now = tick;
            body.extend_from_slice(&[(delta >> 7) as u8 | 0x80, delta as u8 & 0x7f]);
            body.extend_from_slice(&[status, d1, d2]);
        }
        body.extend_from_slice(&[0, 0xff, 0x2f, 0]);
        file.extend_from_slice(b"MTrk");
        file.extend_from_slice(&(body.len() as u32).to_be_bytes());
        file.extend_from_slice(&body);
    }
    parse(&file).expect("parses")
}

/// The performance as `(tick, event)`.
fn events(p: &MidiPerformance) -> Vec<(u32, Event)> {
    let tick = |s: f32| (s * 2.0 * f32::from(DIVISION)).round() as u32;
    p.events.iter().map(|e| (tick(e.time_s), e.event)).collect()
}

/// RMS level of a stretch of the render, dBFS.
fn level(p: &MidiPerformance, from_s: f32, to_s: f32) -> f32 {
    let (l, r) = render_to_buffer(&Preset::default(), &p.events, to_s);
    let from = (from_s * SAMPLE_RATE) as usize;
    let power: f32 = l[from..].iter().chain(&r[from..]).map(|v| v * v).sum();
    10.0 * (power / (2 * (l.len() - from)) as f32).log10()
}

const fn on(key: u8, vel: u16) -> Event {
    Event::NoteOn { key, vel }
}

const fn off(key: u8, vel: u16) -> Event {
    Event::NoteOff { key, vel }
}

/// A key handed from one track to another at one tick is let go and struck
/// again, whichever of the two the file lists first.
#[test]
fn a_key_handed_between_tracks_sounds_in_either_track_order() {
    let first: Track = &[(0, 0x90, 60, 100), (480, 0x80, 60, 64)];
    let second: Track = &[(480, 0x90, 60, 100), (1920, 0x80, 60, 64)];
    for order in [[first, second], [second, first]] {
        let p = file(&order);
        assert_eq!(
            events(&p),
            [
                (0, on(60, 100)),
                (480, off(60, 64)),
                (480, on(60, 100)),
                (1920, off(60, 64))
            ]
        );
        let level = level(&p, 0.8, 1.2);
        println!("after the hand-over: {level:.1} dBFS");
        assert!(level > -45.0, "the second note was damped as it was struck");
    }
}

/// One hammer strikes once: a unison written in two tracks sounds as its louder
/// note, and lasts as long as its longer one.
#[test]
fn a_unison_is_one_strike_at_the_loudest_velocity() {
    let loud: Track = &[(0, 0x90, 60, 100), (480, 0x80, 60, 30)];
    let soft: Track = &[(0, 0x91, 60, 20), (960, 0x81, 60, 90)];
    for order in [[loud, soft], [soft, loud]] {
        assert_eq!(
            events(&file(&order)),
            [(0, on(60, 100)), (960, off(60, 90))]
        );
    }
}

/// The key comes up when the last part holding it lets go. A strike of a key
/// that is down is a strike.
#[test]
fn a_shared_key_is_released_by_its_last_holder() {
    let long: Track = &[(0, 0x90, 60, 80), (960, 0x80, 60, 70)];
    let inner: Track = &[(240, 0x90, 60, 90), (480, 0x80, 60, 64)];
    for order in [[long, inner], [inner, long]] {
        assert_eq!(
            events(&file(&order)),
            [(0, on(60, 80)), (240, on(60, 90)), (960, off(60, 70))]
        );
    }
}

/// A part holds a key once, however often it strikes it: its first note off lets
/// go, unless another part holds the key too.
#[test]
fn a_key_struck_twice_is_released_once() {
    let twice: Track = &[(0, 0x90, 60, 80), (240, 0x90, 60, 90), (480, 0x80, 60, 64)];
    let other: Track = &[(0, 0x91, 60, 70), (960, 0x81, 60, 50)];
    let strikes = [(0, on(60, 80)), (240, on(60, 90))];
    let alone = events(&file(&[twice]));
    assert_eq!(alone, [&strikes[..], &[(480, off(60, 64))]].concat());
    let shared = events(&file(&[twice, other]));
    assert_eq!(shared, [&strikes[..], &[(960, off(60, 50))]].concat());
}

/// Nor does its second note off let go of a key another part has struck at that
/// very tick.
#[test]
fn a_spare_note_off_does_not_end_another_parts_new_note() {
    let twice: Track = &[
        (0, 0x90, 60, 80),
        (240, 0x90, 60, 90),
        (480, 0x80, 60, 64),
        (720, 0x80, 60, 64),
    ];
    let next: Track = &[(720, 0x91, 60, 70), (1920, 0x81, 60, 50)];
    for order in [[twice, next], [next, twice]] {
        let events = events(&file(&order));
        assert!(events.ends_with(&[(720, on(60, 70)), (1920, off(60, 50))]));
    }
}

/// A part that strikes the key ends its own notes only: a note off it has to
/// spare, after its note or before it, leaves the key to the part that holds it.
#[test]
fn a_spare_note_off_does_not_end_another_parts_held_note() {
    let long: Track = &[(0, 0x91, 60, 70), (960, 0x81, 60, 50)];
    let after: Track = &[
        (0, 0x90, 60, 80),
        (240, 0x90, 60, 90),
        (480, 0x80, 60, 64),
        (720, 0x80, 60, 64),
    ];
    let before: Track = &[
        (120, 0x80, 60, 64),
        (240, 0x90, 60, 90),
        (480, 0x80, 60, 64),
    ];
    for (spare, first) in [(after, 80), (before, 70)] {
        for order in [[long, spare], [spare, long]] {
            assert_eq!(
                events(&file(&order)),
                [(0, on(60, first)), (240, on(60, 90)), (960, off(60, 50))]
            );
        }
    }
}

/// A key struck, let go and struck again at one tick is down after it: the note
/// off between the strikes is the first one's.
#[test]
fn a_note_off_between_two_strikes_of_a_tick_leaves_the_key_down() {
    let again: Track = &[
        (480, 0x90, 60, 80),
        (480, 0x80, 60, 64),
        (480, 0x90, 60, 90),
        (960, 0x80, 60, 60),
    ];
    let alone = events(&file(&[again]));
    assert_eq!(alone, [(480, on(60, 90)), (960, off(60, 60))]);

    let other: Track = &[(0, 0x91, 60, 70), (720, 0x81, 60, 50)];
    for order in [[again, other], [other, again]] {
        assert_eq!(
            events(&file(&order)),
            [(0, on(60, 70)), (480, on(60, 90)), (960, off(60, 60))]
        );
    }

    // With no strike after it, the last note off is the end of the note.
    let short = [&again[..3], &[(480, 0x80, 60, 60)]].concat();
    let short = events(&file(&[&short]));
    assert_eq!(short, [(480, on(60, 90)), (480, off(60, 60))]);
}

/// Within a part, the end of an earlier note goes before the strike it meets,
/// the end of a note struck at the same tick stays behind it, and nothing else
/// changes place.
#[test]
fn only_the_end_of_an_earlier_note_moves_within_a_tick() {
    let track: Track = &[
        (0, 0x90, 60, 80),
        (480, 0xb0, 64, 127),
        (480, 0x90, 60, 90),
        (480, 0x90, 64, 70),
        (480, 0x80, 64, 64),
        (480, 0x80, 60, 64),
        (960, 0x80, 60, 64),
    ];
    assert_eq!(
        events(&file(&[track])),
        [
            (0, on(60, 80)),
            (480, Event::Pedal(PedalEvent::Sustain(1.0))),
            (480, off(60, 64)),
            (480, on(60, 90)),
            (480, on(64, 70)),
            (480, off(64, 64)),
            (960, off(60, 64)),
        ]
    );
}

/// A note off with no note of its own ends another part's earlier note, but not
/// one struck at its own tick.
#[test]
fn note_offs_on_a_track_of_their_own_end_the_notes_of_another() {
    let ons: Track = &[(0, 0x90, 60, 80), (480, 0x90, 60, 90)];
    let offs: Track = &[(480, 0x80, 60, 64), (960, 0x80, 60, 64)];
    for order in [[ons, offs], [offs, ons]] {
        assert_eq!(
            events(&file(&order)),
            [
                (0, on(60, 80)),
                (480, off(60, 64)),
                (480, on(60, 90)),
                (960, off(60, 64))
            ]
        );
    }
}

/// All Notes Off ends its channel's holds and All Sound Off everyone's, so a
/// key they left without its note off does not hang afterwards.
#[test]
fn a_panic_ends_the_holds_it_covers() {
    for (panic, status, held) in [(123, 0xb0, false), (123, 0xb1, true), (120, 0xb1, false)] {
        let lost: Track = &[(0, 0x90, 60, 80), (240, status, panic, 0)];
        let later: Track = &[(480, 0x90, 60, 80), (960, 0x80, 60, 64)];
        let released = events(&file(&[lost, later])).ends_with(&[(960, off(60, 64))]);
        assert_eq!(released, !held, "CC {panic} on status {status:#x}");
    }
}
