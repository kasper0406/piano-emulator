//! MIDI in: a standard file replayed offline, and a keyboard played live.
//!
//! Three pieces, and they share one set of rules about what a message means:
//!
//! - this module, the **file** reader ([`parse`], [`load`]);
//! - [`ump`], the **wire format** — Universal MIDI Packets and MIDI 1.0 bytes,
//!   with no platform in it;
//! - [`live`], **Core MIDI** (macOS only), which turns a hardware keyboard into
//!   the same [`Event`]s the file reader produces.
//!
//! [`EventInput`] is where they meet the audio thread. The engine's queue is
//! single-producer, and live playing has more than one producer — the REPL on
//! the terminal thread, Core MIDI's own callback thread, and the pedal slew's
//! ticker — so the producer end is owned by one mutex that only those threads
//! ever touch. The audio thread holds the *consumer* and never locks anything,
//! which is what keeps `DECISIONS.md` 55's contract exactly as it was.
//!
//! # Standard MIDI file replay
//!
//! A `.mid` file is turned into the same timed [`RenderEvent`] list the built-in
//! demo uses, so replay goes through the engine's ordinary event path and comes
//! out of `Engine::process` like everything else. This is both a useful feature
//! on its own and the forward model the interaction-parameter fitting in
//! TUNING.md needs: a ground-truth performance in, our render out.
//!
//! What is read:
//!
//! - note on / note off on every channel, merged (the instrument is one piano);
//!   a note on with velocity 0 is a note off, as the MIDI spec allows;
//! - note-*off* velocity, which the engine plays as release velocity: it sets
//!   how fast the damper falls and how loud the key-off thump is. A note off
//!   written as a note on with velocity 0 carries none, and a keyboard that
//!   cannot measure one sends 0; both are read as the nominal release rather
//!   than as the slowest possible one, which is what the value means;
//! - a note on quiet enough to miss escapement, which lifts the damper and
//!   strikes nothing — the silent press of `PHYSICS.md` §6, playable from a
//!   MIDI file without any new message;
//! - CC 64 as a *continuous* sustain pedal, so half-pedalling in a Disklavier
//!   recording reaches the dampers as the fractional value it was played at
//!   rather than as a switch;
//! - CC 66 sostenuto and CC 67 una corda, which are switches on the pedal
//!   itself (a lever either catches the damper levers or it does not);
//! - CC 120 All Sound Off, CC 123 All Notes Off, and CC 121 Reset All
//!   Controllers, which lifts the three pedals;
//! - the tempo map: every SetTempo meta event, from any track.
//!
//! Everything else — program changes, aftertouch, pitch bend, lyrics — is
//! ignored: the engine has no use for it.
//!
//! # A key that several parts play
//!
//! A part is one channel of one track. A part holds a key from its note on to
//! its next note off, however often it strikes the key in between, and the key
//! comes up when no part holds it. Within one tick, a note off that ends an
//! earlier note comes before the key's new strike, and several note ons of one
//! key are one strike at the loudest velocity. A note off between two strikes of
//! one part in a tick does nothing. A note off from a part that never strikes the
//! key ends another part's earlier note, for files that write the two halves of a
//! note on different tracks. Nothing else moves.
//!
//! Known limitations:
//!
//! - overlapping notes of one key in one part all end at its first note off, so
//!   that a part which strikes twice and releases once leaves no key down;
//! - an All Notes Off ends the holds of its own channel only, though the engine
//!   lifts every key; and strikes on either side of one in a tick stay separate;
//! - pedals have no holds: the last message wins, whichever channel it is on.

#[cfg(target_os = "macos")]
pub mod live;
pub mod slew;
pub mod ump;

use crate::engine::EventSender;
use crate::render::RenderEvent;
use crate::types::{Event, PedalEvent, DEFAULT_RELEASE_VELOCITY, HIGHEST_KEY, LOWEST_KEY};
use midly::{MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use std::collections::HashSet;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// The one way into the engine's event queue, shared by every live producer.
///
/// The queue itself is unchanged — a pre-allocated SPSC ring, popped by the
/// audio thread, never locked from there. What this adds is the *producer*
/// side: `rtrb`'s producer is single-threaded by construction, and live play
/// has three threads that want it (the REPL, Core MIDI's receive callback, and
/// the sustain-pedal slew's ticker). A mutex on the producer end serialises
/// exactly those three and nothing else. The audio thread's contract does not
/// change and cannot be starved by it: it holds the consumer, and no lock the
/// audio thread takes exists.
///
/// A [`send`](EventInput::send) that returns `false` found the queue full.
/// Nothing retries: the queue holds far more events than a keyboard can
/// produce between two audio callbacks, so a full queue means the audio thread
/// has stopped, and dropping is better than blocking a MIDI callback.
#[derive(Clone)]
pub struct EventInput {
    sender: Arc<Mutex<EventSender>>,
}

impl EventInput {
    pub fn new(sender: EventSender) -> EventInput {
        EventInput {
            sender: Arc::new(Mutex::new(sender)),
        }
    }

    /// Queues one event. False if the queue was full or a producer panicked
    /// while holding the lock; either way the event is dropped, not retried.
    pub fn send(&self, event: Event) -> bool {
        match self.sender.lock() {
            Ok(mut sender) => sender.send(event),
            Err(_) => false,
        }
    }
}

/// MIDI controller numbers for the three pedals and channel-mode panic messages.
const CC_SUSTAIN: u8 = 64;
const CC_SOSTENUTO: u8 = 66;
const CC_UNA_CORDA: u8 = 67;
const CC_ALL_SOUND_OFF: u8 = 120;
const CC_RESET_CONTROLLERS: u8 = 121;
const CC_ALL_NOTES_OFF: u8 = 123;

/// What Reset All Controllers does to a piano: RP-015 lists the three pedals
/// among the controllers it returns to zero.
const PEDALS_UP: [Event; 3] = [
    Event::Pedal(PedalEvent::Sustain(0.0)),
    Event::Pedal(PedalEvent::Sostenuto(false)),
    Event::Pedal(PedalEvent::UnaCorda(false)),
];

/// A switched controller is down at 64 and up below it — the convention every
/// sustain-capable controller follows.
const SWITCH_THRESHOLD: u8 = 64;

/// Default tempo when a file never states one: 120 bpm, i.e. half a second per
/// quarter note.
const DEFAULT_US_PER_BEAT: f64 = 500_000.0;

/// Silence appended after the last event so releases and the pedal-down halo
/// are not cut off mid-decay.
pub const RELEASE_TAIL_S: f32 = 4.0;

/// A performance read from a MIDI file.
#[derive(Clone, Debug, PartialEq)]
pub struct MidiPerformance {
    /// Events in time order, ready for [`crate::render::render_to_buffer`].
    pub events: Vec<RenderEvent>,
    /// Time of the last event, seconds.
    pub last_event_s: f32,
}

impl MidiPerformance {
    /// Render length that lets the last note decay.
    pub fn duration_s(&self) -> f32 {
        self.last_event_s + RELEASE_TAIL_S
    }
}

pub fn load(path: &Path) -> Result<MidiPerformance, MidiError> {
    let bytes = std::fs::read(path).map_err(MidiError::Io)?;
    parse(&bytes)
}

/// Parses a standard MIDI file held in memory.
pub fn parse(bytes: &[u8]) -> Result<MidiPerformance, MidiError> {
    let smf = Smf::parse(bytes).map_err(MidiError::Parse)?;
    if smf.header.format == midly::Format::Sequential {
        // Format 2 tracks are independent sequences rather than parts of one
        // performance; playing them at once would be meaningless.
        return Err(MidiError::Unsupported("format 2 (sequential tracks)"));
    }

    // Absolute ticks per track first: a track's delta times are relative to
    // that track alone, and the tempo map is shared by all of them.
    let tracks: Vec<Vec<(u64, TrackEventKind)>> = smf
        .tracks
        .iter()
        .map(|track| {
            let mut tick = 0u64;
            track
                .iter()
                .map(|e| {
                    tick += e.delta.as_int() as u64;
                    (tick, e.kind)
                })
                .collect()
        })
        .collect();

    let clock = Clock::new(smf.header.timing, &tracks)?;

    let mut messages: Vec<Message> = Vec::new();
    for (track, kinds) in tracks.iter().enumerate() {
        for &(tick, kind) in kinds {
            let TrackEventKind::Midi { channel, message } = kind else {
                continue;
            };
            let part = (track, channel.as_int());
            let push = |event| messages.push(Message { tick, part, event });
            match message {
                MidiMessage::Controller { controller, .. }
                    if controller.as_int() == CC_RESET_CONTROLLERS =>
                {
                    PEDALS_UP.into_iter().for_each(push)
                }
                _ => translate(message).into_iter().for_each(push),
            }
        }
    }
    // Stable by tick, so simultaneous events keep the order the file gives them
    // where `merge_parts` does not say otherwise.
    messages.sort_by_key(|m| m.tick);

    let events: Vec<RenderEvent> = merge_parts(&messages)
        .into_iter()
        .map(|(tick, event)| RenderEvent::new(clock.seconds(tick) as f32, event))
        .collect();
    let last_event_s = events.last().map_or(0.0, |e| e.time_s);
    Ok(MidiPerformance {
        events,
        last_event_s,
    })
}

/// The track and channel a message came on.
type Part = (usize, u8);

#[derive(Clone, Copy)]
struct Message {
    tick: u64,
    part: Part,
    event: Event,
}

/// The hold a note off ends: its own part's or, if that part never `strikes` the
/// key, another's from an earlier tick.
fn ended_by(off: &Message, holds: &[(u64, Part)], strikes: bool) -> Option<usize> {
    holds
        .iter()
        .position(|&(t, p)| p == off.part || (!strikes && t < off.tick))
}

/// Plays every part of a file, sorted by tick, on the one keyboard. The module
/// docs give the rules.
fn merge_parts(messages: &[Message]) -> Vec<(u64, Event)> {
    let all_off = |m: &Message| matches!(m.event, Event::AllNotesOff | Event::AllSoundOff);
    let strikes: HashSet<(Part, u8)> = messages
        .iter()
        .filter_map(|m| match m.event {
            Event::NoteOn { key, .. } => Some((m.part, key)),
            _ => None,
        })
        .collect();
    let mut out = Vec::with_capacity(messages.len());
    // The holds on each key, oldest first, one a part: when it was last struck,
    // and by whom.
    let mut holds: Vec<Vec<(u64, Part)>> = vec![Vec::new(); 128];

    for group in messages.chunk_by(|a, b| a.tick == b.tick && !all_off(a) && !all_off(b)) {
        // Messages an earlier one of the group has already dealt with.
        let mut done = vec![false; group.len()];
        for (i, &Message { tick, part, event }) in group.iter().enumerate() {
            if done[i] {
                continue;
            }
            match event {
                Event::NoteOn { key, mut vel } => {
                    let holds = &mut holds[key as usize];
                    let mut strikers = Vec::new();
                    for (m, done) in group.iter().zip(&mut done).skip(i) {
                        match m.event {
                            Event::NoteOff { key: k, .. } if k == key => {
                                let strikes = strikes.contains(&(m.part, key));
                                let earlier = |&hold: &usize| holds[hold].0 < tick;
                                if let Some(hold) = ended_by(m, holds, strikes).filter(earlier) {
                                    *done = true;
                                    holds.remove(hold);
                                    if holds.is_empty() {
                                        out.push((tick, m.event));
                                    }
                                }
                            }
                            Event::NoteOn { key: k, vel: v } if k == key => {
                                *done = true;
                                vel = vel.max(v);
                                strikers.push(m.part);
                            }
                            _ => {}
                        }
                    }
                    for striker in strikers {
                        holds.retain(|&(_, p)| p != striker);
                        holds.push((tick, striker));
                    }
                    out.push((tick, Event::NoteOn { key, vel }));
                    continue;
                }
                Event::NoteOff { key, .. } => {
                    let holds = &mut holds[key as usize];
                    let strikes = strikes.contains(&(part, key));
                    if let Some(hold) = ended_by(&group[i], holds, strikes) {
                        // Struck in this tick and to be struck in it again: both
                        // were played as one, and this note off is between them.
                        let again = |m: &Message| {
                            m.part == part
                                && matches!(m.event, Event::NoteOn { key: k, .. } if k == key)
                        };
                        if holds[hold].0 == tick && group[i + 1..].iter().any(again) {
                            continue;
                        }
                        holds.remove(hold);
                    }
                    if !holds.is_empty() {
                        continue;
                    }
                }
                Event::AllNotesOff => holds
                    .iter_mut()
                    .for_each(|h| h.retain(|&(_, p)| p.1 != part.1)),
                Event::AllSoundOff => holds.iter_mut().for_each(Vec::clear),
                _ => {}
            }
            out.push((tick, event));
        }
    }
    out
}

fn translate(message: MidiMessage) -> Option<Event> {
    match message {
        // Velocity 0 is the note off half of a running-status note on.
        MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
            playable(key.as_int()).map(|key| Event::NoteOn {
                key,
                // A file is MIDI 1.0 by construction, so its velocities stay in
                // the legacy lane of `types::velocity_from_midi` — the number
                // in the file is the number in the event, as it always was.
                vel: u16::from(vel.as_int()),
            })
        }
        MidiMessage::NoteOff { key, vel } => playable(key.as_int()).map(|key| Event::NoteOff {
            key,
            // Zero here is "this keyboard does not measure release velocity",
            // not "released infinitely slowly".
            vel: match vel.as_int() {
                0 => DEFAULT_RELEASE_VELOCITY,
                v => u16::from(v),
            },
        }),
        MidiMessage::NoteOn { key, .. } => playable(key.as_int()).map(|key| Event::NoteOff {
            key,
            vel: DEFAULT_RELEASE_VELOCITY,
        }),
        MidiMessage::Controller { controller, value } => {
            let value = value.as_int();
            let switch = value >= SWITCH_THRESHOLD;
            match controller.as_int() {
                CC_SUSTAIN => Some(Event::Pedal(PedalEvent::Sustain(value as f32 / 127.0))),
                CC_SOSTENUTO => Some(Event::Pedal(PedalEvent::Sostenuto(switch))),
                CC_UNA_CORDA => Some(Event::Pedal(PedalEvent::UnaCorda(switch))),
                CC_ALL_SOUND_OFF => Some(Event::AllSoundOff),
                CC_ALL_NOTES_OFF => Some(Event::AllNotesOff),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Keys outside the 88 are dropped here rather than silently ignored deeper in,
/// so the event list is exactly what the instrument will play.
fn playable(key: u8) -> Option<u8> {
    (LOWEST_KEY..=HIGHEST_KEY).contains(&key).then_some(key)
}

/// Tick-to-seconds conversion.
///
/// A metrical file measures time in beats, and every SetTempo event changes how
/// long a beat lasts, so the map is piecewise linear with a breakpoint at each
/// tempo change. Timecode files are already in real time and have no tempo map.
struct Clock {
    /// `(tick, seconds at that tick, seconds per tick from there on)`, by tick.
    segments: Vec<(u64, f64, f64)>,
}

impl Clock {
    fn new(timing: Timing, tracks: &[Vec<(u64, TrackEventKind)>]) -> Result<Clock, MidiError> {
        let ticks_per_beat = match timing {
            Timing::Metrical(t) => t.as_int() as f64,
            Timing::Timecode(fps, subframes) => {
                // Already real time: one fixed rate, no tempo map.
                let per_second = fps.as_f32() as f64 * subframes as f64;
                if per_second <= 0.0 {
                    return Err(MidiError::Unsupported("zero-rate timecode division"));
                }
                return Ok(Clock {
                    segments: vec![(0, 0.0, 1.0 / per_second)],
                });
            }
        };
        if ticks_per_beat <= 0.0 {
            return Err(MidiError::Unsupported("zero ticks per beat"));
        }

        let mut changes: Vec<(u64, f64)> = tracks
            .iter()
            .flat_map(|track| track.iter())
            .filter_map(|&(tick, kind)| match kind {
                TrackEventKind::Meta(MetaMessage::Tempo(us)) => Some((tick, us.as_int() as f64)),
                _ => None,
            })
            .collect();
        changes.sort_by_key(|&(tick, _)| tick);

        let mut segments = vec![(0u64, 0.0, DEFAULT_US_PER_BEAT / 1.0e6 / ticks_per_beat)];
        for (tick, us_per_beat) in changes {
            let seconds_per_tick = us_per_beat / 1.0e6 / ticks_per_beat;
            let &(last_tick, last_seconds, last_rate) = segments.last().expect("never empty");
            let seconds = last_seconds + (tick - last_tick) as f64 * last_rate;
            if tick == last_tick {
                // Two tempo events on the same tick: the last one wins.
                *segments.last_mut().expect("never empty") = (tick, seconds, seconds_per_tick);
            } else {
                segments.push((tick, seconds, seconds_per_tick));
            }
        }
        Ok(Clock { segments })
    }

    fn seconds(&self, tick: u64) -> f64 {
        let i = self.segments.partition_point(|&(t, _, _)| t <= tick) - 1;
        let (start, seconds, rate) = self.segments[i];
        seconds + (tick - start) as f64 * rate
    }
}

#[derive(Debug)]
pub enum MidiError {
    Io(std::io::Error),
    Parse(midly::Error),
    Unsupported(&'static str),
}

impl fmt::Display for MidiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MidiError::Io(e) => write!(f, "{e}"),
            MidiError::Parse(e) => write!(f, "not a readable MIDI file: {e}"),
            MidiError::Unsupported(what) => write!(f, "unsupported MIDI file: {what}"),
        }
    }
}

impl std::error::Error for MidiError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset::Preset;
    use crate::render::render_to_buffer;
    use crate::types::SAMPLE_RATE;

    /// Variable-length quantity, MIDI's delta-time encoding.
    fn varlen(mut value: u32, out: &mut Vec<u8>) {
        let mut stack = vec![(value & 0x7f) as u8];
        value >>= 7;
        while value > 0 {
            stack.push((value & 0x7f) as u8 | 0x80);
            value >>= 7;
        }
        out.extend(stack.iter().rev());
    }

    /// One track event: delta ticks and raw status/data bytes.
    fn event(delta: u32, bytes: &[u8], out: &mut Vec<u8>) {
        varlen(delta, out);
        out.extend_from_slice(bytes);
    }

    /// Builds a single-track format-0 file with `division` ticks per quarter.
    fn smf(division: u16, track: &[u8]) -> Vec<u8> {
        let mut file = b"MThd".to_vec();
        file.extend_from_slice(&6u32.to_be_bytes());
        file.extend_from_slice(&0u16.to_be_bytes()); // format 0
        file.extend_from_slice(&1u16.to_be_bytes()); // one track
        file.extend_from_slice(&division.to_be_bytes());
        let mut body = track.to_vec();
        event(0, &[0xff, 0x2f, 0x00], &mut body); // end of track
        file.extend_from_slice(b"MTrk");
        file.extend_from_slice(&(body.len() as u32).to_be_bytes());
        file.extend_from_slice(&body);
        file
    }

    /// A quarter note per 480 ticks; at the default 120 bpm that is 0.5 s.
    const DIVISION: u16 = 480;

    fn at(p: &MidiPerformance, i: usize) -> (f32, Event) {
        (p.events[i].time_s, p.events[i].event)
    }

    #[test]
    fn notes_and_tempo_changes_land_where_the_file_puts_them() {
        let mut track = Vec::new();
        // 60 bpm from the start, so a 480-tick quarter lasts a second.
        event(0, &[0xff, 0x51, 0x03, 0x0f, 0x42, 0x40], &mut track);
        event(0, &[0x90, 60, 100], &mut track); // C4 on at t = 0
        event(480, &[0x80, 60, 64], &mut track); // C4 off at t = 1 s
                                                 // Back to 120 bpm: the next quarter is half as long.
        event(0, &[0xff, 0x51, 0x03, 0x07, 0xa1, 0x20], &mut track);
        event(480, &[0x90, 64, 90], &mut track); // E4 on at t = 1.5 s
        event(240, &[0x90, 64, 0], &mut track); // velocity 0 = note off, 1.75 s

        let p = parse(&smf(DIVISION, &track)).expect("parses");
        assert_eq!(p.events.len(), 4);
        assert_eq!(at(&p, 0), (0.0, Event::NoteOn { key: 60, vel: 100 }));
        assert_eq!(at(&p, 1), (1.0, Event::NoteOff { key: 60, vel: 64 }));
        assert_eq!(at(&p, 2), (1.5, Event::NoteOn { key: 64, vel: 90 }));
        assert_eq!(
            at(&p, 3),
            (
                1.75,
                Event::NoteOff {
                    key: 64,
                    vel: DEFAULT_RELEASE_VELOCITY
                }
            )
        );
        assert_eq!(p.last_event_s, 1.75);
        assert!(p.duration_s() > p.last_event_s);
    }

    #[test]
    fn pedals_arrive_as_continuous_sustain_and_switched_levers() {
        let mut track = Vec::new();
        event(0, &[0xb0, CC_SUSTAIN, 127], &mut track);
        event(240, &[0xb0, CC_SUSTAIN, 40], &mut track); // half pedal
        event(240, &[0xb0, CC_SUSTAIN, 0], &mut track);
        event(0, &[0xb0, CC_SOSTENUTO, 127], &mut track);
        event(0, &[0xb0, CC_UNA_CORDA, 10], &mut track);
        event(0, &[0xb0, 7, 100], &mut track); // volume: ignored

        let p = parse(&smf(DIVISION, &track)).expect("parses");
        let pedals: Vec<Event> = p.events.iter().map(|e| e.event).collect();
        assert_eq!(
            pedals,
            vec![
                Event::Pedal(PedalEvent::Sustain(1.0)),
                Event::Pedal(PedalEvent::Sustain(40.0 / 127.0)),
                Event::Pedal(PedalEvent::Sustain(0.0)),
                Event::Pedal(PedalEvent::Sostenuto(true)),
                Event::Pedal(PedalEvent::UnaCorda(false)),
            ]
        );
        assert!((p.events[1].time_s - 0.25).abs() < 1e-6);
    }

    /// Two tracks played at once, with the tempo map on the first one only —
    /// the shape of every format-1 file a sequencer writes.
    #[test]
    fn tracks_are_merged_and_share_one_tempo_map() {
        let mut tempo = Vec::new();
        event(0, &[0xff, 0x51, 0x03, 0x0f, 0x42, 0x40], &mut tempo); // 60 bpm
        event(0, &[0xff, 0x2f, 0x00], &mut tempo);
        let mut notes = Vec::new();
        event(480, &[0x91, 48, 80], &mut notes); // channel 2, t = 1 s
        event(0, &[0xff, 0x2f, 0x00], &mut notes);

        let mut file = b"MThd".to_vec();
        file.extend_from_slice(&6u32.to_be_bytes());
        file.extend_from_slice(&1u16.to_be_bytes()); // format 1
        file.extend_from_slice(&2u16.to_be_bytes());
        file.extend_from_slice(&DIVISION.to_be_bytes());
        for track in [&tempo, &notes] {
            file.extend_from_slice(b"MTrk");
            file.extend_from_slice(&(track.len() as u32).to_be_bytes());
            file.extend_from_slice(track);
        }

        let p = parse(&file).expect("parses");
        assert_eq!(at(&p, 0), (1.0, Event::NoteOn { key: 48, vel: 80 }));
    }

    /// Reset All Controllers lifts all three pedals (RP-015).
    #[test]
    fn reset_all_controllers_lifts_the_pedals() {
        let mut track = Vec::new();
        event(0, &[0xb0, CC_SUSTAIN, 127], &mut track);
        event(480, &[0xb0, 121, 0], &mut track);
        let p = parse(&smf(DIVISION, &track)).expect("parses");
        let events: Vec<Event> = p.events[1..].iter().map(|e| e.event).collect();
        assert_eq!(events, PEDALS_UP);
        assert_eq!(p.events[3].time_s, 0.5);
    }

    /// Release velocity is carried through, and the two ways a file can say
    /// "I do not have one" both land on the nominal release rather than on the
    /// slowest one a key can be let go with.
    #[test]
    fn note_off_velocity_is_carried_through() {
        let mut track = Vec::new();
        event(0, &[0x90, 60, 100], &mut track);
        event(0, &[0x80, 60, 120], &mut track); // let go fast
        event(0, &[0x90, 62, 100], &mut track);
        event(0, &[0x80, 62, 0], &mut track); // keyboard has no measurement
        event(0, &[0x90, 64, 100], &mut track);
        event(0, &[0x90, 64, 0], &mut track); // note off written as velocity 0
                                              // Quiet enough to miss escapement: the damper lifts, nothing sounds.
        event(0, &[0x90, 65, 2], &mut track);

        let p = parse(&smf(DIVISION, &track)).expect("parses");
        let events: Vec<Event> = p.events.iter().map(|e| e.event).collect();
        assert_eq!(events[1], Event::NoteOff { key: 60, vel: 120 });
        assert_eq!(
            events[3],
            Event::NoteOff {
                key: 62,
                vel: DEFAULT_RELEASE_VELOCITY
            }
        );
        assert_eq!(
            events[5],
            Event::NoteOff {
                key: 64,
                vel: DEFAULT_RELEASE_VELOCITY
            }
        );
        assert_eq!(events[6], Event::NoteOn { key: 65, vel: 2 });
    }

    #[test]
    fn keys_outside_the_keyboard_are_dropped() {
        let mut track = Vec::new();
        event(0, &[0x90, 12, 100], &mut track); // C0, below A0
        event(0, &[0x90, 120, 100], &mut track); // above C8
        event(0, &[0x90, 21, 100], &mut track); // A0
        let p = parse(&smf(DIVISION, &track)).expect("parses");
        assert_eq!(p.events.len(), 1);
        assert_eq!(p.events[0].event, Event::NoteOn { key: 21, vel: 100 });
    }

    #[test]
    fn garbage_is_rejected_rather_than_played() {
        assert!(parse(b"not a midi file at all").is_err());
        assert!(parse(&[]).is_err());
    }

    /// The point of the module: a file goes in and audio comes out, with the
    /// note sounding at the time the file asked for.
    #[test]
    fn a_parsed_file_renders_through_the_engine() {
        let mut track = Vec::new();
        event(480, &[0x90, 60, 100], &mut track); // C4 at t = 0.5 s
        event(480, &[0x80, 60, 0], &mut track);
        let p = parse(&smf(DIVISION, &track)).expect("parses");
        let (l, r) = render_to_buffer(&Preset::default(), &p.events, 1.5);

        let energy = |from: f32, to: f32| {
            let (a, b) = ((from * SAMPLE_RATE) as usize, (to * SAMPLE_RATE) as usize);
            l[a..b].iter().chain(&r[a..b]).map(|x| x * x).sum::<f32>()
        };
        assert_eq!(energy(0.0, 0.49), 0.0, "sound before the first note on");
        assert!(energy(0.5, 1.0) > 1e-6, "the note never sounded");
    }

    /// The REPL and a keyboard are two producers and one queue, and the merge
    /// is the whole of what makes `--midi-in` coexist with the terminal. Two
    /// threads push at once; every event arrives, in one piece, and the audio
    /// thread's side of the ring is untouched by either of them.
    #[test]
    fn two_producers_share_one_queue_without_losing_an_event() {
        use crate::engine::Engine;
        use crate::types::BLOCK;

        let (mut engine, sender) = Engine::new(&Preset::default());
        let input = EventInput::new(sender);
        // Sixteen keys from each producer, interleaved by the scheduler.
        let keys: Vec<u8> = (60..68).collect();
        let threads: Vec<_> = [0u8, 1]
            .into_iter()
            .map(|half| {
                let input = input.clone();
                let keys = keys.clone();
                std::thread::spawn(move || {
                    for key in keys {
                        assert!(input.send(Event::NoteOn {
                            key: key + half * 8,
                            vel: 80,
                        }));
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().expect("a producer panicked");
        }

        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        engine.process(&mut l, &mut r);
        assert_eq!(engine.active_voices(), 16, "an event was lost in the merge");
    }
}
