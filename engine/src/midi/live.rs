//! Live MIDI input through Core MIDI (macOS).
//!
//! `piano-emulator --midi-in` opens one input port, connects it to every
//! hardware source (or to the ones a name matches), and publishes a virtual
//! destination so other applications can play the instrument too. Everything
//! that arrives becomes an [`Event`] through [`ump`] and goes into the same
//! queue the REPL uses — [`EventInput`] — so the two are simply merged and the
//! audio thread cannot tell them apart.
//!
//! # The protocol
//!
//! The port is created with `MIDIInputPortCreateWithProtocol(kMIDIProtocol_2_0)`
//! (`coremidi` 0.9's `Client::input_port_with_protocol`). That is the whole of
//! this instrument's MIDI 2.0 story, and it is enough, because **Core MIDI
//! translates**: a MIDI 1.0 keyboard's bytes arrive at a 2.0 port as MIDI 2.0
//! channel-voice UMP, up-scaled by the specification's own min-center-max rule,
//! and a genuine UMP source's 16-bit velocity arrives untouched. One parser
//! reads both, and `DISTRIBUTION.md`'s "we do not implement MIDI-CI" holds: the
//! OS negotiates, we set a protocol and read what comes.
//!
//! Measured on a Core MIDI loopback in this repository's own test
//! (`engine/tests/live_midi.rs`): `0x90 0x3C 0x5A` from a MIDI 1.0 virtual
//! source arrives as `40903C00 B4D30000` — velocity 46 291, which is exactly
//! `upscale_7_to_16(90)` — and a UMP packet sent with a 16-bit velocity arrives
//! with all sixteen bits intact.
//!
//! If the protocol port cannot be created (it needs macOS 11), the client falls
//! back to `MIDIInputPortCreateWithBlock` and the MIDI 1.0 byte parser. The
//! events are the same; only the resolution is lost.
//!
//! # The sustain pedal is slewed
//!
//! A 7-bit CC 64 has 128 positions and no LSB partner — 14-bit CC pairs only
//! exist for controllers 0–31 — so a slow pedal move arrives as a staircase.
//! Against a *continuous* damper model that staircase is audible in a way it
//! never is against a gated sampler, which is why `DISTRIBUTION.md` asks for a
//! slew limiter in the adapter rather than for anyone's 32-bit controller.
//! [`Slew`] is it: a full-travel move takes [`Slew::TRAVEL_S`], stepped at the
//! engine's own block quantum, and a 32-bit CC 64 from a MIDI 2.0 source goes
//! through the same limiter and is simply never seen to step.
//!
//! # Threads
//!
//! Core MIDI calls the receive block on a thread it owns, at high priority.
//! That thread parses, slews, and pushes into the SPSC queue behind
//! [`EventInput`]'s mutex; it never touches the engine. The audio thread is
//! untouched by this module in every sense — it does not lock, and nothing here
//! runs on it.

use super::slew::{FallibleEventSink, PedalSlew};
use super::ump::{self, Midi1Stream};
use super::EventInput;
use crate::types::{Event, PedalEvent};
use coremidi::{
    Client, EventList, InputPort, InputPortWithContext, PacketList, Protocol, Source, Sources,
    VirtualDestination,
};
use std::fmt;
use std::sync::Arc;

pub use super::slew::Slew;

/// Name this client and its virtual destination appear under in other
/// applications' MIDI setup.
pub const CLIENT_NAME: &str = "Piano Emulator";

/// Where a parsed event goes.
///
/// In the standalone this is [`EventInput::send`] and nothing else. It is a
/// parameter rather than a hard-wired queue for one reason: it lets
/// `engine/tests/live_midi.rs` put a channel here and read back the exact
/// events a real Core MIDI endpoint delivered, which is the only way to test
/// the OS's own translation without a keyboard on the desk.
pub type EventSink = Arc<dyn Fn(Event) + Send + Sync + 'static>;

/// One MIDI source, as `--midi-list` reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceInfo {
    pub index: usize,
    pub name: String,
    /// What the endpoint says its own protocol is, when it says anything. Core
    /// MIDI translates either way, so this is information rather than a gate.
    pub protocol: Option<&'static str>,
}

/// Every MIDI source currently on the system, in Core MIDI's own order.
pub fn sources() -> Vec<SourceInfo> {
    Sources
        .into_iter()
        .enumerate()
        .map(|(index, source)| SourceInfo {
            index,
            name: source_name(&source),
            protocol: match source.get_property(&coremidi::Properties::protocol_id()) {
                Ok(1) => Some("MIDI 1.0"),
                Ok(2) => Some("MIDI 2.0"),
                _ => None,
            },
        })
        .collect()
}

fn source_name(source: &Source) -> String {
    source
        .display_name()
        .or_else(|| source.name())
        .unwrap_or_else(|| "(unnamed)".to_string())
}

/// A running live input. Dropping it disconnects and disposes everything.
///
/// Rust drops struct fields in declaration order: `_virtual_destination` and
/// `_port` are disposed before `_client` (which owns them in Core MIDI) and
/// release their callback clones of `Arc<PedalSlew>`, after which `_slew` drops
/// the final reference so the ticker stops and joins before `drop` returns.
pub struct LiveInput {
    _virtual_destination: Option<VirtualDestination>,
    _port: Port,
    _client: Client,
    _slew: Arc<PedalSlew>,
    connected: Vec<String>,
    refused: Vec<(String, i32)>,
    protocol: &'static str,
    virtual_destination_name: Option<String>,
}

/// Which kind of port we ended up with. Both are kept alive; only the
/// constructor cares which.
enum Port {
    Ump(InputPortWithContext<()>),
    Bytes(InputPort),
}

impl LiveInput {
    /// Names of the sources this input is connected to.
    pub fn connected(&self) -> &[String] {
        &self.connected
    }

    /// Sources that were there but would not connect, with Core MIDI's status.
    /// The rest play without them.
    pub fn refused(&self) -> &[(String, i32)] {
        &self.refused
    }

    /// `"MIDI 2.0"` when the port was created with a protocol, `"MIDI 1.0"`
    /// when it fell back to the byte-oriented one.
    pub fn protocol(&self) -> &'static str {
        self.protocol
    }

    /// The virtual destination other applications can send to, if one was
    /// created.
    pub fn virtual_destination(&self) -> Option<&str> {
        self.virtual_destination_name.as_deref()
    }
}

#[derive(Debug)]
pub enum LiveError {
    /// Core MIDI would not give us a client at all — no MIDI server, or a
    /// sandbox that forbids it.
    Client(i32),
    /// Neither `MIDIInputPortCreateWithProtocol` nor the byte-oriented port
    /// could be created.
    Port(i32),
    /// `--midi-in <name>` matched nothing.
    NoSuchSource {
        wanted: String,
        available: Vec<String>,
    },
    /// There are no MIDI sources at all.
    NoSources,
    /// Sources were found, none would connect, and there is nothing else to
    /// play through. This is the first of them.
    Connect { name: String, status: i32 },
}

impl fmt::Display for LiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LiveError::Client(status) => {
                write!(f, "could not open a Core MIDI client (OSStatus {status})")
            }
            LiveError::Port(status) => {
                write!(f, "could not open a MIDI input port (OSStatus {status})")
            }
            LiveError::NoSuchSource { wanted, available } => {
                write!(f, "no MIDI source matches '{wanted}'")?;
                if available.is_empty() {
                    write!(f, " (there are none)")
                } else {
                    write!(f, "; available: {}", available.join(", "))
                }
            }
            LiveError::NoSources => write!(
                f,
                "no MIDI sources: plug a keyboard in, or send to the virtual destination"
            ),
            LiveError::Connect { name, status } => {
                write!(f, "could not connect to '{name}' (OSStatus {status})")
            }
        }
    }
}

impl std::error::Error for LiveError {}

/// Opens live input and starts delivering events into `input`.
///
/// `selector` is `None` for "every source" — the instrument is one piano and a
/// second keyboard is another pair of hands — or a case-insensitive substring
/// of the source name. `virtual_destination` publishes an endpoint other
/// applications can send to; it is what makes the standalone playable from a
/// sequencer, an iPad or the test suite without any hardware.
pub fn open(
    input: EventInput,
    selector: Option<&str>,
    virtual_destination: bool,
) -> Result<LiveInput, LiveError> {
    open_with_fallible_sink(
        Arc::new(move |event| input.send(event)),
        selector,
        virtual_destination,
    )
}

/// [`open`], with somewhere other than the engine's queue to put the events.
/// See [`EventSink`] for why this exists.
pub fn open_with_sink(
    out: EventSink,
    selector: Option<&str>,
    virtual_destination: bool,
) -> Result<LiveInput, LiveError> {
    open_with_fallible_sink(
        Arc::new(move |event| {
            out(event);
            true
        }),
        selector,
        virtual_destination,
    )
}

fn open_with_fallible_sink(
    out: FallibleEventSink,
    selector: Option<&str>,
    virtual_destination: bool,
) -> Result<LiveInput, LiveError> {
    let client = Client::new(CLIENT_NAME).map_err(LiveError::Client)?;
    let slew = Arc::new(PedalSlew::start(Arc::clone(&out)));

    // One sink, used by the port and by the virtual destination, so a note
    // played on the keyboard and a note sent by another application are the
    // same event on the same queue.
    let sink = {
        let slew = Arc::clone(&slew);
        move |event: Event| match event {
            // The pedal is the one message that does not go straight through:
            // it sets the slew's target and the ticker sends the positions.
            Event::Pedal(PedalEvent::Sustain(position)) => slew.set_target(position),
            other => {
                let _ = out(other);
            }
        }
    };

    let (port, protocol) = match client.input_port_with_protocol("in", Protocol::Midi20, {
        let sink = sink.clone();
        move |list: &EventList, _: &mut ()| {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for packet in list.iter() {
                    ump::parse_ump(packet.data(), &sink);
                }
            }));
        }
    }) {
        Ok(port) => (Port::Ump(port), "MIDI 2.0"),
        Err(_) => {
            // macOS 10.x, or a Core MIDI that will not give us a protocol port.
            // The byte parser keeps running status across packets, so it is
            // built once and moved into the callback.
            let mut stream = Midi1Stream::new();
            let sink = sink.clone();
            let port = client
                .input_port("in", move |packets: &PacketList| {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        for packet in packets.iter() {
                            stream.push_bytes(packet.data(), &sink);
                        }
                    }));
                })
                .map_err(LiveError::Port)?;
            (Port::Bytes(port), "MIDI 1.0")
        }
    };

    let (virtual_destination, virtual_destination_name) = if virtual_destination {
        let sink = sink.clone();
        match client.virtual_destination_with_protocol(CLIENT_NAME, Protocol::Midi20, {
            move |list: &EventList| {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    for packet in list.iter() {
                        ump::parse_ump(packet.data(), &sink);
                    }
                }));
            }
        }) {
            Ok(destination) => (Some(destination), Some(CLIENT_NAME.to_string())),
            // Not fatal: the hardware input is the point, and a name clash with
            // another copy of the app is the usual reason this fails.
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    };

    // One snapshot of the source list, kept as endpoints rather than as
    // indices: a keyboard plugged in between the listing and the connecting
    // would otherwise shift every index after it.
    let available: Vec<(String, Source)> = Sources
        .into_iter()
        .map(|source| (source_name(&source), source))
        .collect();
    let wanted: Vec<&(String, Source)> = match selector {
        None => available.iter().collect(),
        Some(name) => {
            let lower = name.to_ascii_lowercase();
            available
                .iter()
                .filter(|(name, _)| name.to_ascii_lowercase().contains(&lower))
                .collect()
        }
    };
    if wanted.is_empty() {
        // With a virtual destination there is still something to play through,
        // so "no keyboard plugged in" is only fatal when it was asked for by
        // name.
        return Err(match selector {
            Some(name) => LiveError::NoSuchSource {
                wanted: name.to_string(),
                available: available.into_iter().map(|(name, _)| name).collect(),
            },
            None if virtual_destination.is_none() => LiveError::NoSources,
            None => {
                return Ok(LiveInput {
                    _client: client,
                    _port: port,
                    _virtual_destination: virtual_destination,
                    _slew: slew,
                    connected: Vec::new(),
                    refused: Vec::new(),
                    protocol,
                    virtual_destination_name,
                })
            }
        });
    }

    let mut port = port;
    let (connected, refused) = connect_each(wanted, |source| match &mut port {
        Port::Ump(p) => p.connect_source(source, ()),
        Port::Bytes(p) => p.connect_source(source),
    });
    // As above: the virtual destination is enough to go on with, except in
    // place of a source that was asked for by name.
    let needed = selector.is_some() || virtual_destination.is_none();
    if let (true, true, Some((name, status))) = (connected.is_empty(), needed, refused.first()) {
        return Err(LiveError::Connect {
            name: name.clone(),
            status: *status,
        });
    }

    Ok(LiveInput {
        _client: client,
        _port: port,
        _virtual_destination: virtual_destination,
        _slew: slew,
        connected,
        refused,
        protocol,
        virtual_destination_name,
    })
}

/// Connects every source it can: one that refuses — a device in exclusive use,
/// or unplugged since it was listed — does not silence the others.
fn connect_each<'a, S: 'a>(
    sources: impl IntoIterator<Item = &'a (String, S)>,
    mut connect: impl FnMut(&S) -> Result<(), i32>,
) -> (Vec<String>, Vec<(String, i32)>) {
    let (mut connected, mut refused) = (Vec::new(), Vec::new());
    for (name, source) in sources {
        match connect(source) {
            Ok(()) => connected.push(name.clone()),
            Err(status) => refused.push((name.clone(), status)),
        }
    }
    (connected, refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Core MIDI cannot be made to refuse a source on demand, so the refusal is
    /// played by a closure.
    #[test]
    fn a_source_that_will_not_connect_leaves_the_others_playing() {
        let sources = [("a", 0), ("b", -10830), ("c", 0)].map(|(n, s)| (n.to_string(), s));
        let (connected, refused) = connect_each(&sources, |&status| match status {
            0 => Ok(()),
            status => Err(status),
        });
        assert_eq!(connected, ["a", "c"]);
        assert_eq!(refused, [("b".to_string(), -10830)]);
    }
}
