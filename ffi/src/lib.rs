//! The C ABI the plugin and the standalone app are built on.
//!
//! This crate is the only new Rust the hosts need (`DISTRIBUTION.md`
//! §Architecture). It owns three things and no more:
//!
//! 1. **The C ABI** below, generated into `include/piano_emulator.h` by
//!    `cbindgen` (`./generate-header.sh`) so the Swift side cannot drift from
//!    it. Every entry point states its thread in the header, because that
//!    contract is the whole reason for writing this by hand rather than
//!    exporting a flat surface.
//! 2. **The host-rate boundary** (`resample`), bypassed bit-exactly at
//!    48 kHz.
//! 3. **The two Rust-specific hazards at an FFI boundary**: a panic must not
//!    unwind into C (every entry point is wrapped in `catch_unwind`, and the
//!    shipped library is built with `--profile dist`, which is `panic =
//!    "abort"`), and `Preset::validate` (`DECISIONS.md` 52) must run on the
//!    main thread before the audio thread ever sees a coefficient — which it
//!    does, inside `pe_load_preset_toml`, which is a main-thread call.
//!
//! ## The thread contract, in one place
//!
//! The handle is not `Sync` and nothing here locks. There are exactly two
//! threads in the contract:
//!
//! - **The audio thread** owns the engine and the resampler: `pe_render` and
//!   `pe_event` and nothing else. Both are allocation-free, lock-free and
//!   syscall-free.
//! - **The main thread** owns construction, the preset and the state blob:
//!   `pe_create`, `pe_destroy`, `pe_reset`, `pe_load_preset_toml`,
//!   `pe_save_state`, `pe_last_error`. These allocate, and they must not
//!   run while a render is in flight — in an AUv3 that means outside the
//!   window between `allocateRenderResources` and `deallocateRenderResources`,
//!   which is exactly where a host makes those calls anyway.
//! - `pe_post_event` is the one crossing: a single producer on *any one*
//!   thread (the standalone app's CoreMIDI callback, or its UI) hands events to
//!   the audio thread through the engine's pre-allocated SPSC queue. It touches
//!   no state the audio thread owns.
//! - `pe_set_output_level` and `pe_output_level` are the other: **any thread,
//!   at any time, including while a render is in flight.** The level is one
//!   atomic the caller stores and `pe_render` loads at the top of each call;
//!   the engine ramps to it over 20 ms, so a fader dragged during a chord does
//!   not click. It survives `pe_load_preset_toml` and `pe_reset`, because it is
//!   the host's level and not the instrument's (`DECISIONS.md` 533).
//!
//! The plugin path does not use the queue at all: a host delivers MIDI to an
//! AUv3 on the audio thread, in the render block's event list, so it calls
//! `pe_event` directly. Both entry points already existed in the engine —
//! `EventSender` and `handle_event` are separate on purpose.

pub mod resample;

use piano_emulator::engine::{Engine, EventSender};
use piano_emulator::preset::Preset;
use piano_emulator::types::FlushToZero;
use piano_emulator::{Event, PedalEvent, BLOCK};
use resample::{Boundary, MAX_SINC_CHUNK};
use std::cell::UnsafeCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU32, Ordering};

/// Version of this ABI. Bumped whenever a signature, a struct layout or the
/// meaning of a field changes, or an entry point is added; a host that loads
/// the library dynamically should compare it against `pe_abi_version` before
/// calling anything else.
///
/// 3 added `pe_set_output_level` and `pe_output_level`.
/// 4 added `PE_EVENT_ALL_NOTES_OFF`, `PE_EVENT_ALL_SOUND_OFF`,
/// `pe_timed_event_t`, and `pe_render_events` for unified host/engine event
/// scheduling across 44.1 / 48 / 96 kHz.
/// 5 added `pe_latency_frames`; at a host rate other than 48 kHz a timed event
/// now lands behind its timestamp by that constant.
pub const PE_ABI_VERSION: u32 = 5;

/// The engine's own sample rate, in Hz. A host running at exactly this rate
/// gets the resampler bypassed and is sample-for-sample what the offline
/// renderer produces.
pub const PE_ENGINE_SAMPLE_RATE: u32 = 48_000;

/// Largest velocity the engine takes. Anything above it is clamped.
///
/// **The field has two lanes**, and they are the engine's own
/// (`piano_emulator::velocity_from_midi`), unchanged by the crossing:
///
/// - `0 ..= 255` is a **MIDI 1.0 velocity**, the 7-bit number a keyboard sends
///   (the lane is a byte wide so that no value the engine's own field could
///   hold before it widened changed meaning). 0 is the silent press — the
///   damper lifts and nothing is struck; anything over 127 is clamped to 127.
/// - `256 ..= 65535` is a **high-resolution velocity** in 1/512 of a MIDI step,
///   which is where MIDI 2.0's 16 bits go (`SHIPPING.md` §4: the SL88 MK2 sends
///   them). A 7-bit velocity `v` is exactly `v * 512` here, so both spellings
///   of the same note play the same note.
///
/// A host with a 7-bit source should use the first lane and can ignore the
/// second entirely. The ABI carried this field in 32 bits from version 1 so
/// that widening it would not move any struct offset; version 2 is the widening
/// itself, and it only added meaning to values that used to be clamped.
pub const PE_MAX_VELOCITY: u32 = 65_535;

/// Lowest master output level `pe_set_output_level` takes, in dB; anything
/// below it is clamped to it.
pub const PE_OUTPUT_LEVEL_MIN_DB: f32 = -60.0;

/// Highest master output level `pe_set_output_level` takes, in dB; anything
/// above it is clamped to it. At this level the safety limiter is most of the
/// sound of a fortissimo chord.
///
/// Both ends restate the engine's `soundboard::OUTPUT_LEVEL_DB`, because
/// cbindgen cannot follow a constant into another crate; a unit test holds
/// them equal.
pub const PE_OUTPUT_LEVEL_MAX_DB: f32 = 24.0;

/// Return codes. Zero is success and every failure is negative, so
/// `if (pe_load_preset_toml(...) != PE_OK)` is the whole of a caller's error
/// handling unless it wants to print `pe_last_error`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum pe_status {
    PE_OK = 0,
    /// A required pointer was null.
    PE_ERR_NULL = -1,
    /// An argument was out of range: a sample rate that is not a positive
    /// finite number, a zero or absurd block size, a length with a null buffer.
    PE_ERR_INVALID_ARGUMENT = -2,
    /// The preset text is not valid UTF-8.
    PE_ERR_UTF8 = -3,
    /// The preset did not parse, or failed `Preset::validate`. The message —
    /// which names the offending field — is at `pe_last_error`.
    PE_ERR_PRESET = -4,
    /// The destination buffer is too small; the call that returns a size tells
    /// you how much it needs.
    PE_ERR_BUFFER_TOO_SMALL = -5,
    /// A panic was caught at the boundary. The library is still usable — no
    /// unwinding crossed into C — but whatever was being done did not happen,
    /// and this is a bug worth reporting.
    PE_ERR_PANIC = -6,
}

/// What a `pe_event_t` is. Values outside this list are ignored rather than
/// rejected, so a newer host cannot crash an older library.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum pe_event_kind {
    /// `key`, `vel`. Any nonzero velocity throws the hammer — velocity 1 is a
    /// genuine pianissimo note and is never reinterpreted as a silent press
    /// (`DECISIONS.md` 55). Velocity 0 means the same as `PE_EVENT_KEY_DOWN`.
    PE_EVENT_NOTE_ON = 0,
    /// `key`, `vel`, where `vel` is the **release** velocity: how fast the key
    /// returns sets how fast the damper lands and how loud the key-off thump
    /// is. A source with no measurement should send 64, not 0.
    PE_EVENT_NOTE_OFF = 1,
    /// `key`. The silent press: the damper lifts, nothing is struck.
    PE_EVENT_KEY_DOWN = 2,
    /// `value`, 0.0 up to 1.0 down, **continuous** — half-pedalling reaches the
    /// dampers as the fraction it was played at. Map CC 64 to `cc / 127.0`, and
    /// slew-limit it over ~15 ms if it came from a 7-bit controller
    /// (`SHIPPING.md` §3).
    PE_EVENT_SUSTAIN = 3,
    /// `value` != 0.0 is down. A lever that either catches the raised damper
    /// levers or does not; there is no half of it.
    PE_EVENT_SOSTENUTO = 4,
    /// `value` != 0.0 is down. Softens the hammer and drops one struck unison
    /// string.
    PE_EVENT_UNA_CORDA = 5,
    /// Everything up, everything silent, immediately. Not a reset of the
    /// instrument's clock — see `pe_reset`.
    PE_EVENT_ALL_OFF = 6,
    /// MIDI CC 123 (All Notes Off): release every currently held key while
    /// preserving active sustain, sostenuto, and una corda pedals.
    PE_EVENT_ALL_NOTES_OFF = 7,
    /// MIDI CC 120 (All Sound Off): immediately silence all sounding audio
    /// while preserving active pedal positions.
    PE_EVENT_ALL_SOUND_OFF = 8,
    /// Master output level change in dB (`value`), clamped to
    /// `PE_OUTPUT_LEVEL_MIN_DB..=PE_OUTPUT_LEVEL_MAX_DB`. Scheduled on the
    /// engine timeline so mid-block trim automation does not split 48 kHz
    /// engine blocks. Ignored by `pe_post_event` (use `pe_set_output_level`
    /// for out-of-band updates).
    PE_EVENT_OUTPUT_LEVEL = 9,
}

/// One event, passed by value. 16 bytes, no padding, no pointers: it can be
/// built in a render callback, copied into a queue and sent over a wire.
///
/// Fields not named by the event's kind are ignored; zero them anyway.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(non_camel_case_types)]
pub struct pe_event_t {
    /// One of `pe_event_kind`. An unrecognised value is ignored.
    pub kind: u32,
    /// MIDI note number. A0 is 21 and C8 is 108; anything outside the 88 keys
    /// is ignored rather than folded into the compass.
    pub key: u32,
    /// MIDI velocity in either of `PE_MAX_VELOCITY`'s two lanes; anything
    /// above it is clamped.
    pub vel: u32,
    /// Pedal position (`0.0..=1.0`) or output level in dB for
    /// `PE_EVENT_OUTPUT_LEVEL`. Ignored by key and panic events.
    pub value: f32,
}

/// One timestamped host event passed to `pe_render_events`. 20 bytes, 4-byte
/// aligned, no padding, no pointers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(non_camel_case_types)]
pub struct pe_timed_event_t {
    /// Host-frame offset within the current render call (`0..frames`).
    /// Values `>= frames` are clamped to `frames`.
    pub frame_offset: u32,
    /// The event to apply at `frame_offset`.
    pub event: pe_event_t,
}

fn clamp_level_db(level_db: f32) -> f32 {
    let clamped = level_db.clamp(PE_OUTPUT_LEVEL_MIN_DB, PE_OUTPUT_LEVEL_MAX_DB);
    if clamped == 0.0 {
        0.0
    } else {
        clamped
    }
}

#[derive(Clone, Copy, PartialEq)]
enum ScheduledAction {
    Event(Event),
    OutputLevelDb(f32),
}

impl ScheduledAction {
    fn is_hard_silence(self) -> bool {
        matches!(
            self,
            ScheduledAction::Event(Event::AllOff | Event::AllSoundOff)
        )
    }

    /// Which of the controllers this moves: a pedal or the output level.
    fn controller(self) -> Option<usize> {
        match self {
            ScheduledAction::Event(Event::Pedal(PedalEvent::Sustain(_))) => Some(0),
            ScheduledAction::Event(Event::Pedal(PedalEvent::Sostenuto(_))) => Some(1),
            ScheduledAction::Event(Event::Pedal(PedalEvent::UnaCorda(_))) => Some(2),
            ScheduledAction::OutputLevelDb(_) => Some(3),
            _ => None,
        }
    }
}

impl pe_event_t {
    /// The engine event this is, or `None` for a kind the engine has nothing to
    /// do with. Every value is range-checked here: this is untrusted input from
    /// C, and the engine's own `Event` is a set of invariants.
    fn to_event(self) -> Option<Event> {
        let key = || u8::try_from(self.key).ok();
        let vel = || u16::try_from(self.vel.min(PE_MAX_VELOCITY)).ok();
        let value = || {
            self.value
                .is_finite()
                .then(|| self.value.clamp(0.0, 1.0))
        };
        Some(match self.kind {
            k if k == pe_event_kind::PE_EVENT_NOTE_ON as u32 => Event::NoteOn {
                key: key()?,
                vel: vel()?,
            },
            k if k == pe_event_kind::PE_EVENT_NOTE_OFF as u32 => Event::NoteOff {
                key: key()?,
                vel: vel()?,
            },
            k if k == pe_event_kind::PE_EVENT_KEY_DOWN as u32 => Event::KeyDown { key: key()? },
            k if k == pe_event_kind::PE_EVENT_SUSTAIN as u32 => {
                Event::Pedal(PedalEvent::Sustain(value()?))
            }
            k if k == pe_event_kind::PE_EVENT_SOSTENUTO as u32 => {
                Event::Pedal(PedalEvent::Sostenuto(value()? != 0.0))
            }
            k if k == pe_event_kind::PE_EVENT_UNA_CORDA as u32 => {
                Event::Pedal(PedalEvent::UnaCorda(value()? != 0.0))
            }
            k if k == pe_event_kind::PE_EVENT_ALL_OFF as u32 => Event::AllOff,
            k if k == pe_event_kind::PE_EVENT_ALL_NOTES_OFF as u32 => Event::AllNotesOff,
            k if k == pe_event_kind::PE_EVENT_ALL_SOUND_OFF as u32 => Event::AllSoundOff,
            _ => return None,
        })
    }

    fn to_action(self) -> Option<ScheduledAction> {
        if self.kind == pe_event_kind::PE_EVENT_OUTPUT_LEVEL as u32 {
            return self
                .value
                .is_finite()
                .then(|| ScheduledAction::OutputLevelDb(clamp_level_db(self.value)));
        }
        self.to_event().map(ScheduledAction::Event)
    }
}

/// Capacity of the audio thread's pre-allocated engine-timeline heap and batch
/// staging buffer. Allocated once in `pe_create`; never grows or reallocates
/// on the audio path.
const SCHEDULED_EVENT_CAPACITY: usize = 4096;

#[derive(Clone, Copy)]
struct ScheduledItem {
    engine_frame: u64,
    seq: u64,
    action: ScheduledAction,
}

impl ScheduledItem {
    #[inline]
    fn key(self) -> (u64, u64) {
        (self.engine_frame, self.seq)
    }
}

/// Fixed-capacity binary min-heap ordered by `(engine_frame, seq)`.
///
/// Guarantees O(log N) worst-case insertion and extraction, zero audio-thread
/// allocations, and strict FIFO stability for equal timestamps.
struct EventHeap {
    buf: Box<[ScheduledItem]>,
    len: usize,
}

impl EventHeap {
    fn new(capacity: usize) -> Self {
        EventHeap {
            buf: vec![
                ScheduledItem {
                    engine_frame: 0,
                    seq: 0,
                    action: ScheduledAction::Event(Event::AllOff),
                };
                capacity
            ]
            .into_boxed_slice(),
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.len == self.buf.len()
    }

    #[inline]
    fn remaining_capacity(&self) -> usize {
        self.buf.len() - self.len
    }

    #[inline]
    fn peek(&self) -> Option<ScheduledItem> {
        if self.len == 0 {
            None
        } else {
            Some(self.buf[0])
        }
    }

    fn push(&mut self, item: ScheduledItem) -> bool {
        if self.len == self.buf.len() {
            return false;
        }
        let mut idx = self.len;
        self.buf[idx] = item;
        self.len += 1;
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if self.buf[parent].key() <= self.buf[idx].key() {
                break;
            }
            self.buf.swap(parent, idx);
            idx = parent;
        }
        true
    }

    fn pop(&mut self) -> Option<ScheduledItem> {
        if self.len == 0 {
            return None;
        }
        let root = self.buf[0];
        self.len -= 1;
        if self.len > 0 {
            self.buf[0] = self.buf[self.len];
            let mut idx = 0;
            loop {
                let left = 2 * idx + 1;
                if left >= self.len {
                    break;
                }
                let right = left + 1;
                let smallest = if right < self.len && self.buf[right].key() < self.buf[left].key() {
                    right
                } else {
                    left
                };
                if self.buf[idx].key() <= self.buf[smallest].key() {
                    break;
                }
                self.buf.swap(idx, smallest);
                idx = smallest;
            }
        }
        Some(root)
    }
}

#[derive(Clone, Copy)]
struct BatchItem {
    offset: u64,
    input_idx: usize,
    action: ScheduledAction,
}

impl BatchItem {
    #[inline]
    fn key(self) -> (u64, usize) {
        (self.offset, self.input_idx)
    }
}

/// In-place allocation-free stable sort by `(offset, input_idx)`.
///
/// O(N) fast path when the caller's batch is already ordered (the common AUv3
/// and MIDI case); O(N log N) worst-case heapsort for arbitrary unsorted input.
fn sort_batch_stable(items: &mut [BatchItem]) {
    let n = items.len();
    if n <= 1 {
        return;
    }
    if items.windows(2).all(|w| w[0].key() <= w[1].key()) {
        return;
    }
    // Build max-heap.
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down_max(items, start, n);
    }
    // Extract elements from max-heap into sorted suffix.
    let mut end = n;
    while end > 1 {
        end -= 1;
        items.swap(0, end);
        sift_down_max(items, 0, end);
    }
}

#[inline]
fn sift_down_max(items: &mut [BatchItem], mut root: usize, len: usize) {
    loop {
        let left = 2 * root + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let largest = if right < len && items[right].key() > items[left].key() {
            right
        } else {
            left
        };
        if items[root].key() >= items[largest].key() {
            break;
        }
        items.swap(root, largest);
        root = largest;
    }
}

/// Everything the audio thread owns, in one place so that no other entry point
/// can reach it by accident.
struct Audio {
    engine: Engine,
    boundary: Boundary,
    /// Host rate this audio context renders at.
    host_sample_rate: f64,
    /// Exact host frames emitted since create / load / reset / hard silence.
    host_frames: u64,
    /// Exact 48 kHz engine frames pulled from `engine.process` since create /
    /// load / reset / hard silence.
    engine_frames: u64,
    /// Engine frames a timed event is scheduled behind its host timestamp: 0 on
    /// the bypass. See `event_latency`.
    latency: u64,
    /// High-water mark of scheduled `engine_frame`s, so an event never lands
    /// before an already-pending earlier one.
    last_scheduled_engine: u64,
    /// Monotonic sequence counter for FIFO tie-breaking in `EventHeap`.
    next_seq: u64,
    /// Pre-allocated timeline min-heap for `pe_render_events`.
    scheduled: EventHeap,
    /// The newest event of each controller to have joined `scheduled`.
    newest_controllers: [Option<ScheduledItem>; 4],
    /// Pre-allocated staging buffer for copying and sorting incoming batches
    /// before output buffers are mutably borrowed.
    batch: Box<[BatchItem]>,
    /// The output level, in dB, last handed to `engine`. Compared with
    /// `pe_engine::level_db` at the top of every render.
    level_db: f32,
    /// Whether `engine` has rendered since it was built, loaded or reset. A
    /// level that arrives before the first render is applied at once rather
    /// than ramped: there is nothing sounding to click, and a host that sets
    /// its level and then plays gets the level from the first sample.
    started: bool,
}

impl Audio {
    fn reset_timeline(&mut self, keep_started: bool) {
        self.boundary.reset();
        self.scheduled.clear();
        self.newest_controllers = [None; 4];
        self.host_frames = 0;
        self.engine_frames = 0;
        self.last_scheduled_engine = 0;
        if !keep_started {
            self.started = false;
        }
    }

    #[inline]
    fn alloc_seq(&mut self) -> u64 {
        let s = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        s
    }

    /// Converts a host-rate frame position to the corresponding 48 kHz engine
    /// frame using exact rational arithmetic whenever `host_sample_rate` is an
    /// exact integer (all standard audio rates: 44.1, 48, 88.2, 96, 192 kHz).
    #[inline]
    fn host_to_engine_ceil(&self, host_frame: u64) -> u64 {
        let rate = self.host_sample_rate;
        if rate.fract() == 0.0 && rate >= 1.0 && rate <= u64::MAX as f64 {
            let den = rate as u128;
            let num = (host_frame as u128) * (PE_ENGINE_SAMPLE_RATE as u128);
            num.div_ceil(den) as u64
        } else {
            ((host_frame as f64) * (PE_ENGINE_SAMPLE_RATE as f64 / rate)).ceil() as u64
        }
    }

    #[inline]
    fn floor_engine(&self) -> u64 {
        self.engine_frames.max(self.last_scheduled_engine)
    }

    /// The engine frame an event at `abs_host` takes effect: the start of the
    /// 128-frame engine block (`DECISIONS.md` 55) containing its timestamp plus
    /// `latency`, never backwards. Off the bypass that block has never been
    /// pulled yet, so the mapping depends on the timestamp alone and not on the
    /// host's buffer sizes.
    ///
    /// A level at frame 0 of a stream is the level it starts at, not a change to
    /// ramp to, so it does not wait.
    #[inline]
    fn map_host_to_engine_frame(&self, abs_host: u64, floor: u64, action: ScheduledAction) -> u64 {
        if abs_host == 0 && !self.started && matches!(action, ScheduledAction::OutputLevelDb(_)) {
            return 0;
        }
        let frame = self
            .host_to_engine_ceil(abs_host)
            .saturating_add(self.latency);
        let block_start = frame - (frame % BLOCK as u64);
        debug_assert!(self.latency == 0 || block_start >= self.engine_frames);
        block_start.max(floor)
    }

    fn apply_action(&mut self, action: ScheduledAction, level_db_atomic: &AtomicU32) {
        match action {
            ScheduledAction::Event(ev) => {
                if matches!(ev, Event::AllOff | Event::AllSoundOff | Event::AllNotesOff) {
                    // Drain any older UI/main-thread SPSC events before a
                    // synchronous panic so a previously posted note cannot
                    // fire after the panic executes.
                    self.engine.drain_queued_events();
                }
                self.engine.handle_event(ev);
            }
            ScheduledAction::OutputLevelDb(db) => {
                if db.to_bits() != self.level_db.to_bits() {
                    if self.started {
                        self.engine.set_output_level_db(db);
                    } else {
                        self.engine.set_output_level_db_now(db);
                    }
                    self.level_db = db;
                }
                level_db_atomic.store(db.to_bits(), Ordering::Relaxed);
            }
        }
    }

    /// Pushes `item` into the min-heap. If the heap is full, evicts and
    /// applies the earliest item (preserving causal and FIFO order) rather
    /// than executing a trailing panic or note-off ahead of earlier events.
    ///
    /// Off the bypass that is up to `latency` too soon, so a controller that
    /// repeats the value still waiting for the same frame, which changes nothing,
    /// takes no room. What is left to fill the heap is more than 8192 notes and
    /// changes of controller within the latency (about 5 ms).
    fn push_ordered(&mut self, item: ScheduledItem, level_db_atomic: &AtomicU32) {
        self.last_scheduled_engine = self.last_scheduled_engine.max(item.engine_frame);
        if let Some(controller) = item.action.controller() {
            let waiting = self.newest_controllers[controller]
                .replace(item)
                .filter(|newest| newest.engine_frame > self.engine_frames);
            let same =
                |w: ScheduledItem| w.engine_frame == item.engine_frame && w.action == item.action;
            if waiting.is_some_and(same) {
                return;
            }
        }
        if self.scheduled.is_full() {
            if let Some(front) = self.scheduled.peek() {
                if front.key() <= item.key() {
                    let earliest = self.scheduled.pop().unwrap();
                    self.apply_action(earliest.action, level_db_atomic);
                    let _ = self.scheduled.push(item);
                    return;
                }
            }
            self.apply_action(item.action, level_db_atomic);
        } else {
            let _ = self.scheduled.push(item);
        }
    }

    fn drain_due(&mut self, level_db_atomic: &AtomicU32) {
        while let Some(front) = self.scheduled.peek() {
            if front.engine_frame <= self.engine_frames {
                let item = self.scheduled.pop().unwrap();
                self.apply_action(item.action, level_db_atomic);
            } else {
                break;
            }
        }
    }

    fn drain_all_scheduled(&mut self, level_db_atomic: &AtomicU32) {
        while let Some(item) = self.scheduled.pop() {
            self.apply_action(item.action, level_db_atomic);
        }
    }

    /// Advances host rendering up to `target_offset` (or the absolute 128-frame
    /// engine block start containing `target_offset` on 48 kHz `Bypass` when
    /// `!exact`) so already-queued earlier events drain before a large group
    /// is applied.
    fn advance_for_offset(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        pos: &mut usize,
        target_offset: usize,
        exact: bool,
        level_db_atomic: &AtomicU32,
    ) {
        let clamped = target_offset.min(l.len());
        let flush_to = if exact || !matches!(self.boundary, Boundary::Bypass) {
            clamped
        } else if clamped <= *pos {
            *pos
        } else {
            let abs_target = self.host_frames.saturating_add((clamped - *pos) as u64);
            let abs_block_start = abs_target - (abs_target % BLOCK as u64);
            let delta = abs_block_start.saturating_sub(self.host_frames) as usize;
            (*pos).saturating_add(delta).min(clamped)
        };
        if flush_to > *pos {
            self.render_audio_span(&mut l[*pos..flush_to], &mut r[*pos..flush_to], level_db_atomic);
            *pos = flush_to;
        }
    }

    /// Enqueues a sorted non-silence slice `self.batch[start..end]`, advancing
    /// `pos` on demand if the heap would otherwise overflow so future events
    /// are never executed early. Sequence numbers are assigned in sorted order
    /// so quantization ties preserve host-offset order.
    fn enqueue_sorted_batch_range(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        pos: &mut usize,
        start: usize,
        end: usize,
        level_db_atomic: &AtomicU32,
    ) {
        if start >= end {
            return;
        }
        if (end - start) <= self.scheduled.remaining_capacity() {
            let base_host = self.host_frames;
            let floor = self.floor_engine();
            let seg_pos = *pos as u64;
            for i in start..end {
                let b = self.batch[i];
                let local_off = b.offset.saturating_sub(seg_pos);
                let abs_host = base_host.saturating_add(local_off);
                let target_engine = self.map_host_to_engine_frame(abs_host, floor, b.action);
                let seq = self.alloc_seq();
                self.push_ordered(
                    ScheduledItem {
                        engine_frame: target_engine,
                        seq,
                        action: b.action,
                    },
                    level_db_atomic,
                );
            }
            return;
        }

        // Heap cannot fit the entire range at once: group by host offset and
        // render audio up to each overflowing offset first so events never
        // fire before their timestamp.
        let mut g = start;
        while g < end {
            let off = self.batch[g].offset;
            let mut g_end = g + 1;
            while g_end < end && self.batch[g_end].offset == off {
                g_end += 1;
            }
            if (g_end - g) > self.scheduled.remaining_capacity() {
                self.advance_for_offset(l, r, pos, off as usize, false, level_db_atomic);
            }
            let base_host = self.host_frames;
            let floor = self.floor_engine();
            let local_off = off.saturating_sub(*pos as u64);
            for i in g..g_end {
                let b = self.batch[i];
                let target_engine = self.map_host_to_engine_frame(
                    base_host.saturating_add(local_off),
                    floor,
                    b.action,
                );
                if target_engine <= self.engine_frames && self.scheduled.is_empty() {
                    self.last_scheduled_engine = self.last_scheduled_engine.max(target_engine);
                    self.apply_action(b.action, level_db_atomic);
                } else if target_engine <= self.engine_frames {
                    self.drain_due(level_db_atomic);
                    if self.scheduled.is_empty() {
                        self.last_scheduled_engine = self.last_scheduled_engine.max(target_engine);
                        self.apply_action(b.action, level_db_atomic);
                    } else {
                        let seq = self.alloc_seq();
                        self.push_ordered(
                            ScheduledItem {
                                engine_frame: target_engine,
                                seq,
                                action: b.action,
                            },
                            level_db_atomic,
                        );
                    }
                } else {
                    let seq = self.alloc_seq();
                    self.push_ordered(
                        ScheduledItem {
                            engine_frame: target_engine,
                            seq,
                            action: b.action,
                        },
                        level_db_atomic,
                    );
                }
            }
            g = g_end;
        }
    }

    fn render_audio_span(&mut self, l: &mut [f32], r: &mut [f32], level_db_atomic: &AtomicU32) {
        if l.is_empty() {
            self.drain_due(level_db_atomic);
            return;
        }
        let frames = l.len() as u64;
        let engine = &mut self.engine;
        let scheduled = &mut self.scheduled;
        let engine_frames = &mut self.engine_frames;
        let level_db = &mut self.level_db;
        let started = &mut self.started;
        self.boundary.render(
            &mut |in_l: &mut [f32], in_r: &mut [f32]| {
                let needed = in_l.len();
                let mut done = 0usize;
                while done < needed {
                    while let Some(front) = scheduled.peek() {
                        if front.engine_frame <= *engine_frames {
                            let item = scheduled.pop().unwrap();
                            match item.action {
                                ScheduledAction::Event(ev) => {
                                    if matches!(
                                        ev,
                                        Event::AllOff | Event::AllSoundOff | Event::AllNotesOff
                                    ) {
                                        engine.drain_queued_events();
                                    }
                                    engine.handle_event(ev);
                                }
                                ScheduledAction::OutputLevelDb(db) => {
                                    if db.to_bits() != level_db.to_bits() {
                                        if *started {
                                            engine.set_output_level_db(db);
                                        } else {
                                            engine.set_output_level_db_now(db);
                                        }
                                        *level_db = db;
                                    }
                                    level_db_atomic.store(db.to_bits(), Ordering::Relaxed);
                                }
                            }
                        } else {
                            break;
                        }
                    }
                    let until_next = match scheduled.peek() {
                        Some(next) => {
                            let delta = next.engine_frame.saturating_sub(*engine_frames);
                            usize::try_from(delta).unwrap_or(usize::MAX)
                        }
                        None => needed - done,
                    };
                    let step = until_next.min(needed - done);
                    engine.process(&mut in_l[done..done + step], &mut in_r[done..done + step]);
                    *started = true;
                    *engine_frames = engine_frames.saturating_add(step as u64);
                    done += step;
                }
            },
            l,
            r,
        );
        self.host_frames = self.host_frames.saturating_add(frames);
    }

    /// Processes a sorted window `self.batch[..count]` against `l`/`r`
    /// starting from `*pos`. When `render_to_end` is true, renders through
    /// `l.len()` after the last event; otherwise advances to `window_end`
    /// (aligned on `Bypass`) so the heap drains before the next window.
    fn render_staged_window(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        pos: &mut usize,
        count: usize,
        window_end: Option<usize>,
        level_db_atomic: &AtomicU32,
    ) {
        let total_frames = l.len();
        let mut idx = 0usize;

        while idx < count {
            let cut = (idx..count).find(|&i| self.batch[i].action.is_hard_silence());
            match cut {
                None => {
                    self.enqueue_sorted_batch_range(l, r, pos, idx, count, level_db_atomic);
                    idx = count;
                }
                Some(cut_idx) => {
                    let cut_offset = (self.batch[cut_idx].offset as usize).min(total_frames);
                    self.enqueue_sorted_batch_range(l, r, pos, idx, cut_idx, level_db_atomic);
                    if cut_offset > *pos {
                        self.render_audio_span(
                            &mut l[*pos..cut_offset],
                            &mut r[*pos..cut_offset],
                            level_db_atomic,
                        );
                        *pos = cut_offset;
                    }
                    // Drain prior queued events (preserving e.g. sustain before
                    // CC120), apply hard silence (which also drains SPSC UI
                    // events), and flush the sinc boundary.
                    self.drain_all_scheduled(level_db_atomic);
                    let silence = self.batch[cut_idx].action;
                    self.apply_action(silence, level_db_atomic);
                    self.reset_timeline(false);
                    idx = cut_idx + 1;
                }
            }
        }

        match window_end {
            None => {
                if *pos < total_frames || (total_frames == 0) {
                    self.render_audio_span(&mut l[*pos..], &mut r[*pos..], level_db_atomic);
                    *pos = total_frames;
                }
            }
            Some(end_off) => {
                self.advance_for_offset(l, r, pos, end_off, false, level_db_atomic);
            }
        }
    }

    /// Allocation-free windowed sweep for callers passing
    /// `> SCHEDULED_EVENT_CAPACITY` events in one call (arbitrary order,
    /// already verified disjoint from `l`/`r`). Preserves exact host-offset
    /// order, exact hard-silence boundary flushing, and never fires future
    /// events early.
    fn render_large_batch(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        timed: &[pe_timed_event_t],
        level_db_atomic: &AtomicU32,
    ) {
        let total_frames = l.len();
        let total_u64 = total_frames as u64;
        let mut pos = 0usize;
        let mut min_off = 0u64;

        loop {
            let mut next_off = u64::MAX;
            let mut remaining = 0usize;
            for te in timed {
                if te.event.to_action().is_some() {
                    let off = (te.frame_offset as u64).min(total_u64);
                    if off >= min_off {
                        remaining += 1;
                        if off < next_off {
                            next_off = off;
                        }
                    }
                }
            }
            if next_off == u64::MAX {
                break;
            }

            let mut at_next = 0usize;
            let mut has_hard_silence_at_next = false;
            for te in timed {
                if let Some(action) = te.event.to_action() {
                    let off = (te.frame_offset as u64).min(total_u64);
                    if off == next_off {
                        at_next += 1;
                        if action.is_hard_silence() {
                            has_hard_silence_at_next = true;
                        }
                    }
                }
            }

            if at_next > SCHEDULED_EVENT_CAPACITY {
                // More than 4096 events share the exact same host offset
                // `next_off`: advance audio up to `next_off` first, then
                // stream all events at `next_off` in original input order.
                self.advance_for_offset(
                    l,
                    r,
                    &mut pos,
                    next_off as usize,
                    has_hard_silence_at_next,
                    level_db_atomic,
                );
                for te in timed {
                    let Some(action) = te.event.to_action() else {
                        continue;
                    };
                    let off = (te.frame_offset as u64).min(total_u64);
                    if off != next_off {
                        continue;
                    }
                    if action.is_hard_silence() {
                        if (next_off as usize) > pos {
                            self.render_audio_span(
                                &mut l[pos..next_off as usize],
                                &mut r[pos..next_off as usize],
                                level_db_atomic,
                            );
                            pos = next_off as usize;
                        }
                        self.drain_all_scheduled(level_db_atomic);
                        self.apply_action(action, level_db_atomic);
                        self.reset_timeline(false);
                    } else {
                        let base_host = self.host_frames;
                        let floor = self.floor_engine();
                        let local_off = off.saturating_sub(pos as u64);
                        let target_engine = self.map_host_to_engine_frame(
                            base_host.saturating_add(local_off),
                            floor,
                            action,
                        );
                        if target_engine <= self.engine_frames {
                            self.drain_due(level_db_atomic);
                            if self.scheduled.is_empty() {
                                self.last_scheduled_engine =
                                    self.last_scheduled_engine.max(target_engine);
                                self.apply_action(action, level_db_atomic);
                                continue;
                            }
                        }
                        let seq = self.alloc_seq();
                        self.push_ordered(
                            ScheduledItem {
                                engine_frame: target_engine,
                                seq,
                                action,
                            },
                            level_db_atomic,
                        );
                    }
                }
                if next_off == total_u64 {
                    break;
                }
                min_off = next_off + 1;
            } else {
                // Find the largest `upper_off >= next_off` whose events fit in
                // `self.batch` (`<= SCHEDULED_EVENT_CAPACITY`).
                let upper_off = if remaining <= SCHEDULED_EVENT_CAPACITY {
                    total_u64
                } else {
                    let mut lo = next_off;
                    let mut hi = total_u64;
                    while lo < hi {
                        let mid = lo + (hi - lo).div_ceil(2);
                        let mut cnt = 0usize;
                        for te in timed {
                            if te.event.to_action().is_some() {
                                let off = (te.frame_offset as u64).min(total_u64);
                                if off >= next_off && off <= mid {
                                    cnt += 1;
                                }
                            }
                        }
                        if cnt <= SCHEDULED_EVENT_CAPACITY {
                            lo = mid;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    lo
                };

                let mut staged = 0usize;
                for (idx, te) in timed.iter().enumerate() {
                    let Some(action) = te.event.to_action() else {
                        continue;
                    };
                    let off = (te.frame_offset as u64).min(total_u64);
                    if off >= next_off && off <= upper_off {
                        self.batch[staged] = BatchItem {
                            offset: off,
                            input_idx: idx,
                            action,
                        };
                        staged += 1;
                    }
                }
                sort_batch_stable(&mut self.batch[..staged]);
                let is_last = upper_off == total_u64;
                self.render_staged_window(
                    l,
                    r,
                    &mut pos,
                    staged,
                    if is_last { None } else { Some(upper_off as usize) },
                    level_db_atomic,
                );
                if is_last {
                    break;
                }
                min_off = upper_off + 1;
            }
        }

        if pos < total_frames || total_frames == 0 {
            self.render_audio_span(&mut l[pos..], &mut r[pos..], level_db_atomic);
        }
    }
}

/// Engine frames a timed event is scheduled behind its host timestamp: the least
/// that never puts an event, moved back to the start of its block, in audio the
/// boundary has already pulled. Onsets fall `(-BLOCK, 0]` engine frames from
/// timestamp + latency, the spread the bypass has about no latency at all.
///
/// The host's position, the resampler's chunk and the block grid come round to
/// where they started, within 2352 host frames at 44.1 kHz and 256 at 96, so one
/// cycle is run and measured. Where the ratio of the rates is not exact in
/// binary, `rubato`'s position drifts, and after hours it can ask for one frame
/// more in a chunk that ends on a whole engine frame, where it rounds up. That
/// frame is counted from the start: it can cost a whole block. A rate whose cycle is too long to
/// run gets both worst cases added. Leaves the boundary reset.
fn event_latency(boundary: &mut Boundary, host_rate: f64) -> u64 {
    if matches!(boundary, Boundary::Bypass) {
        return 0;
    }
    let block = BLOCK as u64;
    let chunk = MAX_SINC_CHUNK as u64;
    let engine_frames = |host: u64| host as f64 * PE_ENGINE_SAMPLE_RATE as f64 / host_rate;
    let mut latency = (boundary.max_lead_frames() + BLOCK - 1) as u64;
    let (mut pulled, mut least) = (0u64, 0u64);
    for host in 1..=16_384u64 {
        let mut count = |l: &mut [f32], r: &mut [f32]| {
            l.fill(0.0);
            r.fill(0.0);
            pulled += l.len() as u64;
        };
        boundary.render(&mut count, &mut [0.0], &mut [0.0]);
        let position = engine_frames(host);
        let chunk_end = engine_frames(host.next_multiple_of(chunk));
        let drift = u64::from(!ratio_is_exact(host_rate) && chunk_end.fract() == 0.0);
        let free = (pulled + drift).next_multiple_of(block);
        least = least.max(free - position.ceil() as u64);
        if host % chunk == 0 && position % block as f64 == 0.0 {
            latency = least;
            break;
        }
    }
    boundary.reset();
    latency
}

/// Whether the engine frames per host frame are a short binary fraction, as at
/// 96 and 32 kHz but not at 44.1, so that the resampler steps without rounding.
fn ratio_is_exact(host_rate: f64) -> bool {
    (PE_ENGINE_SAMPLE_RATE as f64 / host_rate * 1024.0).fract() == 0.0
}

/// An engine, its boundary resampler and its preset. Opaque to C.
///
/// The fields are in `UnsafeCell`s and are handed out one at a time rather than
/// through a `&mut` to the whole struct, because `pe_post_event` runs on a
/// different thread from `pe_render` and the two must never alias: the audio
/// thread reaches `audio`, the producer reaches `sender`, and the main thread
/// reaches the rest.
#[allow(non_camel_case_types)]
pub struct pe_engine {
    audio: UnsafeCell<Audio>,
    sender: UnsafeCell<EventSender>,
    preset_toml: UnsafeCell<String>,
    last_error: UnsafeCell<CString>,
    /// The master output level the host asked for, in dB, as `f32` bits. The
    /// one field any thread may write while the audio thread renders.
    level_db: AtomicU32,
    host_sample_rate: f64,
    max_frames: u32,
    /// `Audio::latency` in host frames, for `pe_latency_frames`.
    latency_frames: u32,
    bypassed: bool,
}

/// Widest host block we will accept. Well past any real device; the point is
/// that a garbage value cannot ask for a gigabyte of scratch.
const MAX_BLOCK_FRAMES: u32 = 1 << 16;

/// Sample rates outside this are not a host, they are a mistake.
const MIN_HOST_RATE: f64 = 8_000.0;
const MAX_HOST_RATE: f64 = 768_000.0;

impl pe_engine {
    fn build(preset: Preset, toml: String, host_sample_rate: f64, max_frames: u32) -> Option<Self> {
        let mut boundary = Boundary::new(host_sample_rate, max_frames)?;
        let bypassed = matches!(boundary, Boundary::Bypass);
        let latency = event_latency(&mut boundary, host_sample_rate);
        let latency_frames =
            (latency as f64 * host_sample_rate / PE_ENGINE_SAMPLE_RATE as f64).ceil() as u32;
        let (engine, sender) = Engine::new(&preset);
        Some(pe_engine {
            audio: UnsafeCell::new(Audio {
                engine,
                boundary,
                host_sample_rate,
                host_frames: 0,
                engine_frames: 0,
                latency,
                last_scheduled_engine: 0,
                next_seq: 0,
                scheduled: EventHeap::new(SCHEDULED_EVENT_CAPACITY * 2),
                newest_controllers: [None; 4],
                batch: vec![
                    BatchItem {
                        offset: 0,
                        input_idx: 0,
                        action: ScheduledAction::Event(Event::AllOff),
                    };
                    SCHEDULED_EVENT_CAPACITY
                ]
                .into_boxed_slice(),
                level_db: 0.0,
                started: false,
            }),
            sender: UnsafeCell::new(sender),
            preset_toml: UnsafeCell::new(toml),
            last_error: UnsafeCell::new(CString::default()),
            level_db: AtomicU32::new(0.0f32.to_bits()),
            host_sample_rate,
            max_frames,
            latency_frames,
            bypassed,
        })
    }

    /// # Safety
    /// The caller must hold the audio-thread half of the contract.
    #[allow(clippy::mut_from_ref)]
    unsafe fn audio(&self) -> &mut Audio {
        &mut *self.audio.get()
    }

    /// # Safety
    /// The caller must be the single producer.
    #[allow(clippy::mut_from_ref)]
    unsafe fn sender(&self) -> &mut EventSender {
        &mut *self.sender.get()
    }

    /// The output level the host last asked for, in dB.
    fn level_db(&self) -> f32 {
        f32::from_bits(self.level_db.load(Ordering::Relaxed))
    }

    /// # Safety
    /// Main thread only.
    unsafe fn set_error(&self, message: &str) {
        // A NUL inside the message would truncate it; nothing that reaches here
        // has one, and if it did the truncation is still a readable message.
        let sanitized: String = message.replace('\0', " ");
        *self.last_error.get() = CString::new(sanitized).unwrap_or_default();
    }
}

/// Runs `body`, turning a panic into a status rather than an unwind into C.
///
/// With `--profile dist` (`panic = "abort"`) no panic ever gets this far; this
/// is what makes the staticlib and the rlib safe to link into a binary that
/// unwinds, and what keeps the tests honest.
fn guard<T>(fallback: T, body: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(fallback)
}

/// Version of the ABI this library was built with; compare against
/// `PE_ABI_VERSION` from the header you compiled against.
///
/// **Thread: any.**
#[no_mangle]
pub extern "C" fn pe_abi_version() -> u32 {
    PE_ABI_VERSION
}

/// Builds an engine for a host running at `host_sample_rate` Hz and rendering
/// at most `max_frames` frames per call.
///
/// The engine starts on the built-in default preset — a complete, shippable
/// instrument — so a host that never calls `pe_load_preset_toml` still makes
/// a piano. `max_frames` is checked and handed back by `pe_max_frames`, and
/// sizes nothing: any render length is correct and allocation-free, and gives
/// the same stream.
///
/// At exactly 48000 Hz the resampler is not built at all and the host's buffers
/// go straight to the engine.
///
/// Returns null if the arguments are out of range, if the preset in the binary
/// is somehow unbuildable, or if the allocation fails. This is the only call
/// that allocates the instrument (88 voices, every coefficient), so it takes
/// hundreds of milliseconds and belongs nowhere near an audio thread.
///
/// **Thread: main.**
#[no_mangle]
pub extern "C" fn pe_create(host_sample_rate: f64, max_frames: u32) -> *mut pe_engine {
    guard(std::ptr::null_mut(), || {
        if !(MIN_HOST_RATE..=MAX_HOST_RATE).contains(&host_sample_rate)
            || max_frames == 0
            || max_frames > MAX_BLOCK_FRAMES
        {
            return std::ptr::null_mut();
        }
        let preset = Preset::default();
        let toml = preset.to_toml();
        match pe_engine::build(preset, toml, host_sample_rate, max_frames) {
            Some(engine) => Box::into_raw(Box::new(engine)),
            None => std::ptr::null_mut(),
        }
    })
}

/// Frees an engine. Null is accepted and does nothing. After this the pointer
/// is dangling: nothing else may be called with it, and no render may be in
/// flight.
///
/// **Thread: main.**
///
/// # Safety
/// `engine` must be a pointer from `pe_create` that has not been destroyed.
#[no_mangle]
pub unsafe extern "C" fn pe_destroy(engine: *mut pe_engine) {
    guard((), || {
        if engine.is_null() {
            return;
        }
        drop(Box::from_raw(engine));
    });
}

/// Silences the instrument and clears the boundary filter's history: every
/// damper down, every string still, no partial resampler chunk left over. What
/// a host calls when the transport stops or the plugin is bypassed.
///
/// It advances the engine by one 128-frame block, which is what flushes the
/// remainder left by the last render; that block is silence and is discarded.
///
/// It deliberately does **not** reset the engine's frame counter, which seeds
/// the mechanism noise: two identical gestures a minute apart are not supposed
/// to make identical key noise, and a transport stop is not a new piano.
/// Rebuild the engine if you want that.
///
/// **Thread: main** (it must not race a render).
///
/// # Safety
/// `engine` must be a live pointer from `pe_create`.
#[no_mangle]
pub unsafe extern "C" fn pe_reset(engine: *mut pe_engine) {
    guard((), || {
        let Some(state) = engine.as_ref() else {
            return;
        };
        let audio = state.audio();
        // Discard queued events before `AllOff` so the throwaway `process`
        // call below cannot drain a pending `pe_post_event` and leave a voice
        // ringing after reset.
        audio.engine.discard_queued_events();
        audio.engine.handle_event(Event::AllOff);
        // `AllOff` silences everything the engine is *about to* render, but the
        // remainder FIFO of `DECISIONS.md` 47 still holds up to a block of audio
        // that was rendered before it — at a host rate that is not a multiple of
        // 128 there is nearly always some. One throwaway block flushes it: after
        // `AllOff` the block that replaces it is exact silence, so what is left
        // in the FIFO is silence too.
        let mut discard = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        audio.engine.process(&mut discard.0, &mut discard.1);
        audio.reset_timeline(false);
    });
}

/// Loads a preset from TOML text, replacing the instrument.
///
/// `text` is `len` bytes of UTF-8; it need not be NUL-terminated. The preset is
/// parsed **and validated** here (`DECISIONS.md` 52) — a negative decay rate, a
/// zero hammer mass, a table of the wrong length are all refused with a message
/// naming the field, which `pe_last_error` returns — so the audio thread
/// never sees a coefficient that has not been checked.
///
/// On success the engine is rebuilt from scratch and everything sounding stops.
/// On failure the old instrument is untouched and still playable.
///
/// This allocates and takes hundreds of milliseconds. It also invalidates the
/// event queue, so no `pe_post_event` may be in flight.
///
/// **Thread: main.**
///
/// # Safety
/// `engine` must be live, and `text` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn pe_load_preset_toml(
    engine: *mut pe_engine,
    text: *const c_char,
    len: usize,
) -> pe_status {
    guard(pe_status::PE_ERR_PANIC, || {
        let Some(state) = engine.as_ref() else {
            return pe_status::PE_ERR_NULL;
        };
        if text.is_null() {
            state.set_error("preset text is null");
            return pe_status::PE_ERR_NULL;
        }
        if len > isize::MAX as usize {
            state.set_error("preset length exceeds addressable range");
            return pe_status::PE_ERR_INVALID_ARGUMENT;
        }
        let bytes = std::slice::from_raw_parts(text as *const u8, len);
        let Ok(toml) = std::str::from_utf8(bytes) else {
            state.set_error("preset text is not valid UTF-8");
            return pe_status::PE_ERR_UTF8;
        };
        let preset = match Preset::from_toml(toml) {
            Ok(preset) => preset,
            Err(e) => {
                state.set_error(&e.to_string());
                return pe_status::PE_ERR_PRESET;
            }
        };
        let (mut new_engine, new_sender) = Engine::new(&preset);
        // The host's level is not the preset's: the new instrument starts at
        // it, with no ramp, because it has not made a sound yet.
        let level_db = state.level_db();
        new_engine.set_output_level_db_now(level_db);
        // Only now, with a validated preset and a built engine in hand, is
        // anything the audio thread reads touched.
        let audio = state.audio();
        audio.engine = new_engine;
        audio.level_db = level_db;
        audio.reset_timeline(false);
        *state.sender.get() = new_sender;
        *state.preset_toml.get() = preset.to_toml();
        state.set_error("");
        pe_status::PE_OK
    })
}

/// The message from the last failed call on this engine, as a NUL-terminated
/// UTF-8 string, or an empty string if the last call succeeded. Never null.
///
/// The pointer is owned by the engine and is valid until the next call that can
/// fail, or until `pe_destroy`.
///
/// **Thread: main.**
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_last_error(engine: *const pe_engine) -> *const c_char {
    guard(c"".as_ptr(), || match engine.as_ref() {
        Some(state) => (*state.last_error.get()).as_ptr(),
        None => c"".as_ptr(),
    })
}

/// Renders `frames` frames into two non-interleaved channel buffers.
///
/// `left` and `right` must each have room for `frames` floats. Any length is
/// accepted, including zero and lengths that are not a multiple of the engine's
/// 128-frame block: the stream is the same however it is cut up
/// (`DECISIONS.md` 47).
///
/// At 48 kHz this is `Engine::process` and nothing else — no copy, no filter,
/// bit-for-bit what the offline renderer writes. At any other rate the output
/// is pulled through the boundary sinc, which asks the engine for as many
/// frames as it needs.
///
/// Allocation-free, lock-free, syscall-free. Denormals are flushed to zero for
/// the length of the call, and the calling thread's own floating-point mode is
/// restored before it returns.
///
/// **Thread: audio.** Never call it concurrently with itself or with any
/// main-thread entry point.
///
/// # Safety
/// `engine` must be live, and both buffers must be writable for `frames`
/// floats.
#[no_mangle]
pub unsafe extern "C" fn pe_render(
    engine: *mut pe_engine,
    left: *mut f32,
    right: *mut f32,
    frames: u32,
) {
    pe_render_events(engine, left, right, frames, std::ptr::null(), 0);
}

/// Renders `frames` host-rate frames while scheduling `event_count`
/// timestamped host events against the engine's 48 kHz timeline before any
/// resampler output chunk is pulled.
///
/// At 48 kHz this applies events on the engine's exact 128-frame block grid
/// (`DECISIONS.md` 55), bit-identical to `Engine::process`. At any other rate
/// every event sounds `pe_latency_frames` after its `frame_offset`, on the same
/// 128-frame engine grid. That delay is constant from the first frame of a
/// stream and does not depend on how the host cuts its buffers.
/// `PE_EVENT_ALL_OFF` and `PE_EVENT_ALL_SOUND_OFF` are not delayed: they apply
/// what is still waiting and silence the output at their own offset, at every
/// rate. A `PE_EVENT_OUTPUT_LEVEL` at the first frame of a stream is the level it
/// starts at.
///
/// `events` may be null when `event_count == 0`. Allocation-free, lock-free,
/// syscall-free.
///
/// **Thread: audio.** Never call concurrently with itself or with any
/// main-thread entry point.
///
/// # Safety
/// `engine` must be live; when `frames > 0`, `left` and `right` must be
/// non-overlapping writable buffers of `frames` floats; when `event_count > 0`
/// and `events` is non-null, `events` must point to `event_count` readable
/// `pe_timed_event_t` values that do not overlap `left` or `right`.
#[no_mangle]
pub unsafe extern "C" fn pe_render_events(
    engine: *mut pe_engine,
    left: *mut f32,
    right: *mut f32,
    frames: u32,
    events: *const pe_timed_event_t,
    event_count: usize,
) {
    guard((), || {
        let Some(state) = engine.as_ref() else {
            return;
        };
        let (has_events, ev_bytes) = if event_count == 0 || events.is_null() {
            (false, 0usize)
        } else {
            let Some(bytes) = event_count.checked_mul(std::mem::size_of::<pe_timed_event_t>())
            else {
                return;
            };
            if bytes > isize::MAX as usize {
                return;
            }
            (true, bytes)
        };

        let ranges_overlap = |a: usize, a_len: usize, b: usize, b_len: usize| -> bool {
            if a_len == 0 || b_len == 0 {
                return false;
            }
            match (a.checked_add(a_len), b.checked_add(b_len)) {
                (Some(a_end), Some(b_end)) => a < b_end && b < a_end,
                _ => true,
            }
        };

        let n = frames as usize;
        if n > 0 {
            if left.is_null() || right.is_null() {
                return;
            }
            let Some(byte_len) = n.checked_mul(std::mem::size_of::<f32>()) else {
                return;
            };
            if byte_len > isize::MAX as usize {
                return;
            }
            let l_addr = left as usize;
            let r_addr = right as usize;
            let ev_addr = events as usize;
            let lr_overlap = ranges_overlap(l_addr, byte_len, r_addr, byte_len);
            let ev_overlaps_out = has_events
                && event_count > SCHEDULED_EVENT_CAPACITY
                && (ranges_overlap(ev_addr, ev_bytes, l_addr, byte_len)
                    || ranges_overlap(ev_addr, ev_bytes, r_addr, byte_len));
            if lr_overlap || ev_overlaps_out {
                // A contract violation, but leaving the host's buffer as it was
                // would play whatever it last held (often the previous block, on
                // a loop). Silence it instead; raw writes, so no aliasing `&mut`.
                std::ptr::write_bytes(left, 0, n);
                std::ptr::write_bytes(right, 0, n);
                return;
            }
        }

        let _denormals = FlushToZero::enter();
        let audio = state.audio();
        // Sync out-of-band output level set by `pe_set_output_level`.
        let wanted = state.level_db();
        if wanted.to_bits() != audio.level_db.to_bits() {
            if audio.started {
                audio.engine.set_output_level_db(wanted);
            } else {
                audio.engine.set_output_level_db_now(wanted);
            }
            audio.level_db = wanted;
        }

        let frames_u64 = n as u64;
        if !has_events || event_count <= SCHEDULED_EVENT_CAPACITY {
            // Stage and sort incoming events BEFORE mutably borrowing `left` /
            // `right`, so even an overlapping event array cannot alias `&mut`.
            let mut staged = 0usize;
            if has_events {
                let timed = std::slice::from_raw_parts(events, event_count);
                for (input_idx, te) in timed.iter().enumerate() {
                    let Some(action) = te.event.to_action() else {
                        continue;
                    };
                    let offset = (te.frame_offset as u64).min(frames_u64);
                    audio.batch[staged] = BatchItem {
                        offset,
                        input_idx,
                        action,
                    };
                    staged += 1;
                }
                // `timed` borrow ends here.
            }
            sort_batch_stable(&mut audio.batch[..staged]);
            let mut pos = 0usize;
            if n == 0 {
                audio.render_staged_window(&mut [], &mut [], &mut pos, staged, None, &state.level_db);
            } else {
                let l = std::slice::from_raw_parts_mut(left, n);
                let r = std::slice::from_raw_parts_mut(right, n);
                audio.render_staged_window(l, r, &mut pos, staged, None, &state.level_db);
            }
        } else {
            // Large batch (> 4096 events): already verified disjoint from
            // `left` / `right` above.
            let timed = std::slice::from_raw_parts(events, event_count);
            if n == 0 {
                audio.render_large_batch(&mut [], &mut [], timed, &state.level_db);
            } else {
                let l = std::slice::from_raw_parts_mut(left, n);
                let r = std::slice::from_raw_parts_mut(right, n);
                audio.render_large_batch(l, r, timed, &state.level_db);
            }
        }
    });
}

/// Applies an event at the start of the next render: the same as a
/// `pe_render_events` event at offset 0 of it. At 48 kHz that is the next block
/// the engine renders; at any other rate it is `pe_latency_frames` later, except
/// that `PE_EVENT_ALL_OFF` and `PE_EVENT_ALL_SOUND_OFF` silence at once.
///
/// This is the plugin path: a host hands an AUv3 its MIDI on the audio thread,
/// in the render block's event list, so the events for a block are applied
/// before the block is rendered. Onsets therefore quantise to the engine's
/// 128-frame block, 2.7 ms (`DECISIONS.md` 55); sub-block placement is
/// `DISTRIBUTION.md` M2 and will not change this signature.
///
/// An unknown kind, a key outside the 88, a velocity or pedal position out of
/// range: all ignored or clamped, never a crash.
///
/// **Thread: audio.**
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_event(engine: *mut pe_engine, event: pe_event_t) {
    guard((), || {
        let Some(state) = engine.as_ref() else {
            return;
        };
        let Some(action) = event.to_action() else {
            return;
        };
        let _denormals = FlushToZero::enter();
        let audio = state.audio();
        if action.is_hard_silence() {
            audio.drain_all_scheduled(&state.level_db);
            audio.apply_action(action, &state.level_db);
            audio.reset_timeline(false);
        } else if audio.latency > 0 || !audio.scheduled.is_empty() {
            // Never ahead of an event still waiting for its frame.
            let engine_frame =
                audio.map_host_to_engine_frame(audio.host_frames, audio.floor_engine(), action);
            let seq = audio.alloc_seq();
            audio.push_ordered(
                ScheduledItem {
                    engine_frame,
                    seq,
                    action,
                },
                &state.level_db,
            );
            audio.drain_due(&state.level_db);
        } else {
            audio.apply_action(action, &state.level_db);
        }
    });
}

/// Silently restores physical pedal positions without triggering pedal-tray
/// noise, snapping every voice's damper immediately to the restored state.
///
/// Intended for AUv3 / host `reset()` and live preset replacement where held
/// pedals must be re-synchronized onto a freshly reset or swapped engine
/// without synthesizing a spurious pedal-down thump.
///
/// `sustain` is clamped to `0.0..=1.0`; `sostenuto` and `una_corda` treat
/// `>= 0.5` as down. Non-finite values are treated as `0.0` (up).
/// Allocation-free, lock-free, syscall-free.
///
/// **Thread: audio.**
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_set_pedals_silent(
    engine: *mut pe_engine,
    sustain: f32,
    sostenuto: f32,
    una_corda: f32,
) {
    guard((), || {
        let Some(state) = engine.as_ref() else {
            return;
        };
        let sus = if sustain.is_finite() {
            sustain.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sos = sostenuto.is_finite() && sostenuto >= 0.5;
        let uc = una_corda.is_finite() && una_corda >= 0.5;
        let _denormals = FlushToZero::enter();
        let audio = state.audio();
        audio.drain_due(&state.level_db);
        audio.engine.set_pedals_silent(sus, sos, uc);
    });
}

/// Queues an event for the audio thread through the engine's pre-allocated SPSC
/// queue. Returns false if the queue is full (1024 events) or the event is not
/// one the engine understands; never blocks, never allocates.
///
/// This is the standalone app's path: CoreMIDI callbacks and the UI post here,
/// and the audio thread drains the queue before every block it renders. An
/// event therefore acts at the engine's next block at every rate, without
/// `pe_latency_frames`, and off 48 kHz it overtakes a `pe_event` or
/// `pe_render_events` event still waiting for its frame: play one handle through
/// one path or the other. A plugin has no use for it — see `pe_event`.
///
/// **Thread: any one thread.** The queue is single-producer: two threads
/// posting at once is undefined. Serialise them, or give each its own engine.
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_post_event(engine: *mut pe_engine, event: pe_event_t) -> bool {
    guard(false, || {
        let Some(state) = engine.as_ref() else {
            return false;
        };
        let Some(event) = event.to_event() else {
            return false;
        };
        state.sender().send(event)
    })
}

/// Sets the master output level, in dB over the calibrated instrument: a gain
/// on the finished signal **ahead of the engine's safety limiter**, so a level
/// that pushes a loud chord past full scale is caught by the limiter rather
/// than clipped by the host. 0 dB — the default, and what a host that never
/// calls this gets — leaves the output bit-identical to an engine without the
/// control.
///
/// The instrument is calibrated so that ten fortissimo notes struck together
/// reach the limiter's -1 dBFS threshold (`DECISIONS.md` 42), which leaves
/// ordinary playing well under full scale; this is the control for a host
/// whose material is quieter than that, such as a transcribed performance.
/// `DECISIONS.md` 534 measures what each level costs.
///
/// `level_db` is clamped to `PE_OUTPUT_LEVEL_MIN_DB ..= PE_OUTPUT_LEVEL_MAX_DB`.
/// A value that is not a finite number is refused with
/// `PE_ERR_INVALID_ARGUMENT` and the level is left where it was; this call does
/// not touch `pe_last_error`, because it is not a main-thread call.
///
/// Each `pe_render` reads the level once, on entry. A change is ramped over
/// 20 ms, so it may move while notes sound — except at the first render after
/// `pe_create`, `pe_load_preset_toml` or `pe_reset`, or the first block after
/// an all-off event, where there is nothing sounding and it applies from the
/// first sample synthesized. The ramp starts on the next block the engine
/// synthesizes; audio synthesized before that still comes out first, at the
/// gain it was made with. That is up to 127 engine frames when the host renders
/// in other than whole 128-frame blocks, and at a rate other than 48 kHz also
/// the resampler's buffered output (up to 16 host frames) and its filter's
/// look-ahead (2.7 ms). It does not wait for `pe_latency_frames`: off 48 kHz it
/// acts ahead of a `PE_EVENT_OUTPUT_LEVEL` still waiting, which then replaces it.
/// An all-off through the queue likewise takes effect at the engine's next block,
/// after any audio already synthesized, as it always has.
///
/// The limiter bounds the engine's own 48 kHz samples by full scale. At any
/// other host rate the resampler reconstructs between those samples and can
/// overshoot one the limiter held near the ceiling: by about 0.01 dB on a
/// dense fortissimo passage at +12 dB, by a few tenths of a dB with the level
/// at the top of the range (`DECISIONS.md` 534). A host that needs a hard
/// ceiling at its own rate clips after this.
///
/// The level belongs to the handle, not to the preset: it survives `pe_load_preset_toml` (the new
/// instrument starts at it) and `pe_reset`, and `pe_save_state` does not carry
/// it — a host that wants it restored saves it beside the state, as it would
/// any other parameter of its own.
///
/// Allocation-free, lock-free, syscall-free: one atomic store.
///
/// **Thread: any, including the audio thread, and including while a render is
/// in flight.** Two threads setting it at once is not undefined, but which of
/// them wins is.
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_set_output_level(engine: *mut pe_engine, level_db: f32) -> pe_status {
    guard(pe_status::PE_ERR_PANIC, || {
        let Some(state) = engine.as_ref() else {
            return pe_status::PE_ERR_NULL;
        };
        if !level_db.is_finite() {
            return pe_status::PE_ERR_INVALID_ARGUMENT;
        }
        let level_db = level_db.clamp(PE_OUTPUT_LEVEL_MIN_DB, PE_OUTPUT_LEVEL_MAX_DB);
        // -0.0 is 0 dB; store the one spelling of it.
        let level_db = if level_db == 0.0 { 0.0 } else { level_db };
        state.level_db.store(level_db.to_bits(), Ordering::Relaxed);
        pe_status::PE_OK
    })
}

/// The master output level last set by `pe_set_output_level`, in dB, after
/// clamping; 0 for a fresh engine. During the 20 ms ramp that follows a change
/// this is where the ramp is going, not where it is.
///
/// **Thread: any.**
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_output_level(engine: *const pe_engine) -> f32 {
    guard(0.0, || engine.as_ref().map_or(0.0, |state| state.level_db()))
}

/// Writes the engine's state — the whole preset, as TOML — into `buf`, and
/// returns the number of bytes it needs.
///
/// Call it with a null `buf` (or too small a `cap`) to ask for the size; call
/// it again with room and it writes that many bytes, **without** a trailing
/// NUL. Returns 0 only if the engine pointer is null or a panic was caught.
///
/// This is what an AUv3's `fullState` should carry: the preset *text*, not a
/// reference to a file (`DISTRIBUTION.md` §Presets and state). Six kilobytes
/// gzipped in a project file is free, and a project saved today still opens
/// when the preset files have moved on. Restore it by handing the same bytes
/// back to `pe_load_preset_toml`.
///
/// **Thread: main.**
///
/// # Safety
/// `engine` must be live, and `buf` must be writable for `cap` bytes if it is
/// not null.
#[no_mangle]
pub unsafe extern "C" fn pe_save_state(engine: *mut pe_engine, buf: *mut u8, cap: usize) -> usize {
    guard(0, || {
        let Some(state) = engine.as_ref() else {
            return 0;
        };
        let toml = &*state.preset_toml.get();
        let needed = toml.len();
        if buf.is_null() || cap < needed {
            return needed;
        }
        std::ptr::copy_nonoverlapping(toml.as_ptr(), buf, needed);
        needed
    })
}

/// The host rate this engine was built for, as it was given to `pe_create`.
///
/// **Thread: any.**
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_host_sample_rate(engine: *const pe_engine) -> f64 {
    guard(0.0, || {
        engine.as_ref().map_or(0.0, |state| state.host_sample_rate)
    })
}

/// Host frames from an event's timestamp to the sound it makes, for the host's
/// latency compensation: 0 at 48000 Hz, 250 (5.7 ms) at 44100, 510 (5.3 ms) at
/// 96000.
///
/// Off 48 kHz the resampler has to have rendered past the host's position, so
/// an event plays a constant time after its timestamp. The figure depends on
/// the host rate alone: it holds from the first frame after `pe_create`,
/// `pe_reset` or a preset load, for any buffer sizes, and never changes for one
/// engine. As at 48 kHz, an onset is then quantised to the 128-frame engine
/// block containing it, so it falls up to 2.7 ms *before* timestamp + latency.
/// `pe_post_event` and `pe_set_output_level` do not wait for it.
///
/// Added in ABI version 5.
///
/// **Thread: any.**
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_latency_frames(engine: *const pe_engine) -> u32 {
    guard(0, || {
        engine.as_ref().map_or(0, |state| state.latency_frames)
    })
}

/// Whether the boundary resampler is bypassed — true exactly when the host runs
/// at 48000 Hz, in which case the output is bit-identical to the engine's own.
///
/// **Thread: any.**
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_is_bypassed(engine: *const pe_engine) -> bool {
    guard(false, || {
        engine.as_ref().is_some_and(|state| state.bypassed)
    })
}

/// Voices that are not idle, 0..=88 — the struck notes *and* every string
/// still ringing sympathetically with them, which is why one note can report
/// seventeen. For a meter or a test; not needed to play the instrument.
///
/// **Thread: audio** (it reads the state the audio thread owns).
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_active_voices(engine: *const pe_engine) -> u32 {
    guard(0, || {
        engine.as_ref().map_or(0, |state| {
            (*state.audio.get()).engine.active_voices() as u32
        })
    })
}

/// The block size this engine was built for, as it was given to `pe_create`.
///
/// **Thread: any.**
///
/// # Safety
/// `engine` must be live.
#[no_mangle]
pub unsafe extern "C" fn pe_max_frames(engine: *const pe_engine) -> u32 {
    guard(0, || {
        engine.as_ref().map_or(0, |state| state.max_frames)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The guard exists to turn a panic into a status instead of an unwind
    /// across the C ABI, which is undefined behaviour. The shipped cdylib is
    /// built with `panic = "abort"` and never gets here; the staticlib and the
    /// rlib are linked into binaries that unwind, and they do.
    #[test]
    fn a_panic_becomes_a_status_rather_than_an_unwind() {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let caught = guard(pe_status::PE_ERR_PANIC, || -> pe_status {
            panic!("a coefficient that should not have got this far")
        });
        let passed_through = guard(0usize, || 42usize);
        std::panic::set_hook(hook);
        assert_eq!(caught, pe_status::PE_ERR_PANIC);
        assert_eq!(passed_through, 42);
    }

    /// A host frame that is a whole engine frame converts to it, and not to the
    /// one after, however long the stream has run.
    #[test]
    fn host_frames_convert_to_engine_frames_exactly() {
        for (rate, host, engine) in [(44_100.0, 147, 160), (96_000.0, 2, 1), (11_025.0, 147, 640)] {
            let handle = pe_create(rate, 512);
            let audio = unsafe { (*handle).audio() };
            for k in [0u64, 1, 4, 1_000_003, 1 << 40] {
                assert_eq!(audio.host_to_engine_ceil(k * host), k * engine, "{rate} Hz");
            }
            unsafe { pe_destroy(handle) };
        }
    }

    /// No event is put in audio already pulled, and some event is put in the
    /// very next block with no frame to spare. Where the resampler drifts, a
    /// chunk that ends on a whole engine frame counts as one frame longer, as it
    /// is after hours (first at frame 387,047,457 at 44.1 kHz, 536,871,153 at 144).
    #[test]
    fn the_latency_is_the_least_that_is_safe() {
        for rate in [
            22_050.0, 44_100.0, 48_048.0, 88_200.0, 96_000.0, 144_000.0, 192_000.0,
        ] {
            let mut boundary = Boundary::new(rate, 512).unwrap();
            let latency = event_latency(&mut boundary, rate);
            let exact = [96_000.0, 192_000.0].contains(&rate);
            let (mut pulled, mut spare) = (0u64, u64::MAX);
            for host in 1..=40_000u64 {
                let mut count = |l: &mut [f32], _: &mut [f32]| pulled += l.len() as u64;
                boundary.render(&mut count, &mut [0.0], &mut [0.0]);
                let frame = (host * 48_000).div_ceil(rate as u64) + latency;
                let whole = host.next_multiple_of(16) * 48_000 % rate as u64 == 0;
                let drift = u64::from(whole && !exact);
                let free = (pulled + drift).next_multiple_of(BLOCK as u64);
                assert!(frame >= free, "{rate} Hz: an event at {host} is in the past");
                spare = spare.min(frame - free);
            }
            assert_eq!(spare, 0, "{rate} Hz");
        }
    }

    /// The header's level range is the engine's, restated for cbindgen.
    #[test]
    fn the_output_level_range_is_the_engines() {
        let (lo, hi) = piano_emulator::soundboard::OUTPUT_LEVEL_DB;
        assert_eq!((PE_OUTPUT_LEVEL_MIN_DB, PE_OUTPUT_LEVEL_MAX_DB), (lo, hi));
    }

    /// The range checks at the boundary, where C's word is not taken for
    /// anything.
    #[test]
    fn events_from_c_are_range_checked_before_they_become_engine_events() {
        let event = |kind: u32, key: u32, vel: u32, value: f32| pe_event_t {
            kind,
            key,
            vel,
            value,
        };
        let note_on = pe_event_kind::PE_EVENT_NOTE_ON as u32;
        assert_eq!(
            event(note_on, 60, 90, 0.0).to_event(),
            Some(Event::NoteOn { key: 60, vel: 90 })
        );
        // Wider than a MIDI note, and wider than the engine's velocity.
        assert_eq!(event(note_on, 300, 90, 0.0).to_event(), None);
        assert_eq!(
            event(note_on, 60, 1_000_000, 0.0).to_event(),
            Some(Event::NoteOn {
                key: 60,
                vel: PE_MAX_VELOCITY as u16
            })
        );
        // Both lanes cross unchanged: the ABI does not reinterpret a velocity,
        // it only refuses one the engine could not hold.
        assert_eq!(
            event(note_on, 60, 90 * 512, 0.0).to_event(),
            Some(Event::NoteOn {
                key: 60,
                vel: 90 * 512
            })
        );
        // Unknown kinds are ignored, not guessed at.
        assert_eq!(event(0xdead_beef, 60, 90, 0.0).to_event(), None);
        // A pedal position that is not a number never reaches a damper.
        let sustain = pe_event_kind::PE_EVENT_SUSTAIN as u32;
        assert_eq!(event(sustain, 0, 0, f32::NAN).to_event(), None);
        assert_eq!(
            event(sustain, 0, 0, 3.0).to_event(),
            Some(Event::Pedal(PedalEvent::Sustain(1.0)))
        );
        assert_eq!(
            event(sustain, 0, 0, -1.0).to_event(),
            Some(Event::Pedal(PedalEvent::Sustain(0.0)))
        );
        // Fields not named by the event's kind are ignored, as documented.
        assert_eq!(
            event(note_on, 60, 90, f32::NAN).to_event(),
            Some(Event::NoteOn { key: 60, vel: 90 })
        );
        assert_eq!(
            event(sustain, 9999, 9999, 0.5).to_event(),
            Some(Event::Pedal(PedalEvent::Sustain(0.5)))
        );
        assert_eq!(
            event(pe_event_kind::PE_EVENT_ALL_OFF as u32, 9999, 0, f32::NAN).to_event(),
            Some(Event::AllOff)
        );
    }
}
