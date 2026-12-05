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
use piano_emulator::types::enable_flush_to_zero;
use piano_emulator::{Event, PedalEvent, BLOCK};
use resample::Boundary;
use std::cell::{Cell, UnsafeCell};
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU32, Ordering};

/// Version of this ABI. Bumped whenever a signature, a struct layout or the
/// meaning of a field changes, or an entry point is added; a host that loads
/// the library dynamically should compare it against `pe_abi_version` before
/// calling anything else.
///
/// 3 added `pe_set_output_level` and `pe_output_level`. Nothing that existed
/// at 2 changed meaning, but a header that declares a function the library does
/// not have is exactly the mismatch this number is for (`DECISIONS.md` 533).
pub const PE_ABI_VERSION: u32 = 3;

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
    /// Pedal position, 0.0..=1.0. Ignored by the key events.
    pub value: f32,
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
            _ => return None,
        })
    }
}

/// Everything the audio thread owns, in one place so that no other entry point
/// can reach it by accident.
struct Audio {
    engine: Engine,
    boundary: Boundary,
    /// The output level, in dB, last handed to `engine`. Compared with
    /// `pe_engine::level_db` at the top of every render.
    level_db: f32,
    /// Whether `engine` has rendered since it was built, loaded or reset. A
    /// level that arrives before the first render is applied at once rather
    /// than ramped: there is nothing sounding to click, and a host that sets
    /// its level and then plays gets the level from the first sample.
    started: bool,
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
    bypassed: bool,
}

thread_local! {
    /// ARM flush-to-zero is per-thread, so it has to be set on the thread that
    /// renders — which, in a plugin, is a thread the host made and we never see
    /// the start of. The first `pe_render` on a thread sets it.
    static FLUSH_TO_ZERO: Cell<bool> = const { Cell::new(false) };
}

/// Widest host block we will accept. Well past any real device; the point is
/// that a garbage value cannot ask for a gigabyte of scratch.
const MAX_BLOCK_FRAMES: u32 = 1 << 16;

/// Sample rates outside this are not a host, they are a mistake.
const MIN_HOST_RATE: f64 = 8_000.0;
const MAX_HOST_RATE: f64 = 768_000.0;

impl pe_engine {
    fn build(preset: Preset, toml: String, host_sample_rate: f64, max_frames: u32) -> Option<Self> {
        let boundary = Boundary::new(host_sample_rate, max_frames)?;
        let bypassed = matches!(boundary, Boundary::Bypass);
        let (engine, sender) = Engine::new(&preset);
        Some(pe_engine {
            audio: UnsafeCell::new(Audio {
                engine,
                boundary,
                level_db: 0.0,
                started: false,
            }),
            sender: UnsafeCell::new(sender),
            preset_toml: UnsafeCell::new(toml),
            last_error: UnsafeCell::new(CString::default()),
            level_db: AtomicU32::new(0.0f32.to_bits()),
            host_sample_rate,
            max_frames,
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
/// a piano. `max_frames` sizes the resampler's chunk: a host that renders
/// exactly that many frames gets one resampler call per render. Rendering more
/// than `max_frames` in one call is still correct and still allocation-free.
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
        audio.boundary.reset();
        audio.started = false;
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
        audio.started = false;
        audio.boundary.reset();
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
/// Allocation-free, lock-free, syscall-free. The first call on a thread sets
/// that thread's ARM flush-to-zero bit, which is why it must be the audio
/// thread that calls it.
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
    guard((), || {
        let Some(state) = engine.as_ref() else {
            return;
        };
        if frames == 0 || left.is_null() || right.is_null() {
            return;
        }
        let n = frames as usize;
        let Some(byte_len) = n.checked_mul(std::mem::size_of::<f32>()) else {
            return;
        };
        if byte_len > isize::MAX as usize {
            return;
        }
        // Overlapping `left` and `right` buffers would create aliasing
        // `&mut [f32]` references.
        let l_addr = left as usize;
        let r_addr = right as usize;
        let overlaps = match (l_addr.checked_add(byte_len), r_addr.checked_add(byte_len)) {
            (Some(l_end), Some(r_end)) => l_addr < r_end && r_addr < l_end,
            _ => true,
        };
        if overlaps {
            // A contract violation, but leaving the host's buffer as it was
            // would play whatever it last held (often the previous block, on
            // a loop). Silence it instead; raw writes, so no aliasing `&mut`.
            std::ptr::write_bytes(left, 0, n);
            std::ptr::write_bytes(right, 0, n);
            return;
        }
        let _ = FLUSH_TO_ZERO.try_with(|set| {
            if !set.get() {
                enable_flush_to_zero();
                set.set(true);
            }
        });
        let l = std::slice::from_raw_parts_mut(left, n);
        let r = std::slice::from_raw_parts_mut(right, n);
        let Audio {
            engine,
            boundary,
            level_db,
            started,
        } = state.audio();
        // One relaxed load per render: the level is a single value with no
        // other memory hanging off it, so there is nothing to order.
        let wanted = state.level_db();
        if wanted.to_bits() != level_db.to_bits() {
            if *started {
                engine.set_output_level_db(wanted);
            } else {
                engine.set_output_level_db_now(wanted);
            }
            *level_db = wanted;
        }
        *started = true;
        boundary.render(
            &mut |l: &mut [f32], r: &mut [f32]| engine.process(l, r),
            l,
            r,
        );
    });
}

/// Applies an event immediately, at the start of the next block the engine
/// renders.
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
        let Some(event) = event.to_event() else {
            return;
        };
        let audio = state.audio();
        audio.engine.handle_event(event);
        if matches!(event, Event::AllOff) {
            audio.boundary.reset();
            // Nothing is sounding, so a level change pending for the next
            // render applies from its first sample, as after `pe_reset` —
            // and as it does when the same `AllOff` arrives through the
            // queue, where the render picks the level up before draining it.
            audio.started = false;
        }
    });
}

/// Queues an event for the audio thread through the engine's pre-allocated SPSC
/// queue. Returns false if the queue is full (1024 events) or the event is not
/// one the engine understands; never blocks, never allocates.
///
/// This is the standalone app's path: CoreMIDI callbacks and the UI post here,
/// and the audio thread drains the queue before every block it renders. A
/// plugin has no use for it — see `pe_event`.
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
/// the resampler's buffered output (up to `max_frames` host frames) and its
/// filter delay. So a change reaches the host's output within about one
/// `max_frames` buffer plus the 20 ms ramp, not on the frame it was set; an
/// all-off through the queue likewise takes effect at the engine's next block,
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
