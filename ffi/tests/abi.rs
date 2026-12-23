//! The C ABI's contract, from the C caller's side: what every entry point does
//! with a null, with a lie, and with the ordinary case.
//!
//! These are the tests that stand in for the Swift that does not exist yet
//! (`DISTRIBUTION.md` M2/M3). A host is not a friendly caller — it hands you the
//! rate it feels like, it saves state at odd moments and it reloads a project
//! whose preset has moved on — so every one of those is spelled out here rather
//! than left to the header's prose.

use piano_emulator_ffi::*;
use std::ffi::CStr;

fn note_on(key: u32, vel: u32) -> pe_event_t {
    pe_event_t {
        kind: pe_event_kind::PE_EVENT_NOTE_ON as u32,
        key,
        vel,
        value: 0.0,
    }
}

/// Renders `frames` and returns both channels.
unsafe fn render(engine: *mut pe_engine, frames: usize) -> (Vec<f32>, Vec<f32>) {
    let mut l = vec![0.0f32; frames];
    let mut r = vec![0.0f32; frames];
    pe_render(engine, l.as_mut_ptr(), r.as_mut_ptr(), frames as u32);
    (l, r)
}

unsafe fn last_error(engine: *mut pe_engine) -> String {
    CStr::from_ptr(pe_last_error(engine))
        .to_string_lossy()
        .into_owned()
}

#[test]
fn the_library_and_the_header_agree_on_the_abi_version() {
    assert_eq!(pe_abi_version(), PE_ABI_VERSION);
    assert_eq!(PE_ENGINE_SAMPLE_RATE, 48_000);
}

/// A null handle is a no-op everywhere, because a host that failed to
/// instantiate us will still call `deallocateRenderResources` and a render
/// block that has been torn down still has a pointer.
#[test]
fn every_entry_point_survives_a_null_handle() {
    unsafe {
        pe_destroy(std::ptr::null_mut());
        pe_reset(std::ptr::null_mut());
        pe_event(std::ptr::null_mut(), note_on(60, 90));
        assert!(!pe_post_event(std::ptr::null_mut(), note_on(60, 90)));
        assert_eq!(
            pe_load_preset_toml(std::ptr::null_mut(), c"".as_ptr(), 0),
            pe_status::PE_ERR_NULL
        );
        assert_eq!(
            pe_save_state(std::ptr::null_mut(), std::ptr::null_mut(), 0),
            0
        );
        assert_eq!(pe_host_sample_rate(std::ptr::null()), 0.0);
        assert!(!pe_is_bypassed(std::ptr::null()));
        assert_eq!(pe_active_voices(std::ptr::null()), 0);
        assert_eq!(pe_max_frames(std::ptr::null()), 0);
        assert_eq!(
            pe_set_output_level(std::ptr::null_mut(), 0.0),
            pe_status::PE_ERR_NULL
        );
        assert_eq!(pe_output_level(std::ptr::null()), 0.0);
        // Never null, so a caller can print it without checking.
        assert!(CStr::from_ptr(pe_last_error(std::ptr::null()))
            .to_bytes()
            .is_empty());
        // A null render target is refused rather than written through.
        let engine = pe_create(48_000.0, 128);
        pe_render(engine, std::ptr::null_mut(), std::ptr::null_mut(), 128);
        pe_render(engine, std::ptr::null_mut(), std::ptr::null_mut(), 0);
        pe_render_events(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            128,
            std::ptr::null(),
            0,
        );
        pe_render_events(
            engine,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            128,
            std::ptr::null(),
            4,
        );
        pe_destroy(engine);
    }
}

/// Rates and block sizes a host cannot really mean are refused at construction,
/// which is the one place a plugin is allowed to say no.
#[test]
fn absurd_arguments_are_refused_rather_than_allocated_for() {
    for &(rate, frames) in &[
        (0.0, 128),
        (-48_000.0, 128),
        (f64::NAN, 128),
        (f64::INFINITY, 128),
        (1.0, 128),
        (1.0e9, 128),
        (48_000.0, 0),
        (48_000.0, u32::MAX),
    ] {
        let engine = pe_create(rate, frames);
        assert!(engine.is_null(), "{rate} Hz / {frames} frames was accepted");
    }
    // ... and the ones a host really does mean are not.
    for &(rate, frames) in &[
        (44_100.0, 1u32),
        (48_000.0, 32),
        (96_000.0, 4096),
        (192_000.0, 65536),
    ] {
        unsafe {
            let engine = pe_create(rate, frames);
            assert!(!engine.is_null(), "{rate} Hz / {frames} frames was refused");
            assert_eq!(pe_max_frames(engine), frames);
            pe_destroy(engine);
        }
    }
}

/// The default preset is a playable instrument before anything is loaded: a
/// host that never calls `pe_load_preset_toml` still gets a piano, which is
/// what makes the AUv3's first instantiation sound.
#[test]
fn a_fresh_engine_plays_the_built_in_preset() {
    unsafe {
        let engine = pe_create(48_000.0, 256);
        assert_eq!(pe_active_voices(engine), 0);
        let (l, r) = render(engine, 256);
        assert!(l.iter().chain(&r).all(|&v| v == 0.0), "idle is not silent");
        pe_event(engine, note_on(60, 90));
        let (l, r) = render(engine, 256);
        // One strike wakes more than one voice: every undamped string that can
        // answer it through the bridge is running too.
        assert!(pe_active_voices(engine) > 0);
        assert!(l.iter().any(|&v| v != 0.0) && r.iter().any(|&v| v != 0.0));
        assert!(last_error(engine).is_empty());
        pe_destroy(engine);
    }
}

/// A preset arrives as bytes and is parsed *and validated* on the main thread
/// (`DECISIONS.md` 52). All three ways it can be wrong are refused with the
/// instrument still playable, and the message names the field.
#[test]
fn a_bad_preset_is_refused_with_the_old_instrument_still_playing() {
    let good = std::fs::read_to_string("../presets/default.toml").expect("the shipped preset");
    // Parses as TOML, fails `Preset::validate`: A0 cannot have a negative
    // fundamental.
    let invalid = good.replacen("f0_hz = [\n    27.5,", "f0_hz = [\n    -27.5,", 1);
    assert_ne!(invalid, good, "the fixture edit did not apply");

    unsafe {
        let engine = pe_create(48_000.0, 256);

        assert_eq!(
            pe_load_preset_toml(engine, good.as_ptr() as *const i8, good.len()),
            pe_status::PE_OK
        );
        assert!(last_error(engine).is_empty());

        let cases: [(&str, pe_status, &str); 3] = [
            ("not a preset at all", pe_status::PE_ERR_PRESET, ""),
            (&invalid, pe_status::PE_ERR_PRESET, "f0_hz"),
            ("", pe_status::PE_ERR_PRESET, ""),
        ];
        for (text, expected, mentions) in cases {
            assert_eq!(
                pe_load_preset_toml(engine, text.as_ptr() as *const i8, text.len()),
                expected
            );
            let message = last_error(engine);
            assert!(!message.is_empty(), "a refusal with no message");
            assert!(
                message.contains(mentions),
                "{message:?} does not name {mentions:?}"
            );
        }

        // Not UTF-8 at all.
        let bytes = [0xffu8, 0xfe, 0x00, 0x01];
        assert_eq!(
            pe_load_preset_toml(engine, bytes.as_ptr() as *const i8, bytes.len()),
            pe_status::PE_ERR_UTF8
        );
        assert_eq!(
            pe_load_preset_toml(engine, std::ptr::null(), 0),
            pe_status::PE_ERR_NULL
        );

        // ... and after all of that the instrument the last *good* load built is
        // still there and still sounds.
        pe_event(engine, note_on(60, 90));
        let (l, _r) = render(engine, 512);
        assert!(l.iter().any(|&v| v != 0.0), "the engine went silent");
        pe_destroy(engine);
    }
}

/// `pe_save_state` is the AUv3's `fullState`: ask for the size, allocate, ask
/// again, and what comes back reloads into a different engine and renders the
/// same audio.
#[test]
fn state_is_the_preset_text_and_it_round_trips() {
    unsafe {
        let engine = pe_create(48_000.0, 256);
        let needed = pe_save_state(engine, std::ptr::null_mut(), 0);
        assert!(needed > 1000, "a preset is bigger than {needed} bytes");
        // Too small a buffer asks again rather than truncating.
        let mut small = vec![0u8; needed - 1];
        assert_eq!(
            pe_save_state(engine, small.as_mut_ptr(), small.len()),
            needed
        );
        assert!(
            small.iter().all(|&b| b == 0),
            "a short buffer was written to"
        );

        let mut state = vec![0u8; needed];
        assert_eq!(
            pe_save_state(engine, state.as_mut_ptr(), state.len()),
            needed
        );
        let text = String::from_utf8(state).expect("state is UTF-8 TOML");
        assert!(
            text.contains("name ="),
            "state is not a preset: {:?}",
            &text[..40]
        );

        // The other half of the round trip: a fresh engine, the saved bytes, the
        // same events, the same samples.
        let restored = pe_create(48_000.0, 256);
        assert_eq!(
            pe_load_preset_toml(restored, text.as_ptr() as *const i8, text.len()),
            pe_status::PE_OK
        );
        for e in [engine, restored] {
            pe_event(e, note_on(55, 88));
        }
        let (a_l, a_r) = render(engine, 4096);
        let (b_l, b_r) = render(restored, 4096);
        for (i, ((x, y), (p, q))) in a_l.iter().zip(&a_r).zip(b_l.iter().zip(&b_r)).enumerate() {
            assert_eq!(x.to_bits(), p.to_bits(), "left differs at {i}");
            assert_eq!(y.to_bits(), q.to_bits(), "right differs at {i}");
        }
        pe_destroy(engine);
        pe_destroy(restored);
    }
}

/// Loading a preset stops everything sounding — it is a new instrument, not a
/// modified one — and leaves the engine playable.
#[test]
fn loading_a_preset_replaces_the_instrument() {
    unsafe {
        let engine = pe_create(48_000.0, 256);
        pe_event(engine, note_on(60, 100));
        render(engine, 256);
        assert!(pe_active_voices(engine) > 0);
        let good = std::fs::read_to_string("../presets/default.toml").expect("the shipped preset");
        assert_eq!(
            pe_load_preset_toml(engine, good.as_ptr() as *const i8, good.len()),
            pe_status::PE_OK
        );
        assert_eq!(
            pe_active_voices(engine),
            0,
            "the old note survived the load"
        );
        let (l, _) = render(engine, 256);
        assert!(l.iter().all(|&v| v == 0.0));
        pe_event(engine, note_on(60, 100));
        let (l, _) = render(engine, 256);
        assert!(l.iter().any(|&v| v != 0.0), "the new instrument is mute");
        pe_destroy(engine);
    }
}

/// `pe_reset` is the transport-stop button: everything down, everything silent,
/// immediately, and playable again straight after.
#[test]
fn reset_silences_the_instrument_without_rebuilding_it() {
    unsafe {
        let engine = pe_create(44_100.0, 256);
        pe_event(
            engine,
            pe_event_t {
                kind: pe_event_kind::PE_EVENT_SUSTAIN as u32,
                key: 0,
                vel: 0,
                value: 1.0,
            },
        );
        for key in [48, 55, 60, 64] {
            pe_event(engine, note_on(key, 110));
        }
        render(engine, 4096);
        assert!(pe_active_voices(engine) > 0);
        pe_reset(engine);
        let (l, r) = render(engine, 4096);
        assert_eq!(pe_active_voices(engine), 0);
        assert!(
            l.iter().chain(&r).all(|&v| v == 0.0),
            "reset left {} nonzero samples",
            l.iter().chain(&r).filter(|&&v| v != 0.0).count()
        );
        pe_event(engine, note_on(60, 90));
        let (l, _) = render(engine, 4096);
        assert!(l.iter().any(|&v| v != 0.0), "the engine did not come back");
        pe_destroy(engine);
    }
}

/// Every way a C caller can hand us a value we cannot use, and what happens: a
/// key off the keyboard and an unknown kind are ignored, a velocity past the
/// engine's range is clamped rather than wrapped, and a pedal position that is
/// not a number is dropped rather than reaching a damper coefficient.
#[test]
fn nonsense_from_c_is_ignored_clamped_or_dropped_but_never_played() {
    unsafe {
        let engine = pe_create(48_000.0, 256);
        for event in [
            note_on(20, 90),        // below A0
            note_on(109, 90),       // above C8
            note_on(1_000_000, 90), // not a MIDI note at all
            pe_event_t {
                kind: 0xdead_beef,
                key: 60,
                vel: 90,
                value: 0.0,
            },
            pe_event_t {
                kind: pe_event_kind::PE_EVENT_SUSTAIN as u32,
                key: 0,
                vel: 0,
                value: f32::NAN,
            },
        ] {
            pe_event(engine, event);
            // The queue takes anything the engine can *represent* — a key
            // number that is a valid `u8` but not one of the 88 goes through
            // and is dropped at the voice lookup, exactly as a MIDI file's
            // out-of-compass note is (`midi.rs::playable`).
            pe_post_event(engine, event);
        }
        let (l, r) = render(engine, 4096);
        assert_eq!(pe_active_voices(engine), 0);
        assert!(
            l.iter().chain(&r).all(|&v| v == 0.0),
            "something out of range made a sound"
        );

        // A velocity past the top is clamped rather than dropped: whatever
        // else `65535` might be, it is not *silent*.
        let loud = pe_create(48_000.0, 256);
        pe_event(engine, note_on(60, PE_MAX_VELOCITY));
        pe_event(loud, note_on(60, 1_000_000));
        let (a, _) = render(engine, 4096);
        let (b, _) = render(loud, 4096);
        assert!(a.iter().any(|&v| v != 0.0));
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "clamping differs at frame {i}");
        }

        // The two lanes of the velocity field (`PE_MAX_VELOCITY`) are one
        // velocity: a MIDI 1.0 host sending 90 and a MIDI 2.0 host sending the
        // same note at full resolution render the same samples.
        let legacy = pe_create(48_000.0, 256);
        let fine = pe_create(48_000.0, 256);
        pe_event(legacy, note_on(60, 90));
        pe_event(fine, note_on(60, 90 * 512));
        let (c, _) = render(legacy, 4096);
        let (d, _) = render(fine, 4096);
        assert!(c.iter().any(|&v| v != 0.0));
        for (i, (x, y)) in c.iter().zip(&d).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "the two lanes differ at frame {i}"
            );
        }
        pe_destroy(legacy);
        pe_destroy(fine);
        pe_destroy(loud);
        pe_destroy(engine);
    }
}

/// The queue is bounded and says so. A UI thread that runs away cannot make the
/// audio thread allocate, and cannot silently lose events either — `false` is
/// the caller's problem to handle.
#[test]
fn the_event_queue_is_bounded_and_reports_its_limit() {
    unsafe {
        let engine = pe_create(48_000.0, 128);
        let mut accepted = 0;
        for _ in 0..5000 {
            if pe_post_event(engine, note_on(60, 1)) {
                accepted += 1;
            } else {
                break;
            }
        }
        assert!(
            (1000..=1024).contains(&accepted),
            "the queue took {accepted} events before refusing"
        );
        // Draining it makes room again.
        render(engine, 128);
        assert!(pe_post_event(engine, note_on(60, 1)));
        pe_destroy(engine);
    }
}

/// `pe_is_bypassed` is documented as callable from any thread, so querying it
/// concurrently with `pe_render` on the audio thread must not alias or race on
/// `Audio`.
#[test]
fn pe_is_bypassed_is_safe_concurrently_with_render() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    struct ConstEnginePtr(*const pe_engine);
    // SAFETY: `pe_is_bypassed` is explicitly thread-safe (`Thread: any`), and
    // the spawned thread is joined before `pe_destroy`.
    unsafe impl Send for ConstEnginePtr {}

    for &(rate, expected) in &[(48_000.0, true), (44_100.0, false)] {
        unsafe {
            let engine = pe_create(rate, 256);
            assert!(!engine.is_null());
            let stop = Arc::new(AtomicBool::new(false));
            let stop_reader = Arc::clone(&stop);
            let ptr = ConstEnginePtr(engine);

            let reader = std::thread::spawn(move || {
                let ptr = ptr;
                while !stop_reader.load(Ordering::Relaxed) {
                    assert_eq!(pe_is_bypassed(ptr.0), expected);
                }
            });

            pe_event(engine, note_on(60, 90));
            for _ in 0..64 {
                render(engine, 256);
            }

            stop.store(true, Ordering::Relaxed);
            reader.join().expect("reader thread panicked");
            pe_destroy(engine);
        }
    }
}

/// Overlapping `left` and `right` render targets (which would create aliasing
/// `&mut [f32]` slices) and oversized preset lengths are refused cleanly.
#[test]
fn overlapping_render_buffers_and_oversized_preset_len_are_refused() {
    unsafe {
        let engine = pe_create(48_000.0, 256);
        assert!(!engine.is_null());
        pe_event(engine, note_on(60, 90));

        // Same pointer and partially overlapping ranges are refused and
        // silenced rather than rendered into, or left holding stale audio.
        let voices = pe_active_voices(engine);
        let mut buf = vec![42.0f32; 256];
        pe_render(engine, buf.as_mut_ptr(), buf.as_mut_ptr(), 128);
        assert!(buf[..128].iter().all(|&v| v == 0.0), "same-pointer target not silenced");
        assert!(buf[128..].iter().all(|&v| v == 42.0), "wrote past `frames`");
        buf.fill(42.0);
        pe_render(engine, buf.as_mut_ptr(), buf.as_mut_ptr().add(64), 128);
        assert!(buf[..192].iter().all(|&v| v == 0.0), "overlapping target not silenced");
        assert!(buf[192..].iter().all(|&v| v == 42.0), "wrote past `frames`");
        assert_eq!(pe_active_voices(engine), voices, "a refused render advanced the engine");

        // Oversized length in `pe_load_preset_toml` must return invalid arg,
        // never constructing an invalid slice or panicking.
        let dummy = b"x";
        assert_eq!(
            pe_load_preset_toml(engine, dummy.as_ptr() as *const i8, usize::MAX),
            pe_status::PE_ERR_INVALID_ARGUMENT
        );
        pe_destroy(engine);
    }
}

/// `pe_reset` must discard events already waiting in the SPSC queue instead of
/// draining and playing them during its internal flush block.
#[test]
fn reset_discards_pending_queued_events() {
    for &rate in &[48_000.0, 44_100.0] {
        unsafe {
            let engine = pe_create(rate, 256);
            assert!(!engine.is_null());
            // Leave a partial spill remainder before queueing a new note.
            pe_event(engine, note_on(48, 90));
            render(engine, 100);
            assert!(pe_post_event(engine, note_on(60, 110)));

            pe_reset(engine);
            assert_eq!(
                pe_active_voices(engine),
                0,
                "{rate} Hz: queued note fired during pe_reset"
            );
            let (l, r) = render(engine, 512);
            assert_eq!(pe_active_voices(engine), 0);
            assert!(
                l.iter().chain(&r).all(|&v| v == 0.0),
                "{rate} Hz: pe_reset left nonzero audio from a queued event"
            );
            pe_destroy(engine);
        }
    }
}

/// Out-of-range hammer speeds (overflow or subnormal) must be rejected by
/// `pe_load_preset_toml`, leaving the previously loaded instrument playable
/// and finite.
#[test]
fn invalid_extreme_hammer_speed_is_refused_and_prior_instrument_stays_playable() {
    unsafe {
        let engine = pe_create(48_000.0, 256);
        assert!(!engine.is_null());
        let valid = piano_emulator::preset::Preset::default().to_toml();
        for bad_max in ["3e38", "100.0"] {
            let mut bad = valid.clone();
            let pos = bad.find("speeds = [").expect("speeds array present");
            let end = bad[pos..].find(']').expect("closing bracket") + pos;
            bad.replace_range(pos..=end, &format!("speeds = [0.2, 0.6, 1.0, 2.0, {bad_max}]"));
            let rc = pe_load_preset_toml(engine, bad.as_ptr().cast(), bad.len());
            assert_ne!(
                rc,
                pe_status::PE_OK,
                "expected load failure for max speed {bad_max}"
            );
        }
        // Subnormal positive min speed is also refused.
        let mut subnormal = valid.clone();
        let pos = subnormal.find("speeds = [").expect("speeds array present");
        let end = subnormal[pos..].find(']').expect("closing bracket") + pos;
        subnormal.replace_range(pos..=end, "speeds = [1e-42, 0.6, 1.0, 2.0, 4.0]");
        assert_ne!(
            pe_load_preset_toml(engine, subnormal.as_ptr().cast(), subnormal.len()),
            pe_status::PE_OK,
            "expected load failure for subnormal hammer speed"
        );

        // The original instrument must still produce finite, audible sound.
        pe_event(engine, note_on(36, 127));
        let (l, r) = render(engine, 1024);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        assert!(l.iter().chain(&r).any(|v| v.abs() > 0.01));
        pe_destroy(engine);
    }
}

/// `pe_reset` during an active damper-lift block must leave the exact same
/// settled pole state as resetting an idle engine, and a synchronous `AllOff`
/// after a partial block must immediately silence the spill remainder.
#[test]
fn reset_during_damper_lift_matches_idle_reset_and_synchronous_all_off_clears_spill() {
    unsafe {
        let a = pe_create(48_000.0, 512);
        let b = pe_create(48_000.0, 512);
        assert!(!a.is_null() && !b.is_null());

        // `b` is mid-damper-lift on C2 when reset; `a` is idle.
        pe_event(b, note_on(36, 127));
        render(a, 128);
        render(b, 128);
        pe_reset(a);
        pe_reset(b);

        // Both must be bit-exact silent after reset and produce bit-identical
        // audio on the next strike.
        let (sa_l, sa_r) = render(a, 512);
        let (sb_l, sb_r) = render(b, 512);
        assert!(sa_l.iter().chain(&sa_r).all(|&v| v == 0.0));
        assert!(sb_l.iter().chain(&sb_r).all(|&v| v == 0.0));

        pe_event(a, note_on(36, 90));
        pe_event(b, note_on(36, 90));
        let (la, ra) = render(a, 512);
        let (lb, rb) = render(b, 512);
        assert_eq!(la, lb, "reset during damper lift differed on left channel");
        assert_eq!(ra, rb, "reset during damper lift differed on right channel");

        // Synchronous `AllOff` after a partial block must immediately discard
        // both the engine's spill remainder and any resampler filter/output
        // history across native and resampled host rates.
        for &rate in &[44_100.0, 48_000.0, 96_000.0] {
            let h = pe_create(rate, 512);
            assert!(!h.is_null());
            pe_event(h, note_on(60, 127));
            render(h, 4097);
            pe_event(
                h,
                pe_event_t {
                    kind: pe_event_kind::PE_EVENT_ALL_OFF as u32,
                    key: 0,
                    vel: 0,
                    value: 0.0,
                },
            );
            let (after_l, after_r) = render(h, 4096);
            assert!(
                after_l.iter().chain(&after_r).all(|&v| v == 0.0),
                "{rate} Hz: synchronous AllOff leaked buffered audio"
            );
            pe_destroy(h);
        }

        pe_destroy(a);
        pe_destroy(b);
    }
}

// ---------------------------------------------------------------------------
// The master output level (`DECISIONS.md` 533)
// ---------------------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A mezzo-forte chord, rendered for `frames` from a fresh engine at `rate`,
/// with `setup` run on the handle before anything is played.
unsafe fn chord_at(rate: f64, frames: usize, setup: impl Fn(*mut pe_engine)) -> (Vec<f32>, Vec<f32>) {
    let engine = pe_create(rate, 256);
    setup(engine);
    for key in [48, 55, 60, 64] {
        pe_event(engine, note_on(key, 80));
    }
    let out = render(engine, frames);
    pe_destroy(engine);
    out
}

/// The call's contract from C: a null handle, a value that is not a number,
/// the two ends of the range, and the one spelling of 0 dB.
#[test]
fn the_output_level_is_range_checked_and_reads_back() {
    unsafe {
        assert_eq!(
            pe_set_output_level(std::ptr::null_mut(), 6.0),
            pe_status::PE_ERR_NULL
        );
        assert_eq!(pe_output_level(std::ptr::null()), 0.0);

        let engine = pe_create(48_000.0, 256);
        assert_eq!(pe_output_level(engine), 0.0, "a fresh engine is at unity");
        assert_eq!(pe_set_output_level(engine, 9.0), pe_status::PE_OK);
        assert_eq!(pe_output_level(engine), 9.0);
        for nonsense in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                pe_set_output_level(engine, nonsense),
                pe_status::PE_ERR_INVALID_ARGUMENT
            );
            assert_eq!(pe_output_level(engine), 9.0, "{nonsense} moved the level");
        }
        // Not a main-thread call, so it leaves the main thread's message alone.
        assert!(last_error(engine).is_empty());
        assert_eq!(pe_set_output_level(engine, 1000.0), pe_status::PE_OK);
        assert_eq!(pe_output_level(engine), PE_OUTPUT_LEVEL_MAX_DB);
        assert_eq!(pe_set_output_level(engine, -1000.0), pe_status::PE_OK);
        assert_eq!(pe_output_level(engine), PE_OUTPUT_LEVEL_MIN_DB);
        assert_eq!(pe_set_output_level(engine, -0.0), pe_status::PE_OK);
        assert_eq!(pe_output_level(engine).to_bits(), 0.0f32.to_bits());
        pe_destroy(engine);
    }
}

/// 0 dB is the library as it was, bit for bit; a level set before the first
/// render is a gain from the first sample on — exactly `g * y` at 48 kHz, where
/// nothing stands between the engine and the host's buffer.
#[test]
fn the_output_level_scales_the_render_and_unity_changes_nothing() {
    unsafe {
        let untouched = chord_at(48_000.0, 8192, |_| {});
        let unity = chord_at(48_000.0, 8192, |e| {
            assert_eq!(pe_set_output_level(e, 0.0), pe_status::PE_OK);
        });
        assert_eq!(bits(&unity.0), bits(&untouched.0));
        assert_eq!(bits(&unity.1), bits(&untouched.1));

        let raised = chord_at(48_000.0, 8192, |e| {
            assert_eq!(pe_set_output_level(e, 6.0), pe_status::PE_OK);
        });
        let g = 10.0f32.powf(6.0 / 20.0);
        for (y, z) in [(&untouched.0, &raised.0), (&untouched.1, &raised.1)] {
            let scaled: Vec<f32> = y.iter().map(|&v| g * v).collect();
            assert_eq!(bits(z), bits(&scaled));
        }

        // Through the boundary resampler the level is applied ahead of it, at
        // the engine's rate, and the resampler is linear: the same gain to
        // f32 rounding.
        let base = chord_at(44_100.0, 8192, |_| {});
        let lifted = chord_at(44_100.0, 8192, |e| {
            pe_set_output_level(e, 6.0);
        });
        let peak = base.0.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        for (y, z) in base.0.iter().zip(&lifted.0) {
            assert!((z - g * y).abs() <= 1.0e-5 * peak, "{z} against {}", g * y);
        }
    }
}

/// The level is the handle's, not the preset's: a preset load starts the new
/// instrument at it, a reset keeps it, and `pe_save_state` does not carry it.
#[test]
fn the_output_level_survives_a_preset_load_and_a_reset() {
    let good = std::fs::read_to_string("../presets/default.toml").expect("the shipped preset");
    unsafe {
        let g = 10.0f32.powf(-6.0 / 20.0);
        let reference = {
            let e = pe_create(48_000.0, 256);
            assert_eq!(
                pe_load_preset_toml(e, good.as_ptr() as *const i8, good.len()),
                pe_status::PE_OK
            );
            pe_event(e, note_on(60, 90));
            let out = render(e, 4096);
            pe_destroy(e);
            out
        };

        let save = |e: *mut pe_engine| {
            let mut buf = vec![0u8; pe_save_state(e, std::ptr::null_mut(), 0)];
            assert_eq!(pe_save_state(e, buf.as_mut_ptr(), buf.len()), buf.len());
            buf
        };

        let e = pe_create(48_000.0, 256);
        pe_set_output_level(e, -6.0);
        pe_event(e, note_on(60, 90));
        render(e, 4096);
        assert_eq!(
            pe_load_preset_toml(e, good.as_ptr() as *const i8, good.len()),
            pe_status::PE_OK
        );
        assert_eq!(pe_output_level(e), -6.0);
        // The state is the preset's alone: moving only the level, or never
        // having set one, writes the same bytes.
        let at_minus_6 = save(e);
        pe_set_output_level(e, 3.0);
        assert_eq!(save(e), at_minus_6, "the level is in the state");
        pe_set_output_level(e, -6.0);
        let unity = pe_create(48_000.0, 256);
        assert_eq!(
            pe_load_preset_toml(unity, good.as_ptr() as *const i8, good.len()),
            pe_status::PE_OK
        );
        assert_eq!(save(unity), at_minus_6, "the level is in the state");
        pe_destroy(unity);
        pe_event(e, note_on(60, 90));
        let (l, _) = render(e, 4096);
        let scaled: Vec<f32> = reference.0.iter().map(|&v| g * v).collect();
        assert_eq!(bits(&l), bits(&scaled), "the loaded instrument is not at -6 dB");

        pe_reset(e);
        assert_eq!(pe_output_level(e), -6.0);
        // A level changed while nothing has rendered since the reset lands at
        // once, so the next note is at it from its first sample.
        pe_set_output_level(e, 0.0);
        pe_event(e, note_on(60, 90));
        let (l, _) = render(e, 4096);
        assert_eq!(bits(&l), bits(&reference.0), "after a reset the level ramped");
        pe_destroy(e);
    }
}

/// An all-off is an all-off whichever way it arrives: with a level change
/// pending, `pe_event` and `pe_post_event` both leave the next note at the new
/// level from its first sample, as after `pe_reset`, rather than one of them
/// ramping into it.
#[test]
fn a_pending_level_lands_the_same_through_either_all_off() {
    let all_off = pe_event_t {
        kind: pe_event_kind::PE_EVENT_ALL_OFF as u32,
        key: 0,
        vel: 0,
        value: 0.0,
    };
    unsafe {
        let play = |level: f32, queued: bool| {
            let e = pe_create(48_000.0, 512);
            pe_event(e, note_on(48, 100));
            render(e, 4096);
            pe_set_output_level(e, level);
            if queued {
                assert!(pe_post_event(e, all_off));
                assert!(pe_post_event(e, note_on(60, 90)));
            } else {
                pe_event(e, all_off);
                pe_event(e, note_on(60, 90));
            }
            let out = render(e, 4096);
            pe_destroy(e);
            out
        };
        let g = 10.0f32.powf(12.0 / 20.0);
        let scaled = |v: &[f32]| bits(&v.iter().map(|&x| g * x).collect::<Vec<_>>());
        let (unity_l, unity_r) = play(0.0, false);
        assert!(unity_l.iter().any(|&v| v != 0.0));
        for queued in [false, true] {
            let (l, r) = play(12.0, queued);
            assert_eq!(bits(&l), scaled(&unity_l), "queued: {queued}");
            assert_eq!(bits(&r), scaled(&unity_r), "queued: {queued}");
        }
    }
}

/// The level may be set from another thread while the audio thread renders.
/// The render never sees a torn value — whatever it reads is one of the values
/// set — and at the engine's own rate the limiter bounds every sample whatever
/// the level was. (Through the boundary resampler a signal the limiter holds at
/// full scale can overshoot it between samples; `DECISIONS.md` 534 measures
/// by how much, and this test only asks that it stays finite there.)
#[test]
fn the_output_level_can_move_while_another_thread_renders() {
    struct Handle(*mut pe_engine);
    // SAFETY: `pe_set_output_level` is documented as callable from any thread
    // concurrently with a render; that contract is what this test exercises.
    unsafe impl Send for Handle {}
    unsafe impl Sync for Handle {}
    impl Handle {
        // A method, so the closures capture the whole `Handle` (which is
        // `Sync`) rather than its raw-pointer field (which is not).
        fn get(&self) -> *mut pe_engine {
            self.0
        }
    }
    /// Stops the setter however the render loop ends, so a failed assertion
    /// fails the test instead of leaving `scope` waiting on a spinning thread.
    struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    for rate in [48_000.0, 44_100.0] {
        unsafe {
            let engine = pe_create(rate, 256);
            let handle = Handle(engine);
            let done = std::sync::atomic::AtomicBool::new(false);
            let stores = std::sync::atomic::AtomicU32::new(0);
            let mut peak = 0.0f32;
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let mut i = 0u32;
                    while !done.load(std::sync::atomic::Ordering::Relaxed) {
                        let level = [0.0, 24.0, -12.0, 9.0][(i % 4) as usize];
                        assert_eq!(pe_set_output_level(handle.get(), level), pe_status::PE_OK);
                        stores.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        i = i.wrapping_add(1);
                        std::thread::yield_now();
                    }
                });
                let _stop = Stop(&done);
                // Start rendering only once the setter is running, so the two
                // really do overlap.
                while stores.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                    std::thread::yield_now();
                }
                let before = stores.load(std::sync::atomic::Ordering::Relaxed);
                for block in 0..200 {
                    if block % 20 == 0 {
                        for key in [36, 43, 48, 52, 55, 60, 64, 67, 72, 76] {
                            pe_event(handle.get(), note_on(key, 127));
                        }
                    }
                    let (l, r) = render(handle.get(), 256);
                    assert!(l.iter().chain(&r).all(|v| v.is_finite()), "block {block}: not finite");
                    peak = l.iter().chain(&r).fold(peak, |m, &v| m.max(v.abs()));
                    // Never a torn value: always one of the four set.
                    let read = pe_output_level(handle.get());
                    assert!(
                        [0.0, 24.0, -12.0, 9.0].contains(&read),
                        "block {block}: read {read}"
                    );
                }
                let during = stores.load(std::sync::atomic::Ordering::Relaxed) - before;
                assert!(during >= 4, "only {during} level changes landed during the renders");
            });
            println!("{rate} Hz: peak {peak:.4} ({:+.2} dBFS)", 20.0 * peak.log10());
            if rate == 48_000.0 {
                assert!(peak <= 1.0, "{rate} Hz: the limiter let {peak} through");
            }
            pe_set_output_level(engine, 9.0);
            assert_eq!(pe_output_level(engine), 9.0);
            pe_destroy(engine);
        }
    }
}

/// Regression for P1 #4: notes 256 host frames apart (`128` vs `384`, both in
/// the first 512-frame host callback and in a subsequent callback) must
/// preserve separation at 44.1, 48, and 96 kHz — never collapsing onto the
/// same sample due to a cached 512-frame sinc output chunk.
#[test]
fn event_separation_256_host_frames_is_preserved_at_44_48_and_96_khz() {
    fn first_onset(samples: &[f32]) -> usize {
        samples
            .iter()
            .position(|&x| x.abs() > 1.0e-6)
            .expect("note never sounded")
    }

    for &rate in &[44_100.0, 48_000.0, 96_000.0] {
        // 1. Timestamped batch path (`pe_render_events`) in Call #1 (offsets 128 vs 384)
        //    and Call #2 (after 512 silent host frames, offsets 128 vs 384).
        for &warmup_calls in &[0usize, 1usize] {
            let run_batched = |offset: u32| -> usize {
                unsafe {
                    let engine = pe_create(rate, 512);
                    assert!(!engine.is_null());
                    let mut l = vec![0.0f32; 2048];
                    let mut r = vec![0.0f32; 2048];
                    let mut pos = 0usize;
                    for _ in 0..warmup_calls {
                        pe_render_events(
                            engine,
                            l[pos..].as_mut_ptr(),
                            r[pos..].as_mut_ptr(),
                            512,
                            std::ptr::null(),
                            0,
                        );
                        pos += 512;
                    }
                    let ev = [pe_timed_event_t {
                        frame_offset: offset,
                        event: note_on(60, 100),
                    }];
                    pe_render_events(
                        engine,
                        l[pos..].as_mut_ptr(),
                        r[pos..].as_mut_ptr(),
                        512,
                        ev.as_ptr(),
                        ev.len(),
                    );
                    pos += 512;
                    while pos < l.len() {
                        pe_render_events(
                            engine,
                            l[pos..].as_mut_ptr(),
                            r[pos..].as_mut_ptr(),
                            512,
                            std::ptr::null(),
                            0,
                        );
                        pos += 512;
                    }
                    pe_destroy(engine);
                    first_onset(&l)
                }
            };

            let onset_128 = run_batched(128);
            let onset_384 = run_batched(384);
            let sep = onset_384.saturating_sub(onset_128);
            if rate == 48_000.0 {
                assert_eq!(
                    sep, 256,
                    "48 kHz warmup={warmup_calls}: expected exact 256-frame separation, got {onset_128} vs {onset_384}"
                );
            } else if rate == 96_000.0 {
                assert!(
                    (250..=262).contains(&sep),
                    "96 kHz warmup={warmup_calls}: expected ~256-frame separation, got {onset_128} vs {onset_384} (sep={sep})"
                );
            } else {
                // At 44.1 kHz, 256 host frames is 278.6 engine frames -> 2 engine blocks = 235.2 host frames.
                assert!(
                    (210..=280).contains(&sep),
                    "44.1 kHz warmup={warmup_calls}: expected ~235-frame separation, got {onset_128} vs {onset_384} (sep={sep})"
                );
            }
        }

        // 2. Legacy interleaved `pe_render` + `pe_event` path (the exact probe
        //    from the audit): render(128) -> event -> render(384) vs render(384) -> event -> render(128).
        let run_interleaved = |offset: u32| -> usize {
            unsafe {
                let engine = pe_create(rate, 512);
                assert!(!engine.is_null());
                let mut l = vec![0.0f32; 1536];
                let mut r = vec![0.0f32; 1536];
                pe_render(engine, l.as_mut_ptr(), r.as_mut_ptr(), offset);
                pe_event(engine, note_on(60, 100));
                let rem = 512 - offset;
                pe_render(
                    engine,
                    l[offset as usize..].as_mut_ptr(),
                    r[offset as usize..].as_mut_ptr(),
                    rem,
                );
                pe_render(engine, l[512..].as_mut_ptr(), r[512..].as_mut_ptr(), 512);
                pe_render(engine, l[1024..].as_mut_ptr(), r[1024..].as_mut_ptr(), 512);
                pe_destroy(engine);
                first_onset(&l)
            }
        };
        let leg_128 = run_interleaved(128);
        let leg_384 = run_interleaved(384);
        let leg_sep = leg_384.saturating_sub(leg_128);
        assert!(
            (210..=280).contains(&leg_sep),
            "{rate} Hz interleaved pe_render/pe_event collapsed separation: {leg_128} vs {leg_384} (sep={leg_sep})"
        );
    }
}

/// FFI MIDI panic events: `PE_EVENT_ALL_NOTES_OFF` (CC123) releases held keys
/// while respecting sustain, and `PE_EVENT_ALL_SOUND_OFF` (CC120) silences
/// immediately while preserving sustain (distinct from `PE_EVENT_ALL_OFF`).
#[test]
fn ffi_cc123_respects_sustain_and_cc120_silences_preserving_sustain() {
    let sustain = |value: f32| pe_event_t {
        kind: pe_event_kind::PE_EVENT_SUSTAIN as u32,
        key: 0,
        vel: 0,
        value,
    };
    let all_notes_off = pe_event_t {
        kind: pe_event_kind::PE_EVENT_ALL_NOTES_OFF as u32,
        key: 0,
        vel: 0,
        value: 0.0,
    };
    let all_sound_off = pe_event_t {
        kind: pe_event_kind::PE_EVENT_ALL_SOUND_OFF as u32,
        key: 0,
        vel: 0,
        value: 0.0,
    };
    let note_off = |key: u32| pe_event_t {
        kind: pe_event_kind::PE_EVENT_NOTE_OFF as u32,
        key,
        vel: 64,
        value: 0.0,
    };
    let rms = |xs: &[f32]| -> f32 {
        (xs.iter().map(|&x| x * x).sum::<f32>() / xs.len() as f32).sqrt()
    };

    unsafe {
        // CC123 with sustain down keeps the note ringing until sustain lifts.
        let engine = pe_create(48_000.0, 256);
        pe_event(engine, sustain(1.0));
        pe_event(engine, note_on(60, 100));
        let _ = render(engine, 2048);
        pe_event(engine, all_notes_off);
        let (ring_l, _) = render(engine, 8192);
        let ring_rms = rms(&ring_l[ring_l.len() - 512..]);
        assert!(ring_rms > 1.0e-3, "CC123 killed sustained note: {ring_rms:e}");
        pe_event(engine, sustain(0.0));
        let (damped_l, _) = render(engine, 24_000);
        let damped_rms = rms(&damped_l[damped_l.len() - 512..]);
        assert!(
            damped_rms < ring_rms * 0.1,
            "lifting sustain after CC123 did not damp note: {damped_rms:e} vs {ring_rms:e}"
        );

        // CC120 silences immediately even with sustain down AND preserves sustain.
        pe_event(engine, sustain(1.0));
        pe_event(engine, note_on(60, 110));
        let _ = render(engine, 2048);
        assert!(pe_active_voices(engine) > 0);
        pe_event(engine, all_sound_off);
        assert_eq!(pe_active_voices(engine), 0);
        let (sil_l, sil_r) = render(engine, 512);
        assert!(
            sil_l.iter().chain(&sil_r).all(|&x| x == 0.0),
            "CC120 leaked nonzero audio"
        );
        // Sustain must still be down: striking and immediately releasing a note
        // must keep it ringing.
        pe_event(engine, note_on(60, 100));
        let _ = render(engine, 512);
        pe_event(engine, note_off(60));
        let (sustained_l, _) = render(engine, 12_000);
        assert!(
            rms(&sustained_l[sustained_l.len() - 512..]) > 1.0e-3,
            "CC120 cleared sustain pedal instead of preserving it"
        );
        pe_destroy(engine);
    }
}

/// At 48 kHz, `pe_render_events` with multiple mid-block events is bit-exact
/// with the 128-frame-grid split rendering (`pe_render` + `pe_event`).
#[test]
fn pe_render_events_at_48_khz_is_bit_exact_with_block_split_render() {
    unsafe {
        let batched = pe_create(48_000.0, 512);
        let split = pe_create(48_000.0, 512);

        let evs = [
            pe_timed_event_t {
                frame_offset: 0,
                event: pe_event_t {
                    kind: pe_event_kind::PE_EVENT_SUSTAIN as u32,
                    key: 0,
                    vel: 0,
                    value: 1.0,
                },
            },
            pe_timed_event_t {
                frame_offset: 128,
                event: note_on(48, 96),
            },
            pe_timed_event_t {
                frame_offset: 384,
                event: note_on(60, 104),
            },
        ];

        let (mut bl, mut br) = (vec![0.0f32; 1024], vec![0.0f32; 1024]);
        pe_render_events(
            batched,
            bl.as_mut_ptr(),
            br.as_mut_ptr(),
            512,
            evs.as_ptr(),
            evs.len(),
        );
        pe_render_events(
            batched,
            bl[512..].as_mut_ptr(),
            br[512..].as_mut_ptr(),
            512,
            std::ptr::null(),
            0,
        );

        let (mut sl, mut sr) = (vec![0.0f32; 1024], vec![0.0f32; 1024]);
        pe_event(split, evs[0].event);
        pe_render(split, sl.as_mut_ptr(), sr.as_mut_ptr(), 128);
        pe_event(split, evs[1].event);
        pe_render(split, sl[128..].as_mut_ptr(), sr[128..].as_mut_ptr(), 256);
        pe_event(split, evs[2].event);
        pe_render(split, sl[384..].as_mut_ptr(), sr[384..].as_mut_ptr(), 128);
        pe_render(split, sl[512..].as_mut_ptr(), sr[512..].as_mut_ptr(), 512);

        for i in 0..1024 {
            assert_eq!(bl[i].to_bits(), sl[i].to_bits(), "left differs at {i}");
            assert_eq!(br[i].to_bits(), sr[i].to_bits(), "right differs at {i}");
        }
        pe_destroy(batched);
        pe_destroy(split);
    }
}

/// Finding #1 & #6: an offset-zero timestamped note on a fresh engine lands
/// where `pe_event` puts it, and exact
/// rational 44.1 kHz boundaries (`588 * 48000 / 44100 == 640`) do not jump an
/// extra engine block from floating-point rounding.
#[test]
fn pe_render_events_agrees_with_pe_event_and_has_exact_44_1_boundaries() {
    let first_onset = |buf: &[f32]| -> usize {
        buf.iter()
            .position(|&s| s.abs() > 1.0e-6)
            .expect("expected audible onset")
    };

    for rate in [44_100.0, 48_000.0, 96_000.0] {
        unsafe {
            let batched = pe_create(rate, 512);
            let direct = pe_create(rate, 512);
            // Longer than the 510-frame event latency at 96 kHz.
            let (mut bl, mut br) = (vec![0.0f32; 1024], vec![0.0f32; 1024]);
            let (mut dl, mut dr) = (vec![0.0f32; 1024], vec![0.0f32; 1024]);
            let ev = [pe_timed_event_t {
                frame_offset: 0,
                event: note_on(60, 100),
            }];
            pe_render_events(batched, bl.as_mut_ptr(), br.as_mut_ptr(), 1024, ev.as_ptr(), 1);
            pe_event(direct, note_on(60, 100));
            pe_render(direct, dl.as_mut_ptr(), dr.as_mut_ptr(), 1024);
            let b_onset = first_onset(&bl);
            let d_onset = first_onset(&dl);
            assert_eq!(
                b_onset, d_onset,
                "{rate} Hz: offset-0 pe_render_events onset ({b_onset}) differed from pe_event ({d_onset})"
            );
            pe_destroy(batched);
            pe_destroy(direct);
        }
    }

    // 588 host frames are 640 engine frames exactly. With the latency on top
    // neither it nor 587 is at a block boundary, so they sound together; the
    // conversion itself is held by a unit test beside it. 102 and 103 are where
    // a boundary does fall: 112 + 271 and 113 + 271 engine frames, about 384.
    let onset_at_44_1 = |offset: u32| -> usize {
        unsafe {
            let engine = pe_create(44_100.0, 2048);
            let (mut l, mut r) = (vec![0.0f32; 2048], vec![0.0f32; 2048]);
            let ev = [pe_timed_event_t {
                frame_offset: offset,
                event: note_on(60, 100),
            }];
            pe_render_events(engine, l.as_mut_ptr(), r.as_mut_ptr(), 2048, ev.as_ptr(), 1);
            pe_destroy(engine);
            first_onset(&l)
        }
    };
    let o587 = onset_at_44_1(587);
    let o588 = onset_at_44_1(588);
    assert_eq!(
        o587, o588,
        "44.1 kHz exact boundary 588 jumped blocks from 587: {o587} vs {o588}"
    );
    let block = onset_at_44_1(103) - onset_at_44_1(102);
    assert!(
        (117..=118).contains(&block),
        "a block boundary moved the onset by {block} host frames, not 128 of the engine's"
    );
}

/// Finding #2: Timed `PE_EVENT_ALL_SOUND_OFF` (CC120) immediately silences
/// buffered sinc resampler audio at 44.1 / 48 / 96 kHz, preserves active
/// sustain, and preserves events arriving after CC120 in the same batch.
#[test]
fn timed_cc120_silences_resampler_immediately_and_preserves_subsequent_events() {
    let sustain = pe_event_t {
        kind: pe_event_kind::PE_EVENT_SUSTAIN as u32,
        key: 0,
        vel: 0,
        value: 1.0,
    };
    let cc120 = pe_event_t {
        kind: pe_event_kind::PE_EVENT_ALL_SOUND_OFF as u32,
        key: 0,
        vel: 0,
        value: 0.0,
    };
    let note_off = pe_event_t {
        kind: pe_event_kind::PE_EVENT_NOTE_OFF as u32,
        key: 64,
        vel: 64,
        value: 0.0,
    };
    let rms = |xs: &[f32]| -> f32 {
        (xs.iter().map(|&x| x * x).sum::<f32>() / xs.len() as f32).sqrt()
    };

    for rate in [44_100.0, 48_000.0, 96_000.0] {
        unsafe {
            let engine = pe_create(rate, 512);
            pe_event(engine, sustain);
            pe_event(engine, note_on(60, 110));
            let _ = render(engine, 1024);

            // Timed CC120 at offset 0 must yield exact silence from host frame 0.
            let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
            let ev_zero = [pe_timed_event_t {
                frame_offset: 0,
                event: cc120,
            }];
            pe_render_events(engine, l.as_mut_ptr(), r.as_mut_ptr(), 512, ev_zero.as_ptr(), 1);
            assert!(
                l.iter().chain(&r).all(|&x| x == 0.0),
                "{rate} Hz: timed CC120 at offset 0 leaked buffered audio (peak {:e})",
                l.iter().chain(&r).fold(0.0f32, |m, &x| m.max(x.abs()))
            );

            // Timed CC120 at offset 0 followed by a new note at offset 256 in
            // the same batch: frames 0..256 must be silent, then the new note
            // sounds AND stays sustained (proving CC120 kept sustain down).
            pe_event(engine, note_on(60, 110));
            let _ = render(engine, 1024);
            let batch = [
                pe_timed_event_t {
                    frame_offset: 0,
                    event: cc120,
                },
                pe_timed_event_t {
                    frame_offset: 256,
                    event: note_on(64, 105),
                },
                pe_timed_event_t {
                    frame_offset: 256,
                    event: note_off,
                },
            ];
            pe_render_events(
                engine,
                l.as_mut_ptr(),
                r.as_mut_ptr(),
                512,
                batch.as_ptr(),
                batch.len(),
            );
            // Account for the symmetric 256-tap sinc pre-ringing wing (~118
            // host frames at 44.1 kHz, ~256 at 96 kHz) of the post-CC120 note
            // itself: verify the note onset does not happen early and that no
            // audible pre-CC120 audio leaks before the new note's sinc wing.
            let pre_peak = l[..240]
                .iter()
                .chain(&r[..240])
                .fold(0.0f32, |m, &x| m.max(x.abs()));
            assert!(
                pre_peak < 1.0e-5,
                "{rate} Hz: audio leaked before post-CC120 note (pre_peak={pre_peak:e})"
            );
            let (tail_l, _) = render(engine, (rate * 0.2) as usize);
            assert!(
                rms(&tail_l[tail_l.len() - 512..]) > 1.0e-3,
                "{rate} Hz: post-CC120 note did not sound/sustain"
            );
            pe_destroy(engine);
        }
    }
}

/// Finding #3 & #11: Saturated batches (> 4096 events) never reverse note/panic
/// ordering, and unsorted batches sort stably without stalling.
#[test]
fn saturated_and_unsorted_batches_preserve_event_ordering() {
    let cc120 = pe_event_t {
        kind: pe_event_kind::PE_EVENT_ALL_SOUND_OFF as u32,
        key: 0,
        vel: 0,
        value: 0.0,
    };
    let idle_filler = pe_event_t {
        kind: pe_event_kind::PE_EVENT_NOTE_OFF as u32,
        key: 0, // out-of-compass no-op
        vel: 64,
        value: 0.0,
    };

    unsafe {
        // 4097 events at offset 0: NoteOn first, 4095 fillers, CC120 last.
        // CC120 must execute AFTER NoteOn, yielding exact silence.
        let engine = pe_create(48_000.0, 512);
        let mut batch = Vec::with_capacity(4097);
        batch.push(pe_timed_event_t {
            frame_offset: 0,
            event: note_on(60, 110),
        });
        for _ in 0..4095 {
            batch.push(pe_timed_event_t {
                frame_offset: 0,
                event: idle_filler,
            });
        }
        batch.push(pe_timed_event_t {
            frame_offset: 0,
            event: cc120,
        });
        let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        pe_render_events(
            engine,
            l.as_mut_ptr(),
            r.as_mut_ptr(),
            512,
            batch.as_ptr(),
            batch.len(),
        );
        let peak = l.iter().chain(&r).fold(0.0f32, |m, &x| m.max(x.abs()));
        assert_eq!(peak, 0.0, "full scheduler executed CC120 ahead of NoteOn (peak={peak:e})");
        pe_destroy(engine);

        // Reverse-sorted 4096-event batch with NoteOn at offset 128 and CC120
        // at offset 384 (supplied in descending order): must execute cleanly.
        let engine = pe_create(48_000.0, 512);
        let mut desc = Vec::with_capacity(4096);
        for i in (0..4096u32).rev() {
            let off = i % 512;
            desc.push(pe_timed_event_t {
                frame_offset: off,
                event: idle_filler,
            });
        }
        desc[0] = pe_timed_event_t {
            frame_offset: 384,
            event: cc120,
        };
        desc[4095] = pe_timed_event_t {
            frame_offset: 128,
            event: note_on(60, 100),
        };
        pe_render_events(
            engine,
            l.as_mut_ptr(),
            r.as_mut_ptr(),
            512,
            desc.as_ptr(),
            desc.len(),
        );
        assert!(
            l[128..384].iter().any(|&x| x.abs() > 1.0e-5),
            "unsorted batch failed to sound note at 128"
        );
        assert!(
            l[384..512].iter().all(|&x| x == 0.0),
            "unsorted batch failed to silence at 384"
        );
        pe_destroy(engine);
    }
}

/// Finding #4: A zero-frame `pe_render_events` flush routes through the
/// scheduler so CC123 at a block boundary executes AFTER a pending NoteOn
/// queued at that same boundary.
#[test]
fn zero_frame_flush_respects_pending_boundary_events() {
    let cc123 = pe_event_t {
        kind: pe_event_kind::PE_EVENT_ALL_NOTES_OFF as u32,
        key: 0,
        vel: 0,
        value: 0.0,
    };
    let rms = |xs: &[f32]| -> f32 {
        (xs.iter().map(|&x| x * x).sum::<f32>() / xs.len() as f32).sqrt()
    };

    for rate in [44_100.0, 48_000.0, 96_000.0] {
        for warmup in [0usize, 1usize] {
            unsafe {
                let engine = pe_create(rate, 512);
                if warmup > 0 {
                    let _ = render(engine, 512);
                }
                let (mut l, mut r) = (vec![0.0f32; 128], vec![0.0f32; 128]);
                // NoteOn at offset == frames (128) stays queued at the boundary.
                let boundary_note = [pe_timed_event_t {
                    frame_offset: 128,
                    event: note_on(60, 100),
                }];
                pe_render_events(
                    engine,
                    l.as_mut_ptr(),
                    r.as_mut_ptr(),
                    128,
                    boundary_note.as_ptr(),
                    1,
                );
                // Zero-frame flush with CC123 must drain NoteOn first, then release
                // the key with CC123.
                let panic_ev = [pe_timed_event_t {
                    frame_offset: 0,
                    event: cc123,
                }];
                pe_render_events(
                    engine,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    panic_ev.as_ptr(),
                    1,
                );
                let (after_l, _) = render(engine, (rate * 0.6) as usize);
                let tail_rms = rms(&after_l[after_l.len() - 512..]);
                assert!(
                    tail_rms < 1.0e-4,
                    "{rate} Hz warmup={warmup}: zero-frame CC123 bypassed pending boundary NoteOn (tail_rms={tail_rms:e})"
                );
                pe_destroy(engine);
            }
        }
    }
}

/// Finding #7: Scheduling `PE_EVENT_OUTPUT_LEVEL` at offset 32 ahead of a MIDI
/// note at offset 64 at 48 kHz keeps the note in block 0 (does not shift it by
/// 128 frames).
#[test]
fn scheduled_output_level_does_not_shift_same_block_note_at_48_khz() {
    let first_onset = |buf: &[f32]| -> usize {
        buf.iter()
            .position(|&s| s.abs() > 1.0e-6)
            .expect("expected audible onset")
    };
    unsafe {
        let with_trim = pe_create(48_000.0, 512);
        let without_trim = pe_create(48_000.0, 512);
        let (mut l1, mut r1) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        let (mut l2, mut r2) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        let batch_trim = [
            pe_timed_event_t {
                frame_offset: 32,
                event: pe_event_t {
                    kind: pe_event_kind::PE_EVENT_OUTPUT_LEVEL as u32,
                    key: 0,
                    vel: 0,
                    value: -3.0,
                },
            },
            pe_timed_event_t {
                frame_offset: 64,
                event: note_on(60, 100),
            },
        ];
        let batch_plain = [pe_timed_event_t {
            frame_offset: 64,
            event: note_on(60, 100),
        }];
        pe_render_events(
            with_trim,
            l1.as_mut_ptr(),
            r1.as_mut_ptr(),
            512,
            batch_trim.as_ptr(),
            batch_trim.len(),
        );
        pe_render_events(
            without_trim,
            l2.as_mut_ptr(),
            r2.as_mut_ptr(),
            512,
            batch_plain.as_ptr(),
            batch_plain.len(),
        );
        assert_eq!(
            first_onset(&l1),
            first_onset(&l2),
            "scheduled trim event shifted same-block note onset"
        );
        assert_eq!(pe_output_level(with_trim), -3.0);
        pe_destroy(with_trim);
        pe_destroy(without_trim);
    }
}

/// Finding #9: `pe_set_pedals_silent` restores held sustain after `pe_reset`
/// with exact zero tray noise while keeping subsequent released notes sustained.
#[test]
fn pe_set_pedals_silent_restores_sustain_after_reset_without_tray_noise() {
    let rms = |xs: &[f32]| -> f32 {
        (xs.iter().map(|&x| x * x).sum::<f32>() / xs.len() as f32).sqrt()
    };
    unsafe {
        let engine = pe_create(48_000.0, 512);
        pe_event(
            engine,
            pe_event_t {
                kind: pe_event_kind::PE_EVENT_SUSTAIN as u32,
                key: 0,
                vel: 0,
                value: 1.0,
            },
        );
        let _ = render(engine, 512);
        pe_reset(engine);
        pe_set_pedals_silent(engine, 1.0, 0.0, 0.0);
        let (sil_l, sil_r) = render(engine, 512);
        assert!(
            sil_l.iter().chain(&sil_r).all(|&x| x == 0.0),
            "pe_set_pedals_silent produced pedal noise (peak {:e})",
            sil_l.iter().chain(&sil_r).fold(0.0f32, |m, &x| m.max(x.abs()))
        );
        // Striking and releasing a note must remain sustained.
        pe_event(engine, note_on(60, 100));
        let _ = render(engine, 256);
        pe_event(
            engine,
            pe_event_t {
                kind: pe_event_kind::PE_EVENT_NOTE_OFF as u32,
                key: 60,
                vel: 64,
                value: 0.0,
            },
        );
        let (ring_l, _) = render(engine, 16_000);
        assert!(
            rms(&ring_l[ring_l.len() - 512..]) > 1.0e-3,
            "pe_set_pedals_silent did not engage sustain pedal"
        );
        pe_set_pedals_silent(std::ptr::null_mut(), 1.0, 0.0, 0.0);
        pe_destroy(engine);
    }
}

/// Round 2 regression suite pinning all 5 FFI scheduler edge cases:
/// - R2-1: zero-frame CC123 while consuming cached sinc output (1 + 63 frames)
///   at 44.1 / 96 kHz must not overtake a pending NoteOn.
/// - R2-2: oversized (>4096) unsorted batch with CC120 at frame 129 flushes
///   sinc history immediately at 44.1 / 96 kHz.
/// - R2-3: full heap (4097 events at offset 384, and unsorted >4096 with CC120
///   at 384 + NoteOn at 128) neither fires future events early nor reverses
///   note/panic ordering.
/// - R2-4: timed CC120 drains older `pe_post_event` UI notes before silencing.
/// - R2-5: unsorted events that quantize to the same engine frame at 96 kHz
///   keep their sorted host-offset order (`(off=2, -12 dB)` after `(off=1, -3 dB)`).
#[test]
fn scheduler_edge_cases_cached_flush_oversized_unsorted_spsc_and_tie_order() {
    let cc120 = pe_event_t {
        kind: pe_event_kind::PE_EVENT_ALL_SOUND_OFF as u32,
        key: 0,
        vel: 0,
        value: 0.0,
    };
    let cc123 = pe_event_t {
        kind: pe_event_kind::PE_EVENT_ALL_NOTES_OFF as u32,
        key: 0,
        vel: 0,
        value: 0.0,
    };
    let idle_filler = pe_event_t {
        kind: pe_event_kind::PE_EVENT_NOTE_OFF as u32,
        key: 0,
        vel: 64,
        value: 0.0,
    };
    let rms = |xs: &[f32]| -> f32 {
        (xs.iter().map(|&x| x * x).sum::<f32>() / xs.len() as f32).sqrt()
    };

    // R2-1: 1 frame -> 63 frames with NoteOn at offset 63 -> 0-frame CC123.
    for rate in [44_100.0, 96_000.0] {
        unsafe {
            let engine = pe_create(rate, 512);
            let _ = render(engine, 1);
            let (mut l, mut r) = (vec![0.0f32; 63], vec![0.0f32; 63]);
            let ev_note = [pe_timed_event_t {
                frame_offset: 63,
                event: note_on(60, 100),
            }];
            pe_render_events(engine, l.as_mut_ptr(), r.as_mut_ptr(), 63, ev_note.as_ptr(), 1);
            let ev_cc123 = [pe_timed_event_t {
                frame_offset: 0,
                event: cc123,
            }];
            pe_render_events(
                engine,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                ev_cc123.as_ptr(),
                1,
            );
            let (after_l, _) = render(engine, (rate * 0.6) as usize);
            let tail_rms = rms(&after_l[after_l.len() - 512..]);
            assert!(
                tail_rms < 1.0e-4,
                "R2-1 ({rate} Hz): zero-frame CC123 overtook cached-chunk NoteOn (tail_rms={tail_rms:e})"
            );
            pe_destroy(engine);
        }
    }

    // R2-2: oversized unsorted batch (>4096) with CC120 at frame 129.
    for rate in [44_100.0, 96_000.0] {
        unsafe {
            let engine = pe_create(rate, 512);
            pe_event(engine, note_on(60, 110));
            let _ = render(engine, 1024);

            let mut batch = Vec::with_capacity(4100);
            for i in (0..4099u32).rev() {
                batch.push(pe_timed_event_t {
                    frame_offset: i % 512,
                    event: idle_filler,
                });
            }
            batch.push(pe_timed_event_t {
                frame_offset: 129,
                event: cc120,
            });
            let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
            pe_render_events(
                engine,
                l.as_mut_ptr(),
                r.as_mut_ptr(),
                512,
                batch.as_ptr(),
                batch.len(),
            );
            let post_peak = l[129..]
                .iter()
                .chain(&r[129..])
                .fold(0.0f32, |m, &x| m.max(x.abs()));
            assert_eq!(
                post_peak, 0.0,
                "R2-2 ({rate} Hz): oversized unsorted CC120 at 129 leaked audio (peak={post_peak:e})"
            );
            pe_destroy(engine);
        }
    }

    // R2-3a: sorted 4097 events ALL at offset 384 at 48 kHz must NOT fire early.
    unsafe {
        let engine = pe_create(48_000.0, 512);
        let mut batch = Vec::with_capacity(4097);
        batch.push(pe_timed_event_t {
            frame_offset: 384,
            event: note_on(60, 110),
        });
        for _ in 0..4096 {
            batch.push(pe_timed_event_t {
                frame_offset: 384,
                event: idle_filler,
            });
        }
        let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        pe_render_events(
            engine,
            l.as_mut_ptr(),
            r.as_mut_ptr(),
            512,
            batch.as_ptr(),
            batch.len(),
        );
        let pre_peak = l[..384]
            .iter()
            .chain(&r[..384])
            .fold(0.0f32, |m, &x| m.max(x.abs()));
        assert_eq!(pre_peak, 0.0, "R2-3a: future note at 384 fired early (peak={pre_peak:e})");
        assert!(
            l[384..].iter().any(|&x| x.abs() > 1.0e-5),
            "R2-3a: note at 384 did not sound"
        );
        pe_destroy(engine);
    }

    // R2-3b: unsorted >4096 with CC120 at 384 + filler + NoteOn at 128.
    unsafe {
        let engine = pe_create(48_000.0, 512);
        let mut batch = Vec::with_capacity(4100);
        batch.push(pe_timed_event_t {
            frame_offset: 384,
            event: cc120,
        });
        for _ in 0..4098 {
            batch.push(pe_timed_event_t {
                frame_offset: 384,
                event: idle_filler,
            });
        }
        batch.push(pe_timed_event_t {
            frame_offset: 128,
            event: note_on(60, 110),
        });
        let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        pe_render_events(
            engine,
            l.as_mut_ptr(),
            r.as_mut_ptr(),
            512,
            batch.as_ptr(),
            batch.len(),
        );
        assert!(
            l[128..384].iter().any(|&x| x.abs() > 1.0e-5),
            "R2-3b: NoteOn at 128 did not sound before CC120 at 384"
        );
        assert!(
            l[384..].iter().chain(&r[384..]).all(|&x| x == 0.0),
            "R2-3b: NoteOn at 128 continued past CC120 at 384"
        );
        pe_destroy(engine);
    }

    // R2-4: pe_post_event NoteOn followed by timed CC120 at offset 0 -> exact 0.0.
    unsafe {
        let engine = pe_create(48_000.0, 512);
        assert!(pe_post_event(engine, note_on(60, 110)));
        let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        let ev = [pe_timed_event_t {
            frame_offset: 0,
            event: cc120,
        }];
        pe_render_events(engine, l.as_mut_ptr(), r.as_mut_ptr(), 512, ev.as_ptr(), 1);
        let peak = l.iter().chain(&r).fold(0.0f32, |m, &x| m.max(x.abs()));
        assert_eq!(
            peak, 0.0,
            "R2-4: older pe_post_event note sounded after timed CC120 (peak={peak:e})"
        );
        pe_destroy(engine);
    }

    // R2-5: unsorted `(offset 2, -12 dB)` then `(offset 1, -3 dB)` at 96 kHz
    // quantize to the same engine frame 1, and must keep sorted order (-12 dB wins).
    unsafe {
        let engine = pe_create(96_000.0, 512);
        let batch = [
            pe_timed_event_t {
                frame_offset: 2,
                event: pe_event_t {
                    kind: pe_event_kind::PE_EVENT_OUTPUT_LEVEL as u32,
                    key: 0,
                    vel: 0,
                    value: -12.0,
                },
            },
            pe_timed_event_t {
                frame_offset: 1,
                event: pe_event_t {
                    kind: pe_event_kind::PE_EVENT_OUTPUT_LEVEL as u32,
                    key: 0,
                    vel: 0,
                    value: -3.0,
                },
            },
        ];
        let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        pe_render_events(
            engine,
            l.as_mut_ptr(),
            r.as_mut_ptr(),
            512,
            batch.as_ptr(),
            batch.len(),
        );
        assert_eq!(
            pe_output_level(engine),
            -12.0,
            "R2-5: quantization tie undid host-offset sort order"
        );
        pe_destroy(engine);
    }

    // R3-1: 4,096 pending events in cached sinc chunk + 1 zero-frame event must
    // NOT saturate the heap or apply the future level change early.
    for rate in [44_100.0, 96_000.0] {
        unsafe {
            let engine = pe_create(rate, 512);
            let _ = render(engine, 1);
            let mut batch = Vec::with_capacity(4096);
            batch.push(pe_timed_event_t {
                frame_offset: 63,
                event: pe_event_t {
                    kind: pe_event_kind::PE_EVENT_OUTPUT_LEVEL as u32,
                    key: 0,
                    vel: 0,
                    value: -12.0,
                },
            });
            for _ in 0..4095 {
                batch.push(pe_timed_event_t {
                    frame_offset: 63,
                    event: idle_filler,
                });
            }
            let (mut l, mut r) = (vec![0.0f32; 63], vec![0.0f32; 63]);
            pe_render_events(
                engine,
                l.as_mut_ptr(),
                r.as_mut_ptr(),
                63,
                batch.as_ptr(),
                batch.len(),
            );
            let extra = [pe_timed_event_t {
                frame_offset: 0,
                event: idle_filler,
            }];
            pe_render_events(
                engine,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                extra.as_ptr(),
                1,
            );
            assert_eq!(
                pe_output_level(engine),
                0.0,
                "R3-1 ({rate} Hz): zero-frame flush after 4096 pending events applied future level early"
            );
            let _ = render(engine, 512);
            assert_eq!(pe_output_level(engine), -12.0);
            pe_destroy(engine);
        }
    }

    // R3-2: overflow path across many offset groups must not compound resampler
    // lead (level change at offset 100 must land within the 512-frame render).
    for rate in [44_100.0, 96_000.0] {
        unsafe {
            let engine = pe_create(rate, 512);
            let _ = render(engine, 1);
            let pending = vec![
                pe_timed_event_t {
                    frame_offset: 63,
                    event: idle_filler,
                };
                4095
            ];
            let (mut l63, mut r63) = (vec![0.0f32; 63], vec![0.0f32; 63]);
            pe_render_events(
                engine,
                l63.as_mut_ptr(),
                r63.as_mut_ptr(),
                63,
                pending.as_ptr(),
                pending.len(),
            );
            let mut next = Vec::with_capacity(4100);
            for i in 1..100u32 {
                for _ in 0..41 {
                    next.push(pe_timed_event_t {
                        frame_offset: i,
                        event: idle_filler,
                    });
                }
            }
            next.push(pe_timed_event_t {
                frame_offset: 100,
                event: pe_event_t {
                    kind: pe_event_kind::PE_EVENT_OUTPUT_LEVEL as u32,
                    key: 0,
                    vel: 0,
                    value: -12.0,
                },
            });
            let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
            pe_render_events(
                engine,
                l.as_mut_ptr(),
                r.as_mut_ptr(),
                512,
                next.as_ptr(),
                next.len(),
            );
            assert_eq!(
                pe_output_level(engine),
                -12.0,
                "R3-2 ({rate} Hz): overflow path compounded resampler lead past 512 frames"
            );
            pe_destroy(engine);
        }
    }

    // R3-3: at 48 kHz after a 64-frame render, an oversized group at offset 128
    // must align to absolute host block 128 (local frame 64), matching a single NoteOn.
    let first_onset = |buf: &[f32]| -> usize {
        buf.iter()
            .position(|&s| s.abs() > 1.0e-6)
            .expect("expected audible onset")
    };
    unsafe {
        let plain = pe_create(48_000.0, 512);
        let big = pe_create(48_000.0, 512);
        let _ = render(plain, 64);
        let _ = render(big, 64);

        let single = [pe_timed_event_t {
            frame_offset: 128,
            event: note_on(60, 100),
        }];
        let mut oversized = Vec::with_capacity(4097);
        oversized.push(pe_timed_event_t {
            frame_offset: 128,
            event: note_on(60, 100),
        });
        for _ in 0..4096 {
            oversized.push(pe_timed_event_t {
                frame_offset: 128,
                event: idle_filler,
            });
        }
        let (mut lp, mut rp) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        let (mut lb, mut rb) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        pe_render_events(plain, lp.as_mut_ptr(), rp.as_mut_ptr(), 512, single.as_ptr(), 1);
        pe_render_events(
            big,
            lb.as_mut_ptr(),
            rb.as_mut_ptr(),
            512,
            oversized.as_ptr(),
            oversized.len(),
        );
        assert_eq!(
            first_onset(&lp),
            first_onset(&lb),
            "R3-3: oversized group at 48 kHz shifted onset after 64-frame render"
        );
        pe_destroy(plain);
        pe_destroy(big);
    }
}
