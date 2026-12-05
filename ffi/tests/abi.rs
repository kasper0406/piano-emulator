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
