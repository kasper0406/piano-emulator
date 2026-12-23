//! When an event sounds, at every host rate.
//!
//! At 48 kHz an onset lands in the 128-frame engine block that contains its
//! timestamp. At any other rate the resampler has already pulled audio past the
//! host's position, so it lands in the block that contains its timestamp plus a
//! constant, `pe_latency_frames`. These tests hold the constant to being one:
//! from the first frame of a stream, and however the host cuts its buffers.

use piano_emulator_ffi::*;

fn event(kind: pe_event_kind, key: u32, vel: u32, value: f32) -> pe_event_t {
    pe_event_t {
        kind: kind as u32,
        key,
        vel,
        value,
    }
}

fn note(key: u32) -> pe_event_t {
    event(pe_event_kind::PE_EVENT_NOTE_ON, key, 100, 0.0)
}

/// Plays `events`, given at absolute host frames, into the left channel of
/// `total` frames, cutting the render into the sizes `blocks` cycles through.
unsafe fn play(
    engine: *mut pe_engine,
    events: &[(usize, pe_event_t)],
    total: usize,
    blocks: &[usize],
) -> Vec<f32> {
    let (mut l, mut r) = (vec![0.0f32; total], vec![0.0f32; total]);
    let mut pos = 0;
    let mut sizes = blocks.iter().cycle();
    while pos < total {
        let n = sizes.next().unwrap().min(&(total - pos)).to_owned();
        let batch: Vec<pe_timed_event_t> = events
            .iter()
            .filter(|(at, _)| (pos..pos + n).contains(at))
            .map(|&(at, event)| pe_timed_event_t {
                frame_offset: (at - pos) as u32,
                event,
            })
            .collect();
        let (left, right) = (l[pos..].as_mut_ptr(), r[pos..].as_mut_ptr());
        pe_render_events(engine, left, right, n as u32, batch.as_ptr(), batch.len());
        pos += n;
    }
    l
}

/// First frame over 2 % of the peak: past the resampler's pre-ringing, and
/// inside the first millisecond of the hammer.
fn onset(out: &[f32]) -> f64 {
    let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    out.iter()
        .position(|v| v.abs() > 0.02 * peak)
        .expect("the note never sounded") as f64
}

#[test]
fn the_reported_latency_is_a_property_of_the_host_rate() {
    assert_eq!(unsafe { pe_latency_frames(std::ptr::null()) }, 0);
    for (rate, frames) in [(44_100.0, 250), (48_000.0, 0), (96_000.0, 510)] {
        for max_frames in [32, 4096] {
            unsafe {
                let engine = pe_create(rate, max_frames);
                assert_eq!(pe_latency_frames(engine), frames, "{rate} Hz");
                pe_destroy(engine);
            }
        }
    }
}

/// The onset error, engine block grid and all, is `(-128, 0]` engine frames
/// about timestamp + latency at every rate, from frame 0 and after a reset.
#[test]
fn an_onset_lands_in_the_block_its_timestamp_plus_the_latency_falls_in() {
    let block = 128.0 / 48_000.0;
    // A frame of either rate, for the rounding of a frame index.
    let slack = 1.0 / 44_100.0 + 1.0 / 48_000.0;
    let mut rise = 0.0;
    for rate in [48_000.0, 44_100.0, 96_000.0] {
        // One engine, reset for each note: building one is most of the cost.
        let engine = pe_create(rate, 512);
        let latency = f64::from(unsafe { pe_latency_frames(engine) });
        let onset_at = |at: usize, buffer| unsafe {
            let out = play(engine, &[(at, note(60))], at + 3000, &[buffer]);
            pe_reset(engine);
            onset(&out)
        };
        if rate == 48_000.0 {
            // The hammer's own rise to the threshold, from a block boundary.
            rise = onset_at(0, 512) / rate;
        }
        for buffer in [512, 441, 100] {
            // The bypass applies an event at the block it is handed over in, so
            // a buffer off the grid costs it up to a block; that is unchanged.
            if rate == 48_000.0 && buffer != 512 {
                continue;
            }
            let positions = (0..6)
                .map(|k| k * 90)
                .chain((0..12).map(|k| 3000 + k * 137));
            let errors: Vec<f64> = positions
                .map(|at| (onset_at(at, buffer) - at as f64 - latency) / rate - rise)
                .collect();
            let min = errors.iter().fold(f64::MAX, |m, &v| m.min(v));
            let max = errors.iter().fold(f64::MIN, |m, &v| m.max(v));
            println!(
                "{rate:>6} Hz, {buffer:>3} frames: onset - (timestamp + latency) {:+.2} .. {:+.2} ms",
                min * 1.0e3,
                max * 1.0e3
            );
            assert!(min > -block - slack && max < slack, "{rate} Hz: {errors:?}");
        }
        unsafe { pe_destroy(engine) };
    }
}

/// Off 48 kHz the same performance is the same samples whatever the host's
/// buffer sizes, timed events and `pe_event` alike.
#[test]
fn the_host_block_size_does_not_move_an_event_off_48_khz() {
    let off = |key| event(pe_event_kind::PE_EVENT_NOTE_OFF, key, 64, 0.0);
    let sustain = |value| event(pe_event_kind::PE_EVENT_SUSTAIN, 0, 0, value);
    let score = [
        (0, note(60)),
        (300, note(64)),
        (301, sustain(1.0)),
        (1023, off(60)),
        (1500, note(60)),
        (2111, sustain(0.0)),
        (2112, off(64)),
        (3000, off(60)),
    ];
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for rate in [44_100.0, 96_000.0, 47_999.5] {
        let fresh = |render: &dyn Fn(*mut pe_engine) -> Vec<f32>| {
            let engine = pe_create(rate, 512);
            let out = render(engine);
            unsafe { pe_destroy(engine) };
            bits(&out)
        };
        let reference = fresh(&|e| unsafe { play(e, &score, 5000, &[5000]) });
        // One frame at a time, and sizes that visit every phase of a chunk.
        for blocks in [&[512usize][..], &[441], &[1], &[64, 1, 63, 17, 128, 5, 300]] {
            let out = fresh(&|e| unsafe { play(e, &score, 5000, blocks) });
            assert!(out == reference, "{rate} Hz: blocks of {blocks:?} differ");
        }
        let direct = fresh(&|e| unsafe {
            let ends = score.iter().skip(1).map(|&(at, _)| at).chain([5000]);
            let mut out = Vec::new();
            for (&(at, event), end) in score.iter().zip(ends) {
                pe_event(e, event);
                out.extend(play(e, &[], end - at, &[100]));
            }
            out
        });
        assert!(direct == reference, "{rate} Hz: pe_event differs");
    }
}

/// A timed level at the first frame of a stream is the one the stream starts
/// at, as if `pe_set_output_level` had set it: the latency before the first note
/// does not make a ramp of it.
#[test]
fn a_level_at_the_first_frame_is_there_before_the_first_note() {
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        let engine = pe_create(rate, 512);
        let level = event(pe_event_kind::PE_EVENT_OUTPUT_LEVEL, 0, 0, -60.0);
        unsafe {
            let timed = play(engine, &[(0, note(60)), (0, level)], 4000, &[64]);
            pe_destroy(engine);
            let engine = pe_create(rate, 512);
            pe_set_output_level(engine, -60.0);
            assert!(
                timed == play(engine, &[(0, note(60))], 4000, &[64]),
                "{rate} Hz"
            );
            pe_destroy(engine);
        }
    }
}

/// More events than the timeline holds do not push a waiting note out ahead of
/// its latency, when they are controllers repeating the value they have.
#[test]
fn a_flood_of_unchanged_controllers_does_not_bring_a_note_forward() {
    let still = [
        event(pe_event_kind::PE_EVENT_SUSTAIN, 0, 0, 0.0),
        event(pe_event_kind::PE_EVENT_SOSTENUTO, 0, 0, 0.0),
        event(pe_event_kind::PE_EVENT_UNA_CORDA, 0, 0, 0.0),
        event(pe_event_kind::PE_EVENT_OUTPUT_LEVEL, 0, 0, 0.0),
    ];
    for rate in [44_100.0, 96_000.0] {
        let engine = pe_create(rate, 512);
        let fresh = |events: &[pe_event_t], direct: bool, buffer: usize| unsafe {
            pe_reset(engine);
            let mut timed = Vec::new();
            for &event in events {
                if direct {
                    pe_event(engine, event);
                } else {
                    timed.push((0, event));
                }
            }
            play(engine, &timed, 2000, &[buffer])
        };
        let alone = fresh(&[note(60)], false, 512);
        // One controller over and over, and all of them by turns.
        for controllers in [&still[..1], &still[..]] {
            let flood = controllers.iter().cycle().take(4 * 8193).copied();
            let events: Vec<pe_event_t> = std::iter::once(note(60)).chain(flood).collect();
            for (direct, buffer) in [(false, 512), (false, 64), (true, 512)] {
                assert!(
                    fresh(&events, direct, buffer) == alone,
                    "{rate} Hz, {} controllers, pe_event: {direct}, {buffer} frames",
                    controllers.len()
                );
            }
        }
        unsafe { pe_destroy(engine) };
    }
}

/// A pedal pressed again after an all-off at the same moment is not a repeat:
/// the all-off let it up.
#[test]
fn a_pedal_pressed_again_after_an_all_off_of_the_same_frame_is_down() {
    let down = event(pe_event_kind::PE_EVENT_SUSTAIN, 0, 0, 1.0);
    let off = event(pe_event_kind::PE_EVENT_ALL_OFF, 0, 0, 0.0);
    let release = event(pe_event_kind::PE_EVENT_NOTE_OFF, 60, 64, 0.0);
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        let engine = pe_create(rate, 512);
        let after = |first: &[pe_event_t]| unsafe {
            pe_reset(engine);
            let mut events: Vec<_> = first.iter().map(|&e| (0, e)).collect();
            events.extend([(0, note(60)), (4000, release)]);
            play(engine, &events, 30_000, &[512])
        };
        // The held string against the damped one: the end of the render tells.
        let end = |first: &[pe_event_t]| {
            after(first)[24_000..].iter().map(|v| v * v).sum::<f32>().sqrt()
        };
        let (again, once, up) = (end(&[down, off, down]), end(&[off, down]), end(&[off]));
        assert!((again / once - 1.0).abs() < 0.01, "{rate} Hz: {again} for {once}");
        assert!(up < 0.1 * once, "the damper made no difference: {up}, {once}");
        unsafe { pe_destroy(engine) };
    }
}
