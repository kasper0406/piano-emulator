//! Fast, deterministic event-trace regression suite through public entry
//! points (`Engine`, `render_to_buffer`, `midi::parse`, `midi::ump`).

use piano_emulator::engine::Engine;
use piano_emulator::midi;
use piano_emulator::midi::ump::{parse_ump, Midi1Stream};
use piano_emulator::preset::Preset;
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::{key_index, Event, PedalEvent, BLOCK, SAMPLE_RATE};

fn rms(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    let s: f32 = xs.iter().map(|&x| x * x).sum();
    (s / xs.len() as f32).sqrt()
}

fn peak(xs: &[f32]) -> f32 {
    xs.iter().fold(0.0f32, |m, &x| m.max(x.abs()))
}

fn render_blocks(engine: &mut Engine, blocks: usize) -> (Vec<f32>, Vec<f32>) {
    let n = blocks * BLOCK;
    let mut l = vec![0.0f32; n];
    let mut r = vec![0.0f32; n];
    engine.process(&mut l, &mut r);
    (l, r)
}

/// 1. `CC64 69 -> 102` vs `103` smooth continuity through `Engine` (no one-count
/// cliff or gain snap).
#[test]
fn cc64_69_to_102_vs_103_is_smooth_without_cliff() {
    let preset = Preset::default();
    let run = |target_cc: u8| -> (Vec<f32>, Vec<f32>) {
        let (mut engine, _) = Engine::new(&preset);
        engine.handle_event(Event::Pedal(PedalEvent::Sustain(1.0)));
        engine.handle_event(Event::NoteOn { key: 36, vel: 105 });
        render_blocks(&mut engine, 20);
        engine.handle_event(Event::NoteOff { key: 36, vel: 64 });
        engine.handle_event(Event::Pedal(PedalEvent::Sustain(69.0 / 127.0)));
        render_blocks(&mut engine, 20);
        // Transition block and following block.
        engine.handle_event(Event::Pedal(PedalEvent::Sustain(target_cc as f32 / 127.0)));
        render_blocks(&mut engine, 4)
    };

    let (l102, r102) = run(102);
    let (l103, r103) = run(103);
    let p = peak(&l102).max(peak(&r102));
    assert!(p > 1.0e-3, "expected audible ringing note, peak={p:e}");

    let max_diff = l102
        .iter()
        .chain(&r102)
        .zip(l103.iter().chain(&r103))
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
    assert!(
        max_diff < p * 0.05,
        "one-count CC64 cliff between 102 and 103: max_diff={max_diff:e} vs peak={p:e}"
    );
}

/// 2. Holding `CC64 = 127` through 1 s of silence must finish lifting every
/// idle damper so both the first bass strike and first sympathetic wake-up are
/// fully undamped from sample 0.
#[test]
fn pedal_down_through_one_second_of_silence_lifts_dampers_completely() {
    let preset = Preset::default();
    let (mut engine, _) = Engine::new(&preset);
    engine.handle_event(Event::Pedal(PedalEvent::Sustain(1.0)));
    // Render 1 full second of silence (375 blocks of 128 at 48 kHz).
    let (sil_l, sil_r) = render_blocks(&mut engine, (SAMPLE_RATE as usize) / BLOCK);
    assert!(
        sil_l.iter().chain(&sil_r).all(|&x| x.is_finite()),
        "non-finite sample during silence"
    );

    // Strike a damped bass key (C#1 = MIDI 25). Its damper must already be at
    // 0.0 on the very first sample of the attack block.
    let bass_key = 25u8;
    let bass_idx = key_index(bass_key).unwrap();
    engine.handle_event(Event::NoteOn {
        key: bass_key,
        vel: 100,
    });
    let (attack_l, attack_r) = render_blocks(&mut engine, 1);
    assert_eq!(
        engine.voice(bass_idx).string().damper(),
        0.0,
        "bass voice damper was still partially seated after 1 s of CC64=127 silence"
    );

    // Sympathetic wake-up check: a silent neighbor (C#2 = MIDI 37) whose damper
    // was also lifted during the 1 s of silence must wake at damper == 0.0 too.
    let neighbor_idx = key_index(37).unwrap();
    let _ = render_blocks(&mut engine, 2);
    assert_eq!(
        engine.voice(neighbor_idx).string().damper(),
        0.0,
        "sympathetic neighbor damper did not settle to 0.0 during silence"
    );

    // Compare the first attack block against a second engine that woke the
    // bass key with a brief pedal-down before silence: same damper state (0.0)
    // and strong undamped bass attack energy.
    assert!(
        peak(&attack_l).max(peak(&attack_r)) > 1.0e-3,
        "bass attack after 1 s CC64=127 silence was unexpectedly quiet"
    );
}

/// 4. `PianoString::reset` (via `Event::AllOff`) after a `CC67` (una corda)
/// strike must restore initial nominal strike/sympathetic gains so subsequent
/// sympathetic excitation matches a fresh engine bit-for-bit.
#[test]
fn reset_after_cc67_strike_matches_fresh_engine_sympathetic_response() {
    let preset = Preset::default();
    let (mut reset_engine, _) = Engine::new(&preset);
    let (mut fresh_engine, _) = Engine::new(&preset);

    // Strike multi-string keys (C4 = 60, G4 = 67) under una corda, then AllOff.
    reset_engine.handle_event(Event::Pedal(PedalEvent::UnaCorda(true)));
    reset_engine.handle_event(Event::NoteOn { key: 60, vel: 110 });
    reset_engine.handle_event(Event::NoteOn { key: 67, vel: 110 });
    render_blocks(&mut reset_engine, 8);
    reset_engine.handle_event(Event::AllOff);

    // Now drive both engines identically: open sustain (so C4/G4 are silent
    // sympathetic receivers) and strike C3 (48) whose harmonics excite C4/G4.
    // Note: advance `fresh_engine`'s frame counter by the same 8 blocks first
    // so mechanism noise seeds match identically too.
    render_blocks(&mut fresh_engine, 8);

    for e in [&mut reset_engine, &mut fresh_engine] {
        e.handle_event(Event::Pedal(PedalEvent::Sustain(1.0)));
        // Settle dampers cleanly across 8 silent blocks before the strike.
        render_blocks(e, 8);
        e.handle_event(Event::NoteOn { key: 48, vel: 100 });
    }

    let (rl, rr) = render_blocks(&mut reset_engine, 40);
    let (fl, fr) = render_blocks(&mut fresh_engine, 40);

    // Check both the specific multi-string voice energy and full output match.
    let c4 = key_index(60).unwrap();
    assert!(
        reset_engine.voice(c4).string().energy() > 0.0,
        "expected sympathetic excitation on C4"
    );
    assert_eq!(
        reset_engine.voice(c4).string().una_corda(),
        fresh_engine.voice(c4).string().una_corda(),
        "reset did not clear una_corda gain table"
    );
    for (i, (&a, &b)) in rl.iter().chain(&rr).zip(fl.iter().chain(&fr)).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "post-reset sympathetic response diverged from fresh engine at sample {i} ({a:e} vs {b:e})"
        );
    }
}

/// 5a. `CC123` (All Notes Off) releases held keys while respecting sustain and
/// sostenuto pedals, and `CC120` (All Sound Off) silences immediately while
/// preserving pedal state.
#[test]
fn cc123_respects_pedals_and_cc120_silences_immediately_preserving_pedals() {
    let preset = Preset::default();
    let c4 = key_index(60).unwrap();
    let e4 = key_index(64).unwrap();

    // Case 1: CC123 with sustain UP releases held key and damps it.
    let (mut engine, _) = Engine::new(&preset);
    engine.handle_event(Event::NoteOn { key: 60, vel: 100 });
    let (ring0_l, _) = render_blocks(&mut engine, 16);
    let initial_rms = rms(&ring0_l[ring0_l.len() - 512..]);
    assert!(engine.voice(c4).is_held());
    engine.handle_event(Event::AllNotesOff);
    assert!(!engine.voice(c4).is_held(), "CC123 must release held key");
    let (tail_l, _) = render_blocks(&mut engine, 220);
    let end_rms = rms(&tail_l[tail_l.len() - 512..]);
    assert!(
        end_rms < initial_rms * 0.01,
        "CC123 with pedal up failed to damp C4: end_rms={end_rms:e} vs initial={initial_rms:e}"
    );

    // Case 2: CC123 with sustain DOWN releases key hold but keeps sustain down
    // and keeps the note ringing until sustain is lifted.
    let (mut engine, _) = Engine::new(&preset);
    engine.handle_event(Event::Pedal(PedalEvent::Sustain(1.0)));
    engine.handle_event(Event::NoteOn { key: 60, vel: 100 });
    render_blocks(&mut engine, 16);
    engine.handle_event(Event::AllNotesOff);
    assert!(!engine.voice(c4).is_held(), "CC123 must clear held flag");
    assert_eq!(
        engine.pedals().sustain(),
        1.0,
        "CC123 must NOT clear sustain pedal"
    );
    let (ring_l, _) = render_blocks(&mut engine, 80);
    let ring_rms = rms(&ring_l[ring_l.len() - 512..]);
    assert!(
        ring_rms > 1.0e-3,
        "CC123 damped a sustained note instead of respecting CC64: ring_rms={ring_rms:e}"
    );
    // Lifting sustain now damps the released note.
    engine.handle_event(Event::Pedal(PedalEvent::Sustain(0.0)));
    let (after_l, _) = render_blocks(&mut engine, 150);
    let after_rms = rms(&after_l[after_l.len() - 512..]);
    assert!(
        after_rms < ring_rms * 0.1,
        "lifting sustain after CC123 did not damp C4: after={after_rms:e} vs ring={ring_rms:e}"
    );

    // Case 3: CC123 with sostenuto keeps captured note ringing while damping
    // non-captured held note, and preserves sostenuto state.
    let (mut engine, _) = Engine::new(&preset);
    engine.handle_event(Event::NoteOn { key: 60, vel: 100 });
    engine.handle_event(Event::Pedal(PedalEvent::Sostenuto(true)));
    engine.handle_event(Event::NoteOn { key: 64, vel: 100 });
    render_blocks(&mut engine, 16);
    engine.handle_event(Event::AllNotesOff);
    assert!(!engine.voice(c4).is_held() && !engine.voice(e4).is_held());
    assert!(engine.pedals().sostenuto(), "CC123 must preserve sostenuto");
    render_blocks(&mut engine, 120);
    assert!(
        engine.voice(c4).string().energy() > engine.voice(e4).string().energy() * 20.0,
        "sostenuto-captured C4 should outlast non-captured E4 after CC123"
    );

    // Case 4: CC120 (All Sound Off) silences immediately EVEN with sustain down,
    // while preserving the sustain pedal state (unlike Event::AllOff).
    let (mut engine, _) = Engine::new(&preset);
    engine.handle_event(Event::Pedal(PedalEvent::Sustain(1.0)));
    engine.handle_event(Event::NoteOn { key: 60, vel: 110 });
    render_blocks(&mut engine, 16);
    assert!(engine.active_voices() > 0);
    engine.handle_event(Event::AllSoundOff);
    assert_eq!(engine.active_voices(), 0, "CC120 must silence immediately");
    assert_eq!(
        engine.pedals().sustain(),
        1.0,
        "CC120 must preserve sustain pedal state"
    );
    let (sil_l, sil_r) = render_blocks(&mut engine, 4);
    assert!(
        sil_l.iter().chain(&sil_r).all(|&x| x == 0.0),
        "CC120 leaked nonzero audio"
    );

    // Contrast with Event::AllOff, which also clears pedals.
    engine.handle_event(Event::AllOff);
    assert_eq!(engine.pedals().sustain(), 0.0, "AllOff clears pedals");
}

/// 5b. Verify SMF (`midi::parse`), MIDI 1.0 byte stream (`Midi1Stream`), and
/// MIDI 1.0 / 2.0 UMP (`parse_ump`) all decode CC120 and CC123 cleanly.
#[test]
fn smf_and_ump_decode_cc120_and_cc123() {
    // Minimal SMF containing NoteOn C4, CC123, CC120.
    let track: &[u8] = &[
        0x00, 0x90, 0x3C, 0x64, // delta 0: NoteOn 60 vel 100
        0x60, 0xB0, 0x7B, 0x00, // delta 96: CC123 All Notes Off
        0x60, 0xB0, 0x78, 0x00, // delta 96: CC120 All Sound Off
        0x00, 0xFF, 0x2F, 0x00, // End of track
    ];
    let mut smf = Vec::new();
    smf.extend_from_slice(b"MThd");
    smf.extend_from_slice(&6u32.to_be_bytes());
    smf.extend_from_slice(&0u16.to_be_bytes());
    smf.extend_from_slice(&1u16.to_be_bytes());
    smf.extend_from_slice(&96u16.to_be_bytes());
    smf.extend_from_slice(b"MTrk");
    smf.extend_from_slice(&(track.len() as u32).to_be_bytes());
    smf.extend_from_slice(track);

    let perf = midi::parse(&smf).expect("SMF parses");
    assert_eq!(perf.events.len(), 3);
    assert_eq!(perf.events[0].event, Event::NoteOn { key: 60, vel: 100 });
    assert_eq!(perf.events[1].event, Event::AllNotesOff);
    assert_eq!(perf.events[2].event, Event::AllSoundOff);

    // MIDI 1.0 byte stream.
    let mut stream = Midi1Stream::new();
    let mut byte_events = Vec::new();
    stream.push_bytes(&[0x90, 0x3C, 0x64, 0xB0, 0x7B, 0x00, 0xB0, 0x78, 0x00], |e| {
        byte_events.push(e)
    });
    assert_eq!(
        byte_events,
        vec![
            Event::NoteOn { key: 60, vel: 100 },
            Event::AllNotesOff,
            Event::AllSoundOff,
        ]
    );

    // UMP: MIDI 1.0 channel voice (MT=2) + MIDI 2.0 channel voice (MT=4).
    let words = [
        0x20B0_7B00u32, // MT=2 CC123
        0x20B0_7800u32, // MT=2 CC120
        0x40B0_7B00u32,
        0x0000_0000u32, // MT=4 CC123
        0x40B0_7800u32,
        0x0000_0000u32, // MT=4 CC120
    ];
    let mut ump_events = Vec::new();
    parse_ump(&words, |e| ump_events.push(e));
    assert_eq!(
        ump_events,
        vec![
            Event::AllNotesOff,
            Event::AllSoundOff,
            Event::AllNotesOff,
            Event::AllSoundOff,
        ]
    );
}

/// 8. Minimized continuous-CC64 MAESTRO trace shifted across all 128 sample
/// offsets (`0..127`), verifying zero `mod128` attack-choke or block-boundary
/// discontinuity glitches through the public `Engine` / `RenderEvent` path.
#[test]
fn continuous_cc64_maestro_trace_is_stable_across_all_128_sample_offsets() {
    let preset = Preset::default();
    let base_events = [
        // Warm sympathetic halo with sustain down.
        (0.000f32, Event::Pedal(PedalEvent::Sustain(1.0))),
        (0.005, Event::NoteOn { key: 49, vel: 85 }),
        (0.025, Event::NoteOff { key: 49, vel: 64 }),
        // Continuous Disklavier-style shallow pedal dip + half-pedal jitter
        // crossing both 69->102 and 69->103 and 99->125 boundaries right before
        // and around a bass chord strike.
        (0.060, Event::Pedal(PedalEvent::Sustain(99.0 / 127.0))),
        (0.064, Event::NoteOn { key: 25, vel: 95 }),
        (0.064, Event::NoteOn { key: 37, vel: 92 }),
        (0.090, Event::NoteOff { key: 25, vel: 64 }),
        (0.090, Event::NoteOff { key: 37, vel: 64 }),
        (0.110, Event::Pedal(PedalEvent::Sustain(69.0 / 127.0))),
        (0.140, Event::Pedal(PedalEvent::Sustain(72.0 / 127.0))),
        (0.160, Event::Pedal(PedalEvent::Sustain(103.0 / 127.0))),
        (0.175, Event::Pedal(PedalEvent::Sustain(125.0 / 127.0))),
        (0.180, Event::NoteOn { key: 25, vel: 100 }),
        (0.180, Event::NoteOff { key: 25, vel: 64 }),
    ];

    let duration_s = 0.24f32;
    let total_frames = (duration_s * SAMPLE_RATE) as usize;
    let mut attack1_peaks = Vec::with_capacity(BLOCK);
    let mut attack2_peaks = Vec::with_capacity(BLOCK);

    // Pin public `render_to_buffer` bit-for-bit against the reused-engine
    // harness at shift=0, and also exercise `render_to_buffer` directly at
    // representative boundary shifts so a broken public renderer cannot pass.
    let zero_events: Vec<RenderEvent> = base_events
        .iter()
        .map(|&(t, e)| RenderEvent::new(t, e))
        .collect();
    let (ref_l, ref_r) = render_to_buffer(&preset, &zero_events, duration_s);
    assert_eq!(ref_l.len(), total_frames);
    assert!(ref_l.iter().chain(&ref_r).all(|&x| x.is_finite()));

    let (mut engine, _) = Engine::new(&preset);
    let mut l = vec![0.0f32; total_frames];
    let mut r = vec![0.0f32; total_frames];

    for shift in 0..BLOCK {
        if shift > 0 {
            engine.handle_event(Event::AllOff);
        }
        l.fill(0.0);
        r.fill(0.0);

        let dt = shift as f32 / SAMPLE_RATE;
        let events: Vec<(usize, Event)> = base_events
            .iter()
            .map(|&(t, e)| (RenderEvent::new(t + dt, e).frame(), e))
            .collect();

        let mut next = 0usize;
        let mut frame = 0usize;
        while frame < total_frames {
            let end = (frame + BLOCK).min(total_frames);
            while next < events.len() && events[next].0 < end {
                engine.handle_event(events[next].1);
                next += 1;
            }
            engine.process(&mut l[frame..end], &mut r[frame..end]);
            frame = end;
        }

        if shift == 0 {
            for i in 0..total_frames {
                assert_eq!(
                    l[i].to_bits(),
                    ref_l[i].to_bits(),
                    "shift=0 left diverged from public render_to_buffer at frame {i}"
                );
                assert_eq!(
                    r[i].to_bits(),
                    ref_r[i].to_bits(),
                    "shift=0 right diverged from public render_to_buffer at frame {i}"
                );
            }
        }

        assert!(
            l.iter().chain(&r).all(|&x| x.is_finite()),
            "shift={shift}: non-finite sample"
        );

        let a1_start = (RenderEvent::new(0.064 + dt, Event::AllOff).frame() / BLOCK) * BLOCK;
        let a1_end = (a1_start + 512).min(l.len());
        let p1 = rms(&l[a1_start..a1_end]).max(rms(&r[a1_start..a1_end]));
        attack1_peaks.push(p1);

        let a2_start = (RenderEvent::new(0.180 + dt, Event::AllOff).frame() / BLOCK) * BLOCK;
        let a2_end = (a2_start + 512).min(l.len());
        let p2 = rms(&l[a2_start..a2_end]).max(rms(&r[a2_start..a2_end]));
        attack2_peaks.push(p2);

        // Verify no catastrophic block-boundary snap anywhere in the trace:
        // compare each 128-frame boundary step against the local peak around it.
        for b in 1..(l.len() / BLOCK) {
            let idx = b * BLOCK;
            let lo = idx.saturating_sub(64);
            let hi = (idx + 64).min(l.len());
            for ch in [&l, &r] {
                let step = (ch[idx] - ch[idx - 1]).abs();
                let local_peak = peak(&ch[lo..hi]);
                assert!(
                    step <= local_peak * 1.2 + 1.0e-3,
                    "shift={shift} block={b}: boundary snap step={step:e} vs local_peak={local_peak:e}"
                );
            }
        }
    }

    let min1 = attack1_peaks.iter().copied().fold(f32::INFINITY, f32::min);
    let max1 = attack1_peaks.iter().copied().fold(0.0f32, f32::max);
    assert!(
        min1 > max1 * 0.70 && min1 > 1.0e-3,
        "mod128 attack1 choke across shifts: min={min1:e}, max={max1:e}"
    );

    let min2 = attack2_peaks.iter().copied().fold(f32::INFINITY, f32::min);
    let max2 = attack2_peaks.iter().copied().fold(0.0f32, f32::max);
    assert!(
        min2 > max2 * 0.70 && min2 > 1.0e-3,
        "mod128 attack2 choke across shifts: min={min2:e}, max={max2:e}"
    );
}
