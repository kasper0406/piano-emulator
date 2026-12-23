//! The floating-point mode of a thread the host owns.
#![cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]

use piano_emulator_ffi::*;
use std::hint::black_box;

/// Whether this thread flushes denormal results, asked of the arithmetic.
fn flushes() -> bool {
    black_box(f32::MIN_POSITIVE) * black_box(0.5) == 0.0
}

/// What a host does that keeps its own floating-point mode: the power-on
/// default, denormals and all.
fn host_restores_its_mode() {
    // SAFETY: both values are the architecture's documented default.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("msr fpcr, {0}", in(reg) 0u64);
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("ldmxcsr [{0}]", in(reg) &0x1f80u32);
    }
}

fn event(kind: pe_event_kind, vel: u32) -> pe_event_t {
    pe_event_t {
        kind: kind as u32,
        key: 60,
        vel,
        value: 0.0,
    }
}

/// Every render flushes denormals, on a thread whose host puts its own mode
/// back between callbacks as much as on one that leaves ours alone. The
/// resampler's last few samples of a dying note are denormal when it does not.
#[test]
fn every_render_flushes_denormals_whatever_mode_the_host_calls_it_in() {
    let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
    unsafe {
        let engine = pe_create(44_100.0, 512);
        pe_event(engine, event(pe_event_kind::PE_EVENT_NOTE_ON, 100));
        let mut denormals = 0;
        for call in 0..300 {
            if call == 20 {
                pe_event(engine, event(pe_event_kind::PE_EVENT_NOTE_OFF, 64));
            }
            host_restores_its_mode();
            pe_render(engine, l.as_mut_ptr(), r.as_mut_ptr(), 512);
            denormals += l.iter().chain(&r).filter(|v| v.is_subnormal()).count();
        }
        assert!(
            l.iter().all(|&v| v == 0.0),
            "the note has not died away yet"
        );
        assert_eq!(denormals, 0, "denormal samples in the output");
        pe_destroy(engine);
    }
}

/// And the host gets its thread back as it was.
#[test]
fn the_hosts_floating_point_mode_survives_every_audio_thread_call() {
    let (mut l, mut r) = (vec![0.0f32; 512], vec![0.0f32; 512]);
    unsafe {
        let engine = pe_create(44_100.0, 512);
        host_restores_its_mode();
        pe_event(engine, event(pe_event_kind::PE_EVENT_NOTE_ON, 100));
        assert!(!flushes(), "pe_event left the mode changed");
        pe_render(engine, l.as_mut_ptr(), r.as_mut_ptr(), 512);
        assert!(!flushes(), "pe_render left the mode changed");
        pe_set_pedals_silent(engine, 1.0, 0.0, 0.0);
        assert!(!flushes(), "pe_set_pedals_silent left the mode changed");
        pe_destroy(engine);
    }
}
