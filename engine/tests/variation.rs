//! Comprehensive verification and acoustic invariant tests for deterministic
//! physical instrument variation (`Preset::varied` and CLI `--vary`/`--seed`).

use piano_emulator::open_plate::{OpenPlateRadiator, OPEN_PLATE_LEN};
use piano_emulator::preset::{
    DuplexMode, Preset, StrikeNoise, Variation, VariationError, VARIATION_VERSION,
};
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::soundboard::LIMIT_THRESHOLD;
use piano_emulator::types::{
    index_to_note, Event, PedalEvent, BLOCK, FIRST_UNDAMPED_KEY, LOWEST_KEY, NUM_KEYS, SAMPLE_RATE,
};
use rustfft::{num_complex::Complex64, FftPlanner};
use std::path::PathBuf;
use std::process::Command;

const BUILTIN_PRESETS: [&str; 7] = [
    "default.toml",
    "concert-grand-d.toml",
    "salamander-c5.toml",
    "upright-parlour.toml",
    "felt-intimate.toml",
    "vintage-honkytonk.toml",
    "bright-stage.toml",
];

fn presets_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets")
}

fn load_builtin(name: &str) -> Preset {
    Preset::load(&presets_dir().join(name)).unwrap_or_else(|e| panic!("{name} loads: {e}"))
}

#[test]
fn variation_amount_zero_is_bit_exact_and_invalid_args_fail() {
    for name in BUILTIN_PRESETS {
        let base = load_builtin(name);
        let varied = base
            .varied(Variation::new(0.0, 12345))
            .unwrap_or_else(|e| panic!("{name}: amount=0.0 failed: {e}"));
        assert_eq!(base, varied, "{name}: amount=0.0 must match base bit-for-bit");
        assert_eq!(
            base.to_toml(),
            varied.to_toml(),
            "{name}: amount=0.0 TOML diverged"
        );
    }

    let base = Preset::default();
    for bad_amount in [-0.001, -1.0, 1.001, 2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = base.varied(Variation::new(bad_amount, 1)).unwrap_err();
        assert!(
            matches!(err, VariationError::InvalidAmount(_)),
            "expected InvalidAmount for {bad_amount}, got {err:?}"
        );
    }

    for bad_version in [0, VARIATION_VERSION + 1, 99] {
        let err = base
            .varied(Variation {
                amount: 0.5,
                seed: 1,
                version: bad_version,
            })
            .unwrap_err();
        assert!(
            matches!(err, VariationError::UnsupportedVersion(v) if v == bad_version),
            "expected UnsupportedVersion({bad_version}), got {err:?}"
        );
    }

    let mut invalid_preset = Preset::default();
    invalid_preset.notes.sigma0[0] = -1.0;
    let err = invalid_preset.varied(Variation::new(0.0, 1)).unwrap_err();
    assert!(
        matches!(err, VariationError::InvalidPreset(_)),
        "expected InvalidPreset even for amount=0.0, got {err:?}"
    );
}

#[test]
fn variation_is_deterministic_and_toml_roundtrip_audio_bit_identical() {
    let base = load_builtin("concert-grand-d.toml");
    let v1 = base.varied(Variation::new(0.75, 42)).unwrap();
    let v2 = base.varied(Variation::new(0.75, 42)).unwrap();
    let v3 = base.varied(Variation::new(0.75, 43)).unwrap();
    assert_eq!(v1, v2, "same seed must be deterministic");
    // Verify physical parameters (not merely provenance text) diverge across seeds.
    assert_ne!(v1.notes.damper_sigma, v3.notes.damper_sigma);
    assert_ne!(v1.notes.sigma0, v3.notes.sigma0);
    assert_ne!(v1.notes.f0_hz, v3.notes.f0_hz);
    assert_ne!(v1.notes.hammer_stiffness, v3.notes.hammer_stiffness);
    assert_ne!(v1.soundboard.open_plate, v3.soundboard.open_plate);

    let reloaded = Preset::from_toml(&v1.to_toml()).expect("varied TOML parses");
    assert_eq!(v1, reloaded, "varied preset must round-trip through TOML bit-for-bit");

    let events = vec![
        RenderEvent::new(0.0, Event::Pedal(PedalEvent::Sustain(1.0))),
        RenderEvent::new(0.02, Event::NoteOn { key: 48, vel: 90 }),
        RenderEvent::new(0.10, Event::NoteOn { key: 60, vel: 96 }),
        RenderEvent::new(0.18, Event::NoteOn { key: 67, vel: 92 }),
        RenderEvent::new(0.35, Event::Pedal(PedalEvent::Sustain(0.0))),
        RenderEvent::new(0.40, Event::NoteOff { key: 48, vel: 64 }),
        RenderEvent::new(0.40, Event::NoteOff { key: 60, vel: 64 }),
        RenderEvent::new(0.40, Event::NoteOff { key: 67, vel: 64 }),
    ];
    let (l1, r1) = render_to_buffer(&v1, &events, 0.7);
    let (l2, r2) = render_to_buffer(&reloaded, &events, 0.7);
    assert_eq!(l1, l2, "left channel audio must be bit-identical after TOML round-trip");
    assert_eq!(r1, r2, "right channel audio must be bit-identical after TOML round-trip");
}

#[test]
fn named_streams_isolate_optional_sections_and_edge_cases_are_continuous() {
    // 1. Toggling optional sections (`open_plate`, `mics`, `noise.strike`) must not
    //    shift the random draws of unrelated physical axes.
    let base = Preset::default();
    let mut stripped = base.clone();
    stripped.soundboard.open_plate = None;
    stripped.soundboard.board_mix = 0.35;
    stripped.voicing.mics = None;
    stripped.noise.strike.level_db[0].db = -35.0;
    stripped.validate().expect("stripped preset valid");

    let va = base.varied(Variation::new(0.8, 77)).unwrap();
    let vb = stripped.varied(Variation::new(0.8, 77)).unwrap();
    assert_eq!(va.notes.damper_sigma, vb.notes.damper_sigma);
    assert_eq!(va.notes.sigma0, vb.notes.sigma0);
    assert_eq!(va.notes.f0_hz, vb.notes.f0_hz);
    assert_eq!(va.notes.hammer_stiffness, vb.notes.hammer_stiffness);
    assert_eq!(va.notes.detune_cents, vb.notes.detune_cents);
    assert_eq!(va.voicing.damper_weight, vb.voicing.damper_weight);

    // 2. High-f0 custom preset (21,000 Hz, inside 0.45 * 48 kHz = 21,600 Hz):
    //    tiny amount must not snap down to a lower arbitrary cap.
    let mut high_f0 = Preset::default();
    high_f0.notes.f0_hz[NUM_KEYS - 1] = 21_000.0;
    high_f0.notes.inharmonicity_b[NUM_KEYS - 1] = 0.0;
    high_f0.validate().expect("21 kHz fundamental validates");
    let v_hi = high_f0.varied(Variation::new(1.0e-6, 22)).unwrap();
    let hi_cents = 1200.0 * (v_hi.notes.f0_hz[NUM_KEYS - 1] / 21_000.0).log2();
    assert!(
        hi_cents.abs() <= 1.0e-4,
        "21 kHz top key jumped {hi_cents:.4} cents at amount=1e-6"
    );

    // 3. Legacy inert `horizontal_offset_hz = [27.5, 0, 0]` must remain valid
    //    even on seeds that attempt to pull A0 downward.
    let mut legacy_off = Preset::default();
    legacy_off.voicing.horizontal_offset_hz = vec![27.5, 0.0, 0.0];
    legacy_off.validate().expect("legacy offset validates");
    for seed in 1_u64..=20 {
        let v = legacy_off.varied(Variation::new(1.0, seed)).unwrap();
        assert!(v.notes.f0_hz[0] >= 27.5);
    }

    // 4. Continuity as amount -> 0+ across all shipped presets (including
    //    vintage-honkytonk's asymmetric unison layout) and a legacy 500 Hz shelf.
    for name in BUILTIN_PRESETS {
        let p = load_builtin(name);
        let tiny = p.varied(Variation::new(1.0e-6, 42)).unwrap();
        for (row_b, row_t) in p
            .voicing
            .unison_layout
            .iter()
            .zip(&tiny.voicing.unison_layout)
        {
            for (&db, &dt) in row_b.detune.iter().zip(&row_t.detune) {
                assert!(
                    (db - dt).abs() < 1.0e-5,
                    "{name}: unison_layout jumped {db} -> {dt} at amount=1e-6"
                );
            }
        }
    }
    let mut low_shelf = Preset::default();
    low_shelf.soundboard.open_plate = None;
    low_shelf.soundboard.board_mix = 0.35;
    low_shelf.soundboard.shelf_hz = 500.0;
    low_shelf.validate().unwrap();
    let tiny_shelf = low_shelf.varied(Variation::new(1.0e-6, 42)).unwrap();
    assert!(
        (tiny_shelf.soundboard.shelf_hz - 500.0).abs() < 1.0e-2,
        "legacy 500 Hz shelf jumped to {} at amount=1e-6",
        tiny_shelf.soundboard.shelf_hz
    );

    // 5. Explicit zero damper_weight anchor stays exact 0.0 under variation,
    //    and strictly ordered weights near MAX_DAMPER_WEIGHT never flatten.
    let mut zero_dw = Preset::default();
    zero_dw.voicing.damper_weight.last_mut().unwrap().weight = 0.0;
    zero_dw.validate().unwrap();
    let v_zdw = zero_dw.varied(Variation::new(1.0, 22)).unwrap();
    assert_eq!(v_zdw.voicing.damper_weight.last().unwrap().weight, 0.0);

    let mut top_dw = Preset::default();
    top_dw.voicing.damper_weight[0].weight = 100.0;
    top_dw.voicing.damper_weight[1].weight = 99.99;
    top_dw.validate().unwrap();
    let v_top = top_dw.varied(Variation::new(1.0, 1)).unwrap();
    assert!(
        v_top.voicing.damper_weight[1].weight < v_top.voicing.damper_weight[0].weight,
        "damper_weight near ceiling flattened: {:?}",
        v_top.voicing.damper_weight
    );

    // 6. Low-corner guard with tiny valid `spacing_m = 0.0001` must not panic
    //    and must stay continuous at `amount = 1e-6`.
    let mut tiny_sp = Preset::default();
    tiny_sp.soundboard.open_plate.as_mut().unwrap().stereo_corner_hz = 160.0;
    tiny_sp.voicing.mics.as_mut().unwrap().spacing_m = 0.0001;
    tiny_sp.validate().unwrap();
    let v_sp = tiny_sp.varied(Variation::new(1.0e-6, 1)).unwrap();
    assert!(
        (v_sp.voicing.mics.unwrap().spacing_m - 0.0001).abs() < 1.0e-7,
        "tiny spacing_m jumped: {}",
        v_sp.voicing.mics.unwrap().spacing_m
    );

    // 7. Continuity at `amount = 1e-6` / `1e-12` on valid boundary custom bases:
    //    non-monotone plate T60s (0.04/0.06), reflection_gain = 1.0, resonance_coupling = 0.05,
    //    single-string unison_layout[0].detune[0] = 0.5, and strike_position = 0.99999994.
    let mut edge = Preset::default();
    edge.soundboard.open_plate.as_mut().unwrap().t60_lf_s = 0.04;
    edge.soundboard.open_plate.as_mut().unwrap().t60_mid_s = 0.06;
    edge.hammer.reflection_gain = 1.0;
    edge.voicing.resonance_coupling = 0.05;
    edge.voicing.unison_layout[0].detune[0] = 0.5;
    let max_sp = f32::from_bits(1.0_f32.to_bits() - 1);
    edge.notes.strike_position[0] = max_sp;
    edge.validate().unwrap();
    let v_edge = edge.varied(Variation::new(1.0e-6, 1)).unwrap();
    assert!(
        (v_edge.soundboard.open_plate.unwrap().t60_mid_s - 0.06).abs() < 1.0e-4,
        "non-monotone plate t60_mid_s jumped: {}",
        v_edge.soundboard.open_plate.unwrap().t60_mid_s
    );
    assert!(
        (v_edge.hammer.reflection_gain - 1.0).abs() < 1.0e-4,
        "reflection_gain = 1.0 jumped: {}",
        v_edge.hammer.reflection_gain
    );
    assert!(
        (v_edge.voicing.resonance_coupling - 0.05).abs() < 1.0e-4,
        "resonance_coupling = 0.05 jumped: {}",
        v_edge.voicing.resonance_coupling
    );
    let v_tiny = edge.varied(Variation::new(1.0e-12, 1)).unwrap();
    assert_eq!(
        v_tiny.voicing.unison_layout[0].detune[0], 0.5,
        "unison_layout[0].detune[0] jumped at amount=1e-12"
    );
    assert!(
        (v_tiny.notes.strike_position[0] - max_sp).abs() <= 1.0e-6,
        "strike_position near 1.0 jumped: {} vs {max_sp}",
        v_tiny.notes.strike_position[0]
    );

    // 8. Duplex coupling ceiling computed AFTER final `excitation_scale`
    //    calibration so tight duplex presets always validate across seeds.
    let mut tight_duplex = Preset::default();
    tight_duplex.notes.duplex = vec![
        vec![DuplexMode {
            hz: 4_000.0,
            gain_db: 0.0,
            t60_s: 1.0,
        }];
        NUM_KEYS
    ];
    tight_duplex.voicing.resonance_coupling = 0.005051455;
    tight_duplex.validate().expect("tight duplex base valid");
    for seed in 1_u64..=20 {
        tight_duplex
            .varied(Variation::new(1.0, seed))
            .unwrap_or_else(|e| panic!("tight duplex seed={seed} failed: {e}"));
    }
}

/// Pins representative physical outputs of `VARIATION_VERSION == 1` on
/// `Preset::default()` (`amount = 0.5, seed = 42`) so any unintended drift in
/// the versioned deterministic mapping fails immediately.
#[test]
fn version_1_mapping_golden_fixture() {
    let v = Preset::default()
        .varied(Variation {
            amount: 0.5,
            seed: 42,
            version: 1,
        })
        .unwrap();
    let c4 = usize::from(60u8 - LOWEST_KEY);
    let op = v.soundboard.open_plate.as_ref().unwrap();
    let mics = v.voicing.mics.as_ref().unwrap();

    assert_eq!(v.notes.f0_hz[c4].to_bits(), 261.30338_f32.to_bits(), "f0_hz[C4] bits");
    assert_eq!(
        v.notes.damper_sigma[c4].to_bits(),
        11.8178425_f32.to_bits(),
        "damper_sigma[C4] bits"
    );
    assert_eq!(
        v.notes.sigma0[c4].to_bits(),
        0.56293666_f32.to_bits(),
        "sigma0[C4] bits"
    );
    assert_eq!(
        v.notes.hammer_stiffness[c4].to_bits(),
        16_835_084_000.0_f32.to_bits(),
        "hammer_stiffness[C4] bits"
    );
    assert_eq!(
        v.notes.detune_cents[c4].to_bits(),
        3.2136064_f32.to_bits(),
        "detune_cents[C4] bits"
    );
    assert_eq!(
        v.voicing.excitation_scale.to_bits(),
        0.3951732_f32.to_bits(),
        "excitation_scale bits"
    );
    assert_eq!(op.t60_lf_s.to_bits(), 0.09824201_f32.to_bits(), "open_plate.t60_lf_s bits");
    assert_eq!(op.lid_mix.to_bits(), 0.3337057_f32.to_bits(), "open_plate.lid_mix bits");
    assert_eq!(
        op.stereo_width.to_bits(),
        0.63770646_f32.to_bits(),
        "open_plate.stereo_width bits"
    );
    assert_eq!(op.upright_cabinet, 0.0, "default upright_cabinet stays 0.0");
    assert_eq!(mics.spacing_m.to_bits(), 0.31989762_f32.to_bits(), "mics.spacing_m bits");
    assert_eq!(mics.position_coloration, 0.0, "default position_coloration stays 0.0");
}

#[test]
fn cli_preset_and_render_vary_are_bit_identical() {
    let bin = env!("CARGO_BIN_EXE_piano-emulator");
    let tmp = std::env::temp_dir().join(format!(
        "piano_emulator_var_cli_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");

    let base_toml = presets_dir().join("default.toml");
    let preset_toml_a = tmp.join("varied_a.toml");
    let preset_toml_b = tmp.join("varied_b.toml");
    let wav_a = tmp.join("render_a.wav");
    let wav_b = tmp.join("render_b.wav");

    // 1. `preset --vary 0.65 --seed 12345` + `render --preset`
    let status = Command::new(bin)
        .args([
            "preset",
            preset_toml_a.to_str().unwrap(),
            "--preset",
            base_toml.to_str().unwrap(),
            "--vary",
            "0.65",
            "--seed",
            "12345",
        ])
        .status()
        .expect("run preset subcommand");
    assert!(status.success(), "preset --vary failed");

    let status = Command::new(bin)
        .args([
            "render",
            wav_a.to_str().unwrap(),
            "demo",
            "--duration",
            "0.4",
            "--preset",
            preset_toml_a.to_str().unwrap(),
        ])
        .status()
        .expect("run render from saved preset");
    assert!(status.success(), "render from saved preset failed");

    // 2. `render --vary 0.65 --seed 12345 --write-preset`
    let status = Command::new(bin)
        .args([
            "render",
            wav_b.to_str().unwrap(),
            "demo",
            "--duration",
            "0.4",
            "--preset",
            base_toml.to_str().unwrap(),
            "--vary",
            "0.65",
            "--seed",
            "12345",
            "--write-preset",
            preset_toml_b.to_str().unwrap(),
        ])
        .status()
        .expect("run render with --vary and --write-preset");
    assert!(status.success(), "render --vary failed");

    let toml_a = std::fs::read(&preset_toml_a).expect("read varied_a.toml");
    let toml_b = std::fs::read(&preset_toml_b).expect("read varied_b.toml");
    assert_eq!(toml_a, toml_b, "preset --vary TOML must match render --write-preset byte-for-byte");

    let bytes_a = std::fs::read(&wav_a).expect("read render_a.wav");
    let bytes_b = std::fs::read(&wav_b).expect("read render_b.wav");
    assert!(!bytes_a.is_empty());
    assert_eq!(
        bytes_a, bytes_b,
        "render --vary WAV must be byte-for-byte identical to preset --vary + render --preset"
    );

    // 3. Error paths: missing --seed when --vary > 0, --seed without --vary.
    let bad1 = Command::new(bin)
        .args(["preset", preset_toml_a.to_str().unwrap(), "--vary", "0.5"])
        .output()
        .expect("run unseeded vary");
    assert!(!bad1.status.success(), "--vary > 0 without --seed must fail");

    let bad2 = Command::new(bin)
        .args(["preset", preset_toml_a.to_str().unwrap(), "--seed", "42"])
        .output()
        .expect("run seed without vary");
    assert!(!bad2.status.success(), "--seed without --vary must fail");

    let _ = std::fs::remove_dir_all(&tmp);
}

/// 7 built-in presets x 50 seeds x 3 amounts (`0.25, 0.5, 1.0`) = 1,050 variants:
/// 100% pass `Preset::validate()`, canonical TOML round-trip, and structural physical invariants.
#[test]
fn all_seven_presets_50_seeds_three_amounts_validate_and_roundtrip() {
    let mut total_checked = 0usize;
    for name in BUILTIN_PRESETS {
        let base = load_builtin(name);
        let base_strike_silent = base.noise.strike == StrikeNoise::default();

        for amount in [0.25_f32, 0.5_f32, 1.0_f32] {
            for seed in 1_u64..=50 {
                let varied = base
                    .varied(Variation::new(amount, seed))
                    .unwrap_or_else(|e| panic!("{name} amount={amount} seed={seed}: {e}"));
                varied
                    .validate()
                    .unwrap_or_else(|e| panic!("{name} amount={amount} seed={seed}: validate: {e}"));
                assert!(
                    varied.inert_fields().is_empty(),
                    "{name} seed={seed}: varied preset introduced inert fields"
                );

                // Canonical TOML round-trip.
                let toml_text = varied.to_toml();
                let round_trip = Preset::from_toml(&toml_text).unwrap_or_else(|e| {
                    panic!("{name} amount={amount} seed={seed}: round-trip parse: {e}")
                });
                assert_eq!(
                    varied, round_trip,
                    "{name} amount={amount} seed={seed}: TOML round-trip mismatch"
                );

                // Undamped top treble preserved.
                for i in 0..NUM_KEYS {
                    let key = index_to_note(i);
                    if key >= FIRST_UNDAMPED_KEY {
                        assert_eq!(
                            varied.notes.damper_sigma[i], base.notes.damper_sigma[i],
                            "{name} seed={seed}: undamped treble key {key} damper_sigma moved"
                        );
                    }
                    // Single-string bass detune stays at 0 cents.
                    if varied.notes.unison[i] == 1 {
                        assert_eq!(
                            varied.notes.detune_cents[i], 0.0,
                            "{name} seed={seed}: single-string key {key} has non-zero detune"
                        );
                    }
                    // Pitch deviation bounded within +-12 cents of base preset.
                    let cents = 1200.0 * (varied.notes.f0_hz[i] / base.notes.f0_hz[i]).log2();
                    assert!(
                        cents.abs() <= 12.01 * amount,
                        "{name} amount={amount} seed={seed} key={key}: pitch shifted {cents:.2} c"
                    );
                }

                // Unison layout perturbation stays zero-mean relative to base.
                for (row_idx, (base_l, var_l)) in base
                    .voicing
                    .unison_layout
                    .iter()
                    .zip(&varied.voicing.unison_layout)
                    .enumerate()
                {
                    let share_sum: f32 = var_l.share.iter().sum();
                    if share_sum > 0.0 {
                        let delta_wmean: f32 = base_l
                            .detune
                            .iter()
                            .zip(&var_l.detune)
                            .zip(&var_l.share)
                            .map(|((&bd, &vd), &s)| (vd - bd) * s)
                            .sum::<f32>()
                            / share_sum;
                        assert!(
                            delta_wmean.abs() < 1.0e-5,
                            "{name} seed={seed} unison row {row_idx}: weighted detune delta mean {delta_wmean}"
                        );
                    }
                }

                // Damper weight adjacent ordering (HF roll-off) preserved.
                for (bw, vw) in base
                    .voicing
                    .damper_weight
                    .windows(2)
                    .zip(varied.voicing.damper_weight.windows(2))
                {
                    if bw[1].weight < bw[0].weight {
                        assert!(
                            vw[1].weight < vw[0].weight,
                            "{name} amount={amount} seed={seed}: damper_weight roll-off reversed ({} -> {} vs base {} -> {})",
                            vw[0].weight,
                            vw[1].weight,
                            bw[0].weight,
                            bw[1].weight
                        );
                    } else if bw[1].weight > bw[0].weight {
                        assert!(vw[1].weight > vw[0].weight);
                    }
                }

                // Open-plate monotonic T60 decay bounds.
                if let Some(op) = &varied.soundboard.open_plate {
                    assert!(
                        op.t60_lf_s >= op.t60_mid_s && op.t60_mid_s >= op.t60_hf_s,
                        "{name} seed={seed}: non-monotonic open_plate T60s: lf={} mid={} hf={}",
                        op.t60_lf_s,
                        op.t60_mid_s,
                        op.t60_hf_s
                    );
                }

                // Silent strike noise sentinel preserved.
                if base_strike_silent {
                    assert_eq!(
                        varied.noise.strike,
                        StrikeNoise::default(),
                        "{name} seed={seed}: silent strike noise was perturbed"
                    );
                }

                total_checked += 1;
            }
        }
    }
    assert_eq!(total_checked, 7 * 50 * 3);
}

#[test]
fn legacy_soundboard_without_open_plate_varies_cleanly() {
    let mut base = Preset::default();
    base.soundboard.open_plate = None;
    base.soundboard.board_mix = 0.35;
    base.validate().expect("legacy base valid");

    let ev = vec![
        RenderEvent::new(0.0, Event::NoteOn { key: 60, vel: 90 }),
        RenderEvent::new(0.3, Event::NoteOff { key: 60, vel: 64 }),
    ];
    for seed in 1_u64..=10 {
        let varied = base.varied(Variation::new(1.0, seed)).unwrap();
        assert!(varied.soundboard.open_plate.is_none());
        let (l, r) = render_to_buffer(&varied, &ev, 0.5);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let peak = l.iter().chain(&r).fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(peak > 0.01 && peak < LIMIT_THRESHOLD);
    }
}

/// Detector for isolated block-boundary clicks/steps (identical to `tests/preset.rs`).
fn find_boundary_snap(ch: &[f32]) -> Option<(usize, f32, f32)> {
    for b in 1..(ch.len() / BLOCK) {
        let idx = b * BLOCK;
        let lo = idx.saturating_sub(64);
        let hi = (idx + 64).min(ch.len());
        let step = (ch[idx] - ch[idx - 1]).abs();
        let mut neighbor_max = 0.0_f32;
        for k in (lo + 1)..hi {
            if k == idx || k == idx + 1 {
                continue;
            }
            neighbor_max = neighbor_max.max((ch[k] - ch[k - 1]).abs());
        }
        if step > neighbor_max * 3.0 + 1.0e-3 {
            return Some((b, step, neighbor_max));
        }
    }
    None
}

fn render_shifted(
    preset: &Preset,
    base: &[(f32, Event)],
    shift: usize,
    total_frames: usize,
) -> (Vec<f32>, Vec<f32>) {
    let (mut engine, _) = piano_emulator::Engine::new(preset);
    let mut l = vec![0.0_f32; total_frames];
    let mut r = vec![0.0_f32; total_frames];
    let dt = shift as f32 / SAMPLE_RATE;
    let events: Vec<(usize, Event)> = base
        .iter()
        .map(|&(t, e)| (RenderEvent::new(t + dt, e).frame(), e))
        .collect();
    let mut next = 0;
    let mut frame = 0;
    while frame < total_frames {
        let end = (frame + BLOCK).min(total_frames);
        while next < events.len() && events[next].0 < end {
            engine.handle_event(events[next].1);
            next += 1;
        }
        engine.process(&mut l[frame..end], &mut r[frame..end]);
        frame = end;
    }
    (l, r)
}

fn window_rms(l: &[f32], r: &[f32], t0_s: f32, t1_s: f32) -> f64 {
    let i0 = ((t0_s * SAMPLE_RATE) as usize).min(l.len());
    let i1 = ((t1_s * SAMPLE_RATE) as usize).min(l.len());
    let n = (i1.saturating_sub(i0)).max(1);
    let e: f64 = l[i0..i1]
        .iter()
        .zip(&r[i0..i1])
        .map(|(&a, &b)| {
            let m = 0.5 * (f64::from(a) + f64::from(b));
            m * m
        })
        .sum();
    (e / n as f64).sqrt()
}

/// Estimates extrapolated T60 (seconds) from RMS decay between two time windows.
fn decay_t60(l: &[f32], r: &[f32], w1: (f32, f32), w2: (f32, f32)) -> f64 {
    let r1 = window_rms(l, r, w1.0, w1.1).max(1.0e-12);
    let r2 = window_rms(l, r, w2.0, w2.1).max(1.0e-12);
    let dt = f64::from(0.5 * (w2.0 + w2.1) - 0.5 * (w1.0 + w1.1));
    let db_drop = 20.0 * (r1 / r2).log10();
    if db_drop <= 0.5 {
        return 60.0;
    }
    60.0 * dt / db_drop
}

/// The seeds the diversity spans are claimed over.
const SWEEP_SEEDS: [u64; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

/// Acoustic invariants of all 7 built-in presets at `amount = 1.0`, on a quarter
/// of the sweep's seeds.
#[test]
fn all_seven_presets_acoustic_invariants_at_full_amount() {
    acoustic_invariants_and_diversity(&SWEEP_SEEDS[..4]);
}

/// The whole sweep, 7 presets x 16 seeds, and the diversity across it: how far
/// the rendered spectra, widths and decays spread is a statement about the
/// population, and four seeds of it do not make it. Minutes of CPU.
#[test]
#[ignore = "slow: the whole seed sweep; run with `--ignored slow_`"]
fn slow_all_seven_presets_acoustic_invariants_and_diversity_at_full_amount() {
    acoustic_invariants_and_diversity(&SWEEP_SEEDS);
}

/// The part of the diversity that needs no render.
#[test]
fn the_sweeps_seeds_spread_the_unison_and_the_tuning() {
    let c4 = usize::from(60u8 - LOWEST_KEY);
    for name in BUILTIN_PRESETS {
        let base = load_builtin(name);
        let (mut detune, mut cents) = (Vec::new(), Vec::new());
        for seed in SWEEP_SEEDS {
            let notes = base.varied(Variation::new(1.0, seed)).unwrap().notes;
            detune.push(notes.detune_cents[c4]);
            cents.push(1200.0 * (notes.f0_hz[c4] / base.notes.f0_hz[c4]).log2());
        }
        let hi = |xs: &[f32]| xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lo = |xs: &[f32]| xs.iter().copied().fold(f32::INFINITY, f32::min);
        let (ratio, span) = (hi(&detune) / lo(&detune), hi(&cents) - lo(&cents));
        assert!(ratio >= 1.50, "{name}: unison detune ratio {ratio:.2}x < 1.50x");
        assert!(span >= 5.0, "{name}: C4 pitch spread {span:.2} c < 5.0 c");
    }
}

fn acoustic_invariants_and_diversity(seeds: &[u64]) {
    assert_eq!(OPEN_PLATE_LEN, 2048);

    // Multi-register test piece for RMS, spectral balance, stereo S/M, and bass r0.
    let piece: Vec<RenderEvent> = [
        RenderEvent::new(0.0, Event::Pedal(PedalEvent::Sustain(1.0))),
        RenderEvent::new(0.02, Event::NoteOn { key: 36, vel: 88 }),
        RenderEvent::new(0.02, Event::NoteOn { key: 48, vel: 84 }),
        RenderEvent::new(0.10, Event::NoteOn { key: 55, vel: 82 }),
        RenderEvent::new(0.18, Event::NoteOn { key: 60, vel: 86 }),
        RenderEvent::new(0.26, Event::NoteOn { key: 64, vel: 84 }),
        RenderEvent::new(0.34, Event::NoteOn { key: 67, vel: 86 }),
        RenderEvent::new(0.42, Event::NoteOn { key: 72, vel: 88 }),
        RenderEvent::new(0.50, Event::NoteOn { key: 79, vel: 90 }),
        RenderEvent::new(1.10, Event::Pedal(PedalEvent::Sustain(0.0))),
    ]
    .into_iter()
    .collect();

    // Ten-note velocity-127 fortissimo chord for headroom invariant.
    let ff_chord: Vec<RenderEvent> = [36u8, 43, 48, 52, 55, 60, 64, 67, 72, 76]
        .into_iter()
        .map(|key| RenderEvent::new(0.0, Event::NoteOn { key, vel: 127 }))
        .collect();

    // Pedal-up release probe (C4 struck at 0.0, released at 0.25 s).
    let release_probe = vec![
        RenderEvent::new(0.0, Event::NoteOn { key: 60, vel: 90 }),
        RenderEvent::new(0.25, Event::NoteOff { key: 60, vel: 64 }),
    ];

    // Pedal-down / held-key sustain probe (C4 held; strike at 0.0, measure decay over 0.20..1.50 s).
    let sustain_probe = vec![RenderEvent::new(0.0, Event::NoteOn { key: 60, vel: 90 })];

    // Onset probe (C4 at exact block 1).
    let onset_probe = vec![RenderEvent::new(
        BLOCK as f32 / SAMPLE_RATE,
        Event::NoteOn { key: 60, vel: 96 },
    )];

    // Continuous-CC64 sweep trace.
    let cc64_base = [
        (0.000_f32, Event::Pedal(PedalEvent::Sustain(1.0))),
        (0.005, Event::NoteOn { key: 49, vel: 85 }),
        (0.025, Event::NoteOff { key: 49, vel: 64 }),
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

    const N: usize = 4096;
    const HOP: usize = 2048;
    let hann: Vec<f64> = (0..N)
        .map(|i| 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / N as f64).cos()))
        .collect();

    let c4_idx = usize::from(60u8 - LOWEST_KEY);
    let cc64_frames = (0.24 * SAMPLE_RATE) as usize;

    struct RowResult {
        name: &'static str,
        line: String,
        rel_ratio: f64,
        sus_ratio: f64,
        hi_span: f64,
        sm_span: f64,
        det_ratio: f64,
        pit_span: f64,
    }

    let rows: Vec<RowResult> = std::thread::scope(|scope| {
        let handles: Vec<_> = BUILTIN_PRESETS
            .iter()
            .map(|&name| {
                let piece = &piece;
                let ff_chord = &ff_chord;
                let release_probe = &release_probe;
                let sustain_probe = &sustain_probe;
                let onset_probe = &onset_probe;
                let cc64_base = &cc64_base;
                let hann = &hann;
                scope.spawn(move || {
                    let fft = FftPlanner::<f64>::new().plan_fft_forward(N);
                    let analyze_piece_local = |preset: &Preset| -> (f64, f64, f64, f64, f64) {
                        let (l, r) = render_to_buffer(preset, piece, 1.4);
                        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
                        let mut m_e = 0.0_f64;
                        let mut s_e = 0.0_f64;
                        for (&lv, &rv) in l.iter().zip(&r) {
                            let m = 0.5 * (f64::from(lv) + f64::from(rv));
                            let s = 0.5 * (f64::from(lv) - f64::from(rv));
                            m_e += m * m;
                            s_e += s * s;
                        }
                        let rms = (m_e / l.len() as f64).sqrt();
                        let sm_db = 10.0 * (s_e / m_e.max(1.0e-30)).log10();

                        let (mut bass_ll, mut bass_rr, mut bass_lr) = (0.0_f64, 0.0_f64, 0.0_f64);
                        let (mut mid_e, mut hi_e) = (0.0_f64, 0.0_f64);
                        let (mut cent_num, mut cent_den) = (0.0_f64, 0.0_f64);
                        let mut buf_l = vec![Complex64::new(0.0, 0.0); N];
                        let mut buf_r = vec![Complex64::new(0.0, 0.0); N];
                        let mut start = 0;
                        while start + N <= l.len() {
                            for i in 0..N {
                                buf_l[i] = Complex64::new(f64::from(l[start + i]) * hann[i], 0.0);
                                buf_r[i] = Complex64::new(f64::from(r[start + i]) * hann[i], 0.0);
                            }
                            fft.process(&mut buf_l);
                            fft.process(&mut buf_r);
                            for k in 1..N / 2 {
                                let f = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
                                let pl = buf_l[k].norm_sqr();
                                let pr = buf_r[k].norm_sqr();
                                let p = 0.5 * (pl + pr);
                                if (63.0..125.0).contains(&f) {
                                    bass_ll += pl;
                                    bass_rr += pr;
                                    bass_lr += (buf_l[k] * buf_r[k].conj()).re;
                                }
                                if (250.0..1000.0).contains(&f) {
                                    mid_e += p;
                                }
                                if (1000.0..4000.0).contains(&f) {
                                    hi_e += p;
                                }
                                if (60.0..8000.0).contains(&f) {
                                    cent_num += f * p;
                                    cent_den += p;
                                }
                            }
                            start += HOP;
                        }
                        let bass_r0 = bass_lr / (bass_ll * bass_rr).sqrt().max(1.0e-30);
                        let hi_rel_db = 10.0 * (hi_e / mid_e.max(1.0e-30)).log10();
                        let centroid_hz = cent_num / cent_den.max(1.0e-30);
                        (rms, sm_db, bass_r0, hi_rel_db, centroid_hz)
                    };

                    let base = load_builtin(name);
                    let (base_rms, _, base_r0, _, _) = analyze_piece_local(&base);
                    assert!(base_r0 >= 0.95, "{name}: base bass r0={base_r0:.4} < 0.95");

                    let mut base_dry = base.clone();
                    base_dry.soundboard.board_mix = 0.0;
                    let (bdl, bdr) = render_to_buffer(&base_dry, onset_probe, 0.02);
                    let base_onset = bdl
                        .iter()
                        .zip(&bdr)
                        .position(|(a, b)| (0.5 * (a + b)).abs() > 0.0)
                        .expect("base dry onset");

                    let (bfl, bfr) = render_to_buffer(&base, ff_chord, 0.5);
                    let base_ff_peak = bfl.iter().chain(&bfr).fold(0.0_f32, |m, &v| m.max(v.abs()));
                    // Headroom contract: presets whose unvaried base sits below the
                    // safety limiter stay strictly below `LIMIT_THRESHOLD`; presets
                    // whose unvaried base already touches the soft limiter never
                    // exceed their base FF10 peak.
                    let ff_ceiling = if base_ff_peak < LIMIT_THRESHOLD {
                        LIMIT_THRESHOLD
                    } else {
                        base_ff_peak
                    };

                    let mut rel_t60s = Vec::new();
                    let mut sust_t60s = Vec::new();
                    let mut hi_dbs = Vec::new();
                    let mut centroids = Vec::new();
                    let mut sm_dbs = Vec::new();
                    let mut detunes = Vec::new();
                    let mut pitches = Vec::new();
                    let mut max_rms_delta_db = 0.0_f64;
                    let mut max_ff_peak = 0.0_f32;
                    let mut min_bass_r0 = 1.0_f64;
                    let mut max_onset_shift = 0usize;
                    let mut cc64_bursts = 0usize;

                    let side_zero = [0.0_f32; BLOCK];
                    let total_ir_blocks = (OPEN_PLATE_LEN / BLOCK) + 4;

                    for (seed_idx, &seed) in seeds.iter().enumerate() {
                        let varied = base.varied(Variation::new(1.0, seed)).unwrap();

                        // 1a. Open-plate radiator sample-0 zero-latency onset + 2048-sample horizon
                        //     exercising the varied preset's actual virtual mic configuration.
                        if let Some(op) = &varied.soundboard.open_plate {
                            let mut rad =
                                OpenPlateRadiator::with_mics(op, varied.voicing.mics.as_ref());
                            let mut ir_l = Vec::with_capacity(total_ir_blocks * BLOCK);
                            let mut ir_r = Vec::with_capacity(total_ir_blocks * BLOCK);
                            let (mut ol, mut or_) = ([0.0_f32; BLOCK], [0.0_f32; BLOCK]);
                            for b in 0..total_ir_blocks {
                                let mut mid = [0.0_f32; BLOCK];
                                if b == 0 {
                                    mid[0] = 1.0;
                                }
                                rad.process(&mid, &side_zero, &mut ol, &mut or_);
                                ir_l.extend_from_slice(&ol);
                                ir_r.extend_from_slice(&or_);
                            }
                            let prompt_m = 0.5 * (ir_l[0] + ir_r[0]);
                            let prompt_s = 0.5 * (ir_l[0] - ir_r[0]);
                            assert!(
                                prompt_m.abs() > 1.0e-3 && prompt_s.abs() < 1.0e-5,
                                "{name} seed={seed}: open_plate prompt_m={prompt_m:e} prompt_s={prompt_s:e}"
                            );
                            let total_e: f64 = ir_l
                                .iter()
                                .zip(&ir_r)
                                .map(|(&l, &r)| 0.5 * (f64::from(l).powi(2) + f64::from(r).powi(2)))
                                .sum();
                            let post_e: f64 = ir_l[OPEN_PLATE_LEN..]
                                .iter()
                                .zip(&ir_r[OPEN_PLATE_LEN..])
                                .map(|(&l, &r)| 0.5 * (f64::from(l).powi(2) + f64::from(r).powi(2)))
                                .sum();
                            assert!(
                                post_e / total_e < 1.0e-10,
                                "{name} seed={seed}: open_plate post-2048 energy {:.3e} >= 1e-10",
                                post_e / total_e
                            );
                        }

                        // 1b. Full-engine 0-sample onset invariance vs base + wet-vs-dry arrival.
                        let (vl, vr) = render_to_buffer(&varied, onset_probe, 0.02);
                        assert!(
                            vl[..BLOCK].iter().chain(&vr[..BLOCK]).all(|&v| v == 0.0),
                            "{name} seed={seed}: pre-onset energy before note-on block"
                        );
                        let mut dry = varied.clone();
                        dry.soundboard.board_mix = 0.0;
                        let (dl, dr) = render_to_buffer(&dry, onset_probe, 0.02);
                        let var_onset = dl
                            .iter()
                            .zip(&dr)
                            .position(|(a, b)| (0.5 * (a + b)).abs() > 0.0)
                            .expect("varied dry onset");
                        let shift = var_onset.abs_diff(base_onset);
                        max_onset_shift = max_onset_shift.max(shift);
                        assert_eq!(
                            var_onset, base_onset,
                            "{name} seed={seed}: dry onset shifted {var_onset} vs base {base_onset}"
                        );
                        let dry_onset = dl
                            .iter()
                            .zip(&dr)
                            .position(|(a, b)| (0.5 * (a + b)).abs() > 1.0e-6)
                            .expect("dry audible onset");
                        let dry_at = (0.5 * (dl[dry_onset] + dr[dry_onset])).abs();
                        let wet_at = (0.5 * (vl[dry_onset] + vr[dry_onset])).abs();
                        assert!(
                            dry_onset >= BLOCK && wet_at >= dry_at * 0.01,
                            "{name} seed={seed}: wet onset missed dry onset at sample {dry_onset} (wet={wet_at:e}, dry={dry_at:e})"
                        );

                        // 2. Continuous-CC64 zero block-boundary snaps across all seeds & representative shifts.
                        let _ = seed_idx;
                        for &mod_shift in &[0usize, 63, 127] {
                            let (cl, cr) = render_shifted(&varied, cc64_base, mod_shift, cc64_frames);
                            assert!(cl.iter().chain(&cr).all(|v| v.is_finite()));
                            if find_boundary_snap(&cl).is_some() || find_boundary_snap(&cr).is_some() {
                                cc64_bursts += 1;
                            }
                        }
                        assert_eq!(cc64_bursts, 0, "{name} seed={seed}: CC64 boundary burst");

                        // 3. FF10 peak headroom.
                        let (fl, fr) = render_to_buffer(&varied, ff_chord, 0.5);
                        assert!(fl.iter().chain(&fr).all(|v| v.is_finite()));
                        let ff_peak = fl.iter().chain(&fr).fold(0.0_f32, |m, &v| m.max(v.abs()));
                        max_ff_peak = max_ff_peak.max(ff_peak);
                        assert!(
                            ff_peak < ff_ceiling,
                            "{name} seed={seed}: FF10 peak {ff_peak:.4} exceeded ceiling {ff_ceiling:.4} (base={base_ff_peak:.4})"
                        );

                        // 4. Multi-register piece: active RMS, bass r0, spectral balance, stereo S/M.
                        let (rms, sm_db, bass_r0, hi_rel_db, centroid_hz) = analyze_piece_local(&varied);
                        let rms_delta_db = 20.0 * (rms / base_rms.max(1.0e-12)).log10();
                        max_rms_delta_db = max_rms_delta_db.max(rms_delta_db.abs());
                        assert!(
                            rms_delta_db.abs() <= 3.0,
                            "{name} seed={seed}: active RMS delta {rms_delta_db:+.2} dB exceeded +-3.0 dB"
                        );
                        min_bass_r0 = min_bass_r0.min(bass_r0);
                        assert!(
                            bass_r0 >= 0.95,
                            "{name} seed={seed}: bass 63-125 Hz correlation r0={bass_r0:.4} < 0.95"
                        );

                        // 5. Pedal-up release T60 vs pedal-down sustain T60.
                        let (rl, rr) = render_to_buffer(&varied, release_probe, 0.85);
                        let rel_t60 = decay_t60(&rl, &rr, (0.28, 0.36), (0.50, 0.62));
                        let (sl, sr) = render_to_buffer(&varied, sustain_probe, 1.8);
                        let sust_t60 = decay_t60(&sl, &sr, (0.20, 0.45), (1.10, 1.50));
                        assert!(
                            sust_t60 > rel_t60 * 1.8,
                            "{name} seed={seed}: pedal-down sustain T60 ({sust_t60:.2} s) not clearly longer than pedal-up release T60 ({rel_t60:.2} s)"
                        );

                        rel_t60s.push(rel_t60);
                        sust_t60s.push(sust_t60);
                        hi_dbs.push(hi_rel_db);
                        centroids.push(centroid_hz);
                        sm_dbs.push(sm_db);
                        detunes.push(f64::from(varied.notes.detune_cents[c4_idx]));
                        pitches.push(
                            1200.0 * f64::from(varied.notes.f0_hz[c4_idx] / base.notes.f0_hz[c4_idx]).log2(),
                        );
                    }

                    let span = |xs: &[f64]| -> (f64, f64) {
                        let lo = xs.iter().copied().fold(f64::INFINITY, f64::min);
                        let hi = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        (lo, hi)
                    };
                    let (rel_lo, rel_hi) = span(&rel_t60s);
                    let (sus_lo, sus_hi) = span(&sust_t60s);
                    let (hi_lo, hi_hi) = span(&hi_dbs);
                    let (c_lo, c_hi) = span(&centroids);
                    let (sm_lo, sm_hi) = span(&sm_dbs);
                    let (det_lo, det_hi) = span(&detunes);
                    let (pit_lo, pit_hi) = span(&pitches);

                    RowResult {
                        name,
                        line: format!(
                            "| {name:<22} | {rel_lo:.2}..{rel_hi:.2} | {sus_lo:.2}..{sus_hi:.2} | {hi_lo:+.2}..{hi_hi:+.2} | {c_lo:.0}..{c_hi:.0} | {sm_lo:+.2}..{sm_hi:+.2} | {det_lo:.2}..{det_hi:.2} | {pit_lo:+.1}..{pit_hi:+.1} | {max_rms_delta_db:.2} dB | {base_ff_peak:.4} | {max_ff_peak:.4} | {min_bass_r0:.4} | {max_onset_shift} | {cc64_bursts} |"
                        ),
                        rel_ratio: rel_hi / rel_lo.max(1e-6),
                        sus_ratio: sus_hi / sus_lo.max(1e-6),
                        hi_span: hi_hi - hi_lo,
                        sm_span: sm_hi - sm_lo,
                        det_ratio: det_hi / det_lo.max(1e-6),
                        pit_span: pit_hi - pit_lo,
                    }
                })
            })
            .collect();

        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    println!(
        "\n| Preset | Rel T60 (s) | Sust T60 (s) | 1-4kHz (dB) | Centroid (Hz) | S/M (dB) | Detune C4 (c) | Pitch C4 (c) | Max |RMS dB| | Base FF10 | Max Var FF10 | Min Bass r0 | Onset | CC64 |"
    );
    println!(
        "|--------|-------------|--------------|-------------|---------------|----------|---------------|--------------|-------------|-----------|--------------|-------------|-------|------|"
    );
    for row in &rows {
        println!("{}", row.line);
    }

    if seeds != SWEEP_SEEDS {
        return;
    }
    for row in &rows {
        assert!(
            row.rel_ratio >= 1.50,
            "{}: pedal-up release T60 ratio {:.2}x < 1.50x",
            row.name,
            row.rel_ratio
        );
        assert!(
            row.sus_ratio >= 1.20,
            "{}: pedal-down sustain T60 ratio {:.2}x < 1.20x",
            row.name,
            row.sus_ratio
        );
        assert!(
            row.hi_span >= 2.0,
            "{}: 1-4 kHz spectral spread {:.2} dB < 2.0 dB",
            row.name,
            row.hi_span
        );
        assert!(
            row.sm_span >= 2.0,
            "{}: stereo S/M spread {:.2} dB < 2.0 dB",
            row.name,
            row.sm_span
        );
        assert!(
            row.det_ratio >= 1.50,
            "{}: unison detune ratio {:.2}x < 1.50x",
            row.name,
            row.det_ratio
        );
        assert!(
            row.pit_span >= 5.0,
            "{}: C4 pitch spread {:.2} c < 5.0 c",
            row.name,
            row.pit_span
        );
    }
}

/// Regression tests for review counterexamples:
/// - `default.toml` seed 25 (plus seeds 1..=50) stays strictly under `LIMIT_THRESHOLD` on FF10;
/// - `concert-grand-d.toml` seed 100 stays within `+-3.0 dB` active RMS of base;
/// - custom `stereo_corner_hz = 160 Hz` base (which starts coherent at `r0 >= 0.95`) stays `r0 >= 0.95` across seeds.
///
/// The headroom is read on the seeds a review named and the two loudest of the
/// first hundred on each preset.
#[test]
fn acoustic_regressions_headroom_rms_and_low_corner_coherence() {
    headroom_rms_and_low_corner_coherence(&[6, 13, 25, 31, 48, 63, 64, 76, 81, 100]);
}

/// The same with the headroom checked on 100 seeds.
#[test]
#[ignore = "slow: the whole seed sweep; run with `--ignored slow_`"]
fn slow_acoustic_regressions_headroom_rms_and_low_corner_coherence() {
    headroom_rms_and_low_corner_coherence(&(1..=100).collect::<Vec<_>>());
}

fn headroom_rms_and_low_corner_coherence(headroom_seeds: &[u64]) {
    let ff_chord: Vec<RenderEvent> = [36u8, 43, 48, 52, 55, 60, 64, 67, 72, 76]
        .into_iter()
        .map(|key| RenderEvent::new(0.0, Event::NoteOn { key, vel: 127 }))
        .collect();

    let piece: Vec<RenderEvent> = [
        RenderEvent::new(0.0, Event::Pedal(PedalEvent::Sustain(1.0))),
        RenderEvent::new(0.02, Event::NoteOn { key: 36, vel: 88 }),
        RenderEvent::new(0.02, Event::NoteOn { key: 48, vel: 84 }),
        RenderEvent::new(0.10, Event::NoteOn { key: 55, vel: 82 }),
        RenderEvent::new(0.18, Event::NoteOn { key: 60, vel: 86 }),
        RenderEvent::new(0.26, Event::NoteOn { key: 64, vel: 84 }),
        RenderEvent::new(0.34, Event::NoteOn { key: 67, vel: 86 }),
        RenderEvent::new(0.42, Event::NoteOn { key: 72, vel: 88 }),
        RenderEvent::new(0.50, Event::NoteOn { key: 79, vel: 90 }),
        RenderEvent::new(1.10, Event::Pedal(PedalEvent::Sustain(0.0))),
    ]
    .into_iter()
    .collect();

    // 1. default.toml FF10 headroom across `headroom_seeds` at full amount
    //    plus intermediate strength `amount = 0.25` (incl. seed 48).
    let default_base = load_builtin("default.toml");
    let mut worst_default_ff_full = 0.0_f32;
    for &seed in headroom_seeds {
        let varied = default_base.varied(Variation::new(1.0, seed)).unwrap();
        let (l, r) = render_to_buffer(&varied, &ff_chord, 0.5);
        let peak = l.iter().chain(&r).fold(0.0_f32, |m, &v| m.max(v.abs()));
        worst_default_ff_full = worst_default_ff_full.max(peak);
        assert!(
            peak < LIMIT_THRESHOLD,
            "default.toml amount=1.0 seed={seed}: FF10 peak {peak:.5} >= {LIMIT_THRESHOLD:.5}"
        );
    }
    let mut worst_default_ff_qtr = 0.0_f32;
    for &seed in &[1_u64, 6, 12, 25, 31, 42, 48, 59, 76, 100] {
        let varied = default_base.varied(Variation::new(0.25, seed)).unwrap();
        let (l, r) = render_to_buffer(&varied, &ff_chord, 0.5);
        let peak = l.iter().chain(&r).fold(0.0_f32, |m, &v| m.max(v.abs()));
        worst_default_ff_qtr = worst_default_ff_qtr.max(peak);
        assert!(
            peak < LIMIT_THRESHOLD,
            "default.toml amount=0.25 seed={seed}: FF10 peak {peak:.5} >= {LIMIT_THRESHOLD:.5}"
        );
    }
    println!(
        "default.toml FF10 max peak: amount=1.0 ({} seeds) {worst_default_ff_full:.5}, amount=0.25 {worst_default_ff_qtr:.5} (< {LIMIT_THRESHOLD:.5})",
        headroom_seeds.len()
    );

    // Hot-base headroom preservation: `salamander-c5.toml` (unvaried base FF10 ~0.9847)
    // stays strictly below its own base peak across full and intermediate amounts.
    let sal_base = load_builtin("salamander-c5.toml");
    let (sbl, sbr) = render_to_buffer(&sal_base, &ff_chord, 0.5);
    let sal_base_ff = sbl.iter().chain(&sbr).fold(0.0_f32, |m, &v| m.max(v.abs()));
    for &(amount, seed) in &[(1.0_f32, 25_u64), (0.25_f32, 1_u64)] {
        let varied = sal_base.varied(Variation::new(amount, seed)).unwrap();
        let (l, r) = render_to_buffer(&varied, &ff_chord, 0.5);
        let peak = l.iter().chain(&r).fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(
            peak < sal_base_ff,
            "salamander-c5.toml amount={amount} seed={seed}: FF10 peak {peak:.5} >= base {sal_base_ff:.5}"
        );
    }

    // 2. concert-grand-d.toml seed 100 (plus seeds 17..=40) active RMS within +-3.0 dB.
    let cg_base = load_builtin("concert-grand-d.toml");
    let piece_rms = |p: &Preset| -> f64 {
        let (l, r) = render_to_buffer(p, &piece, 1.4);
        let e: f64 = l
            .iter()
            .zip(&r)
            .map(|(&a, &b)| {
                let m = 0.5 * (f64::from(a) + f64::from(b));
                m * m
            })
            .sum();
        (e / l.len() as f64).sqrt()
    };
    let cg_base_rms = piece_rms(&cg_base);
    for &seed in &[25_u64, 50, 75, 100, 123, 200] {
        let varied = cg_base.varied(Variation::new(1.0, seed)).unwrap();
        let rms = piece_rms(&varied);
        let delta_db = 20.0 * (rms / cg_base_rms.max(1.0e-12)).log10();
        println!("concert-grand-d.toml seed={seed}: RMS delta {delta_db:+.2} dB");
        assert!(
            delta_db.abs() <= 3.0,
            "concert-grand-d.toml seed={seed}: RMS delta {delta_db:+.2} dB exceeded +-3.0 dB"
        );
    }

    // 3. Bass-coherent base near threshold (`stereo_corner_hz = 160 Hz`): stays >= 0.95.
    const N: usize = 4096;
    const HOP: usize = 2048;
    let hann: Vec<f64> = (0..N)
        .map(|i| 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / N as f64).cos()))
        .collect();
    let fft = FftPlanner::<f64>::new().plan_fft_forward(N);
    let bass_r0 = |p: &Preset| -> f64 {
        let (l, r) = render_to_buffer(p, &piece, 1.4);
        let (mut ll, mut rr, mut lr) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut bl = vec![Complex64::new(0.0, 0.0); N];
        let mut br = vec![Complex64::new(0.0, 0.0); N];
        let mut start = 0;
        while start + N <= l.len() {
            for i in 0..N {
                bl[i] = Complex64::new(f64::from(l[start + i]) * hann[i], 0.0);
                br[i] = Complex64::new(f64::from(r[start + i]) * hann[i], 0.0);
            }
            fft.process(&mut bl);
            fft.process(&mut br);
            for k in 1..N / 2 {
                let f = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
                if (63.0..125.0).contains(&f) {
                    ll += bl[k].norm_sqr();
                    rr += br[k].norm_sqr();
                    lr += (bl[k] * br[k].conj()).re;
                }
            }
            start += HOP;
        }
        lr / (ll * rr).sqrt().max(1.0e-30)
    };

    for &corner in &[160.0_f32, 157.1_f32] {
        let mut low_corner = Preset::default();
        low_corner.soundboard.open_plate.as_mut().unwrap().stereo_corner_hz = corner;
        low_corner.validate().unwrap();
        let base_r0 = bass_r0(&low_corner);
        assert!(base_r0 >= 0.95, "{corner} Hz base r0={base_r0:.4}");
        for &seed in &[1_u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 59] {
            let varied = low_corner.varied(Variation::new(1.0, seed)).unwrap();
            let r0 = bass_r0(&varied);
            assert!(
                r0 >= 0.95,
                "{corner} Hz base seed={seed}: bass r0 dropped to {r0:.4} (base={base_r0:.4})"
            );
        }
    }

    // 4. Upright cabinet + mic coloration presets stay strictly below LIMIT_THRESHOLD
    //    on FF10 across `headroom_seeds` at full amount and intermediate amount=0.25, and
    //    converge continuously (both controls and synthesized FIR kernels) as amount -> 0+.
    for name in ["upright-parlour.toml", "vintage-honkytonk.toml"] {
        let base = load_builtin(name);
        let (bl, br) = render_to_buffer(&base, &ff_chord, 0.5);
        let base_ff = bl.iter().chain(&br).fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(
            base_ff < LIMIT_THRESHOLD,
            "{name} unvaried base FF10 peak {base_ff:.5} >= {LIMIT_THRESHOLD:.5}"
        );
        let mut worst_full = 0.0_f32;
        for &seed in headroom_seeds {
            let varied = base.varied(Variation::new(1.0, seed)).unwrap();
            let (l, r) = render_to_buffer(&varied, &ff_chord, 0.5);
            let peak = l.iter().chain(&r).fold(0.0_f32, |m, &v| m.max(v.abs()));
            worst_full = worst_full.max(peak);
            assert!(
                peak < LIMIT_THRESHOLD,
                "{name} amount=1.0 seed={seed}: FF10 peak {peak:.5} >= {LIMIT_THRESHOLD:.5}"
            );
        }
        for &seed in &[1_u64, 6, 12, 25, 31, 42, 48, 59, 76, 100] {
            let varied = base.varied(Variation::new(0.25, seed)).unwrap();
            let (l, r) = render_to_buffer(&varied, &ff_chord, 0.5);
            let peak = l.iter().chain(&r).fold(0.0_f32, |m, &v| m.max(v.abs()));
            assert!(
                peak < LIMIT_THRESHOLD,
                "{name} amount=0.25 seed={seed}: FF10 peak {peak:.5} >= {LIMIT_THRESHOLD:.5}"
            );
        }
        println!(
            "{name} FF10 peak: base {base_ff:.5}, amount=1.0 ({} seeds) max {worst_full:.5} (< {LIMIT_THRESHOLD:.5})",
            headroom_seeds.len()
        );
    }

    // Kernel & control continuity across amounts `[0, 1e-6, 1e-4, 0.25, 1.0]` on
    // both neutral (`default.toml`) and active upright (`upright-parlour.toml`,
    // `vintage-honkytonk.toml` with `upright_cabinet == 1.0`) bases.
    for name in ["default.toml", "upright-parlour.toml", "vintage-honkytonk.toml"] {
        let base = load_builtin(name);
        let base_op = base.soundboard.open_plate.as_ref().unwrap();
        let (bh, bd) = piano_emulator::open_plate::synthesize_kernels_with_mics(
            base_op,
            base.voicing.mics.as_ref(),
        );
        let mut prev_dist = 0.0_f64;
        for &amount in &[0.0_f32, 1.0e-6, 1.0e-4, 0.25, 1.0] {
            let v = base.varied(Variation::new(amount, 42)).unwrap();
            let v_op = v.soundboard.open_plate.as_ref().unwrap();
            let v_m = v.voicing.mics.as_ref().unwrap();
            let b_m = base.voicing.mics.as_ref().unwrap();
            let (vh, vd) = piano_emulator::open_plate::synthesize_kernels_with_mics(
                v_op,
                v.voicing.mics.as_ref(),
            );
            let k_dist = bh
                .iter()
                .zip(&vh)
                .chain(bd.iter().zip(&vd))
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                .sqrt();
            if amount == 0.0 {
                assert_eq!(k_dist, 0.0);
            } else if amount <= 1.0e-6 {
                assert!(
                    (v_op.upright_cabinet - base_op.upright_cabinet).abs() < 1.0e-5
                        && (v_m.position_coloration - b_m.position_coloration).abs() < 1.0e-5
                        && k_dist < 1.0e-4,
                    "{name} amount={amount}: discontinuity detected (k_dist={k_dist:e})"
                );
            } else if amount <= 1.0e-4 {
                assert!(
                    k_dist < 5.0e-3 && k_dist >= prev_dist,
                    "{name} amount={amount}: unexpected kernel jump (k_dist={k_dist:e}, prev={prev_dist:e})"
                );
            }
            prev_dist = k_dist;
        }
    }

    // Dry board (`board_mix = 0.0`) receives identical Section 7 excitation_scale
    // and velocity_curve calibration regardless of inaudible cabinet/mic coloration.
    let mut dry_plain = Preset::default();
    dry_plain.soundboard.board_mix = 0.0;
    let mut dry_colored = dry_plain.clone();
    dry_colored.soundboard.open_plate.as_mut().unwrap().upright_cabinet = 0.9;
    dry_colored.voicing.mics.as_mut().unwrap().height_m = 0.12;
    dry_colored.voicing.mics.as_mut().unwrap().position_coloration = 0.8;
    dry_plain.validate().unwrap();
    dry_colored.validate().unwrap();
    for seed in [1_u64, 7, 42, 99] {
        let vp = dry_plain.varied(Variation::new(1.0, seed)).unwrap();
        let vc = dry_colored.varied(Variation::new(1.0, seed)).unwrap();
        assert_eq!(
            vp.voicing.excitation_scale.to_bits(),
            vc.voicing.excitation_scale.to_bits(),
            "dry board_mix=0 seed={seed}: coloration altered excitation_scale"
        );
        assert_eq!(
            vp.hammer.velocity_curve, vc.hammer.velocity_curve,
            "dry board_mix=0 seed={seed}: coloration altered velocity_curve"
        );
    }
}
