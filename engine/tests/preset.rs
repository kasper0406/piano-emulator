//! The preset file and the built-in default must be the same instrument.
//!
//! This is the gate on the preset extraction: every parameter the engine used
//! to hold as a constant now travels through `presets/default.toml`, and a
//! render made with that file has to be the render the hand-tuned v1 engine
//! made. Anything less and the tuning pipeline would be fitting a different
//! instrument from the one being played.

use piano_emulator::open_plate::{OpenPlateRadiator, OPEN_PLATE_LEN};
use piano_emulator::preset::Preset;
use piano_emulator::render::{demo_sequence, render_to_buffer, RenderEvent, DEMO_DURATION_S};
use piano_emulator::soundboard::LIMIT_THRESHOLD;
use piano_emulator::types::{Event, PedalEvent, BLOCK, SAMPLE_RATE};
use rustfft::{num_complex::Complex64, FftPlanner};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn default_preset_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets/default.toml")
}

fn rms_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / a.len().max(1) as f32).sqrt()
}

#[test]
fn rendering_the_demo_from_the_preset_file_is_bit_identical() {
    let from_file = Preset::load(&default_preset_path()).expect("presets/default.toml loads");
    let built_in = Preset::default();

    let demo = demo_sequence();
    let (file_l, file_r) = render_to_buffer(&from_file, &demo, DEMO_DURATION_S);
    let (ref_l, ref_r) = render_to_buffer(&built_in, &demo, DEMO_DURATION_S);

    // Loud enough that a difference would have somewhere to hide.
    assert!(ref_l.iter().any(|v| v.abs() > 0.1));
    for (channel, from_file, built_in) in [("left", &file_l, &ref_l), ("right", &file_r, &ref_r)] {
        let difference = rms_difference(from_file, built_in);
        assert_eq!(
            from_file, built_in,
            "{channel} channel differs: {difference:e} RMS"
        );
    }
}

/// The checked-in file is not merely *equivalent* to what the engine writes,
/// it is character for character what the engine writes.
///
/// Every field added to the schema since has to leave it alone: the file is the
/// interface to the tuner, which reads and rewrites it through its own copy of
/// the schema, and a field the engine started emitting would break that
/// contract even though every number in the instrument stayed the same. Fields
/// with a neutral value are therefore skipped on the way out — see
/// `preset.rs`'s "Fields a preset may leave out".
#[test]
fn the_checked_in_default_is_character_for_character_what_the_engine_writes() {
    let text = std::fs::read_to_string(default_preset_path()).expect("presets/default.toml reads");
    assert_eq!(
        Preset::default().to_toml(),
        text,
        "presets/default.toml is out of date; regenerate it with \
         `piano-emulator preset presets/default.toml`"
    );
}

/// The sounding path, pinned.
///
/// Ten strikes across the compass with no release and no pedal move, so no
/// damper is ever between its two seats and no event ever fires: everything the
/// probe touches is the sounding path — hammer, string, unison, the resonance
/// bus, the soundboard, the master chain — and nothing else.
///
/// A failure here is not "update the constant". It means a change reached the
/// strings, and the question to answer is which one and whether it was meant.
///
/// # The four times it has been meant
///
/// The constant stood at `63686423443ec4d3` from the engine built at commit
/// `16307c4` — the last one before `notes.inharmonicity_b4`,
/// `notes.contact_width`, `voicing.unison_sigma_scale`,
/// `voicing.polarization_pan_spread` and `noise.rs` — through every milestone
/// that added a schema field, because item 103's rule is that a preset without a
/// new field renders what it always rendered, and each of them held it.
///
/// It moved to `61e29d4abaa316f9` when the unison stopped being `2N`
/// free-running oscillators and became the `2N` coupled eigenmodes of one
/// bridge (`docs/history/FUNDAMENTALS.md` §5, `DECISIONS.md` 223-230). That is not a field
/// with a neutral value; it is a different construction of the same instrument
/// from the same numbers, and it *cannot* be bit-exact — the poles are the
/// eigenvalues of a matrix where they used to be the diagonal of it. What was
/// held instead is measured equivalence, and it is pinned in
/// `tests/partials.rs` and in `string`'s own tests: **0.5 cents of pitch, 5 % of
/// T60, 0.5 dB of level**, each asserted at that number on the quantity the
/// construction sets and with the harness's own share stated separately
/// (`DECISIONS.md` 259). The demo's samples differ from the free-running render
/// by **-7.7 dB RMS** (the sweep by -8.8, the measured preset's demo by -12.1),
/// which is most of what a change of construction is worth and is stated rather
/// than avoided.
///
/// It has not moved since, and the one change measured against it that would
/// have moved it was not taken: `decay_scale` returning the best point of its
/// bisection rather than the last is worth 4.5 points of the worst T60 error,
/// costs -61.8 dB RMS here, and takes two of `tuner/tests/calibration.rs`'s
/// round trips red (`DECISIONS.md` 259).
///
/// It moved to `11a08741631adb99` when `types::IDLE_ENERGY` — the threshold that
/// decides *when a note ends*, because a bank that reports idle lets
/// `Voice::process` stop writing samples altogether — was re-derived from the
/// reference recordings' own noise floor instead of a nominal -100 dBFS. At the
/// old value the top octave was switched off at 1.8-2.5 s where the recordings
/// of the same keys ring for 3.5, and the compass read the step as -176.0 dB/s
/// of decay against a neighbourhood of -19.9 (`DECISIONS.md` 275, family 1).
///
/// This is a change to the sounding path and it was meant, so what is held is
/// the size of it, measured on this probe: **-115.0 dB RMS** against a render
/// whose own RMS is -40.4, i.e. 74.6 dB under the signal it is added to, with a
/// largest single-sample difference of 2.3e-5 (-92.9 dBFS). Nothing that can be
/// heard moved; what moved is how far into silence a dead voice is followed.
///
/// It moved to `b77c69714fdb6f21` when `types::OUTPUT_GAIN` was recalibrated
/// 9.0 -> 4.95, which is the one clause `DECISIONS.md` 42 sets that number by:
/// the ten-note fortissimo chord had been driving the safety limiter 5.19 dB
/// past its threshold and now arrives 0.02 dB under it, with no sample of it
/// shaped (`DECISIONS.md` 277).
///
/// **This one is a pure scale and the fingerprint is the only thing that can
/// see it.** The two end-of-note floors were frozen in internal units in the
/// same change precisely so that it would be (`types::FLOOR_REFERENCE_GAIN`),
/// so every sample of this probe is the old sample times 0.55 to within f32
/// rounding: undo the scale and the residual is **-167.9 dBFS RMS, 122.3 dB
/// under the signal**, largest single sample 4.5e-8 (-147.0 dBFS, 129.4 dB
/// under the peak). The probe's own RMS moves -40.41 -> -45.61 dBFS, which is
/// -5.20 against the -5.1927 the constants say. Nothing about the instrument
/// moved; where full scale is did.
/// It moved to `45740db4769c629a` for the v2 pure-acoustic DSP upgrade:
/// per-register PCHIP hammer velocity curve, physical LF dipole radiation
/// high-pass (`soundboard.lf_radiation_hz`), passive short allpass dispersion
/// and L1-normalised 6-tap stereo lid/cabinet early reflections
/// (`voicing.early_reflections`), default stereo mic pair (`voicing.mics`),
/// and anti-aliased one-way passive bass longitudinal modes
/// (`voicing.longitudinal_gain`). Every one of those is an intentional change
/// to the default sounding path; physical invariants remain pinned in
/// `tests/acceptance.rs`, `tests/partials.rs`, and `tests/smoke.rs`.
/// It moved to `e936844f6a51f011` when `Preset::default()` adopted the
/// clean-room 42.7 ms zero-latency partitioned-FFT open-plate soundboard and
/// open-lid radiator (`[soundboard.open_plate]`, replacing the boxy 8-line FDN
/// and sparse 6-tap EarlyReflections comb) with mid-register damper T60 tuned
/// to `0.56 s`.
#[test]
fn the_sounding_path_is_what_it_was_before_the_mechanism() {
    let mut events = Vec::new();
    for (i, key) in [21u8, 33, 45, 57, 60, 64, 67, 72, 84, 96]
        .into_iter()
        .enumerate()
    {
        events.push(RenderEvent::new(
            0.35 * i as f32,
            Event::NoteOn {
                key,
                vel: 40 + 8 * i as u16,
            },
        ));
    }
    let (l, r) = render_to_buffer(&Preset::default(), &events, 8.0);
    assert!(l.iter().any(|v| v.abs() > 0.02), "the probe made no sound");
    assert_eq!(
        fingerprint(&l, &r),
        "e936844f6a51f011",
        "the sounding path has moved since the open-plate soundboard upgrade"
    );
}

/// Clearing `[soundboard.open_plate]` selects the legacy FDN + body-mode +
/// early-reflection chain and must reproduce `0f86fc5` bit for bit (also
/// guarding `MechanismCalibration::new`'s board-reset reuse).
#[test]
fn the_legacy_soundboard_path_is_bit_exact_with_main() {
    let mut events = Vec::new();
    for (i, key) in [21u8, 33, 45, 57, 60, 64, 67, 72, 84, 96]
        .into_iter()
        .enumerate()
    {
        events.push(RenderEvent::new(
            0.35 * i as f32,
            Event::NoteOn {
                key,
                vel: 40 + 8 * i as u16,
            },
        ));
    }
    let mut legacy = Preset::default();
    legacy.soundboard.open_plate = None;
    legacy.soundboard.board_mix = 0.35;
    let anchors = [
        (0.0f32, 0.82f32),
        ((60.0 - 21.0) / 87.0, 0.52),
        ((84.0 - 21.0) / 87.0, 0.36),
        (1.0, 0.26),
    ];
    for (idx, slot) in legacy.notes.damper_sigma.iter_mut().enumerate() {
        let p = idx as f32 / 87.0;
        let t60 = anchors
            .windows(2)
            .find_map(|w| {
                let ((x0, y0), (x1, y1)) = (w[0], w[1]);
                (p >= x0 && p <= x1).then(|| y0 + (p - x0) / (x1 - x0) * (y1 - y0))
            })
            .unwrap_or(0.26);
        *slot = 6.91 / t60;
    }
    let (l, r) = render_to_buffer(&legacy, &events, 8.0);
    assert_eq!(
        fingerprint(&l, &r),
        "45740db4769c629a",
        "the legacy soundboard path drifted from 0f86fc5"
    );
}

/// The three inert fields are inert on the *render*, not merely on inspection.
///
/// `DECISIONS.md` 225 declared `voicing.unison_coupling`,
/// `voicing.horizontal_offset_hz` and `voicing.unison_sigma_scale` parsed,
/// validated and never read once the unison became a coupled eigenproblem, and
/// nothing tested it — the claim was made by reading the construction. Both
/// shipped presets have since had them stripped, which is only safe if the
/// claim is true, so it is checked here the only way that settles it: put the
/// values the two files used to carry back into the loaded preset and render.
/// A single sample of difference is a field that is read after all, and the
/// stripping of the files would have been a voicing change made silently.
///
/// The restored values are the historical ones: `presets/default.toml` carried
/// `horizontal_offset_hz = [0.35, 0.52, 0.27]` and `unison_coupling = 0.02`,
/// and `presets/salamander-c5.toml` carried those plus a fitted three-string
/// `unison_sigma_scale` row of `[0.87782794, 1.0, 1.1221721]`
/// (`DECISIONS.md` 105 fitted it, `docs/history/FUNDAMENTALS.md` §5 superseded it).
#[test]
fn the_inert_fields_do_not_reach_the_render_of_either_shipped_preset() {
    let probe: Vec<RenderEvent> = [21u8, 45, 60, 64, 67, 84, 96]
        .into_iter()
        .enumerate()
        .map(|(i, key)| {
            RenderEvent::new(
                0.3 * i as f32,
                Event::NoteOn {
                    key,
                    vel: 48 + 10 * i as u16,
                },
            )
        })
        .collect();

    for name in ["default.toml", "salamander-c5.toml"] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../presets")
            .join(name);
        let shipped = Preset::load(&path).unwrap_or_else(|e| panic!("{name} loads: {e}"));
        assert!(
            shipped.inert_fields().is_empty(),
            "{name} still carries inert fields: {:?}",
            shipped.inert_fields()
        );

        let mut legacy = shipped.clone();
        legacy.voicing.horizontal_offset_hz = vec![0.35, 0.52, 0.27];
        legacy.voicing.unison_coupling = 0.02;
        legacy.voicing.unison_sigma_scale[2].scale = vec![0.87782794, 1.0, 1.1221721];
        legacy
            .validate()
            .expect("the schema still accepts what the files used to carry");
        assert_eq!(
            legacy.inert_fields(),
            [
                "voicing.unison_coupling",
                "voicing.horizontal_offset_hz",
                "voicing.unison_sigma_scale"
            ],
            "{name}: the load-time warning does not name all three"
        );

        let (shipped_l, shipped_r) = render_to_buffer(&shipped, &probe, 5.0);
        let (legacy_l, legacy_r) = render_to_buffer(&legacy, &probe, 5.0);
        assert!(
            shipped_l.iter().any(|v| v.abs() > 0.02),
            "{name}: the probe made no sound"
        );
        assert_eq!(
            fingerprint(&shipped_l, &shipped_r),
            fingerprint(&legacy_l, &legacy_r),
            "{name}: restoring the inert fields moved the render by {:e} RMS",
            rms_difference(&shipped_l, &legacy_l)
        );
    }
}

/// FNV-1a over the samples' bits, left channel then right. Any difference at
/// all, in any sample, changes it.
fn fingerprint(left: &[f32], right: &[f32]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for value in left.iter().chain(right.iter()) {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

/// ... and the preset is genuinely in the signal path: a changed one must
/// change the sound, or the test above would pass on an engine that ignored it.
#[test]
fn a_retuned_preset_produces_a_different_render() {
    let mut stretched = Preset::default();
    for f0 in &mut stretched.notes.f0_hz {
        *f0 *= 1.002; // ~3.5 cents sharp, the top of a Railsback curve
    }
    let events = demo_sequence();
    let (l, _) = render_to_buffer(&stretched, &events, 2.0);
    let (reference, _) = render_to_buffer(&Preset::default(), &events, 2.0);
    assert!(
        rms_difference(&l, &reference) > 1.0e-4,
        "retuning the preset did not reach the strings"
    );
}

/// Every key the shipped measured preset says is drawn has rows, and no key it
/// does not say is drawn has one it should not.
///
/// The provenance field (`DECISIONS.md` 291) is only worth having if it is
/// true, and the two ways it can go wrong are both silent: a stage that rebuilt
/// a whole table would empty the drawn rows and leave the list naming keys with
/// nothing in them, and a fit that measured a key for the first time would
/// leave it named as drawn. Both are checked here rather than trusted, because
/// the second one is exactly what this file exists for — a library that samples
/// one of these 60 keys is the next thing that happens to this preset.
#[test]
fn the_measured_presets_provenance_list_matches_its_own_tables() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets/salamander-c5.toml");
    let preset = Preset::load(&path).expect("presets/salamander-c5.toml loads");
    let drawn = &preset.notes.synthesized_texture;
    // 56 and not 60: the draw visits the 58 keys the library never sampled plus
    // A7 and C8, whose recordings measured nothing. The draw itself left ten of
    // those sixty carrying nothing — eight top-octave keys whose drawn row came
    // out shorter than a roughness can live in, and D3 and D4, whose gain rows
    // their own roughness ceiling refused and whose wires wrote no split
    // (`DECISIONS.md` 287, 300). The colour stage (`DECISIONS.md` 544) then
    // writes a row for every unsampled key from C5 up and names the six it
    // wrote from nothing here (C#7, E7, F7, G7, G#7 and B7), because the row
    // is not a measurement of the key. A7 and C8 are recorded keys, which it
    // does not touch, and D3 and D4 are under C5; the four stay empty. A key
    // that carries nothing declares nothing. The presence stage (`DECISIONS.md`
    // 561) then closes both rows of every key from A1 up, D3 and D4 included,
    // and names the two it wrote from nothing: 58, every key the library never
    // sampled. A7 and C8 it closes on their own recordings and does not name.
    assert_eq!(drawn.len(), 58, "drawn keys: {drawn:?}");
    for &key in drawn {
        let index = usize::from(key - piano_emulator::types::LOWEST_KEY);
        assert!(
            !preset.notes.partial_gains[index].is_empty()
                || !preset.notes.false_beat[index].is_empty(),
            "key {key} is named as drawn and carries neither a gain row nor a split"
        );
    }
    // The measured keys are every third semitone from A0, and none of them is
    // in the list: 28 before the presence stage, 30 after it, because A7 and C8
    // now carry the rows it closed on their own recordings.
    let measured: Vec<u8> = (21..=108u8)
        .filter(|key| {
            let index = usize::from(key - piano_emulator::types::LOWEST_KEY);
            !preset.notes.partial_gains[index].is_empty() && !drawn.contains(key)
        })
        .collect();
    assert_eq!(measured.len(), 30, "measured keys: {measured:?}");
    assert!(
        measured.iter().all(|key| (key - 21) % 3 == 0),
        "the measured keys are not the library's own: {measured:?}"
    );

    // The decay list is its own field (`DECISIONS.md` 304): every key it names
    // carries a `partial_sigma_scale` row and no key the library sampled is in
    // it. Before the presence stage the two lists disagreed; see the end.
    let drawn_decay = &preset.notes.synthesized_decay;
    assert!(
        !drawn_decay.is_empty(),
        "the shipped preset draws no decay rows"
    );
    for &key in drawn_decay {
        let index = usize::from(key - piano_emulator::types::LOWEST_KEY);
        assert!(
            !preset.notes.partial_sigma_scale[index].is_empty(),
            "key {key} is named as a drawn decay and carries no row"
        );
        assert!(
            (key - 21) % 3 != 0,
            "key {key} is one the library sampled and its decay row is not a draw"
        );
    }
    // On this preset the two lists now coincide, and that is a measurement of
    // its history rather than a redundancy: the presence stage closes both
    // rows of every unsampled key from A1 up, and the draws under A1 wrote
    // both too (`DECISIONS.md` 561). They stay two fields because a library
    // that records a key can replace one row without the other.
    assert_eq!(
        drawn_decay, drawn,
        "the presence stage closes both rows of every unsampled key, so the two lists name \
         the same keys"
    );
}

/// Every shipped preset loads, validates, carries no inert fields, round-trips
/// through TOML cleanly, and renders finite, non-silent, non-clipping stereo audio.
#[test]
fn all_shipped_presets_load_validate_and_render_cleanly() {
    let probe: Vec<RenderEvent> = [
        RenderEvent::new(0.0, Event::Pedal(PedalEvent::Sustain(1.0))),
        RenderEvent::new(0.02, Event::NoteOn { key: 36, vel: 95 }),
        RenderEvent::new(0.12, Event::NoteOn { key: 48, vel: 90 }),
        RenderEvent::new(0.22, Event::NoteOn { key: 60, vel: 96 }),
        RenderEvent::new(0.32, Event::NoteOn { key: 64, vel: 92 }),
        RenderEvent::new(0.42, Event::NoteOn { key: 67, vel: 94 }),
        RenderEvent::new(0.52, Event::NoteOn { key: 76, vel: 98 }),
        RenderEvent::new(1.2, Event::Pedal(PedalEvent::Sustain(0.0))),
    ]
    .into_iter()
    .collect();

    let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets");
    for name in [
        "default.toml",
        "concert-grand-d.toml",
        "salamander-c5.toml",
        "upright-parlour.toml",
        "felt-intimate.toml",
        "vintage-honkytonk.toml",
        "bright-stage.toml",
    ] {
        let path = presets_dir.join(name);
        let preset = Preset::load(&path).unwrap_or_else(|e| panic!("{name} loads: {e}"));
        assert!(
            preset.inert_fields().is_empty(),
            "{name} carries inert fields: {:?}",
            preset.inert_fields()
        );
        let round_trip = Preset::from_toml(&preset.to_toml())
            .unwrap_or_else(|e| panic!("{name} round-trip parses: {e}"));
        assert_eq!(preset, round_trip, "{name} did not round-trip identically");

        let (l, r) = render_to_buffer(&preset, &probe, 2.0);
        assert!(
            l.iter().chain(&r).all(|v| v.is_finite()),
            "{name} rendered non-finite audio"
        );
        let peak = l
            .iter()
            .chain(&r)
            .fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(
            peak > 0.02 && peak < LIMIT_THRESHOLD,
            "{name} probe peak {peak} outside (0.02, {LIMIT_THRESHOLD})"
        );
        assert!(
            rms_difference(&l, &r) > 1.0e-4,
            "{name} rendered mono instead of stereo"
        );
    }

    // The three generalization presets plus upright-parlour must serialize
    // byte-for-byte identically, leave single-string bass detuning at 0.0 on the
    // generalization presets, and stay strictly below the -1 dBFS safety limiter
    // on the repo's reference ten-note velocity-127 fortissimo chord
    // (`DECISIONS.md` 42, 277; `forensics/src/bin/limiter_probe.rs`).
    let ff_chord: Vec<RenderEvent> = [36u8, 43, 48, 52, 55, 60, 64, 67, 72, 76]
        .into_iter()
        .map(|key| RenderEvent::new(0.0, Event::NoteOn { key, vel: 127 }))
        .collect();
    for name in [
        "felt-intimate.toml",
        "vintage-honkytonk.toml",
        "bright-stage.toml",
        "upright-parlour.toml",
    ] {
        let path = presets_dir.join(name);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name} reads: {e}"));
        let preset = Preset::from_toml(&text).unwrap_or_else(|e| panic!("{name} parses: {e}"));
        assert_eq!(
            preset.to_toml(),
            text,
            "{name} is not byte-for-byte canonical; re-emit with `piano-emulator preset`"
        );
        if name != "upright-parlour.toml" {
            for (i, (&u, &c)) in preset
                .notes
                .unison
                .iter()
                .zip(&preset.notes.detune_cents)
                .enumerate()
            {
                if u == 1 {
                    assert_eq!(
                        c, 0.0,
                        "{name}: single-string key index {i} carries unused detune_cents = {c}"
                    );
                }
            }
        }
        let (l, r) = render_to_buffer(&preset, &ff_chord, 0.6);
        let over = l
            .iter()
            .chain(&r)
            .filter(|&&v| v.abs() >= LIMIT_THRESHOLD)
            .count();
        let ff_peak = l.iter().chain(&r).fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(
            over == 0 && ff_peak < LIMIT_THRESHOLD,
            "{name} engaged safety limiter on ten-note vel=127 chord: peak={ff_peak:.4} ({over} samples >= {LIMIT_THRESHOLD})"
        );
    }
}

/// The three generalization presets occupy distinct acoustic regimes:
/// dark soft-felt, wide-detuned vintage upright, and bright dynamically compressed stage.
#[test]
fn generalization_presets_have_distinct_physical_signatures() {
    let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets");
    let default = Preset::load(&presets_dir.join("default.toml")).unwrap();
    let felt = Preset::load(&presets_dir.join("felt-intimate.toml")).unwrap();
    let honky = Preset::load(&presets_dir.join("vintage-honkytonk.toml")).unwrap();
    let bright = Preset::load(&presets_dir.join("bright-stage.toml")).unwrap();

    // Felt is darker and softer-hammered than default; bright-stage is brighter.
    assert!(felt.soundboard.shelf_gain_db < default.soundboard.shelf_gain_db - 1.5);
    assert!(felt.soundboard.shelf_hz < default.soundboard.shelf_hz);
    assert!(felt.hammer.felt_hysteresis > default.hammer.felt_hysteresis * 1.5);
    assert!(bright.soundboard.shelf_gain_db > default.soundboard.shelf_gain_db + 4.0);

    // Vintage honkytonk has charming bar-piano unison spread (7-11 c at C4) and bounded drift.
    let c4 = usize::from(60u8 - piano_emulator::types::LOWEST_KEY);
    assert!(
        (7.0..=11.0).contains(&honky.notes.detune_cents[c4]),
        "expected vintage-honkytonk C4 detune_cents in 7..=11, got {}",
        honky.notes.detune_cents[c4]
    );
    for (i, &f0) in honky.notes.f0_hz.iter().enumerate() {
        let eq = piano_emulator::types::note_to_freq(piano_emulator::types::index_to_note(i));
        let cents = 1200.0 * (f0 / eq).log2();
        assert!(
            cents.abs() <= 12.0,
            "vintage-honkytonk key index {i} drifted {cents:.2} cents (beyond +-12 cents)"
        );
    }

    // Bright-stage has a noticeably compressed dynamic range (vel=110 vs vel=35 dB delta).
    let rms = |preset: &Preset, vel: u16| -> f32 {
        let ev = vec![
            RenderEvent::new(0.0, Event::NoteOn { key: 60, vel }),
            RenderEvent::new(0.4, Event::NoteOff { key: 60, vel: 64 }),
        ];
        let (l, r) = render_to_buffer(preset, &ev, 0.5);
        let energy: f32 = l
            .iter()
            .zip(&r)
            .map(|(a, b)| {
                let m = 0.5 * (a + b);
                m * m
            })
            .sum();
        (energy / l.len() as f32).sqrt()
    };
    let delta_db = |preset: &Preset| -> f32 {
        20.0 * (rms(preset, 110) / rms(preset, 35).max(1e-9)).log10()
    };
    let default_dyn = delta_db(&default);
    let bright_dyn = delta_db(&bright);
    assert!(
        bright_dyn < default_dyn - 6.0,
        "expected bright-stage dynamic range ({bright_dyn:.2} dB) to be >6 dB more compressed than default ({default_dyn:.2} dB)"
    );
}

/// Every built-in preset under `presets/*.toml` must enable the clean-room 42.7 ms
/// `open_plate_v1` spruce radiator (`board_mix == 1.0`), carry no legacy modal lobe,
/// serialize canonically, satisfy zero-latency onset across sub-block impulse offsets,
/// obey the hard 2048-sample tail horizon, exhibit comb-free processed IR
/// autocorrelation (`< 0.03` over 3-15 ms), and render without block-boundary clicks
/// or attack chokes on continuous-CC64 pedal sweeps.
#[test]
fn all_builtin_presets_enable_open_plate_and_meet_radiator_invariants() {
    const EXPECTED_HORIZON: usize = 2048;
    assert_eq!(
        OPEN_PLATE_LEN, EXPECTED_HORIZON,
        "open_plate horizon drifted from 2048 samples (42.7 ms at 48 kHz)"
    );

    let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets");
    let expected: BTreeSet<&str> = [
        "bright-stage.toml",
        "concert-grand-d.toml",
        "default.toml",
        "felt-intimate.toml",
        "salamander-c5.toml",
        "upright-parlour.toml",
        "vintage-honkytonk.toml",
    ]
    .into_iter()
    .collect();

    let mut discovered = Vec::new();
    for entry in std::fs::read_dir(&presets_dir).expect("read presets/") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("toml") {
            let name = path
                .file_name()
                .expect("filename")
                .to_string_lossy()
                .into_owned();
            discovered.push(name);
        }
    }
    discovered.sort();
    let discovered_set: BTreeSet<&str> = discovered.iter().map(String::as_str).collect();
    assert_eq!(
        discovered_set, expected,
        "presets/*.toml registry mismatch; ensure every shipped preset is covered"
    );

    let max_ac_3_15ms = |ir: &[f64]| -> f64 {
        let norm: f64 = ir.iter().map(|&x| x * x).sum();
        assert!(norm > 1.0e-12, "zero-energy impulse response");
        let mut best = 0.0f64;
        for lag in 144..=720 {
            let mut acc = 0.0;
            for i in 0..ir.len() - lag {
                acc += ir[i] * ir[i + lag];
            }
            best = best.max((acc / norm).abs());
        }
        best
    };

    // Detector for isolated block-boundary clicks/steps: compares the boundary
    // first difference `|x[idx] - x[idx - 1]|` against neighboring first differences
    // excluding both edges of sample `idx` (`k == idx` and `k == idx + 1`).
    let find_boundary_snap = |ch: &[f32]| -> Option<(usize, f32, f32)> {
        for b in 1..(ch.len() / BLOCK) {
            let idx = b * BLOCK;
            let lo = idx.saturating_sub(64);
            let hi = (idx + 64).min(ch.len());
            let step = (ch[idx] - ch[idx - 1]).abs();
            let mut neighbor_max = 0.0f32;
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
    };

    // Self-check: verify the boundary detector catches both an isolated 1-sample spike
    // (`0, A, 0`) and a step discontinuity (`0, 0, A, A`) at a block boundary.
    let mut spike = vec![0.0f32; BLOCK * 4];
    spike[BLOCK * 2] = 0.05;
    assert!(
        find_boundary_snap(&spike).is_some(),
        "boundary snap detector missed isolated 1-sample spike"
    );
    let mut step_buf = vec![0.0f32; BLOCK * 4];
    step_buf[BLOCK * 2..].fill(0.05);
    assert!(
        find_boundary_snap(&step_buf).is_some(),
        "boundary snap detector missed block-boundary step discontinuity"
    );

    let render_shifted = |preset: &Preset, base: &[(f32, Event)], shift: usize, total_frames: usize| -> (Vec<f32>, Vec<f32>) {
        let (mut engine, _) = piano_emulator::Engine::new(preset);
        let mut l = vec![0.0f32; total_frames];
        let mut r = vec![0.0f32; total_frames];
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
    };

    // Continuous-CC64 pedal trace across representative mod-128 block offsets.
    let cc64_base = [
        (0.000f32, Event::Pedal(PedalEvent::Sustain(1.0))),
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
    // Matched controls omitting only the target attack NoteOn(s) so subtracting the
    // control isolates the target strike energy from the sustained background halo.
    let cc64_no_a1: Vec<(f32, Event)> = cc64_base
        .iter()
        .copied()
        .filter(|&(t, e)| !((t - 0.064).abs() < 1e-6 && matches!(e, Event::NoteOn { .. })))
        .collect();
    let cc64_no_a2: Vec<(f32, Event)> = cc64_base
        .iter()
        .copied()
        .filter(|&(t, e)| !((t - 0.180).abs() < 1e-6 && matches!(e, Event::NoteOn { .. })))
        .collect();

    for name in &discovered {
        let path = presets_dir.join(name);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name} reads: {e}"));
        let preset = Preset::from_toml(&text).unwrap_or_else(|e| panic!("{name} parses: {e}"));
        assert_eq!(
            preset.to_toml(),
            text,
            "{name} is not byte-for-byte canonical; re-emit with `piano-emulator preset`"
        );

        let open_plate = preset.soundboard.open_plate.as_ref().unwrap_or_else(|| {
            panic!("{name}: built-in preset must enable [soundboard.open_plate]")
        });
        assert_eq!(
            preset.soundboard.board_mix, 1.0,
            "{name}: expected board_mix == 1.0 with [soundboard.open_plate]"
        );
        assert!(
            preset
                .voicing
                .mics
                .as_ref()
                .and_then(|m| m.modal.as_ref())
                .is_none(),
            "{name}: built-in open_plate preset must not carry legacy [voicing.mics.modal]"
        );

        // 1. Processed OpenPlateRadiator zero-latency onset across sub-block offsets,
        //    hard 2048-sample tail horizon, and comb-free processed IR autocorrelation.
        let total_blocks = (EXPECTED_HORIZON / BLOCK) + 8;
        let side_zero = [0.0f32; BLOCK];
        let (mut ol, mut or_) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);

        for offset in [0usize, 17, 127] {
            let mut rad = OpenPlateRadiator::with_mics(open_plate, preset.voicing.mics.as_ref());
            let mut ir_l = Vec::with_capacity(total_blocks * BLOCK);
            let mut ir_r = Vec::with_capacity(total_blocks * BLOCK);
            for b in 0..total_blocks {
                let mut mid = [0.0f32; BLOCK];
                let block_start = b * BLOCK;
                if offset >= block_start && offset < block_start + BLOCK {
                    mid[offset - block_start] = 1.0;
                }
                rad.process(&mid, &side_zero, &mut ol, &mut or_);
                ir_l.extend_from_slice(&ol);
                ir_r.extend_from_slice(&or_);
            }
            assert!(
                ir_l.iter().chain(&ir_r).all(|v| v.is_finite()),
                "{name} offset {offset}: open_plate IR contained non-finite samples"
            );
            let prompt_m = 0.5 * (ir_l[offset] + ir_r[offset]);
            let prompt_s = 0.5 * (ir_l[offset] - ir_r[offset]);
            assert!(
                prompt_m.abs() > 1.0e-3,
                "{name} offset {offset}: prompt arrival too small ({prompt_m:e})"
            );
            assert!(
                prompt_s.abs() < 1.0e-5,
                "{name} offset {offset}: sample-0 side not centered ({prompt_s:e})"
            );
            for pre in 0..offset {
                assert!(
                    ir_l[pre].abs() < 1.0e-6 && ir_r[pre].abs() < 1.0e-6,
                    "{name} offset {offset}: pre-impulse energy at sample {pre}"
                );
            }

            let horizon_end = offset + EXPECTED_HORIZON;
            if open_plate.upright_cabinet > 0.0
                || preset
                    .voicing
                    .mics
                    .as_ref()
                    .is_some_and(|m| m.position_coloration > 0.0)
            {
                assert!(
                    ir_l[horizon_end - 1].abs() < 1.0e-6 && ir_r[horizon_end - 1].abs() < 1.0e-6,
                    "{name} offset {offset}: last tap before horizon not zero ({:e}, {:e})",
                    ir_l[horizon_end - 1],
                    ir_r[horizon_end - 1]
                );
            }
            let total_e: f64 = ir_l
                .iter()
                .zip(&ir_r)
                .map(|(&l, &r)| 0.5 * (f64::from(l).powi(2) + f64::from(r).powi(2)))
                .sum();
            let post_e: f64 = ir_l[horizon_end..]
                .iter()
                .zip(&ir_r[horizon_end..])
                .map(|(&l, &r)| 0.5 * (f64::from(l).powi(2) + f64::from(r).powi(2)))
                .sum();
            assert!(
                post_e / total_e < 1.0e-10,
                "{name} offset {offset}: post-2048 energy fraction {:.3e} exceeded 1e-10",
                post_e / total_e
            );

            // Also verify side-only impulse matches direct convolution and stays within horizon.
            let (exp_h, _) = piano_emulator::open_plate::synthesize_kernels_with_mics(
                open_plate,
                preset.voicing.mics.as_ref(),
            );
            let mut srad = OpenPlateRadiator::with_mics(open_plate, preset.voicing.mics.as_ref());
            let mut s_l = Vec::with_capacity(total_blocks * BLOCK);
            let mut s_r = Vec::with_capacity(total_blocks * BLOCK);
            for b in 0..total_blocks {
                let mut side = [0.0f32; BLOCK];
                let block_start = b * BLOCK;
                if offset >= block_start && offset < block_start + BLOCK {
                    side[offset - block_start] = 1.0;
                }
                srad.process(&side_zero, &side, &mut ol, &mut or_);
                s_l.extend_from_slice(&ol);
                s_r.extend_from_slice(&or_);
            }
            let mut max_side_err = 0.0_f32;
            for n in 0..s_l.len() {
                let (el, er) = if n >= offset && n - offset < EXPECTED_HORIZON {
                    let k = n - offset;
                    (exp_h[k], -exp_h[k])
                } else {
                    (0.0, 0.0)
                };
                max_side_err = max_side_err
                    .max((s_l[n] - el).abs())
                    .max((s_r[n] - er).abs());
            }
            assert!(
                max_side_err < 2.0e-5,
                "{name} offset {offset}: side-only impulse max_err {max_side_err:e} >= 2e-5"
            );

            if offset == 0 {
                let proc_m: Vec<f64> = ir_l[..EXPECTED_HORIZON]
                    .iter()
                    .zip(&ir_r[..EXPECTED_HORIZON])
                    .map(|(&l, &r)| 0.5 * (f64::from(l) + f64::from(r)))
                    .collect();
                let proc_l: Vec<f64> = ir_l[..EXPECTED_HORIZON]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let proc_r: Vec<f64> = ir_r[..EXPECTED_HORIZON]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                for (ch, ir) in [("mid", &proc_m), ("L", &proc_l), ("R", &proc_r)] {
                    let ac = max_ac_3_15ms(ir);
                    assert!(
                        ac < 0.03,
                        "{name} processed {ch} IR 3-15 ms autocorr {ac:.4} >= 0.03"
                    );
                }
            }
        }

        // 2. Block-level full-engine zero-latency onset check vs dry board_mix = 0.0.
        let mut dry = preset.clone();
        dry.soundboard.board_mix = 0.0;
        let ev = vec![RenderEvent::new(
            BLOCK as f32 / SAMPLE_RATE,
            Event::NoteOn { key: 60, vel: 96 },
        )];
        let (dl, dr) = render_to_buffer(&dry, &ev, 0.02);
        let (wl, wr) = render_to_buffer(&preset, &ev, 0.02);
        assert!(
            wl[..BLOCK].iter().chain(&wr[..BLOCK]).all(|&v| v == 0.0),
            "{name}: non-zero pre-onset output before note-on block"
        );
        let dry_onset = dl
            .iter()
            .zip(&dr)
            .position(|(a, b)| (0.5 * (a + b)).abs() > 1.0e-6)
            .expect("dry audible onset");
        let dry_at = (0.5 * (dl[dry_onset] + dr[dry_onset])).abs();
        let wet_at = (0.5 * (wl[dry_onset] + wr[dry_onset])).abs();
        assert!(
            dry_onset >= BLOCK && wet_at >= dry_at * 0.02,
            "{name}: full-engine wet onset missed dry onset at sample {dry_onset} (wet={wet_at:e}, dry={dry_at:e})"
        );

        // 3. Zero block-boundary clicks and zero attack chokes on continuous-CC64
        //    pedal sweeps across representative mod-128 offsets (fresh Engine per shift).
        //    Matched controls omitting only each target NoteOn isolate the added
        //    strike waveform from the sustained background halo.
        let total_frames = (0.24 * SAMPLE_RATE) as usize;
        let mut attack1_rms = Vec::new();
        let mut attack2_rms = Vec::new();

        for &shift in &[0usize, 17, 63, 64, 127] {
            let dt = shift as f32 / SAMPLE_RATE;
            let (l, r) = render_shifted(&preset, &cc64_base, shift, total_frames);
            assert!(
                l.iter().chain(&r).all(|v| v.is_finite()),
                "{name} shift={shift}: non-finite sample in CC64 trace"
            );

            let (c1_l, c1_r) = render_shifted(&preset, &cc64_no_a1, shift, total_frames);
            let a1_start = (RenderEvent::new(0.064 + dt, Event::AllOff).frame() / BLOCK) * BLOCK;
            let a1_end = (a1_start + 512).min(total_frames);
            attack1_rms.push(
                rms_difference(&l[a1_start..a1_end], &c1_l[a1_start..a1_end])
                    .max(rms_difference(&r[a1_start..a1_end], &c1_r[a1_start..a1_end])),
            );

            let (c2_l, c2_r) = render_shifted(&preset, &cc64_no_a2, shift, total_frames);
            let a2_start = (RenderEvent::new(0.180 + dt, Event::AllOff).frame() / BLOCK) * BLOCK;
            let a2_end = (a2_start + 512).min(total_frames);
            attack2_rms.push(
                rms_difference(&l[a2_start..a2_end], &c2_l[a2_start..a2_end])
                    .max(rms_difference(&r[a2_start..a2_end], &c2_r[a2_start..a2_end])),
            );

            for (ch_name, ch) in [("L", &l), ("R", &r)] {
                if let Some((b, step, neighbor)) = find_boundary_snap(ch) {
                    panic!(
                        "{name} shift={shift} {ch_name} block={b}: CC64 boundary snap step={step:e} vs neighbor={neighbor:e}"
                    );
                }
            }
        }

        for (label, peaks) in [("attack1", &attack1_rms), ("attack2", &attack2_rms)] {
            let min_p = peaks.iter().copied().fold(f32::INFINITY, f32::min);
            let max_p = peaks.iter().copied().fold(0.0f32, f32::max);
            assert!(
                min_p > 1.0e-3 && min_p > max_p * 0.70,
                "{name} {label} choked across CC64 shifts: min={min_p:e}, max={max_p:e}"
            );
        }
    }
}

/// Built-in presets preserve mono-coherent bass (`r0(63-125 Hz) > 0.90`),
/// physically ordered stereo width (open-lid stage/concert grands wider than
/// parlour uprights and close felt), and distinct spectral brightness (`bright > default > felt`).
#[test]
fn all_builtin_presets_have_coherent_bass_and_distinct_stereo_profiles() {
    let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets");
    let probe: Vec<RenderEvent> = [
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

    const N: usize = 4096;
    const HOP: usize = 2048;
    let hann: Vec<f64> = (0..N)
        .map(|i| 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / N as f64).cos()))
        .collect();
    let fft = FftPlanner::<f64>::new().plan_fft_forward(N);

    // Hann-windowed Welch cross-power analysis using `rustfft`.
    let analyze = |name: &str| -> (f64, f64, f64) {
        let preset = Preset::load(&presets_dir.join(name)).expect("preset loads");
        let (l, r) = render_to_buffer(&preset, &probe, 1.4);
        let mut m_e = 0.0f64;
        let mut s_e = 0.0f64;
        for (&lv, &rv) in l.iter().zip(&r) {
            let m = 0.5 * (f64::from(lv) + f64::from(rv));
            let s = 0.5 * (f64::from(lv) - f64::from(rv));
            m_e += m * m;
            s_e += s * s;
        }
        let sm_db = 10.0 * (s_e / m_e.max(1.0e-30)).log10();

        let (mut bass_ll, mut bass_rr, mut bass_lr) = (0.0f64, 0.0f64, 0.0f64);
        let (mut mid_e, mut hi_e) = (0.0f64, 0.0f64);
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
                if (63.0..125.0).contains(&f) {
                    bass_ll += pl;
                    bass_rr += pr;
                    bass_lr += (buf_l[k] * buf_r[k].conj()).re;
                } else if (250.0..1000.0).contains(&f) {
                    mid_e += 0.5 * (pl + pr);
                } else if (2000.0..4000.0).contains(&f) {
                    hi_e += 0.5 * (pl + pr);
                }
            }
            start += HOP;
        }
        let bass_r0 = bass_lr / (bass_ll * bass_rr).sqrt().max(1.0e-30);
        let hi_rel_db = 10.0 * (hi_e / mid_e.max(1.0e-30)).log10();
        (sm_db, bass_r0, hi_rel_db)
    };

    let (sm_default, r0_default, hi_default) = analyze("default.toml");
    let (_, r0_c5, _) = analyze("salamander-c5.toml");
    let (sm_d, r0_d, _) = analyze("concert-grand-d.toml");
    let (sm_bright, r0_bright, hi_bright) = analyze("bright-stage.toml");
    let (sm_felt, r0_felt, hi_felt) = analyze("felt-intimate.toml");
    let (sm_upright, r0_upright, _) = analyze("upright-parlour.toml");
    let (sm_honky, r0_honky, _) = analyze("vintage-honkytonk.toml");

    for (name, r0) in [
        ("default.toml", r0_default),
        ("salamander-c5.toml", r0_c5),
        ("concert-grand-d.toml", r0_d),
        ("bright-stage.toml", r0_bright),
        ("felt-intimate.toml", r0_felt),
        ("upright-parlour.toml", r0_upright),
        ("vintage-honkytonk.toml", r0_honky),
    ] {
        assert!(
            r0 > 0.90,
            "{name}: 63-125 Hz bass correlation r0={r0:+.3} <= 0.90"
        );
    }

    assert!(
        sm_bright > sm_upright && sm_bright > sm_felt && sm_bright > sm_honky,
        "bright-stage S/M ({sm_bright:+.2} dB) should be wider than uprights ({sm_upright:+.2}, {sm_honky:+.2}) and felt ({sm_felt:+.2})"
    );
    assert!(
        sm_upright < sm_d && sm_honky < sm_d && sm_felt < sm_default,
        "uprights ({sm_upright:+.2}, {sm_honky:+.2}) should be narrower than concert-grand-d ({sm_d:+.2}), and felt ({sm_felt:+.2}) narrower than default ({sm_default:+.2})"
    );
    assert!(
        hi_bright > hi_default && hi_default > hi_felt,
        "2-4 kHz relative brightness ordering broken: bright={hi_bright:+.2} dB, default={hi_default:+.2} dB, felt={hi_felt:+.2} dB"
    );
}

#[test]
fn salamander_sub_fundamental_hpf_cuts_mid_melody_63hz_thump() {
    use rustfft::{num_complex::Complex, FftPlanner};

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets/salamander-c5.toml");
    let shipped = Preset::load(&path).expect("salamander loads");
    assert!(
        shipped
            .soundboard
            .open_plate
            .is_some_and(|op| op.sub_fundamental_hpf),
        "salamander-c5.toml must enable open_plate.sub_fundamental_hpf"
    );
    let mut unfiltered = shipped.clone();
    unfiltered
        .soundboard
        .open_plate
        .as_mut()
        .unwrap()
        .sub_fundamental_hpf = false;

    let notes = [60u8, 62, 64, 65, 67];
    let mut events = Vec::new();
    for (i, &key) in notes.iter().enumerate() {
        let t = 0.05 + i as f32 * 0.5;
        events.push(RenderEvent::new(t, Event::NoteOn { key, vel: 76 }));
        events.push(RenderEvent::new(t + 0.45, Event::NoteOff { key, vel: 64 }));
    }

    let share_63_db = |preset: &Preset| -> f64 {
        let (l, r) = render_to_buffer(preset, &events, 2.8);
        let n = l.len().next_power_of_two();
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n);
        let mut band = 0.0f64;
        let mut total = 0.0f64;
        let df = f64::from(SAMPLE_RATE) / n as f64;
        for ch in [&l, &r] {
            let mut buf = vec![Complex::new(0.0, 0.0); n];
            let len = ch.len();
            for i in 0..len {
                let w = 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / len as f64).cos());
                buf[i].re = f64::from(ch[i]) * w;
            }
            fft.process(&mut buf);
            for k in 1..=n / 2 {
                let f = k as f64 * df;
                if !(20.0..=20_000.0).contains(&f) {
                    continue;
                }
                let p = buf[k].norm_sqr();
                total += p;
                if (56.1..=70.7).contains(&f) {
                    band += p;
                }
            }
        }
        10.0 * (band / total.max(1e-30)).log10()
    };

    let off_db = share_63_db(&unfiltered);
    let on_db = share_63_db(&shipped);
    let cut_db = off_db - on_db;
    assert!(
        cut_db > 12.0,
        "sub_fundamental_hpf cut C4-G4 63 Hz band by only {cut_db:.2} dB (off {off_db:+.2}, on {on_db:+.2})"
    );
}

#[test]
fn salamander_sub_fundamental_hpf_preserves_c3_note_and_silent_press_bit_for_bit() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets/salamander-c5.toml");
    let mut on = Preset::load(&path).expect("salamander loads");
    on.voicing.resonance_coupling = 0.0;
    on.soundboard.open_plate.as_mut().unwrap().sub_fundamental_hpf = true;

    let mut off = on.clone();
    off.soundboard.open_plate.as_mut().unwrap().sub_fundamental_hpf = false;

    // Silent key press isolates damper-lift mechanism noise (calibrated via
    // anchor interpolation across MIDI 45..57) and must be bit-identical at C3.
    let silent_press = [RenderEvent::new(0.0, Event::KeyDown { key: 48 })];
    let (sl0, sr0) = render_to_buffer(&off, &silent_press, 0.20);
    let (sl1, sr1) = render_to_buffer(&on, &silent_press, 0.20);
    assert!(
        sl0.iter().any(|&v| v.abs() > 1e-6),
        "C3 silent press must produce audible damper-lift noise"
    );
    assert_eq!(sl0, sl1, "C3 silent press left differs with sub_fundamental_hpf");
    assert_eq!(sr0, sr1, "C3 silent press right differs with sub_fundamental_hpf");

    // Full C3 strike + release (speaking strings + strike noise + key-off noise).
    let note = [
        RenderEvent::new(0.0, Event::NoteOn { key: 48, vel: 90 }),
        RenderEvent::new(0.10, Event::NoteOff { key: 48, vel: 64 }),
    ];
    let (nl0, nr0) = render_to_buffer(&off, &note, 0.25);
    let (nl1, nr1) = render_to_buffer(&on, &note, 0.25);
    assert_eq!(nl0, nl1, "C3 note-on/off left differs with sub_fundamental_hpf");
    assert_eq!(nr0, nr1, "C3 note-on/off right differs with sub_fundamental_hpf");
}
