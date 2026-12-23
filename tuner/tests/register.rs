//! The register board's gate (`DECISIONS.md` 541): `presets/salamander-c5.toml`
//! against `data/salamander`, every recorded key at velocities 30-90, read by
//! [`piano_tuner::register`].
//!
//! Four things are asserted, in the shape the rest of this crate's gates have:
//!
//! * **the gate** — level by register and the strike's share above 4 kHz, each
//!   register mean inside its bar ([`Board::verdicts`]), on every one of the
//!   five (column, register) cells it names;
//! * **its falsification** — the same board with nothing changed but the
//!   hammer speed law `ab057c7` shipped (PR 7's, `bf6ccb7`), which must fail
//!   the strike column, because a gate nobody has seen fail is not a gate
//!   (`tuner/tests/melody.rs`'s own rule);
//! * **the known gap** — the body band at 200-500 ms, `#[ignore]`d with its
//!   distance in the reason, as `melody.rs` carries D488's — plus the guard that
//!   *is* asserted on it: with nothing changed but `fdn_t60_lf` put back to the
//!   0.4 s `ab057c7` shipped, the board must sit further from the recording
//!   there, by more than the register's own floor, so the fitted decay is
//!   pinned by a measurement and not only by a number in the preset.
//!
//! * **the upper bands by time** (`DECISIONS.md` 545) — the treble's shares of
//!   2-4 and 4-8 kHz and the tenor's of 4-8 kHz, over 0-30 and 30-100 ms, read
//!   at *every* key from C3 up (the unsampled ones against the reference
//!   player's transposition of their neighbour), inside bars from the same
//!   take-to-take floor; its falsification, the same instrument with every row
//!   the library did not measure taken back out (the engine's own colour, which
//!   is what a draw that carries no colour leaves standing); and its two known
//!   gaps, the top octave's 8-16 kHz and the tenor's 2-4 kHz.
//!
//! * **the presence board** (`DECISIONS.md` 564) — every recorded key from A1
//!   up, read **per channel** (each channel's power summed, never the
//!   fold-down): the 2-5 kHz share of the strike, tenor and treble, as the
//!   mean over keys and velocities of |engine - recording|, inside a bar from
//!   the same take-to-take floor; its falsification, the same instrument with
//!   every row from A1 up taken back out (the engine's own colour and decay);
//!   and the sustain as a known gap.
//!
//! Every test skips when `data/salamander` is not in the tree, like every other
//! test that needs the library, and is `#[cfg_attr(debug_assertions, ignore)]`
//! like `tuner/tests/calibration.rs`'s gates: a board of 150 engine notes is a
//! release-mode measurement. Each board is measured once per run and shared.

use std::path::PathBuf;
use std::sync::OnceLock;

use piano_emulator::preset::{Preset, RegisterVelocityCurve, VelocityCurve};
use piano_tuner::realism::STEREO_PREROLL_SAMPLES;
use piano_tuner::register::{
    body_band, fit_law, law_cost, law_errors, law_slope, measure_law, measure_presence_uncached,
    measure_uncached, measure_upper_uncached, presence_column_name, read_from_onset,
    without_strike, Board, Keys, LawCell, LawRefusal, PresenceBoard, PresenceVerdict, Register,
    Statistic, UpperBoard, LAW_REACH_DB, PRESENCE_LOWEST_KEY, RENDER_S, UPPER_BANDS_HZ,
    UPPER_LOWEST_KEY, UPPER_WINDOWS_S, VELOCITIES,
};
use piano_tuner::renders::{EngineRenders, NoteSpec};
use piano_tuner::SAMPLE_RATE;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn sfz() -> Option<PathBuf> {
    let path = repo()
        .join("data/salamander")
        .join("SalamanderGrandPiano-V3+20200602.sfz");
    path.exists().then_some(path)
}

fn shipped_preset() -> Preset {
    Preset::load(&repo().join("presets/salamander-c5.toml")).expect("the measured preset loads")
}

/// The shipped preset with only its hammer speed law put back to the one
/// `ab057c7` shipped: PR 7's per-register curve, exactly as `bf6ccb7` wrote it.
fn with_ab057c7s_hammer_law(mut preset: Preset) -> Preset {
    let knots = |key, speeds: [f32; 5]| RegisterVelocityCurve {
        key,
        speeds: speeds.to_vec(),
    };
    preset.hammer.velocity_curve = VelocityCurve {
        velocities: vec![1.0, 32.0, 64.0, 96.0, 127.0],
        registers: vec![
            knots(36, [0.13, 0.58, 1.62, 3.65, 7.2]),
            knots(60, [0.13, 0.62, 1.65, 3.55, 6.3]),
            knots(84, [0.16, 0.68, 1.68, 3.4, 5.85]),
        ],
    };
    preset.validate().expect("ab057c7's curve is legal");
    preset
}

/// The shipped preset on the matched pre-`open_plate_v1` legacy FDN soundboard
/// (`open_plate = None`, `board_mix = 0.35`, `shelf_gain_db = -4.0`, carrying
/// the fitted `fdn_t60_lf = 0.65`).
fn with_legacy_fdn_board(mut preset: Preset) -> Preset {
    preset.soundboard.open_plate = None;
    preset.soundboard.board_mix = 0.35;
    preset.soundboard.shelf_gain_db = -4.0;
    preset.validate().expect("legacy FDN fixture is legal");
    preset
}

/// The matched legacy FDN fixture with `fdn_t60_lf` put back to the 0.4 s
/// `ab057c7` shipped (hand-set long before PR 7, and kept by it).
fn with_ab057c7s_board_decay(preset: Preset) -> Preset {
    let mut preset = with_legacy_fdn_board(preset);
    preset.soundboard.fdn_t60_lf = 0.4;
    preset.validate().expect("ab057c7's decay is legal");
    preset
}

/// The shipped `open_plate` preset with `fdn_t60_lf` perturbed to 0.4 s:
/// under the pure-acoustic finite open-plate radiator, legacy FDN parameters
/// must have zero effect on the rendered sound.
fn with_open_plate_fdn_perturbed(mut preset: Preset) -> Preset {
    preset.soundboard.fdn_t60_lf = 0.4;
    preset
        .validate()
        .expect("perturbed FDN field on open_plate is legal");
    preset
}

fn board(preset: &Preset) -> Board {
    let sfz = sfz().expect("checked by the caller");
    // Uncached on both sides: the reference cache is keyed on the instrument
    // definition and not on the samples, and a gate must not score a stale one.
    measure_uncached(preset, &sfz, &VELOCITIES).expect("the board measures")
}

fn shipped() -> Option<&'static Board> {
    static BOARD: OnceLock<Option<Board>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| board(&shipped_preset())))
        .as_ref()
}

fn old_hammer_law() -> Option<&'static Board> {
    static BOARD: OnceLock<Option<Board>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| board(&with_ab057c7s_hammer_law(shipped_preset()))))
        .as_ref()
}

fn legacy_fitted_board() -> Option<&'static Board> {
    static BOARD: OnceLock<Option<Board>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| board(&with_legacy_fdn_board(shipped_preset()))))
        .as_ref()
}

fn old_board_decay() -> Option<&'static Board> {
    static BOARD: OnceLock<Option<Board>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| board(&with_ab057c7s_board_decay(shipped_preset()))))
        .as_ref()
}

fn open_plate_fdn_perturbed() -> Option<&'static Board> {
    static BOARD: OnceLock<Option<Board>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| board(&with_open_plate_fdn_perturbed(shipped_preset()))))
        .as_ref()
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(salamander), not(debug_assertions)),
    ignore = "needs data/salamander"
)]
fn level_by_register_and_the_strikes_upper_share_are_inside_their_bars() {
    let Some(board) = shipped() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let report = board.report();
    println!("{report}");
    // Salamander records 30 keys; every one of them is read at every velocity.
    assert_eq!(
        board.cells.len(),
        30 * VELOCITIES.len(),
        "the board read {} cells\n{report}",
        board.cells.len()
    );
    // Every reading the board should have, it has, on all three sides: level
    // and strike share for every cell, the band under the note wherever the
    // key has one. A short or silent render reads NaN and would otherwise drop
    // out of a mean without a sound.
    let unread: Vec<String> = board
        .cells
        .iter()
        .flat_map(|c| {
            Statistic::ALL
                .into_iter()
                .filter(move |&s| s != Statistic::Body || body_band(c.key).is_some())
                .filter(|&s| !board.reads(c, s))
                .map(move |s| format!("key {} v{} {}", c.key, c.velocity, s.name()))
        })
        .collect();
    assert!(unread.is_empty(), "unread cells: {unread:?}\n{report}");
    let verdicts = board.verdicts();
    // Every cell the gate names must have been measured: a library missing a
    // register would otherwise pass by having nothing to judge.
    assert_eq!(
        verdicts.len(),
        5,
        "the gate judged {} of its 5 cells\n{report}",
        verdicts.len()
    );
    let failed: Vec<String> = verdicts
        .iter()
        .filter(|v| !v.pass)
        .map(|v| {
            format!(
                "{} {}: {:+.2} dB against a bar of {:.2}",
                v.statistic.name(),
                v.register.name(),
                v.value,
                v.bar
            )
        })
        .collect();
    assert!(failed.is_empty(), "{}\n{report}", failed.join("\n"));
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(salamander), not(debug_assertions)),
    ignore = "needs data/salamander"
)]
fn the_register_gate_fails_on_pr7s_hammer_law() {
    let Some(before) = old_hammer_law() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let report = before.report();
    println!("{report}");
    // The strike share is the column the hammer law moves, in both registers
    // it gates; nothing else differs from the shipped preset.
    let strike: Vec<_> = before
        .verdicts()
        .into_iter()
        .filter(|v| v.statistic == Statistic::StrikeHf)
        .collect();
    assert_eq!(strike.len(), 2, "{report}");
    for v in strike {
        assert!(
            !v.pass,
            "PR 7's hammer law passes the strike column in the {} ({:+.2} against \
             {:.2}), so that column does not test what it was written for\n{report}",
            v.register.name(),
            v.value,
            v.bar
        );
    }
}

/// How far the band under the note sits from the recording on the matched
/// pre-`open_plate_v1` legacy FDN fixture (`open_plate = None`,
/// `board_mix = 0.35`, `shelf_gain_db = -4.0`, `fdn_t60_lf = 0.65`), dB, by
/// register. A ratchet: the guard below refuses any change that moves the
/// legacy FDN fixture's column further out than this measured baseline by more
/// than the register's take-to-take floor.
///
/// Historically `(2.09, 4.12)` on `fafbb0e` before the OpenPlate refit;
/// re-baselined to `(2.89, 5.73)` for the refitted Salamander strings/hammer
/// rendered through the matched legacy FDN board. The tenor went from 2.89 to
/// 4.07 when the ringing segments were capped at the recordings' level: they had
/// put 1.2 dB into the band. The owner's decision (`DECISIONS.md` 672).
const BODY_AT_THE_FIT: [(Register, f64); 2] = [(Register::Tenor, 4.07), (Register::Treble, 5.73)];

/// The guard on the legacy FDN body-band fit (`DECISIONS.md` 538) and
/// FDN-invariance of the shipped `open_plate_v1` radiator.
///
/// The `open_plate_v1` soundboard is a finite 42.7 ms pure-acoustic radiator
/// with no legacy 0.65 s FDN ring-out tail (what follows it is `body_modes`), so `fdn_t60_lf` is inactive on
/// the shipped preset. Accordingly:
/// 1. On the matched legacy FDN fixture (`open_plate = None`, `board_mix = 0.35`,
///    `shelf_gain_db = -4.0`), the fitted `fdn_t60_lf = 0.65` still holds the
///    200-500 ms body band closer than the 0.4 s board `ab057c7` shipped by
///    more than each register's take-to-take floor.
/// 2. On the shipped `open_plate` preset, perturbing `fdn_t60_lf` from 0.65 s
///    to 0.40 s leaves both `Statistic::Body` and `Statistic::Level` invariant
///    within 1e-5 dB (zero legacy FDN bleed), while reporting the finite
///    radiator's 200-500 ms diagnostic.
#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(salamander), not(debug_assertions)),
    ignore = "needs data/salamander"
)]
fn the_fitted_board_decay_holds_the_body_band_closer_than_the_old_one() {
    let preset = shipped_preset();
    assert!(
        preset.soundboard.open_plate.is_some(),
        "the shipped preset must use the finite open_plate radiator"
    );
    let (Some(op_now), Some(op_perturbed), Some(legacy_now), Some(legacy_before)) = (
        shipped(),
        open_plate_fdn_perturbed(),
        legacy_fitted_board(),
        old_board_decay(),
    ) else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    for (register, at_the_fit) in BODY_AT_THE_FIT {
        let a = legacy_now
            .mean(register, None, Statistic::Body)
            .expect("cells");
        let b = legacy_before
            .mean(register, None, Statistic::Body)
            .expect("cells");
        let floor = legacy_now.floor(register, Statistic::Body).expect("cells");
        assert!(
            a.abs() <= at_the_fit + floor,
            "legacy FDN fixture {}: the band under the note reads {a:+.2} dB, out past \
             its {at_the_fit:.2} at the fit by more than the floor of {floor:.2}\n{}",
            register.name(),
            legacy_now.report()
        );
        assert!(
            b.abs() - a.abs() > floor,
            "legacy FDN fixture {}: the body band reads {a:+.2} dB against the 0.4 s \
             board's {b:+.2}, an improvement of {:.2} against a floor of {floor:.2}\n{}",
            register.name(),
            b.abs() - a.abs(),
            legacy_now.report()
        );
        // OpenPlate FDN-parameter invariance: changing fdn_t60_lf must have zero effect.
        let op_body = op_now
            .mean(register, None, Statistic::Body)
            .expect("cells");
        let op_body_pert = op_perturbed
            .mean(register, None, Statistic::Body)
            .expect("cells");
        let op_level = op_now
            .mean(register, None, Statistic::Level)
            .expect("cells");
        let op_level_pert = op_perturbed
            .mean(register, None, Statistic::Level)
            .expect("cells");
        assert!(
            (op_body - op_body_pert).abs() < 1e-5 && (op_level - op_level_pert).abs() < 1e-5,
            "open_plate {}: perturbing fdn_t60_lf changed Body ({op_body:+.6} -> \
             {op_body_pert:+.6}) or Level ({op_level:+.6} -> {op_level_pert:+.6})",
            register.name()
        );
    }
}

#[test]
#[ignore = "DECISIONS.md 538/541 known gap: on the shipped preset the share of the band under the note at 200-500 ms reads -4.8 dB in the tenor and -5.5 in the treble against bars of 1.4 (DECISIONS.md 660; -51 and -93 before the body modes rang on beside the open plate). The recording's share includes its room and floor. Run with --ignored --release to read the current distance"]
fn the_body_band_under_the_note_is_inside_its_bar() {
    let Some(board) = shipped() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let report = board.report();
    for v in board.known_gaps() {
        assert!(
            v.pass,
            "{} {}: {:+.2} dB against a bar of {:.2}\n{report}",
            v.statistic.name(),
            v.register.name(),
            v.value,
            v.bar
        );
    }
}

// ---------------------------------------------------------------------------
// The upper bands by time, at every key (`DECISIONS.md` 545)
// ---------------------------------------------------------------------------

/// The shipped preset with every row the library did not measure taken back
/// out: each key named in `notes.synthesized_texture` loses its gain row and
/// its splits, and plays the engine's own excitation. That is the colour a
/// drawn row with no tilt of its own leaves standing (`DECISIONS.md` 286). It
/// is not the parent of this change, which kept its drawn rows and read
/// +4.74 dB in the treble's 4-8 kHz over 0-30 ms on this board; this control
/// reads +3.86 there.
fn without_unmeasured_rows(mut preset: Preset) -> Preset {
    let drawn = preset.notes.synthesized_texture.clone();
    assert!(
        !drawn.is_empty(),
        "the shipped preset names no unmeasured rows"
    );
    for key in drawn {
        let i = usize::from(key - 21);
        if let Some(row) = preset.notes.partial_gains.get_mut(i) {
            row.clear();
        }
        if let Some(row) = preset.notes.false_beat.get_mut(i) {
            row.clear();
        }
    }
    preset.notes.synthesized_texture.clear();
    preset.validate().expect("taking rows out is still legal");
    preset
}

fn upper(preset: &Preset) -> UpperBoard {
    let sfz = sfz().expect("checked by the caller");
    measure_upper_uncached(preset, &sfz, &VELOCITIES).expect("the upper board measures")
}

fn shipped_upper() -> Option<&'static UpperBoard> {
    static BOARD: OnceLock<Option<UpperBoard>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| upper(&shipped_preset())))
        .as_ref()
}

fn colourless_upper() -> Option<&'static UpperBoard> {
    static BOARD: OnceLock<Option<UpperBoard>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| upper(&without_unmeasured_rows(shipped_preset()))))
        .as_ref()
}

fn verdict_line(v: &piano_tuner::register::UpperVerdict) -> String {
    let (lo, hi) = UPPER_BANDS_HZ[v.band];
    let (a, b) = UPPER_WINDOWS_S[v.window];
    format!(
        "{} {}-{} kHz {:.0}-{:.0} ms: {:+.2} dB against a bar of {:.2}",
        v.register.name(),
        lo / 1000.0,
        hi / 1000.0,
        a * 1000.0,
        b * 1000.0,
        v.value,
        v.bar
    )
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(salamander), not(debug_assertions)),
    ignore = "needs data/salamander"
)]
fn the_upper_bands_of_every_key_are_inside_their_bars() {
    let Some(board) = shipped_upper() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let report = board.report();
    println!("{report}");
    let keys = usize::from(piano_emulator::types::HIGHEST_KEY - UPPER_LOWEST_KEY + 1);
    assert_eq!(
        board.cells.len(),
        keys * VELOCITIES.len(),
        "the board read {} cells\n{report}",
        board.cells.len()
    );
    // Every unsampled key is on the board — the whole point of it. Salamander
    // records every third key, 21 of the 61 from C3 up.
    let unsampled = board
        .cells
        .iter()
        .filter(|c| !c.recorded && c.velocity == VELOCITIES[0])
        .count();
    assert_eq!(
        unsampled,
        keys - 21,
        "unsampled keys read: {unsampled}\n{report}"
    );
    let verdicts = board.verdicts();
    assert_eq!(
        verdicts.len(),
        6,
        "the gate judged {} of its 6 cells\n{report}",
        verdicts.len()
    );
    // Every gated mean reads every cell it was written for, the unsampled
    // keys' and the recorded keys' at every velocity: a mean the recorded keys
    // alone carried would pass on exactly the defect this gate exists for.
    for v in &verdicts {
        for keys in [Keys::Unsampled, Keys::Recorded] {
            let cells = board
                .cells
                .iter()
                .filter(|c| Register::of(c.key) == v.register)
                .filter(|c| c.recorded == (keys == Keys::Recorded))
                .count();
            let read = board.count(v.register, None, keys, v.band, v.window);
            assert!(
                cells > 0 && read == cells,
                "{}: {keys:?} keys read {read} of {cells} cells\n{report}",
                verdict_line(v)
            );
        }
    }
    let failed: Vec<String> = verdicts
        .iter()
        .filter(|v| !v.pass)
        .map(verdict_line)
        .collect();
    assert!(failed.is_empty(), "{}\n{report}", failed.join("\n"));
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(salamander), not(debug_assertions)),
    ignore = "needs data/salamander"
)]
fn the_upper_band_gate_fails_on_rows_that_carry_no_colour() {
    let Some(before) = colourless_upper() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let report = before.report();
    println!("{report}");
    // The treble is where the drawn rows left the engine's own colour
    // standing, and every cell the gate names there must see it.
    let treble: Vec<_> = before
        .verdicts()
        .into_iter()
        .filter(|v| v.register == Register::Treble)
        .collect();
    assert_eq!(treble.len(), 4, "{report}");
    for v in treble {
        // Over the bar on the bright side: the defect was too much upper band,
        // and a reading too dark would be a different failure.
        assert!(
            v.value > v.bar,
            "the engine's own colour passes the upper-band gate at {}, so the column \
             does not test what it was written for\n{report}",
            verdict_line(&v)
        );
    }
}

#[test]
#[ignore = "DECISIONS.md 545 known gap: the top octave's 8-16 kHz reads about -1.5 dB over 30-100 ms and +5.6 over 100-500 ms against bars of 1.5 and 1.6 on the shipped preset, per channel (DECISIONS.md 571-573; +10.8 and +14.9 on the fold-down before the colour stage), growing with velocity: the presence stage closes the top octave's tails on the recording's room noise, and reading them against that noise instead switches C8 off before 3 s (DECISIONS.md 574). Run with --ignored --release to read the current distance"]
fn the_top_octaves_upper_band_is_inside_its_bar() {
    known_gap(Register::Top);
}

#[test]
#[ignore = "DECISIONS.md 545 known gap: the tenor's 2-4 kHz read about -5.2 dB over 0-30 ms and -5.8 over 30-100 ms against bars of 3.0 on the fold-down before the presence stage; per channel on the shipped preset it reads -1.2 and -0.6 against 3.0 and 2.9, inside (DECISIONS.md 573), and is left ignored for the owner to promote. Run with --ignored --release to read the current distance"]
fn the_tenors_2_to_4_khz_is_inside_its_bar() {
    known_gap(Register::Tenor);
}

fn known_gap(register: Register) {
    let Some(board) = shipped_upper() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let report = board.report();
    let gaps: Vec<_> = board
        .known_gaps()
        .into_iter()
        .filter(|v| v.register == register)
        .collect();
    assert_eq!(gaps.len(), 2, "{report}");
    for v in gaps {
        assert!(v.pass, "{}\n{report}", verdict_line(&v));
    }
}

// ---------------------------------------------------------------------------
// Each recorded key's presence, per channel (`DECISIONS.md` 564)
// ---------------------------------------------------------------------------

/// The shipped preset with every key's `partial_gains` and
/// `partial_sigma_scale` row from [`PRESENCE_LOWEST_KEY`] up taken back out:
/// the engine's own colour and decay at every key the presence stage closes.
fn without_presence_rows(mut preset: Preset) -> Preset {
    for key in PRESENCE_LOWEST_KEY..=piano_emulator::types::HIGHEST_KEY {
        let i = usize::from(key - 21);
        for table in [
            &mut preset.notes.partial_gains,
            &mut preset.notes.partial_sigma_scale,
        ] {
            if let Some(row) = table.get_mut(i) {
                row.clear();
            }
        }
    }
    preset.validate().expect("taking rows out is still legal");
    preset
}

fn presence(preset: &Preset) -> PresenceBoard {
    let sfz = sfz().expect("checked by the caller");
    measure_presence_uncached(preset, &sfz, &VELOCITIES).expect("the presence board measures")
}

fn shipped_presence() -> Option<&'static PresenceBoard> {
    static BOARD: OnceLock<Option<PresenceBoard>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| presence(&shipped_preset())))
        .as_ref()
}

fn bare_presence() -> Option<&'static PresenceBoard> {
    static BOARD: OnceLock<Option<PresenceBoard>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| presence(&without_presence_rows(shipped_preset()))))
        .as_ref()
}

fn presence_line(v: &PresenceVerdict) -> String {
    format!(
        "{} {}: mean |engine - recording| {:.2} dB (signed {:+.2}) over {} cells against a bar of {:.2}",
        v.register.name(),
        presence_column_name(v.column),
        v.value,
        v.signed,
        v.read,
        v.bar
    )
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(salamander), not(debug_assertions)),
    ignore = "needs data/salamander"
)]
fn every_recorded_keys_strike_presence_is_inside_its_bar() {
    let Some(board) = shipped_presence() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let report = board.report();
    println!("{report}");
    // Every recorded key from A1 up at every velocity: Salamander records
    // every third key, 26 of them from A1.
    assert_eq!(board.cells.len(), 26 * VELOCITIES.len(), "{report}");
    let verdicts = board.verdicts();
    assert_eq!(verdicts.len(), 2, "{report}");
    for v in &verdicts {
        // every key of the register at every velocity is read
        let cells = board
            .cells
            .iter()
            .filter(|c| Register::of(c.key) == v.register)
            .count();
        assert_eq!(v.read, cells, "{}\n{report}", presence_line(v));
    }
    let failed: Vec<String> = verdicts
        .iter()
        .filter(|v| !v.pass)
        .map(presence_line)
        .collect();
    assert!(failed.is_empty(), "{}\n{report}", failed.join("\n"));
}

/// A preset's second partial stands where its recordings have it against the
/// fundamental, over the strike, within 4 dB on average in each register. Fitted
/// on the mono sum of a spaced pair these were up to 16 dB off (`DECISIONS.md`
/// 671, 674).
fn the_fundamentals_hold_their_place(name: &str, sfz: &str) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let preset = Preset::load(&root.join(format!("presets/{name}.toml"))).expect("loads");
    let sfz = root.join("data").join(sfz);
    let board = measure_presence_uncached(&preset, &sfz, &VELOCITIES).expect("the board measures");
    let read: Vec<PresenceVerdict> = board
        .all()
        .into_iter()
        .filter(|v| presence_column_name(v.column) == "p2 re p1 0-100 ms")
        .filter(|v| matches!(v.register, Register::Bass | Register::Tenor | Register::Treble))
        .collect();
    assert_eq!(read.len(), 3);
    for v in &read {
        let register = v.register.name();
        println!("{name}, {register}: {:.2} dB off (limit 4)", v.value);
    }
    assert!(read.iter().all(|v| v.read > 0 && v.value < 4.0), "{name}");
}

/// The mono fit read 5.2, 4.7 and 12.8 dB here, bass to treble; now 1.5, 1.3, 3.0.
#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(vcsl), not(debug_assertions)),
    ignore = "needs data/vcsl-knight-upright"
)]
fn the_uprights_fundamentals_hold_their_place() {
    the_fundamentals_hold_their_place(
        "upright-parlour",
        "vcsl-knight-upright/vcsl-knight-upright.sfz",
    );
}

/// The mono fit read 1.9, 6.3 and 16.5 dB here; now 0.4, 0.3 and 2.6.
#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(bitklavier), not(debug_assertions)),
    ignore = "needs data/bitklavier-piano-bar"
)]
fn the_grands_fundamentals_hold_their_place() {
    the_fundamentals_hold_their_place(
        "concert-grand-d",
        "bitklavier-piano-bar/bitklavier-piano-bar.sfz",
    );
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(salamander), not(debug_assertions)),
    ignore = "needs data/salamander"
)]
fn the_presence_gate_fails_on_the_engines_own_colour() {
    let Some(board) = bare_presence() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let report = board.report();
    println!("{report}");
    let verdicts = board.verdicts();
    assert_eq!(verdicts.len(), 2, "{report}");
    for v in verdicts {
        // read, and over the bar: a register that read nothing also fails, and
        // would show nothing about the rows
        let cells = board
            .cells
            .iter()
            .filter(|c| Register::of(c.key) == v.register)
            .count();
        assert_eq!(v.read, cells, "{}\n{report}", presence_line(&v));
        assert!(
            v.value > v.bar,
            "the engine's own colour passes the presence gate at {}, so the board does \
             not test what it was written for\n{report}",
            presence_line(&v)
        );
    }
}

#[test]
#[ignore = "DECISIONS.md 564 known gap: the 2-5 kHz share of the sustain (200-1000 ms) reads a mean |engine - recording| of 5.88 dB in the tenor and 4.41 in the treble against bars of 2.25 and 1.76 (signed -4.89 and -0.26): one gain and one rate per partial cannot follow the recordings' decay shape, and one row cannot follow the engine's velocity law of colour (darker than the recording at soft velocities, brighter at loud). Run with --ignored --release to read the current distance"]
fn every_recorded_keys_sustain_presence_is_inside_its_bar() {
    let Some(board) = shipped_presence() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let report = board.report();
    let sustain_2_5k = piano_tuner::register::PRESENCE_PER_WINDOW + 1;
    let failed: Vec<String> = board
        .all()
        .into_iter()
        .filter(|v| {
            v.column == sustain_2_5k && matches!(v.register, Register::Tenor | Register::Treble)
        })
        .filter(|v| !v.pass)
        .map(|v| presence_line(&v))
        .collect();
    assert!(failed.is_empty(), "{}\n{report}", failed.join("\n"));
}

// ---------------------------------------------------------------------------
// The strike's velocity law (`DECISIONS.md` 583-585)
// ---------------------------------------------------------------------------

/// How far the falsification moves the shipped `[noise.strike] velocity_db`, dB
/// per unit of drive. It used to put back 43.90, the value from before the law
/// was fitted, and the law now asks for 43.18 (`DECISIONS.md` 672): the old
/// value is no longer a wrong one.
const LAW_PUT_OUT_BY_DB: f32 = -6.0;

/// How far from the recording's the shipped preset's strike column may stand
/// across velocity, as the change to `velocity_db` the fit would still ask for, dB
/// per unit of drive. One is half a decibel of event at velocity 30 — a fifth
/// of the tenor's take-to-take floor on that column. The recipe runs the law
/// last, and over its own output it asks for a hundredth of this
/// (`DECISIONS.md` 584).
const LAW_TOLERANCE_DB: f64 = 1.0;

fn law_cells(preset: &Preset, board: &Board) -> Vec<LawCell> {
    measure_law(board, preset, &EngineRenders::off())
}

/// **The law is the recording's**: over its own preset, the fit asks for
/// nothing.
#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(salamander), not(debug_assertions)),
    ignore = "needs data/salamander"
)]
fn the_strikes_velocity_law_is_the_recordings() {
    let Some(board) = shipped() else {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    };
    let preset = shipped_preset();
    let cells = law_cells(&preset, board);
    // every recorded key of the bass, tenor and treble at every velocity
    assert_eq!(cells.len(), 25 * VELOCITIES.len());
    let errors = law_errors(&cells, 0.0);
    let delta = fit_law(&cells).expect("a law inside the reach");
    assert!(
        delta.abs() <= LAW_TOLERANCE_DB,
        "the strike column is not on the recording's across velocity: the fit asks \
         velocity_db to move {delta:+.2} dB per unit of drive (rms {:.2} dB, slope {:+.2} dB \
         per 60 velocity steps); engine minus recording by velocity {errors:?}",
        law_cost(&cells, 0.0).sqrt(),
        law_slope(&cells, 0.0) * 60.0 / 127.0
    );
}

/// Its falsification: the shipped preset with nothing changed but its
/// `velocity_db`, put out by [`LAW_PUT_OUT_BY_DB`], which the same fit must
/// refuse and put back.
#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(
    all(not(salamander), not(debug_assertions)),
    ignore = "needs data/salamander"
)]
fn the_strike_law_gate_fails_on_a_law_that_is_put_out() {
    if sfz().is_none() {
        panic!("data/salamander is missing: run data/fetch_salamander.sh");
    }
    let mut before = shipped_preset();
    before.noise.strike.velocity_db += LAW_PUT_OUT_BY_DB;
    let put_out = before.noise.strike.velocity_db;
    let cells = law_cells(&before, &board(&before));
    let delta = fit_law(&cells).expect("a law inside the reach");
    assert!(
        delta.abs() > LAW_TOLERANCE_DB,
        "velocity_db {put_out} passes the strike-law gate (the fit asks \
         for {delta:+.2}), so the gate does not test what it was written for"
    );
    // And it asks for the law that shipped, not merely for a change: a fit
    // that returned the wrong sign, or no minimum at all, fails here.
    let shipped = f64::from(shipped_preset().noise.strike.velocity_db);
    let landed = f64::from(put_out) + delta;
    assert!(
        (landed - shipped).abs() <= LAW_TOLERANCE_DB,
        "from velocity_db {put_out} the fit lands on {landed:.2}, not on the \
         shipped {shipped:.2}"
    );
    assert!(law_cost(&cells, delta) < law_cost(&cells, 0.0));
}

/// One engine note split the way the law splits it, without a recording: the
/// arithmetic below is the engine's alone and needs no library.
fn engine_cell(preset: &Preset, key: u8, velocity: u8) -> LawCell {
    let spec = NoteSpec::new(key, velocity, RENDER_S, STEREO_PREROLL_SAMPLES);
    let renders = EngineRenders::off();
    let engine = renders.note(preset, spec);
    let tone = renders.note(&without_strike(preset), spec).channels;
    let burst = engine
        .channels
        .iter()
        .zip(&tone)
        .map(|(e, t)| e.iter().zip(t).map(|(&a, &b)| a - b).collect())
        .collect();
    LawCell {
        key,
        velocity,
        recording: f64::NAN,
        tone,
        burst,
    }
}

/// **The fit's arithmetic is the engine's**: re-levelling the event inside the
/// fit reads what a render of the re-levelled preset reads, because the event
/// is linear in its own level all the way to the capsules (`DECISIONS.md` 338).
/// One soft note, where the slope acts most.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "a render comparison is only meaningful in --release"
)]
fn re_levelling_the_event_reads_what_a_render_of_it_reads() {
    let preset = shipped_preset();
    let cell = engine_cell(&preset, 60, VELOCITIES[0]);
    let delta = 12.0;
    let mut moved = preset.clone();
    moved.noise.strike.velocity_db -= delta as f32;
    let render = EngineRenders::off().note(
        &moved,
        NoteSpec::new(cell.key, cell.velocity, RENDER_S, STEREO_PREROLL_SAMPLES),
    );
    let rendered = read_from_onset(&render.channels, f64::from(SAMPLE_RATE), cell.key).strike_hf_db;
    let predicted = cell.engine_at(-delta);
    assert!(
        (rendered - predicted).abs() < 0.05,
        "C4 at velocity {}: the fit predicts {predicted:+.3} dB with velocity_db moved by \
         {:+.1} and a render of that preset reads {rendered:+.3}",
        cell.velocity,
        -delta
    );
    // and the move is not nothing, or the comparison above shows nothing
    assert!((predicted - cell.engine_at(0.0)).abs() > 0.5);
}

/// Past the safety limiter the re-levelling no longer stands for a render, and
/// the fit neither answers from such a sum nor is stopped by one: one C4,
/// scaled as a whole (the strike share is a ratio, so its reading does not
/// move until the limiter bends it) and fitted against its own reading, whose
/// law is therefore the one it has.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "a render comparison is only meaningful in --release"
)]
fn the_law_refuses_cells_the_limiter_would_bend() {
    let limit = piano_emulator::soundboard::LIMIT_THRESHOLD;
    let mut cell = engine_cell(&shipped_preset(), 60, VELOCITIES[0]);
    cell.recording = cell.engine_at(0.0);
    let unbent = fit_law(std::slice::from_ref(&cell)).expect("the unbent cell fits");
    assert!(unbent.abs() < 0.5, "it fits its own law, not {unbent:+.2}");
    let scaled = |cell: &LawCell, by: f32| {
        let mut out = cell.clone();
        for channel in out.tone.iter_mut().chain(out.burst.iter_mut()) {
            for x in channel.iter_mut() {
                *x *= by;
            }
        }
        out
    };

    // A cell whose own render reached the limiter stands for no render at all.
    let bent = scaled(&cell, 1.2 * limit / cell.peak_at(0.0));
    assert!(bent.peak_at(0.0) > limit);
    assert_eq!(
        fit_law(std::slice::from_ref(&bent)),
        Err(LawRefusal::UnusableCell)
    );

    // One whose render is clear but whose louder laws would reach it is still
    // fitted: those laws are not candidates, and the answer is among the rest.
    // Its event is made to carry its peak, so that a louder law moves the peak.
    let peak = |channels: &[Vec<f32>]| channels.iter().flatten().fold(0f32, |m, &x| m.max(x.abs()));
    let by = 10.0 * peak(&cell.tone) / peak(&cell.burst);
    let mut loud_event = cell.clone();
    for channel in &mut loud_event.burst {
        for x in channel.iter_mut() {
            *x *= by;
        }
    }
    loud_event.recording = loud_event.engine_at(0.0);
    let own = fit_law(std::slice::from_ref(&loud_event)).expect("it fits its own law");
    let soft_loud = -LAW_REACH_DB;
    let near = scaled(&loud_event, 1.1 * limit / loud_event.peak_at(soft_loud));
    assert!(near.peak_at(soft_loud) > limit && near.peak_at(0.0) < limit);
    assert!(near.engine_at(soft_loud).is_nan());
    let delta = fit_law(std::slice::from_ref(&near)).expect("the clear laws are fitted");
    assert!((delta - own).abs() < 0.05, "{delta:+.3} against {own:+.3}");

    // And a cell whose event is silent cannot show what a louder law would
    // trigger.
    let mut silent = cell.clone();
    for channel in &mut silent.burst {
        channel.fill(0.0);
    }
    assert_eq!(
        fit_law(std::slice::from_ref(&silent)),
        Err(LawRefusal::UnusableCell)
    );
}

/// Every top-octave key (C7–C8, MIDI 96–108) of the shipped Salamander preset
/// must keep its effective fundamental decay rate
/// `partial_sigma(1) * partial_sigma_scale[0]` at or below
/// `MAX_TOP_OCTAVE_P1_SIGMA` (4.9 s⁻¹), preventing premature switch-off before
/// 3 s (`DECISIONS.md` 574).
#[test]
fn the_top_octave_fundamental_decay_rate_stays_within_the_ceiling() {
    let preset = shipped_preset();
    let limit = f64::from(piano_tuner::estimate::presence::MAX_TOP_OCTAVE_P1_SIGMA);
    for key in 96..=108u8 {
        let p1_sigma = f64::from(preset.string_params(key).partial_sigma(1));
        let ps0 = f64::from(
            preset
                .notes
                .partial_sigma_scale
                .get(usize::from(key - 21))
                .and_then(|row| row.first().copied())
                .unwrap_or(1.0),
        );
        let eff = p1_sigma * ps0;
        assert!(
            eff <= limit,
            "MIDI key {key}: fundamental decay rate partial_sigma(1)*ps[0] = {eff:.6} s^-1 \
             exceeds MAX_TOP_OCTAVE_P1_SIGMA ({limit:.2} s^-1)"
        );
    }
}
