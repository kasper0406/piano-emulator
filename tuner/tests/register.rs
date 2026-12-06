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
//! Every test skips when `data/salamander` is not in the tree, like every other
//! test that needs the library, and is `#[cfg_attr(debug_assertions, ignore)]`
//! like `tuner/tests/calibration.rs`'s gates: a board of 150 engine notes is a
//! release-mode measurement. Each board is measured once per run and shared.

use std::path::PathBuf;
use std::sync::OnceLock;

use piano_emulator::preset::{Preset, RegisterVelocityCurve, VelocityCurve};
use piano_tuner::register::{body_band, measure_uncached, Board, Register, Statistic, VELOCITIES};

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

/// The shipped preset with only `fdn_t60_lf` put back to the 0.4 s `ab057c7`
/// shipped (hand-set long before PR 7, and kept by it).
fn with_ab057c7s_board_decay(mut preset: Preset) -> Preset {
    preset.soundboard.fdn_t60_lf = 0.4;
    preset.validate().expect("ab057c7's decay is legal");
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

fn old_board_decay() -> Option<&'static Board> {
    static BOARD: OnceLock<Option<Board>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| board(&with_ab057c7s_board_decay(shipped_preset()))))
        .as_ref()
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
fn level_by_register_and_the_strikes_upper_share_are_inside_their_bars() {
    let Some(board) = shipped() else {
        eprintln!("no data/salamander in this tree; skipping the register gate");
        return;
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
fn the_register_gate_fails_on_pr7s_hammer_law() {
    let Some(before) = old_hammer_law() else {
        eprintln!("no data/salamander in this tree; skipping the register falsification");
        return;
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

/// How far the band under the note sat from the recording when `fdn_t60_lf`
/// was fitted (`DECISIONS.md` 538), dB, by register. A ratchet: the guard
/// below refuses any change that moves the column further out than this by
/// more than the register's floor, and these come down when the gap does.
const BODY_AT_THE_FIT: [(Register, f64); 2] = [(Register::Tenor, 3.88), (Register::Treble, 5.88)];

/// The guard on the known gap below. Whatever the band under the note's
/// distance from the recording, (i) the fitted `fdn_t60_lf` must hold it
/// closer than the 0.4 s board `ab057c7` shipped, with nothing else changed,
/// by more than the register's own take-to-take floor, and (ii) it must not
/// sit further out than it did at the fit by more than that floor — so a
/// decay halfway back to 0.4 s fails here too, not only the whole way.
#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
fn the_fitted_board_decay_holds_the_body_band_closer_than_the_old_one() {
    let (Some(now), Some(before)) = (shipped(), old_board_decay()) else {
        eprintln!("no data/salamander in this tree; skipping the body-band guard");
        return;
    };
    for (register, at_the_fit) in BODY_AT_THE_FIT {
        let a = now.mean(register, None, Statistic::Body).expect("cells");
        let b = before.mean(register, None, Statistic::Body).expect("cells");
        let floor = now.floor(register, Statistic::Body).expect("cells");
        assert!(
            a.abs() <= at_the_fit + floor,
            "{}: the band under the note reads {a:+.2} dB, out past its {at_the_fit:.2} at \
             the fit by more than the floor of {floor:.2}\n{}",
            register.name(),
            now.report()
        );
        assert!(
            b.abs() - a.abs() > floor,
            "{}: the body band reads {a:+.2} dB against the 0.4 s board's {b:+.2}, an \
             improvement of {:.2} against a floor of {floor:.2}\n{}",
            register.name(),
            b.abs() - a.abs(),
            now.report()
        );
    }
}

#[test]
#[ignore = "DECISIONS.md 538/541 known gap: the share of the band under the note at 200-500 ms reads about -5.9 dB in the treble against a bar of 1.6 and -3.9 in the tenor against 1.5 on the shipped preset. fdn_t60_lf 0.8 s reads this column closed, but only by averaging a 31-125 Hz still short with a 125-250 Hz 9 dB over; the residual is the shape of the board's low band. Run with --ignored --release to read the current distance"]
fn the_body_band_under_the_note_is_inside_its_bar() {
    let Some(board) = shipped() else {
        eprintln!("no data/salamander in this tree; skipping the body-band gap");
        return;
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
