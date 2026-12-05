//! The register board's gate (`DECISIONS.md` 541): `presets/salamander-c5.toml`
//! against `data/salamander`, every recorded key at velocities 30-90, read by
//! [`piano_tuner::register`].
//!
//! Three things are asserted, in the shape the rest of this crate's gates have:
//!
//! * **the gate** — level by register and the strike's share above 4 kHz, each
//!   register mean inside its bar ([`Board::verdicts`]);
//! * **its falsification** — the same board on the shipped preset with the
//!   hammer speed law, LF corner and board LF decay `ab057c7` shipped put back
//!   (PR 7's, `bf6ccb7`, and the 0.4 s it kept), which must fail it, because a
//!   gate nobody has seen fail is not a gate (`tuner/tests/melody.rs`'s own
//!   rule);
//! * **the known gap** — the body band at 200-500 ms, `#[ignore]`d with its
//!   distance in the reason, as `melody.rs` carries D488's — plus the guard that
//!   *is* asserted on it: the recalibration must sit closer to the recording
//!   there than PR 7 did, by more than the register's own floor.
//!
//! Every test skips when `data/salamander` is not in the tree, like every other
//! test that needs the library, and is `#[cfg_attr(debug_assertions, ignore)]`
//! like `tuner/tests/calibration.rs`'s gates: a board of 150 engine notes is a
//! release-mode measurement.

use std::path::PathBuf;
use std::sync::OnceLock;

use piano_emulator::preset::{Preset, RegisterVelocityCurve, VelocityCurve};
use piano_tuner::register::{measure, Board, Register, Statistic, VELOCITIES};
use piano_tuner::renders::EngineRenders;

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

/// The shipped preset with the three values that are scalars or short knot
/// lists put back exactly as `ab057c7` shipped them: PR 7's per-register
/// velocity curve and `lf_radiation_hz` 92 (`bf6ccb7`), and `fdn_t60_lf` 0.4,
/// hand-set long before PR 7 and kept by it. PR 7's other change that this
/// recalibration undoes, the bridge-gain ramp, is an 88-entry table and is
/// left restored: the falsification does not need it, and leaving it out
/// makes the variant fail on the hammer and the board alone.
fn with_pr7s_values(mut preset: Preset) -> Preset {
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
    preset.soundboard.lf_radiation_hz = 92.0;
    preset.soundboard.fdn_t60_lf = 0.4;
    preset.validate().expect("ab057c7's values are legal");
    preset
}

fn board(preset: &Preset) -> Board {
    let sfz = sfz().expect("checked by the caller");
    measure(preset, &sfz, &VELOCITIES, &EngineRenders::off()).expect("the board measures")
}

fn shipped() -> Option<&'static Board> {
    static BOARD: OnceLock<Option<Board>> = OnceLock::new();
    BOARD
        .get_or_init(|| sfz().map(|_| board(&shipped_preset())))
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
    let failed: Vec<String> = board
        .verdicts()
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
fn the_register_gate_fails_on_pr7s_hammer_law_and_board() {
    if sfz().is_none() {
        eprintln!("no data/salamander in this tree; skipping the register falsification");
        return;
    }
    let before = board(&with_pr7s_values(shipped_preset()));
    let report = before.report();
    println!("{report}");
    // The strike share is the column the hammer law moves, in both registers
    // it gates: PR 7's faster hammer read +7.3 and +4.6 dB here on `ab057c7`.
    for v in before.verdicts() {
        if v.statistic == Statistic::StrikeHf {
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
}

/// The guard on the known gap below: whatever the body band's distance from
/// the recording, the recalibration's `fdn_t60_lf` must hold it closer than PR
/// 7's board did, by more than the register's own take-to-take floor.
#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
fn the_body_band_sits_closer_to_the_recording_than_pr7_left_it() {
    let Some(now) = shipped() else {
        eprintln!("no data/salamander in this tree; skipping the body-band guard");
        return;
    };
    let before = board(&with_pr7s_values(shipped_preset()));
    for register in [Register::Tenor, Register::Treble] {
        let a = now.mean(register, None, Statistic::Body).expect("cells");
        let b = before.mean(register, None, Statistic::Body).expect("cells");
        let floor = now.floor(register, Statistic::Body).expect("cells");
        assert!(
            b.abs() - a.abs() > floor,
            "{}: the body band reads {a:+.2} dB against PR 7's {b:+.2}, an improvement \
             of {:.2} against a floor of {floor:.2}\n{}",
            register.name(),
            b.abs() - a.abs(),
            now.report()
        );
    }
}

#[test]
#[ignore = "DECISIONS.md 538/541 known gap: the treble's 50-250 Hz share at 200-500 ms reads about -6.0 dB against a bar of 1.6 (tenor -1.6 against 1.0) on the shipped preset; one fdn_t60_lf for the whole low band cannot close it without putting 250-630 Hz over the recording. Run with --ignored --release to read the current distance"]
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
