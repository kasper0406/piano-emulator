//! **Is any key of a shipped preset louder or quieter than the keys around it
//! by more than a real piano's are?** (`DECISIONS.md` 632)
//!
//! Every shipped preset, all 88 keys at three velocities, each key's level as
//! the level stage reads it (`estimate::level::head_level_db`) against its own
//! neighbours' line and against the key before it. No recording is needed: the
//! bars are two pianos' own numbers, kept as constants here, and re-measured
//! from the libraries where those are in the tree.

use std::path::PathBuf;

use piano_tuner::checks::level::{
    bar, complaints, engine_levels, readings, Departure, Piano, Reading, Step, KNIGHT, SALAMANDER,
};
use piano_tuner::checks::shipped;
use piano_tuner::estimate::level::{head_level_db, EVENNESS_VELOCITIES, HEAD_S};
use piano_tuner::{SampleLibrary, Sampler, SamplerEvent, TimedEvent, SAMPLE_RATE};
use rayon::prelude::*;

/// A shipped preset, its bar, and its readings known to be over it.
type Row = (&'static str, &'static Piano, &'static [Reading]);

/// The presets in the tree and what is known to be over the bar in each.
/// Nothing is, since the refit of `DECISIONS.md` 671.
const SHIPPED: [Row; 11] = [
    ("salamander-c5", &SALAMANDER, &[]),
    ("concert-grand-d", &SALAMANDER, &[]),
    ("upright-parlour", &KNIGHT, &[]),
    ("default", &SALAMANDER, &[]),
    ("bright-stage", &SALAMANDER, &[]),
    ("felt-intimate", &SALAMANDER, &[]),
    ("vintage-honkytonk", &SALAMANDER, &[]),
    ("warm-grand", &SALAMANDER, &[]),
    ("felt-upright", &SALAMANDER, &[]),
    ("fortepiano", &SALAMANDER, &[]),
    ("small-grand", &SALAMANDER, &[]),
];

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

#[test]
fn no_key_of_a_shipped_preset_stands_out_more_than_a_real_pianos_does() {
    let mut failed = Vec::new();
    for (name, piano, known) in SHIPPED {
        let levels = engine_levels(&shipped(name));
        for line in complaints(&levels, piano, known) {
            failed.push(format!("{name}: {line}"));
        }
        for (kind, key, velocity, db) in known {
            println!("{name}: known gap, {kind:?} key {key} v{velocity} {db:+.1} dB");
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The gate sees a key that is 8 dB hot, a run of keys that is 8 dB down (as a
/// departure or as the step at its edge), and passes the preset they are made
/// from.
#[test]
fn the_evenness_gate_fails_on_an_uneven_compass() {
    let levels = engine_levels(&shipped("default"));
    assert_eq!(complaints(&levels, &SALAMANDER, &[]), Vec::<String>::new());
    let moved = |keys: std::ops::RangeInclusive<u8>, by: f64| -> Vec<Vec<(u8, f64)>> {
        levels
            .iter()
            .map(|l| {
                l.iter()
                    .map(|&(k, db)| (k, if keys.contains(&k) { db + by } else { db }))
                    .collect()
            })
            .collect()
    };
    for piano in [&SALAMANDER, &KNIGHT] {
        assert!(!complaints(&moved(60..=60, 8.0), piano, &[]).is_empty());
        assert!(!complaints(&moved(97..=108, -8.0), piano, &[]).is_empty());
    }
}

/// The bars are what the recordings read.
fn bars_are_the_recordings_own(piano: &Piano) {
    let sfz = piano_tuner::adapter::instrument_path(&repo().join(piano.data)).expect("a map");
    let library = SampleLibrary::from_sfz(&sfz).expect("the library reads");
    let keys: Vec<u8> = library.keys().collect();
    let levels: Vec<Vec<(u8, f64)>> = EVENNESS_VELOCITIES
        .iter()
        .map(|&vel| {
            keys.par_iter()
                .map(|&key| {
                    let mut sampler = Sampler::new(&sfz).expect("the reference player builds");
                    let strike = TimedEvent::new(0.0, SamplerEvent::NoteOn { key, vel });
                    // The recordings lead in by up to 0.1 s.
                    let note = sampler.render(&[strike], HEAD_S + 0.4).expect("renders");
                    let channels: Vec<&[f32]> =
                        note.channels.iter().map(Vec::as_slice).collect();
                    (key, head_level_db(&channels, f64::from(SAMPLE_RATE)))
                })
                .collect()
        })
        .collect();
    for kind in [Departure, Step] {
        let (_, key, _, db) = readings(&levels, kind)
            .into_iter()
            .max_by(|a, b| a.3.abs().total_cmp(&b.3.abs()))
            .expect("recorded keys");
        println!("{}: worst {kind:?} {db:+.2} dB at key {key}", piano.data);
        assert!(
            (db.abs() - bar(piano, kind)).abs() < 0.01,
            "{}: the worst {kind:?} is {db:+.3} dB at key {key}, and the bar is {:.2}",
            piano.data,
            bar(piano, kind)
        );
    }
}

#[test]
#[cfg_attr(not(salamander), ignore = "needs data/salamander")]
fn the_salamanders_evenness_bars_are_its_recordings_own() {
    bars_are_the_recordings_own(&SALAMANDER);
}

#[test]
#[cfg_attr(not(vcsl), ignore = "needs data/vcsl-knight-upright")]
fn the_knights_evenness_bars_are_its_recordings_own() {
    bars_are_the_recordings_own(&KNIGHT);
}
