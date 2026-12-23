//! **Is any key of a shipped preset louder or quieter than the keys around it
//! by more than a real piano's are?** (`DECISIONS.md` 632)
//!
//! Every shipped preset, all 88 keys at three velocities, each key's level as
//! the level stage reads it (`estimate::level::head_level_db`) against its own
//! neighbours' line and against the key before it. No recording is needed: the
//! bars are two pianos' own numbers, kept as constants here, and re-measured
//! from the libraries where those are in the tree.

use std::path::PathBuf;

use piano_emulator::preset::Preset;
use piano_emulator::types::{HIGHEST_KEY, LOWEST_KEY};
use piano_tuner::estimate::level::{
    departures_db, head_level_db, steps_db, EVENNESS_VELOCITIES, HEAD_S,
};
use piano_tuner::renders::engine_level_db;
use piano_tuner::{SampleLibrary, Sampler, SamplerEvent, TimedEvent, SAMPLE_RATE};
use rayon::prelude::*;

/// How uneven a real piano is: the furthest any of its recorded keys stands
/// from its neighbours, and the largest step between two adjacent recorded
/// keys, dB, over [`EVENNESS_VELOCITIES`].
///
/// The worst key and not a percentile, because the gate asks about every key.
/// The recorded keys are two or three semitones apart, so their steps are
/// steps of that much; a key's own departure is white across a compass
/// (`DECISIONS.md` 272, 457), so two adjacent keys differ by as much as two
/// that are a minor third apart.
struct Piano {
    data: &'static str,
    departure_db: f64,
    step_db: f64,
}

/// The Yamaha C5: the bar for its own preset, and for every preset that is not
/// a measurement of a piano whose recordings are here.
const SALAMANDER: Piano = Piano {
    data: "data/salamander",
    departure_db: 4.55,
    step_db: 6.20,
};
/// The Knight upright is a less even piano, and the bar for its own preset.
const KNIGHT: Piano = Piano {
    data: "data/vcsl-knight-upright",
    departure_db: 7.55,
    step_db: 6.46,
};

/// The two things a key is read for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// From its own neighbours' line.
    Departure,
    /// From this key to the next one up.
    Step,
}
use Kind::{Departure, Step};

/// One reading of a compass: which kind, of which key, at which velocity, dB.
type Reading = (Kind, u8, u8, f64);

/// A shipped preset, its bar, and its readings known to be over it.
type Row = (&'static str, &'static Piano, &'static [Reading]);

/// The presets in the tree and what is known to be over the bar in each.
///
/// All three lists are presets levelled through a window that did not hear the
/// attack, or not levelled at all where a key had no gain row (`DECISIONS.md`
/// 630, 631). Re-running `piano-tuner level` on each clears every entry here.
const SHIPPED: [Row; 7] = [
    (
        "salamander-c5",
        &SALAMANDER,
        &[
            (Departure, 77, 50, 4.6),
            (Departure, 78, 50, 7.4),
            (Departure, 78, 80, 6.3),
            (Departure, 78, 110, 5.4),
            (Departure, 95, 50, -4.7),
            (Departure, 99, 50, 6.1),
            (Departure, 99, 110, 4.7),
            (Departure, 100, 50, 6.2),
            (Departure, 102, 50, 5.6),
            (Departure, 103, 50, 8.8),
            (Departure, 103, 80, 6.5),
            (Departure, 103, 110, 5.6),
            (Departure, 104, 50, 7.3),
            (Departure, 104, 80, 6.0),
            (Departure, 104, 110, 5.9),
            (Step, 104, 50, -8.1),
        ],
    ),
    (
        "concert-grand-d",
        &SALAMANDER,
        &[
            (Departure, 54, 50, -6.1),
            (Departure, 54, 80, -6.6),
            (Departure, 54, 110, -6.4),
            (Departure, 65, 80, -5.2),
            (Departure, 65, 110, -5.7),
            (Departure, 69, 50, 8.0),
            (Departure, 69, 80, 6.0),
            (Departure, 69, 110, 4.7),
            (Departure, 70, 50, 4.7),
            (Departure, 93, 50, 8.4),
            (Departure, 93, 80, 8.1),
            (Departure, 93, 110, 7.8),
            (Departure, 94, 50, 9.5),
            (Departure, 94, 80, 8.7),
            (Departure, 94, 110, 8.5),
            (Departure, 95, 50, 8.8),
            (Departure, 95, 80, 8.1),
            (Departure, 95, 110, 8.1),
            (Departure, 96, 50, 10.0),
            (Departure, 96, 80, 10.0),
            (Departure, 96, 110, 10.4),
            (Step, 53, 50, -6.7),
            (Step, 53, 80, -7.3),
            (Step, 53, 110, -7.1),
            (Step, 54, 50, 7.2),
            (Step, 54, 80, 7.6),
            (Step, 54, 110, 7.3),
            (Step, 66, 110, 6.6),
            (Step, 96, 50, -12.4),
            (Step, 96, 80, -12.3),
            (Step, 96, 110, -12.7),
        ],
    ),
    (
        "upright-parlour",
        &KNIGHT,
        &[
            (Step, 54, 50, -7.9),
            (Step, 54, 80, -9.6),
            (Step, 54, 110, -10.3),
            (Step, 96, 50, -6.6),
        ],
    ),
    ("default", &SALAMANDER, &[]),
    ("bright-stage", &SALAMANDER, &[]),
    ("felt-intimate", &SALAMANDER, &[]),
    ("vintage-honkytonk", &SALAMANDER, &[]),
];

/// How far a known gap may move before the list is out of date, dB: it may not
/// grow by more, and once it is inside its bar by more it has to come off.
const SLACK_DB: f64 = 0.5;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn preset(name: &str) -> Preset {
    Preset::load(&repo().join(format!("presets/{name}.toml"))).expect("a shipped preset loads")
}

/// Every key's level at each of [`EVENNESS_VELOCITIES`].
fn engine_levels(preset: &Preset) -> Vec<Vec<(u8, f64)>> {
    EVENNESS_VELOCITIES
        .iter()
        .map(|&v| {
            (LOWEST_KEY..=HIGHEST_KEY)
                .into_par_iter()
                .map(|key| (key, engine_level_db(preset, key, v)))
                .collect()
        })
        .collect()
}

/// Every key's reading of one kind at every velocity.
fn readings(levels: &[Vec<(u8, f64)>], kind: Kind) -> Vec<Reading> {
    EVENNESS_VELOCITIES
        .iter()
        .zip(levels)
        .flat_map(|(&velocity, at)| {
            let read = match kind {
                Departure => departures_db(at),
                Step => steps_db(at),
            };
            read.into_iter().map(move |(key, db)| (kind, key, velocity, db))
        })
        .collect()
}

fn bar(piano: &Piano, kind: Kind) -> f64 {
    match kind {
        Departure => piano.departure_db,
        Step => piano.step_db,
    }
}

/// What is wrong with a compass against its bars and its known gaps. A gap
/// excuses the one reading it names.
fn complaints(levels: &[Vec<(u8, f64)>], piano: &Piano, known: &[Reading]) -> Vec<String> {
    let mut out = Vec::new();
    for kind in [Departure, Step] {
        let bar = bar(piano, kind);
        for (_, key, velocity, db) in readings(levels, kind) {
            let at = format!("{kind:?} key {key} v{velocity}");
            let gap = known
                .iter()
                .find(|g| (g.0, g.1, g.2) == (kind, key, velocity))
                .map(|g| g.3);
            if !db.is_finite() {
                out.push(format!("{at}: not read"));
            } else if let Some(was) = gap {
                if db.abs() > was.abs() + SLACK_DB || db * was < 0.0 {
                    out.push(format!("{at}: known gap {was:+.1}, now {db:+.1} dB"));
                } else if db.abs() < bar - SLACK_DB {
                    out.push(format!(
                        "{at}: known gap {was:+.1} is closed at {db:+.1} dB; take it off the list"
                    ));
                }
            } else if db.abs() > bar {
                out.push(format!("{at}: {db:+.1} dB against {bar:.2}"));
            }
        }
    }
    out
}

#[test]
fn no_key_of_a_shipped_preset_stands_out_more_than_a_real_pianos_does() {
    let mut failed = Vec::new();
    for (name, piano, known) in SHIPPED {
        let levels = engine_levels(&preset(name));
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
    let levels = engine_levels(&preset("default"));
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
