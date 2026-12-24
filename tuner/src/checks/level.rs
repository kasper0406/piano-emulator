//! **Is any key of a preset louder or quieter than the keys around it by more
//! than a real piano's are?** (`DECISIONS.md` 632)
//!
//! All 88 keys at three velocities, each key's level as the level stage reads it
//! (`estimate::level::head_level_db`) against its own neighbours' line and
//! against the key before it. The bars are two pianos' own numbers.

use piano_emulator::preset::Preset;
use piano_emulator::types::{HIGHEST_KEY, LOWEST_KEY};
use rayon::prelude::*;

use crate::estimate::level::{departures_db, steps_db, EVENNESS_VELOCITIES};
use crate::renders::engine_level_db;

/// How uneven a real piano is: the furthest any of its recorded keys stands
/// from its neighbours, and the largest step between two adjacent recorded
/// keys, dB, over [`EVENNESS_VELOCITIES`].
///
/// The worst key and not a percentile, because the gate asks about every key.
/// The recorded keys are two or three semitones apart, so their steps are
/// steps of that much; a key's own departure is white across a compass
/// (`DECISIONS.md` 272, 457), so two adjacent keys differ by as much as two
/// that are a minor third apart.
pub struct Piano {
    pub data: &'static str,
    pub departure_db: f64,
    pub step_db: f64,
}

/// The Yamaha C5: the bar for its own preset, and for every preset that is not
/// a measurement of a piano whose recordings are here. `small-grand` too: one key
/// of its piano, F#6, stands 8.8 dB out, and a bar set by it would hold nothing.
pub const SALAMANDER: Piano = Piano {
    data: "data/salamander",
    departure_db: 4.55,
    step_db: 6.20,
};
/// The Knight upright is a less even piano, and the bar for its own preset.
pub const KNIGHT: Piano = Piano {
    data: "data/vcsl-knight-upright",
    departure_db: 7.55,
    step_db: 6.46,
};

/// The two things a key is read for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// From its own neighbours' line.
    Departure,
    /// From this key to the next one up.
    Step,
}
pub use Kind::{Departure, Step};

/// One reading of a compass: which kind, of which key, at which velocity, dB.
pub type Reading = (Kind, u8, u8, f64);

/// How far a known gap may move before the list is out of date, dB: it may not
/// grow by more, and once it is inside its bar by more it has to come off.
pub const SLACK_DB: f64 = 0.5;

/// Every key's level at each of [`EVENNESS_VELOCITIES`].
pub fn engine_levels(preset: &Preset) -> Vec<Vec<(u8, f64)>> {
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
pub fn readings(levels: &[Vec<(u8, f64)>], kind: Kind) -> Vec<Reading> {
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

pub fn bar(piano: &Piano, kind: Kind) -> f64 {
    match kind {
        Departure => piano.departure_db,
        Step => piano.step_db,
    }
}

/// What is wrong with a compass against its bars and its known gaps. A gap
/// excuses the one reading it names.
pub fn complaints(levels: &[Vec<(u8, f64)>], piano: &Piano, known: &[Reading]) -> Vec<String> {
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
