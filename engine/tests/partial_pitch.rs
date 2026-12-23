//! A partial keeps its pitch while it is audible (`DECISIONS.md` 625).
//!
//! `notes.false_beat` splits one string's horizontal plane off the partial it
//! names. That plane decays slower, so the companion ends up carrying the
//! partial, and a 3 Hz split of a bass fundamental then ended it up to 162 cents
//! sharp: B2 of `upright-parlour` by 41 from 1 s on.

use std::path::PathBuf;

use piano_emulator::preset::{
    FalseBeat, Preset, StrikeDirection, MAX_FALSE_BEATS_PER_KEY, MAX_FALSE_BEAT_DB,
    MAX_FALSE_BEAT_HZ, MIN_FALSE_BEAT_DB,
};
use piano_emulator::string::{PianoString, StringMode};
use piano_emulator::types::{HIGHEST_KEY, LOWEST_KEY, NUM_KEYS};

/// How far the mode that carries a partial may sit from the partial's own
/// frequency. The Knight's recorded partials stay within 11 cents of where they
/// start in 95 % of cells, the Yamaha's within 4.
const BAR_CENTS: f32 = 15.0;
/// The same under rows no shipped preset has, at the schema's rails. The engine
/// bounds the string that is split, and a sibling on a lossy bridge may end a
/// little past it (`engine::preset::MAX_FALSE_BEAT_CENTS`): C#2's fundamental on
/// `upright-parlour`, which damps twice as fast since `DECISIONS.md` 671, by
/// 15.3 cents, 45 dB down after 7 s. The preset's own row there names other
/// partials.
const RAIL_BAR_CENTS: f32 = 16.0;
/// How far under the strike a partial still counts as audible.
const FLOOR_DB: f32 = -45.0;

fn shipped() -> Vec<(String, Preset)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../presets");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("presets/ is there")
        .map(|e| e.expect("a directory entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    paths.sort();
    assert!(paths.len() >= 7, "only {} presets in {dir:?}", paths.len());
    paths
        .iter()
        .map(|p| {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            (name, Preset::load(p).expect("a shipped preset loads"))
        })
        .collect()
}

/// Level of one mode `t` seconds after the strike.
fn level(m: &StringMode, t: f32) -> f32 {
    m.gain() * (-m.sigma * t).exp()
}

/// The furthest, in cents, that the loudest mode of partial `k` gets from the
/// partial's own frequency while it is above [`FLOOR_DB`], and when.
fn worst_pitch(string: &PianoString, k: usize) -> (f32, f32) {
    let modes = string.partial_modes(k);
    let nominal = string.params().partial_freq(k);
    let strike = modes.iter().fold(0.0f32, |x, m| x.max(m.gain()));
    let mut worst = (0.0f32, 0.0f32);
    for step in 0..=240 {
        let t = 0.05 * step as f32;
        let top = modes
            .iter()
            .max_by(|a, b| level(a, t).total_cmp(&level(b, t)))
            .expect("a partial has modes");
        if level(top, t) < strike * 10f32.powf(FLOOR_DB / 20.0) {
            break;
        }
        let cents = 1200.0 * (top.hz / nominal).log2();
        if cents.abs() > worst.0.abs() {
            worst = (cents, t);
        }
    }
    worst
}

/// Every cell of a preset over the bar, over the velocity range and both
/// hammers, for the first eight partials and any higher one a row names.
fn cells_over_the_bar(name: &str, preset: &Preset, bar_cents: f32) -> Vec<String> {
    let mut over = Vec::new();
    for key in LOWEST_KEY..=HIGHEST_KEY {
        let shaping = preset.partial_shaping(key);
        let mut string = PianoString::new(preset.string_params(key), &preset.voicing, shaping);
        for (una_corda, vel) in [(false, 1), (false, 90), (false, 127), (true, 90)] {
            string.set_strike(una_corda, vel);
            for k in (1..=string.partial_count())
                .filter(|&k| k <= 8 || shaping.false_beat_at(k).is_some())
            {
                let (cents, t) = worst_pitch(&string, k);
                if cents.abs() > bar_cents {
                    over.push(format!(
                        "{name} key {key} partial {k} velocity {vel}: {cents:+.0} cents at {t:.1} s"
                    ));
                }
            }
        }
    }
    over
}

/// The gate. Fails on the code before `DECISIONS.md` 625 at 59 partials.
#[test]
fn every_partial_of_every_shipped_preset_keeps_its_pitch() {
    let over: Vec<String> = shipped()
        .iter()
        .flat_map(|(name, preset)| cells_over_the_bar(name, preset, BAR_CENTS))
        .collect();
    assert!(
        over.is_empty(),
        "{} cells:\n{}",
        over.len(),
        over.join("\n")
    );
}

/// The same with the widest rows the schema accepts, on every key of every
/// shipped instrument, at both level rails and with the velocity law leaning on
/// the companion as hard as it may: no preset that loads can do it.
#[test]
fn no_row_the_schema_accepts_can_move_a_partials_pitch() {
    for (name, mut preset) in shipped() {
        // The strike direction is a gain on the plane the companion lives in.
        preset.voicing.strike_direction = Some(StrikeDirection {
            vh_db_at_pp: 12.0,
            vh_db_at_ff: 12.0,
            share_tilt: 0.0,
        });
        // A key holds eight rows, and they may name any partial it has.
        for (db, top) in [
            (MIN_FALSE_BEAT_DB, false),
            (MIN_FALSE_BEAT_DB, true),
            (MAX_FALSE_BEAT_DB, false),
            (MAX_FALSE_BEAT_DB, true),
        ] {
            for key in 0..NUM_KEYS {
                let partials = preset.string_params(key as u8 + LOWEST_KEY).partial_count();
                if preset.notes.false_beat.is_empty() {
                    preset.notes.false_beat = vec![Vec::new(); NUM_KEYS];
                }
                let rows = partials.min(MAX_FALSE_BEATS_PER_KEY);
                let below = if top { partials - rows } else { 0 };
                preset.notes.false_beat[key] = (1..=rows)
                    .map(|k| below + k)
                    .map(|k| FalseBeat {
                        k: k as u16,
                        hz: MAX_FALSE_BEAT_HZ,
                        db,
                    })
                    .collect();
            }
            preset
                .validate()
                .expect("rows at the schema's own rails load");
            let over = cells_over_the_bar(&name, &preset, RAIL_BAR_CENTS);
            assert!(
                over.is_empty(),
                "{} cells:\n{}",
                over.len(),
                over.join("\n")
            );
        }
    }
}

/// ... nor with the split on the sharpest string of its group, which no shipped
/// layout has.
#[test]
fn a_split_on_the_sharp_string_keeps_its_pitch_too() {
    let mut preset = Preset::default();
    for row in &mut preset.voicing.unison_layout {
        row.detune.reverse();
    }
    preset.notes.detune_cents[26] = 12.0;
    preset.notes.false_beat = vec![Vec::new(); NUM_KEYS];
    preset.notes.false_beat[26] = vec![FalseBeat {
        k: 1,
        hz: MAX_FALSE_BEAT_HZ,
        db: -3.0,
    }];
    preset.validate().expect("a legal preset");
    let over = cells_over_the_bar("default", &preset, BAR_CENTS);
    assert!(over.is_empty(), "{}", over.join("\n"));
}

/// A preset written before the bound existed still loads, unchanged, and is
/// played at the bound: rows over it all sound the same.
#[test]
fn a_row_over_the_bound_loads_and_plays_at_the_bound() {
    let with_row = |hz: f32| {
        let mut p = Preset::default();
        p.notes.false_beat = vec![Vec::new(); NUM_KEYS];
        p.notes.false_beat[26] = vec![FalseBeat { k: 1, hz, db: -6.0 }];
        let loaded = Preset::from_toml(&p.to_toml()).expect("an old preset loads");
        assert_eq!(loaded, p);
        PianoString::new(
            loaded.string_params(47),
            &loaded.voicing,
            loaded.partial_shaping(47),
        )
        .partial_modes(1)
    };
    for (a, b) in with_row(MAX_FALSE_BEAT_HZ).iter().zip(&with_row(2.0)) {
        assert_eq!((a.hz, a.sigma, a.gain_re), (b.hz, b.sigma, b.gain_re));
    }
}
