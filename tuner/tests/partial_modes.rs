//! A partial keeps its pitch while it is audible, read off the modes themselves
//! (`piano_tuner::checks::modes`, `DECISIONS.md` 625).

use piano_emulator::preset::{
    FalseBeat, Preset, StrikeDirection, MAX_FALSE_BEATS_PER_KEY, MAX_FALSE_BEAT_DB,
    MAX_FALSE_BEAT_HZ, MIN_FALSE_BEAT_DB,
};
use piano_emulator::string::PianoString;
use piano_emulator::types::{LOWEST_KEY, NUM_KEYS};
use piano_tuner::checks::modes::cells_over_the_bar;
use piano_tuner::checks::SHIPPED;

fn shipped() -> [(&'static str, Preset); SHIPPED.len()] {
    SHIPPED.map(|name| (name, piano_tuner::checks::shipped(name)))
}

/// The gate. Fails on the code before `DECISIONS.md` 625 at 59 partials.
#[test]
fn every_partial_of_every_shipped_preset_keeps_its_pitch() {
    let over: Vec<String> = shipped()
        .iter()
        .flat_map(|(name, preset)| cells_over_the_bar(name, preset))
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
            let over = cells_over_the_bar(name, &preset);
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
    let over = cells_over_the_bar("default", &preset);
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
