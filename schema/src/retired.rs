//! Reading preset files written before the old soundboard was removed
//! (`DECISIONS.md` 675-676). Everything the two preset schemas know about the
//! fields that went with it is here.

use serde::de::DeserializeOwned;
use std::fmt;
use toml::{Table, Value};

/// Only the old soundboard read these.
const UNREAD_BOARD: [&str; 4] = ["board_level", "fdn_t60_lf", "fdn_t60_hf", "fdn_hf_hz"];
const UNREAD_EARLY_REFLECTIONS: [&str; 4] = ["dispersion", "mix", "hf_hz", "lid_scale"];
const UNREAD_MICS: [&str; 1] = ["diffuse_coherence"];

/// Why a preset file could not be read.
#[derive(Debug)]
pub enum ReadError {
    Parse(toml::de::Error),
    /// It has or lacks something the old soundboard took with it. One line, for a person.
    Retired(String),
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadError::Parse(e) => write!(f, "{e}"),
            ReadError::Retired(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for ReadError {}

/// Reads a preset. A field `T` does not know is refused unless it is a retired
/// one: those with nothing left to act on are ignored, and the two that every
/// preset now has at one value are ignored at that value.
pub fn read_preset<T: DeserializeOwned>(text: &str) -> Result<T, ReadError> {
    let error = match toml::from_str(text) {
        Ok(preset) => return Ok(preset),
        Err(error) => error,
    };
    let Ok(mut file) = text.parse::<Table>() else {
        return Err(ReadError::Parse(error));
    };
    if drop_retired(&mut file)? {
        file.try_into().map_err(ReadError::Parse)
    } else {
        // This one says which line.
        Err(ReadError::Parse(error))
    }
}

/// Whether there was anything to drop.
fn drop_retired(file: &mut Table) -> Result<bool, ReadError> {
    let mut dropped = false;
    if let Some(board) = file.get_mut("soundboard").and_then(Value::as_table_mut) {
        if !board.contains_key("open_plate") {
            return Err(ReadError::Retired(
                "this preset uses the old soundboard, which has been removed: start from a \
                 shipped preset, or add a [soundboard.open_plate] section to this one"
                    .into(),
            ));
        }
        dropped |= drop_unread(board, &UNREAD_BOARD);
        if let Some(early) = board.get_mut("early_reflections").and_then(Value::as_table_mut) {
            drop_unread(early, &UNREAD_EARLY_REFLECTIONS);
            if let Some(name) = early.keys().next() {
                return Err(ReadError::Retired(format!(
                    "unknown field `{name}` in [soundboard.early_reflections]"
                )));
            }
            dropped |= board.remove("early_reflections").is_some();
        }
        dropped |= drop_constant(board, "soundboard", "board_mix", 1.0)?;
    }
    if let Some(voicing) = file.get_mut("voicing").and_then(Value::as_table_mut) {
        if let Some(mics) = voicing.get_mut("mics").and_then(Value::as_table_mut) {
            dropped |= drop_unread(mics, &UNREAD_MICS);
        }
        if let Some(direction) = voicing.get_mut("strike_direction").and_then(Value::as_table_mut) {
            dropped |= drop_constant(direction, "voicing.strike_direction", "share_tilt", 0.0)?;
        }
    }
    Ok(dropped)
}

fn drop_unread(table: &mut Table, names: &[&str]) -> bool {
    let before = table.len();
    // `lid_scale.x = 1.0` was never one of these.
    let nested = |value: &Value| value.is_table() || value.is_array();
    table.retain(|name, value| nested(value) || !names.contains(&name));
    table.len() < before
}

fn drop_constant(
    table: &mut Table,
    section: &str,
    name: &str,
    constant: f64,
) -> Result<bool, ReadError> {
    let Some(value) = table.remove(name) else {
        return Ok(false);
    };
    let number = value.as_float().or(value.as_integer().map(|n| n as f64));
    if number == Some(constant) {
        return Ok(true);
    }
    Err(ReadError::Retired(format!(
        "{section}.{name} = {value} can no longer be set: every preset now plays with it at \
         {constant:?}, so delete the line to hear this one that way"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Deserialize, PartialEq)]
    #[serde(deny_unknown_fields)]
    struct File {
        voicing: Voicing,
        soundboard: Board,
    }
    #[derive(Debug, Deserialize, PartialEq)]
    #[serde(deny_unknown_fields)]
    struct Voicing {
        mics: Mics,
        strike_direction: Direction,
    }
    #[derive(Debug, Deserialize, PartialEq)]
    #[serde(deny_unknown_fields)]
    struct Mics {
        width: f32,
    }
    #[derive(Debug, Deserialize, PartialEq)]
    #[serde(deny_unknown_fields)]
    struct Direction {
        vh_db_at_pp: f32,
    }
    #[derive(Debug, Deserialize, PartialEq)]
    #[serde(deny_unknown_fields)]
    struct Board {
        body_mix: f32,
        open_plate: Plate,
    }
    #[derive(Debug, Deserialize, PartialEq)]
    #[serde(deny_unknown_fields)]
    struct Plate {
        plate_mix: f32,
    }

    const NOW: &str = "\
[voicing.mics]
width = 0.28

[voicing.strike_direction]
vh_db_at_pp = -4.1

[soundboard]
body_mix = 0.7

[soundboard.open_plate]
plate_mix = 0.88
";
    const BEFORE: &str = "\
[voicing.mics]
width = 0.28
diffuse_coherence = 2.0

[voicing.strike_direction]
vh_db_at_pp = -4.1
share_tilt = 0.0

[soundboard]
board_mix = 1.0
body_mix = 0.7
board_level = 1.44
fdn_t60_lf = 0.45
fdn_t60_hf = 0.12
fdn_hf_hz = 8000.0

[soundboard.early_reflections]
dispersion = 0.6
mix = 0.46
hf_hz = 4400.0
lid_scale = 1.0

[soundboard.open_plate]
plate_mix = 0.88
";

    fn refusal(text: &str) -> String {
        read_preset::<File>(text).expect_err("refused").to_string()
    }

    #[test]
    fn a_file_with_the_retired_fields_reads_as_one_without_them() {
        let now = read_preset::<File>(NOW).unwrap();
        assert_eq!(read_preset::<File>(BEFORE).unwrap(), now);
        let integers = BEFORE
            .replace("board_mix = 1.0", "board_mix = 1")
            .replace("share_tilt = 0.0", "share_tilt = 0");
        assert_eq!(read_preset::<File>(&integers).unwrap(), now);
    }

    #[test]
    fn the_old_soundboard_is_refused_in_one_line() {
        let old = BEFORE.split("[soundboard.open_plate]").next().unwrap();
        let said = refusal(old);
        assert!(said.contains("old soundboard") && said.contains("shipped preset"), "{said}");
        assert!(!said.contains('\n'), "{said}");
    }

    #[test]
    fn a_retired_setting_at_another_value_is_refused_by_name() {
        for (is, other, name) in [
            ("board_mix = 1.0", "board_mix = 0.35", "soundboard.board_mix"),
            ("board_mix = 1.0", "board_mix = \"1.0\"", "soundboard.board_mix"),
            ("share_tilt = 0.0", "share_tilt = 0.1", "voicing.strike_direction.share_tilt"),
        ] {
            let said = refusal(&BEFORE.replace(is, other));
            assert!(said.contains(name) && !said.contains('\n'), "{other}: {said}");
        }
    }

    /// With and without retired fields beside it.
    #[test]
    fn a_misspelt_field_is_still_refused() {
        for (is, typo) in [
            ("body_mix = 0.7", "body_mix = 0.7\nbody_mux = 0.7"),
            ("board_level = 1.44", "board_levle = 1.44"),
            ("lid_scale = 1.0", "lid_scael = 1.0"),
            ("plate_mix = 0.88", "plate_mix = 0.88\nmix = 0.46"),
            ("lid_scale = 1.0", "lid_scale.x = 1.0"),
            ("lid_scale = 1.0", "lid_scale = [{ x = 1.0 }]"),
            ("width = 0.28", "width = 0.28\ndiffuse_coherense = 2.0"),
        ] {
            for text in [NOW, BEFORE] {
                let edited = text.replace(is, typo);
                if edited == text {
                    continue;
                }
                let said = refusal(&edited);
                let name = typo.lines().last().unwrap().split([' ', '.']).next().unwrap();
                assert!(said.contains(&format!("unknown field `{name}`")), "{typo}: {said}");
            }
        }
    }
}
