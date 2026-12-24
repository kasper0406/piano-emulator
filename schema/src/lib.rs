//! Shared preset wire schema types, defaults, and scalar validation bounds.
//!
//! Engine-independent: depends only on `serde` and `toml` so `piano-tuner` (with
//! `default-features = false`) and `piano-emulator` share one authoritative
//! definition of migrated preset wire sections without pulling DSP or audio
//! dependencies into the tuner library.

use serde::{Deserialize, Serialize};
use std::fmt;

mod retired;
pub use retired::{read_preset, ReadError};

/// Validated parameter rails for `[soundboard.open_plate]`.
pub const OPEN_PLATE_MIX: (f32, f32) = (0.0, 1.5);
pub const OPEN_PLATE_STEREO_WIDTH: (f32, f32) = (0.0, 1.0);
pub const OPEN_PLATE_STEREO_CORNER_HZ: (f32, f32) = (80.0, 600.0);
pub const OPEN_PLATE_T60_LF: (f32, f32) = (0.04, 0.20);
pub const OPEN_PLATE_T60_MID: (f32, f32) = (0.02, 0.14);
pub const OPEN_PLATE_T60_HF: (f32, f32) = (0.01, 0.08);
pub const OPEN_PLATE_LID_MIX: (f32, f32) = (0.0, 0.8);
pub const OPEN_PLATE_TRIM_DB: (f32, f32) = (-6.0, 6.0);
pub const OPEN_PLATE_PRESENCE_HZ: (f32, f32) = (400.0, 3_000.0);
pub const OPEN_PLATE_AIR_HZ: (f32, f32) = (2_500.0, 16_000.0);
pub const OPEN_PLATE_AIR_DB: (f32, f32) = (-18.0, 6.0);
pub const OPEN_PLATE_UPRIGHT_CABINET: (f32, f32) = (0.0, 1.0);

/// Bound on `voicing.mics.width`, the scale of the geometric difference signal.
///
/// **The ceiling is 0.3 and it is the owner's, not a fit's**
/// (`DECISIONS.md` 485). Shown a ladder of instruments differing in nothing but
/// this number, rendered from a pair with the polarization spread zeroed and
/// the source extent fitted, the owner named the effect and sized it: *"It
/// should be 0.3 or less for sure. This effect shouldn't be dominating at
/// all."* The effect is what `width` scales — the geometric difference signal,
/// which is where a key's position along the string band becomes an
/// interchannel level difference, so the bass comes out of one loudspeaker and
/// the treble out of the other, steadily, all the way up the compass.
///
/// It was **2.0** from `DECISIONS.md` 351 to 484 and the preset that shipped
/// through those items sat at **1.632**, which is why this is a rail and not a
/// bar: a bar says *this instrument is too far off*, and the whole content of
/// the verdict is that instruments above 0.3 are not ones this repository
/// builds. `Preset::validate` refuses them by name, `Knob::Width`'s search
/// bound stops there, and `melody`'s `gradient` column
/// (`estimate::melody::METRIC_IS_GRADIENT`) is the statistic that reads the
/// effect the ceiling exists to hold down. A preset written before item 485
/// with a larger `width` is refused rather than clamped; it has to be refitted
/// under the rail, which is what item 486 does to the one in this tree.
pub const MIC_WIDTH: (f32, f32) = (0.0, 0.3);

/// Bound on `voicing.mics.source_extent_m`, metres: how long a line the key's
/// own radiation is averaged over before the capsules read it
/// (`DECISIONS.md` 468).
///
/// Zero is the point source every preset before that item describes, bit for
/// bit. The ceiling is three metres because that is about the length of a
/// concert grand's string band, and a source longer than the instrument is not
/// a source this model has a meaning for.
pub const MIC_SOURCE_EXTENT_M: (f32, f32) = (0.0, 3.0);

/// The range of `soundboard.output_gain_db`, the preset's own output gain.
/// Wide enough to bring any instrument to any other's loudness; the host's
/// level is a separate control with its own range.
pub const OUTPUT_GAIN_DB: (f32, f32) = (-24.0, 24.0);

/// Checks `soundboard.output_gain_db` against [`OUTPUT_GAIN_DB`].
pub fn validate_output_gain_db(value: f32) -> Result<(), SchemaValidationError> {
    within("soundboard.output_gain_db", value, OUTPUT_GAIN_DB)
}

/// Default mid-presence contour center frequency (Hz).
pub const DEFAULT_OPEN_PLATE_PRESENCE_HZ: f32 = 1_400.0;
/// Default air high-shelf corner frequency (Hz).
pub const DEFAULT_OPEN_PLATE_AIR_HZ: f32 = 5_800.0;

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn default_open_plate_presence_hz() -> f32 {
    DEFAULT_OPEN_PLATE_PRESENCE_HZ
}

fn is_default_open_plate_presence_hz(v: &f32) -> bool {
    *v == DEFAULT_OPEN_PLATE_PRESENCE_HZ
}

fn default_open_plate_air_hz() -> f32 {
    DEFAULT_OPEN_PLATE_AIR_HZ
}

fn is_default_open_plate_air_hz(v: &f32) -> bool {
    *v == DEFAULT_OPEN_PLATE_AIR_HZ
}

/// Shortest decimal representation of an `f32` widened through `f64`, matching
/// `engine/src/preset.rs`'s and `tuner/src/preset.rs`'s TOML wire formatting
/// byte for byte.
mod short {
    use serde::ser::Serializer;

    fn widen(x: f32) -> f64 {
        x.to_string().parse().unwrap_or(x as f64)
    }

    pub fn scalar<S: Serializer>(x: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(widen(*x))
    }
}

/// Scalar validation failure on a schema field.
#[derive(Clone, Debug, PartialEq)]
pub struct SchemaValidationError {
    pub field: &'static str,
    pub value: f32,
    pub lo: f32,
    pub hi: f32,
}

impl fmt::Display for SchemaValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} must be in {}..={}, got {}",
            self.field, self.lo, self.hi, self.value
        )
    }
}

impl std::error::Error for SchemaValidationError {}

fn within(field: &'static str, value: f32, bounds: (f32, f32)) -> Result<(), SchemaValidationError> {
    let (lo, hi) = bounds;
    if !value.is_finite() || value < lo || value > hi {
        return Err(SchemaValidationError {
            field,
            value,
            lo,
            hi,
        });
    }
    Ok(())
}

/// Clean-room 42.7 ms open spruce soundboard + open-lid stereo radiator (`open_plate_v1`).
///
/// A zero-latency uniform-partitioned stereo FIR radiator. The body modes ring on beside
/// it after each blow.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenPlateVoicing {
    /// Balance of early spruce-plate diffuse radiation relative to prompt direct hit (`0.0..=1.5`).
    #[serde(serialize_with = "short::scalar")]
    pub plate_mix: f32,
    /// Target high-frequency stereo radiation side-to-mid ratio `q_max` (`0.0..=1.0`).
    /// Zero produces a strictly centered mono-radiating open plate.
    #[serde(serialize_with = "short::scalar")]
    pub stereo_width: f32,
    /// Crossover frequency (Hz) below which plate radiation stays mono-coherent (`80.0..=600.0`).
    #[serde(serialize_with = "short::scalar")]
    pub stereo_corner_hz: f32,
    /// Low-frequency early plate decay time T60, seconds (`0.04..=0.20`).
    #[serde(serialize_with = "short::scalar")]
    pub t60_lf_s: f32,
    /// Mid-frequency early plate decay time T60, seconds (`0.02..=0.14`).
    #[serde(serialize_with = "short::scalar")]
    pub t60_mid_s: f32,
    /// High-frequency early plate decay time T60, seconds (`0.01..=0.08`).
    #[serde(serialize_with = "short::scalar")]
    pub t60_hf_s: f32,
    /// Open-lid aperture reflection weight (`0.0..=0.8`).
    #[serde(serialize_with = "short::scalar")]
    pub lid_mix: f32,
    /// Optional gentle low-body trim (dB at 160 Hz, Q=0.8; `-6.0..=6.0`, 0.0 = bypass).
    #[serde(
        default,
        skip_serializing_if = "is_zero",
        serialize_with = "short::scalar"
    )]
    pub body_trim_db: f32,
    /// Optional gentle mid-presence contour center (Hz, `400.0..=3000.0`).
    #[serde(
        default = "default_open_plate_presence_hz",
        skip_serializing_if = "is_default_open_plate_presence_hz",
        serialize_with = "short::scalar"
    )]
    pub presence_hz: f32,
    /// Optional gentle mid-presence contour gain (dB, Q=0.75; `-6.0..=6.0`, 0.0 = bypass).
    #[serde(
        default,
        skip_serializing_if = "is_zero",
        serialize_with = "short::scalar"
    )]
    pub presence_db: f32,
    /// Optional smooth 2nd-order air high-shelf corner (Hz, `2500.0..=16000.0`).
    #[serde(
        default = "default_open_plate_air_hz",
        skip_serializing_if = "is_default_open_plate_air_hz",
        serialize_with = "short::scalar"
    )]
    pub air_shelf_hz: f32,
    /// Optional smooth 2nd-order air high-shelf gain (dB, `-18.0..=6.0`, 0.0 = bypass).
    #[serde(
        default,
        skip_serializing_if = "is_zero",
        serialize_with = "short::scalar"
    )]
    pub air_shelf_db: f32,
    /// Optional upright cabinet geometry & enclosure coloration (`0.0..=1.0`, 0.0 = grand open plate).
    #[serde(
        default,
        skip_serializing_if = "is_zero",
        serialize_with = "short::scalar"
    )]
    pub upright_cabinet: f32,
    /// Optional key-dependent sub-fundamental bridge-radiation high-pass filter
    /// on each voice's radiated speaking-string signal (`false` = exact bypass).
    #[serde(default, skip_serializing_if = "is_false")]
    pub sub_fundamental_hpf: bool,
}

impl Default for OpenPlateVoicing {
    fn default() -> Self {
        OpenPlateVoicing {
            plate_mix: 0.88,
            stereo_width: 0.72,
            stereo_corner_hz: 235.0,
            t60_lf_s: 0.095,
            t60_mid_s: 0.060,
            t60_hf_s: 0.030,
            lid_mix: 0.35,
            body_trim_db: 0.0,
            presence_hz: DEFAULT_OPEN_PLATE_PRESENCE_HZ,
            presence_db: 0.0,
            air_shelf_hz: DEFAULT_OPEN_PLATE_AIR_HZ,
            air_shelf_db: 0.0,
            upright_cabinet: 0.0,
            sub_fundamental_hpf: false,
        }
    }
}

impl OpenPlateVoicing {
    /// Checks every scalar parameter against the shared wire bounds.
    pub fn validate(&self) -> Result<(), SchemaValidationError> {
        within("soundboard.open_plate.plate_mix", self.plate_mix, OPEN_PLATE_MIX)?;
        within(
            "soundboard.open_plate.stereo_width",
            self.stereo_width,
            OPEN_PLATE_STEREO_WIDTH,
        )?;
        within(
            "soundboard.open_plate.stereo_corner_hz",
            self.stereo_corner_hz,
            OPEN_PLATE_STEREO_CORNER_HZ,
        )?;
        within("soundboard.open_plate.t60_lf_s", self.t60_lf_s, OPEN_PLATE_T60_LF)?;
        within(
            "soundboard.open_plate.t60_mid_s",
            self.t60_mid_s,
            OPEN_PLATE_T60_MID,
        )?;
        within("soundboard.open_plate.t60_hf_s", self.t60_hf_s, OPEN_PLATE_T60_HF)?;
        within("soundboard.open_plate.lid_mix", self.lid_mix, OPEN_PLATE_LID_MIX)?;
        within(
            "soundboard.open_plate.body_trim_db",
            self.body_trim_db,
            OPEN_PLATE_TRIM_DB,
        )?;
        within(
            "soundboard.open_plate.presence_hz",
            self.presence_hz,
            OPEN_PLATE_PRESENCE_HZ,
        )?;
        within(
            "soundboard.open_plate.presence_db",
            self.presence_db,
            OPEN_PLATE_TRIM_DB,
        )?;
        within(
            "soundboard.open_plate.air_shelf_hz",
            self.air_shelf_hz,
            OPEN_PLATE_AIR_HZ,
        )?;
        within(
            "soundboard.open_plate.air_shelf_db",
            self.air_shelf_db,
            OPEN_PLATE_AIR_DB,
        )?;
        within(
            "soundboard.open_plate.upright_cabinet",
            self.upright_cabinet,
            OPEN_PLATE_UPRIGHT_CABINET,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_open_plate_voicing_is_valid() {
        assert_eq!(OpenPlateVoicing::default().validate(), Ok(()));
    }

    #[test]
    fn the_output_gain_is_finite_and_inside_its_range() {
        for good in [OUTPUT_GAIN_DB.0, -0.0, 0.0, 4.5, OUTPUT_GAIN_DB.1] {
            assert_eq!(validate_output_gain_db(good), Ok(()));
        }
        for bad in [-24.1, 24.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let error = validate_output_gain_db(bad).unwrap_err();
            assert_eq!(error.field, "soundboard.output_gain_db");
        }
    }

    #[test]
    fn out_of_range_and_nan_fields_are_refused() {
        let mut bad = OpenPlateVoicing::default();
        bad.plate_mix = 2.0;
        assert_eq!(
            bad.validate().unwrap_err().field,
            "soundboard.open_plate.plate_mix"
        );

        let mut nan = OpenPlateVoicing::default();
        nan.air_shelf_db = f32::NAN;
        assert_eq!(
            nan.validate().unwrap_err().field,
            "soundboard.open_plate.air_shelf_db"
        );

        for bad_cab in [-0.01_f32, 1.01, f32::NAN, f32::INFINITY] {
            let mut cab = OpenPlateVoicing::default();
            cab.upright_cabinet = bad_cab;
            assert_eq!(
                cab.validate().unwrap_err().field,
                "soundboard.open_plate.upright_cabinet"
            );
        }
    }
}
