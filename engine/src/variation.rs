//! Deterministic physical instrument variation (`Preset::varied`).
//!
//! Perturbs a validated [`Preset`] along coupled, preset-relative physical
//! instrument axes — damper felt & release, held-string sustain & sympathetic
//! coupling, hammer felt & touch dynamics, tuning / inharmonicity / unison
//! spread, open-plate soundboard / lid / virtual mics, and mechanism noise —
//! while strictly preserving [`Preset::validate`] invariants, zero-latency
//! onset, undamped top treble, bass stereo coherence, and calibrated headroom.
//!
//! Strictly excludes downstream / non-piano effects (no late room reverb, no
//! amp/cab FX, no microphone EQ/AGC/codecs, no ML dataset sampling policy).

use crate::hammer::{MAX_HAMMER_SPEED, MIN_HAMMER_SPEED};
use crate::open_plate::{ColorationTransfer, COLORATION_PROBE_HZ, COLORATION_PROBE_W};
use crate::preset::{
    EventNoise, Preset, PresetError, StrikeNoise, MAX_DAMPER_SIGMA, MAX_DAMPER_WEIGHT,
    MAX_DETUNE_CENTS, MAX_STRIKE_DECAY_S, MIN_STRIKE_DECAY_S,
};
use crate::resonance::MAX_COUPLING;
use crate::soundboard::{
    EARLY_HF_HZ, EARLY_LID_SCALE, EARLY_MIX, LF_RADIATION_HZ, MAX_MIC_SPACING_M,
    MIC_DIFFUSE_COHERENCE, MIC_HEIGHT_M, MIC_POSITION_COLORATION, MIC_UNISON_FIELD_DEPTH,
    MIC_WIDTH,
};
use crate::string::{
    StringParams, MAX_CONTACT_WIDTH, MAX_PARTIAL_SIGMA_SCALE, MIN_MODE_SIGMA,
    MIN_PARTIAL_SIGMA_SCALE,
};
use crate::types::{
    index_to_note, FIRST_UNDAMPED_KEY, MAX_PARTIALS, MAX_PARTIAL_RATIO, NUM_KEYS, SAMPLE_RATE,
};
use piano_emulator_schema::{
    OPEN_PLATE_AIR_DB, OPEN_PLATE_AIR_HZ, OPEN_PLATE_LID_MIX, OPEN_PLATE_MIX,
    OPEN_PLATE_PRESENCE_HZ, OPEN_PLATE_STEREO_CORNER_HZ, OPEN_PLATE_STEREO_WIDTH,
    OPEN_PLATE_T60_HF, OPEN_PLATE_T60_LF, OPEN_PLATE_T60_MID, OPEN_PLATE_TRIM_DB,
    OPEN_PLATE_UPRIGHT_CABINET,
};
use std::fmt;

/// Current version of the deterministic physical variation mapping.
pub const VARIATION_VERSION: u32 = 1;

/// Noise level threshold (dB re strike) at or below which an anchor is treated
/// as intentionally silent (`preset::SILENT_LEVEL_DB = -200.0`, engine gate
/// `-160 dB`) and left untouched by variation.
const SILENT_ANCHOR_GUARD_DB: f32 = -150.0;

/// Minimum/maximum decay for the four non-strike mechanism noise events
/// (mirrors `preset.rs`'s `MIN_NOISE_DECAY_S` / `MAX_NOISE_DECAY_S`).
const MIN_EVENT_NOISE_DECAY_S: f64 = 0.01;
const MAX_EVENT_NOISE_DECAY_S: f64 = 10.0;

/// Minimum open-plate stereo crossover corner (Hz) enforced when widening the
/// stereo image so `63–125 Hz` bass monopole coherence stays intact.
const BASS_COHERENT_CORNER_HZ: f64 = 190.0;

/// Parameters controlling deterministic physical instrument variation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Variation {
    /// Variation strength in `0.0..=1.0`. `0.0` returns the base preset bit-for-bit.
    pub amount: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Variation algorithm version (`VARIATION_VERSION`).
    pub version: u32,
}

impl Variation {
    /// Constructs a [`Variation`] targeting [`VARIATION_VERSION`].
    pub const fn new(amount: f32, seed: u64) -> Self {
        Self {
            amount,
            seed,
            version: VARIATION_VERSION,
        }
    }

    /// Validates `version` and `amount`.
    pub fn validate(&self) -> Result<(), VariationError> {
        if self.version != VARIATION_VERSION {
            return Err(VariationError::UnsupportedVersion(self.version));
        }
        if !self.amount.is_finite() || !(0.0..=1.0).contains(&self.amount) {
            return Err(VariationError::InvalidAmount(self.amount));
        }
        Ok(())
    }
}

/// Failure returned by [`Variation::validate`] or [`Preset::varied`].
#[derive(Debug)]
pub enum VariationError {
    /// `variation.amount` was NaN, infinite, or outside `0.0..=1.0`.
    InvalidAmount(f32),
    /// `variation.version` is not supported by this build.
    UnsupportedVersion(u32),
    /// Either the input preset or the varied preset failed [`Preset::validate`].
    InvalidPreset(PresetError),
}

impl fmt::Display for VariationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VariationError::InvalidAmount(v) => {
                write!(f, "variation amount {v} must be finite and in 0.0..=1.0")
            }
            VariationError::UnsupportedVersion(ver) => write!(
                f,
                "unsupported variation version {ver} (supported: {VARIATION_VERSION})"
            ),
            VariationError::InvalidPreset(err) => write!(f, "invalid preset: {err}"),
        }
    }
}

impl std::error::Error for VariationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            VariationError::InvalidPreset(err) => Some(err),
            _ => None,
        }
    }
}

impl From<PresetError> for VariationError {
    fn from(err: PresetError) -> Self {
        VariationError::InvalidPreset(err)
    }
}

/// Deterministic, zero-dependency SplitMix64 stream with FNV-1a domain separation.
///
/// Seeding each subsystem stream purely from `(version, seed, domain)` means:
/// - the same `(version, seed)` produces the same relative physical shift across
///   presets, and
/// - optional preset sections (`open_plate`, `mics`, `noise.strike`, etc.) never
///   shift the random draws of any other subsystem.
struct Stream {
    state: u64,
}

impl Stream {
    fn new(version: u32, seed: u64, domain: &str) -> Self {
        let mut domain_hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &byte in domain.as_bytes() {
            domain_hash ^= u64::from(byte);
            domain_hash = domain_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mixed = splitmix64_mix(seed ^ domain_hash.rotate_left(17))
            ^ splitmix64_mix(u64::from(version).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ domain_hash);
        Self { state: mixed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        splitmix64_mix(self.state)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    fn unit(&mut self) -> f64 {
        const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * INV_2_53
    }

    /// Uniform `f64` in `[-1.0, 1.0]`.
    fn signed(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }
}

#[inline]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Normalized signed keyboard position in `[-1.0, 1.0]` (`-1` at A0, `+1` at C8).
#[inline]
fn key_slope(index: usize) -> f64 {
    2.0 * (index as f64 / (NUM_KEYS - 1) as f64) - 1.0
}

impl Preset {
    /// Returns a deterministically varied copy of this instrument along coupled
    /// physical axes.
    ///
    /// - Validates `variation` and `self`.
    /// - When `variation.amount == 0.0`, returns `self.clone()` bit-for-bit.
    /// - Perturbations are continuous as `variation.amount -> 0.0+` relative to
    ///   the validated base preset (except that unused `detune_cents` on
    ///   single-string bass keys `unison == 1` is normalized to `0.0` for any
    ///   positive amount).
    /// - Always validates the resulting preset via [`Preset::validate`].
    pub fn varied(&self, variation: Variation) -> Result<Preset, VariationError> {
        variation.validate()?;
        self.validate()?;
        if variation.amount == 0.0 {
            return Ok(self.clone());
        }

        let a = f64::from(variation.amount);
        let ver = variation.version;
        let seed = variation.seed;

        let mut out = self.clone();

        // -----------------------------------------------------------------
        // 1. Held-string sustain decay & double-decay aftersound
        // -----------------------------------------------------------------
        let mut s_sustain = Stream::new(ver, seed, "sustain");
        let z_sustain = s_sustain.signed();
        let z_sustain_tilt = s_sustain.signed();
        let z_hf_loss = s_sustain.signed();
        let z_aftersound = s_sustain.signed();
        let z_res_resid = s_sustain.signed();

        for i in 0..NUM_KEYS {
            let s = key_slope(i);
            let base_s0 = f64::from(self.notes.sigma0[i]);
            let s0_mult = (a * (-0.32 * z_sustain + 0.11 * z_sustain_tilt * s)).exp();
            let s0_floor = (f64::from(MIN_MODE_SIGMA) * 1.1).min(base_s0);
            out.notes.sigma0[i] = (base_s0 * s0_mult).max(s0_floor) as f32;

            let base_s1 = f64::from(self.notes.sigma1[i]);
            if base_s1 > 0.0 {
                let s1_mult = (a * (-0.18 * z_sustain + 0.24 * z_hf_loss)).exp();
                out.notes.sigma1[i] = (base_s1 * s1_mult).max(0.0) as f32;
            }
        }

        // Smooth high-partial decay tilt for measured presets that carry
        // `partial_sigma_scale` (preserving row lengths and bounds).
        if !out.notes.partial_sigma_scale.is_empty() {
            for row in &mut out.notes.partial_sigma_scale {
                for (k_idx, val) in row.iter_mut().enumerate() {
                    let k = (k_idx + 1) as f64;
                    let hf_w = (k.ln() / 3.0).clamp(0.0, 1.0);
                    let mult = (a * 0.14 * z_hf_loss * hf_w).exp();
                    *val = (f64::from(*val) * mult).clamp(
                        f64::from(MIN_PARTIAL_SIGMA_SCALE),
                        f64::from(MAX_PARTIAL_SIGMA_SCALE),
                    ) as f32;
                }
            }
        }

        // Double-decay aftersound contrast (guarded so vertical_decay_factor stays healthy).
        {
            let base_hdr = f64::from(self.voicing.horizontal_decay_ratio);
            let hdr_lo = base_hdr.min(0.08);
            let hdr_hi = base_hdr.max(0.85);
            let hdr_mult = (a * (0.16 * z_aftersound)).exp();
            out.voicing.horizontal_decay_ratio = (base_hdr * hdr_mult).clamp(hdr_lo, hdr_hi) as f32;

            let base_hg = f64::from(self.voicing.horizontal_gain_db);
            let hg_lo = base_hg.min(-40.0);
            let hg_hi = base_hg.max(-4.0);
            let cand_hg = (base_hg + a * 1.2 * z_aftersound).clamp(hg_lo, hg_hi) as f32;
            let saved_hg = out.voicing.horizontal_gain_db;
            out.voicing.horizontal_gain_db = cand_hg;
            if !out.voicing.vertical_decay_factor().is_finite()
                || out.voicing.vertical_decay_factor() <= 0.5
            {
                out.voicing.horizontal_gain_db = saved_hg;
            }
        }

        // -----------------------------------------------------------------
        // 2. Damper felt & pedal-up release (preserving undamped top treble
        //    and monotone damper-weight roll-off)
        // -----------------------------------------------------------------
        let mut s_damper = Stream::new(ver, seed, "damper");
        let z_damper_firm = s_damper.signed();
        let z_damper_tilt = s_damper.signed();
        let z_damper_hf = s_damper.signed();

        for i in 0..NUM_KEYS {
            let key = index_to_note(i);
            let base_ds = f64::from(self.notes.damper_sigma[i]);
            // Preserve undamped top treble (`>= FIRST_UNDAMPED_KEY`) and any
            // key whose preset explicitly disables damping (`0.0`).
            if key >= FIRST_UNDAMPED_KEY || base_ds == 0.0 {
                continue;
            }
            let s = key_slope(i);
            let mult = (a * (0.44 * z_damper_firm + 0.14 * z_damper_tilt * s)).exp();
            let min_distinct = (2.0 * f64::from(out.notes.sigma0[i])).min(base_ds);
            let lo = min_distinct.max(0.5_f64.min(base_ds));
            out.notes.damper_sigma[i] =
                (base_ds * mult).clamp(lo, f64::from(MAX_DAMPER_SIGMA)) as f32;
        }

        // Vary `voicing.damper_weight` with a uniform firmness shift plus a
        // frequency-dependent HF tilt, backing off both together (falling back
        // to the validated base weights) so adjacent anchor ordering (e.g.,
        // monotone HF roll-off) and zero-weight anchors are never inverted or
        // flattened by ceiling saturation.
        {
            let base_anchors = &self.voicing.damper_weight;
            let ln_lo = 500.0_f64.ln();
            let ln_hi = 12_000.0_f64.ln();
            let uniform_log = a * 0.06 * z_damper_firm;
            let tilt_log = a * (0.18 * z_damper_firm + 0.22 * z_damper_hf);

            let compute_weights = |scale: f64| -> Vec<f32> {
                base_anchors
                    .iter()
                    .map(|anchor| {
                        let base_w = f64::from(anchor.weight);
                        if base_w == 0.0 {
                            return 0.0;
                        }
                        let hf_frac =
                            ((f64::from(anchor.hz).ln() - ln_lo) / (ln_hi - ln_lo)).clamp(0.0, 1.0);
                        let mult = (scale * (uniform_log + hf_frac * tilt_log)).exp();
                        let lo = 0.02_f64.min(base_w);
                        (base_w * mult).clamp(lo, f64::from(MAX_DAMPER_WEIGHT)) as f32
                    })
                    .collect()
            };

            let preserves_order = |cand: &[f32]| -> bool {
                base_anchors
                    .windows(2)
                    .zip(cand.windows(2))
                    .all(|(bw, cw)| {
                        let b0 = bw[0].weight;
                        let b1 = bw[1].weight;
                        if b1 < b0 {
                            cw[1] < cw[0]
                        } else if b1 > b0 {
                            cw[1] > cw[0]
                        } else {
                            cw[1] <= cw[0] || (cw[1] - cw[0]).abs() <= 1e-6
                        }
                    })
            };

            let mut chosen: Vec<f32> = base_anchors.iter().map(|a| a.weight).collect();
            let mut scale = 1.0_f64;
            for _ in 0..16 {
                let cand = compute_weights(scale);
                if preserves_order(&cand) {
                    chosen = cand;
                    break;
                }
                scale *= 0.5;
            }
            for (anchor, w) in out.voicing.damper_weight.iter_mut().zip(chosen) {
                anchor.weight = w;
            }
        }

        // -----------------------------------------------------------------
        // 3. Hammer felt & touch dynamics (headroom-preserving)
        // -----------------------------------------------------------------
        let mut s_hammer = Stream::new(ver, seed, "hammer");
        let z_felt_hard = s_hammer.signed();
        let z_felt_tilt = s_hammer.signed();
        let z_hyst_resid = s_hammer.signed();
        let z_cw_resid = s_hammer.signed();
        let z_refl_resid = s_hammer.signed();
        let z_uc_resid = s_hammer.signed();
        let z_strike_pos = s_hammer.signed();
        let z_touch_curve = s_hammer.signed();
        let z_touch_mid = s_hammer.signed();
        let z_touch_reg_tilt = s_hammer.signed();

        for i in 0..NUM_KEYS {
            let s = key_slope(i);
            let base_k = f64::from(self.notes.hammer_stiffness[i]);
            let k_mult = (a * (0.34 * z_felt_hard + 0.14 * z_felt_tilt * s)).exp();
            out.notes.hammer_stiffness[i] =
                (base_k * k_mult).max(f64::from(f32::MIN_POSITIVE)) as f32;

            let base_cw = f64::from(self.notes.contact_width[i]);
            if base_cw > 0.0 {
                let cw_mult = (a * (-0.20 * z_felt_hard + 0.12 * z_cw_resid)).exp();
                out.notes.contact_width[i] =
                    (base_cw * cw_mult).clamp(0.0, f64::from(MAX_CONTACT_WIDTH)) as f32;
            }

            let base_sp = f64::from(self.notes.strike_position[i]);
            let sp_lo = base_sp.min(0.02);
            // Largest `f32` strictly below 1.0 (`0.99999994`) so any valid
            // `0 < strike_position < 1` remains continuous as `amount -> 0+`.
            let max_strike_pos = f64::from(f32::from_bits(1.0_f32.to_bits() - 1));
            let sp_hi = base_sp.max(0.45).min(max_strike_pos);
            let sp_mult = (a * 0.015 * z_strike_pos).exp();
            out.notes.strike_position[i] = (base_sp * sp_mult).clamp(sp_lo, sp_hi) as f32;
        }

        {
            let base_hyst = f64::from(self.hammer.felt_hysteresis);
            if base_hyst > 0.0 {
                let lo = base_hyst.min(0.02);
                let hi = base_hyst.max(0.85);
                let mult = (a * (-0.18 * z_felt_hard + 0.12 * z_hyst_resid)).exp();
                out.hammer.felt_hysteresis = (base_hyst * mult).clamp(lo, hi) as f32;
            }

            let base_refl = f64::from(self.hammer.reflection_gain);
            let lo = base_refl.min(0.50);
            let hi = base_refl.max(0.96);
            let mult = (a * (0.04 * z_felt_hard + 0.05 * z_refl_resid)).exp();
            out.hammer.reflection_gain = (base_refl * mult).clamp(lo, hi) as f32;

            let base_uc = f64::from(self.hammer.una_corda_stiffness);
            let lo = base_uc.min(0.35);
            let hi = base_uc.max(0.96);
            let mult = (a * (0.08 * z_felt_hard + 0.08 * z_uc_resid)).exp();
            out.hammer.una_corda_stiffness = (base_uc * mult).clamp(lo, hi) as f32;
        }

        // Velocity-curve touch variation is applied after open-plate/soundboard
        // variation so it can coordinate `fff` (`t -> 1`) crest-factor margin
        // and `pp..mf` loudness recovery with the final EQ/hammer/sustain shifts.

        // -----------------------------------------------------------------
        // 4. Tuning, inharmonicity & unison spread
        // -----------------------------------------------------------------
        let mut s_tuning = Stream::new(ver, seed, "tuning");
        let z_pitch = s_tuning.signed();
        let z_inharm = s_tuning.signed();
        let z_inharm_tilt = s_tuning.signed();
        let z_stretch_resid = s_tuning.signed();
        let z_age = s_tuning.signed();
        let z_unison = s_tuning.signed();

        let mut s_key_tuning = Stream::new(ver, seed, "per_key_tuning");
        let drift_amp = a * (1.2 + 1.8 * 0.5 * (z_age + 1.0));
        // Respect legacy inert `voicing.horizontal_offset_hz` lower bound checked
        // by `Preset::validate()` (`|offset| <= lowest_f0`).
        let min_f0_floor = self
            .voicing
            .horizontal_offset_hz
            .iter()
            .fold(0.0_f32, |m, &o| m.max(o.abs()));

        for i in 0..NUM_KEYS {
            let s = key_slope(i);
            let z_key_drift = s_key_tuning.signed();
            let z_key_unison = s_key_tuning.signed();

            let base_f0 = f64::from(self.notes.f0_hz[i]);
            let base_b = f64::from(self.notes.inharmonicity_b[i]);
            let base_b4 = f64::from(self.notes.inharmonicity_b4[i]);

            // Coupled Railsback stretch centered at A4 (index 48) + global
            // concert-pitch micro-shift + bounded static per-key drift.
            let x = (i as f64 - 48.0) / 48.0;
            let global_cents = a * 4.0 * z_pitch;
            let stretch_cents = a * (3.5 * z_inharm + 2.0 * z_stretch_resid) * (x * x * x);
            let key_cents = drift_amp * z_key_drift;
            let total_cents = (global_cents + stretch_cents + key_cents).clamp(-12.0 * a, 12.0 * a);

            let b_log = a * (0.20 * z_inharm + 0.08 * z_inharm_tilt * s);

            // Start from the validated base and back off toward base if any
            // partial violates the engine's exact `StringParams` radicand /
            // Nyquist / ordering check or the legacy `horizontal_offset_hz` floor.
            let mut backoff = 1.0_f64;
            let mut chosen = (self.notes.f0_hz[i], self.notes.inharmonicity_b[i], self.notes.inharmonicity_b4[i]);
            let base_params = self.string_params(index_to_note(i));
            for _ in 0..16 {
                let f0_cand = (base_f0 * (backoff * total_cents / 1200.0).exp2()) as f32;
                let b_mult = (backoff * b_log).exp();
                let b_cand = (base_b * b_mult).max(0.0) as f32;
                let b4_cand = if base_b4 == 0.0 {
                    0.0
                } else if b_mult < 1.0 {
                    // Shrink |B4| quadratically when B decreases so `1 + B k^2 + B4 k^4`
                    // remains strictly positive on negative-B4 bass strings.
                    (base_b4 * b_mult * b_mult) as f32
                } else {
                    (base_b4 * b_mult) as f32
                };
                if f0_cand >= min_f0_floor
                    && partial_series_is_valid(&base_params, f0_cand, b_cand, b4_cand)
                {
                    chosen = (f0_cand, b_cand, b4_cand);
                    break;
                }
                backoff *= 0.5;
            }
            out.notes.f0_hz[i] = chosen.0;
            out.notes.inharmonicity_b[i] = chosen.1;
            out.notes.inharmonicity_b4[i] = chosen.2;

            // Unison detune spread: preserve single-string bass at exact 0 cents.
            if out.notes.unison[i] == 1 {
                out.notes.detune_cents[i] = 0.0;
            } else {
                let base_det = f64::from(self.notes.detune_cents[i]);
                if base_det > 0.0 {
                    let d_mult =
                        (a * (0.34 * z_unison + 0.18 * z_age + 0.10 * z_key_unison)).exp();
                    let lo = 0.05_f64.min(base_det);
                    let hi = f64::from(MAX_DETUNE_CENTS).min(base_det.max(25.0));
                    out.notes.detune_cents[i] = (base_det * d_mult).clamp(lo, hi) as f32;
                }
            }
        }

        // Subtle unison layout asymmetry perturbation: add a zero-weighted-mean
        // perturbation delta so nominal pitch centering is preserved AND the
        // mapping remains continuous as `amount -> 0+` even for presets whose
        // base layout carries a slight non-zero mean.
        {
            let mut s_layout = Stream::new(ver, seed, "unison_layout");
            for (row_idx, layout) in out.voicing.unison_layout.iter_mut().enumerate() {
                if row_idx == 0 {
                    // Single-string row is untouched (preserving continuity as `amount -> 0+`).
                    continue;
                }
                let base_dets: Vec<f64> = layout.detune.iter().map(|&d| f64::from(d)).collect();
                let shares: Vec<f64> = layout.share.iter().map(|&s| f64::from(s)).collect();
                let share_sum: f64 = shares.iter().sum();

                let mut deltas: Vec<f64> = (0..base_dets.len())
                    .map(|_| a * 0.04 * s_layout.signed())
                    .collect();
                if share_sum > 0.0 {
                    let delta_mean: f64 = deltas
                        .iter()
                        .zip(&shares)
                        .map(|(&d, &w)| d * w)
                        .sum::<f64>()
                        / share_sum;
                    for d in &mut deltas {
                        *d -= delta_mean;
                    }
                }
                // Scale delta uniformly if any string would exceed [-1.0, 1.0],
                // keeping the exact zero-weighted-mean property intact.
                let mut scale = 1.0_f64;
                for (&b, &d) in base_dets.iter().zip(&deltas) {
                    if d > 0.0 && b + scale * d > 1.0 {
                        scale = scale.min(((1.0 - b) / d).max(0.0));
                    } else if d < 0.0 && b + scale * d < -1.0 {
                        scale = scale.min(((-1.0 - b) / d).max(0.0));
                    }
                }
                for (slot, (&b, &d)) in layout
                    .detune
                    .iter_mut()
                    .zip(base_dets.iter().zip(&deltas))
                {
                    *slot = (b + scale * d).clamp(-1.0, 1.0) as f32;
                }
            }
        }

        // Keep per-partial ragged tables strictly within each key's new partial count.
        for i in 0..NUM_KEYS {
            let partials = out.string_params(index_to_note(i)).partial_count();
            if !out.notes.partial_gains.is_empty() && out.notes.partial_gains[i].len() > partials {
                out.notes.partial_gains[i].truncate(partials);
            }
            if !out.notes.partial_sigma_scale.is_empty()
                && out.notes.partial_sigma_scale[i].len() > partials
            {
                out.notes.partial_sigma_scale[i].truncate(partials);
            }
            if !out.notes.false_beat.is_empty() {
                out.notes.false_beat[i].retain(|fb| fb.k >= 1 && (fb.k as usize) <= partials);
            }
        }

        // -----------------------------------------------------------------
        // 5. Open-plate soundboard, lid & virtual stereo mics
        // -----------------------------------------------------------------
        let mut s_board = Stream::new(ver, seed, "open_plate");
        let z_lid = s_board.signed();
        let z_plate_decay = s_board.signed();
        let z_plate_tilt = s_board.signed();
        let z_plate_mix_resid = s_board.signed();
        let z_tone_resid = s_board.signed();
        let z_pres_hz = s_board.signed();
        let z_air_hz = s_board.signed();
        let z_body_resid = s_board.signed();
        let z_stereo = s_board.signed();
        let z_corner_resid = s_board.signed();
        let z_lf_rad = s_board.signed();

        let z_bright_eff = 0.25 * z_felt_hard + 0.75 * z_tone_resid;
        // If a custom preset's open_plate crossover already sits below the
        // 190 Hz bass-coherence floor, never lower the corner further and avoid
        // widening stereo past base so 63-125 Hz correlation cannot degrade.
        let low_corner_guard = self
            .soundboard
            .open_plate
            .as_ref()
            .is_some_and(|op| f64::from(op.stereo_corner_hz) < BASS_COHERENT_CORNER_HZ);
        let z_stereo_eff = if low_corner_guard {
            z_stereo.min(0.0)
        } else {
            z_stereo
        };

        if let Some(ref mut op) = out.soundboard.open_plate {
            let base_lf = f64::from(op.t60_lf_s);
            let base_mid = f64::from(op.t60_mid_s);
            let base_hf = f64::from(op.t60_hf_s);

            let mut lf = (base_lf * (a * (0.24 * z_plate_decay - 0.06 * z_plate_tilt)).exp())
                .clamp(f64::from(OPEN_PLATE_T60_LF.0), f64::from(OPEN_PLATE_T60_LF.1));
            let mut mid = (base_mid * (a * 0.24 * z_plate_decay).exp()).clamp(
                f64::from(OPEN_PLATE_T60_MID.0),
                f64::from(OPEN_PLATE_T60_MID.1),
            );
            let mut hf = (base_hf * (a * (0.24 * z_plate_decay + 0.08 * z_plate_tilt)).exp())
                .clamp(f64::from(OPEN_PLATE_T60_HF.0), f64::from(OPEN_PLATE_T60_HF.1));

            // Preserve monotone early-plate damping (`t60_lf >= t60_mid >= t60_hf`)
            // whenever the base preset is monotone, while staying continuous as
            // `amount -> 0+` on custom presets whose base is non-monotone.
            if base_lf >= base_mid && mid > lf {
                mid = lf;
            }
            if base_mid >= base_hf && hf > mid {
                hf = mid;
            }
            lf = lf.clamp(f64::from(OPEN_PLATE_T60_LF.0), f64::from(OPEN_PLATE_T60_LF.1));
            mid = mid.clamp(
                f64::from(OPEN_PLATE_T60_MID.0),
                if base_lf >= base_mid {
                    lf.min(f64::from(OPEN_PLATE_T60_MID.1))
                } else {
                    f64::from(OPEN_PLATE_T60_MID.1)
                },
            );
            hf = hf.clamp(
                f64::from(OPEN_PLATE_T60_HF.0),
                if base_mid >= base_hf {
                    mid.min(f64::from(OPEN_PLATE_T60_HF.1))
                } else {
                    f64::from(OPEN_PLATE_T60_HF.1)
                },
            );
            op.t60_lf_s = lf as f32;
            op.t60_mid_s = mid as f32;
            op.t60_hf_s = hf as f32;

            let base_pm = f64::from(op.plate_mix);
            let pm_lo = base_pm.min(0.35).max(f64::from(OPEN_PLATE_MIX.0));
            let pm_hi = base_pm.max(1.25).min(f64::from(OPEN_PLATE_MIX.1));
            op.plate_mix =
                (base_pm * (a * (0.12 * z_plate_decay + 0.08 * z_plate_mix_resid)).exp())
                    .clamp(pm_lo, pm_hi) as f32;

            let base_lid = f64::from(op.lid_mix);
            let lid_lo = base_lid.min(0.02).max(f64::from(OPEN_PLATE_LID_MIX.0));
            op.lid_mix = (base_lid + a * 0.16 * z_lid)
                .clamp(lid_lo, f64::from(OPEN_PLATE_LID_MIX.1)) as f32;

            // Coherent lid-coupled spectral contour (pivoted around midrange to
            // preserve active RMS and FF10 headroom).
            let base_pres_db = f64::from(op.presence_db);
            let pres_lo = base_pres_db.min(-4.5).max(f64::from(OPEN_PLATE_TRIM_DB.0));
            let pres_hi = base_pres_db.max(4.5).min(f64::from(OPEN_PLATE_TRIM_DB.1));
            op.presence_db = (base_pres_db + a * (0.75 * z_lid + 1.05 * z_bright_eff))
                .clamp(pres_lo, pres_hi) as f32;

            op.presence_hz = (f64::from(op.presence_hz) * (a * 0.18 * z_pres_hz).exp()).clamp(
                f64::from(OPEN_PLATE_PRESENCE_HZ.0),
                f64::from(OPEN_PLATE_PRESENCE_HZ.1),
            ) as f32;

            let base_air_db = f64::from(op.air_shelf_db);
            let air_hi = base_air_db.max(3.0).min(f64::from(OPEN_PLATE_AIR_DB.1));
            op.air_shelf_db = (base_air_db + a * (1.25 * z_lid + 1.70 * z_bright_eff))
                .clamp(f64::from(OPEN_PLATE_AIR_DB.0), air_hi) as f32;

            op.air_shelf_hz = (f64::from(op.air_shelf_hz) * (a * 0.15 * z_air_hz).exp()).clamp(
                f64::from(OPEN_PLATE_AIR_HZ.0),
                f64::from(OPEN_PLATE_AIR_HZ.1),
            ) as f32;

            let base_body_db = f64::from(op.body_trim_db);
            let body_lo = base_body_db.min(-4.0).max(f64::from(OPEN_PLATE_TRIM_DB.0));
            let body_hi = base_body_db.max(4.0).min(f64::from(OPEN_PLATE_TRIM_DB.1));
            op.body_trim_db =
                (base_body_db + a * (-0.45 * z_lid - 0.55 * z_bright_eff + 0.55 * z_body_resid))
                    .clamp(body_lo, body_hi) as f32;

            // Stereo width & crossover corner: keep `stereo_corner_hz >= 190 Hz`
            // (or `>= base_sc` if the base already sat below 190 Hz) so 63-125 Hz
            // bass correlation stays mono-coherent without a discontinuity at small `a`.
            let base_sw = f64::from(op.stereo_width);
            if base_sw > 0.0 {
                let sw_lo = base_sw.min(0.12).max(f64::from(OPEN_PLATE_STEREO_WIDTH.0));
                let sw_hi = if low_corner_guard {
                    base_sw
                } else {
                    base_sw.max(0.95).min(f64::from(OPEN_PLATE_STEREO_WIDTH.1))
                };
                let lid_width = if low_corner_guard {
                    0.10 * z_lid.min(0.0)
                } else {
                    0.10 * z_lid
                };
                op.stereo_width = (base_sw * (a * (0.30 * z_stereo_eff + lid_width)).exp())
                    .clamp(sw_lo, sw_hi) as f32;
            }
            let base_sc = f64::from(op.stereo_corner_hz);
            let sc_hi = base_sc
                .max(480.0)
                .min(f64::from(OPEN_PLATE_STEREO_CORNER_HZ.1));
            if low_corner_guard {
                // Smoothly move low-corner bases upward toward 190 Hz (O(a),
                // continuous as `a -> 0+`) so 63-125 Hz bass coherence cannot
                // dip under `0.95` from secondary plate/pitch shifts.
                let lift_frac = 0.25 + 0.25 * 0.5 * (z_corner_resid + 1.0);
                let raised = base_sc + a * (BASS_COHERENT_CORNER_HZ - base_sc) * lift_frac;
                op.stereo_corner_hz = raised.clamp(base_sc, sc_hi) as f32;
            } else {
                let sc_delta = -0.14 * z_stereo_eff + 0.08 * z_corner_resid;
                op.stereo_corner_hz =
                    (base_sc * (a * sc_delta).exp()).clamp(BASS_COHERENT_CORNER_HZ, sc_hi) as f32;
            }

            // Opt-in upright cabinet coloration (domain-separated stream; exact 0 stays locked).
            let mut s_cabinet = Stream::new(ver, seed, "cabinet");
            let z_cab = s_cabinet.signed();
            let base_cab = f64::from(op.upright_cabinet);
            if base_cab > 0.0 {
                op.upright_cabinet = (base_cab
                    * (a * (0.08 * z_cab + 0.05 * z_plate_decay - 0.05 * z_lid)).exp())
                .clamp(
                    f64::from(OPEN_PLATE_UPRIGHT_CABINET.0),
                    f64::from(OPEN_PLATE_UPRIGHT_CABINET.1),
                ) as f32;
            }
        } else {
            // Legacy soundboard fallback when `open_plate` is absent, with all
            // rails bounded relative to the validated base for continuity as `a -> 0+`.
            let sb = &mut out.soundboard;
            let base_sg = f64::from(sb.shelf_gain_db);
            sb.shelf_gain_db = (base_sg + a * (0.8 * z_lid + 1.1 * z_bright_eff))
                .clamp(base_sg.min(-18.0), base_sg.max(6.0)) as f32;

            let base_shz = f64::from(sb.shelf_hz);
            sb.shelf_hz = (base_shz * (a * 0.12 * z_air_hz).exp()).clamp(
                base_shz.min(1_000.0).max(f64::from(f32::MIN_POSITIVE)),
                base_shz.max(12_000.0),
            ) as f32;

            let fdn_mult = (a * 0.18 * z_plate_decay).exp();
            let base_lf = f64::from(sb.fdn_t60_lf);
            let base_hf = f64::from(sb.fdn_t60_hf);
            sb.fdn_t60_lf = (base_lf * fdn_mult).max(base_lf.min(0.02)) as f32;
            sb.fdn_t60_hf = (base_hf * fdn_mult).max(base_hf.min(0.01)) as f32;

            if sb.early_reflections.mix > 0.0 {
                sb.early_reflections.mix = (f64::from(sb.early_reflections.mix) + a * 0.08 * z_lid)
                    .clamp(f64::from(EARLY_MIX.0), f64::from(EARLY_MIX.1))
                    as f32;
            }
            sb.early_reflections.lid_scale =
                (f64::from(sb.early_reflections.lid_scale) * (a * 0.14 * z_lid).exp()).clamp(
                    f64::from(EARLY_LID_SCALE.0),
                    f64::from(EARLY_LID_SCALE.1),
                ) as f32;
            sb.early_reflections.hf_hz =
                (f64::from(sb.early_reflections.hf_hz) * (a * 0.12 * z_bright_eff).exp())
                    .clamp(f64::from(EARLY_HF_HZ.0), f64::from(EARLY_HF_HZ.1))
                    as f32;
        }

        // Baffle LF dipole radiation corner.
        {
            let base_lf = f64::from(out.soundboard.lf_radiation_hz);
            let lo = base_lf.min(30.0).max(f64::from(LF_RADIATION_HZ.0));
            let hi = base_lf.max(150.0).min(f64::from(LF_RADIATION_HZ.1));
            out.soundboard.lf_radiation_hz =
                (base_lf * (a * (-0.10 * z_plate_decay + 0.10 * z_lf_rad)).exp()).clamp(lo, hi)
                    as f32;
        }

        // Virtual stereo mics coordinated with soundboard stereo width.
        let mut s_mics = Stream::new(ver, seed, "mics");
        let z_mic_sp = s_mics.signed();
        let z_mic_h = s_mics.signed();
        let z_mic_coh = s_mics.signed();
        let z_mic_uf = s_mics.signed();

        if let Some(ref mut m) = out.voicing.mics {
            let base_sp = f64::from(m.spacing_m);
            let sp_lo = base_sp.min(0.08);
            let sp_hi = if low_corner_guard {
                base_sp
            } else {
                base_sp.max(0.65).min(f64::from(MAX_MIC_SPACING_M))
            };
            m.spacing_m = (base_sp * (a * (0.22 * z_stereo_eff + 0.08 * z_mic_sp)).exp())
                .clamp(sp_lo, sp_hi) as f32;

            let base_h = f64::from(m.height_m);
            let h_lo = if low_corner_guard {
                base_h
            } else {
                base_h.min(0.08).max(f64::from(MIC_HEIGHT_M.0))
            };
            let h_hi = base_h.max(0.65).min(f64::from(MIC_HEIGHT_M.1));
            m.height_m = (base_h * (a * (-0.18 * z_stereo_eff + 0.10 * z_mic_h)).exp())
                .clamp(h_lo, h_hi) as f32;

            let base_w = f64::from(m.width);
            if base_w > 0.0 {
                let w_lo = base_w.min(0.06).max(f64::from(MIC_WIDTH.0));
                let w_hi = if low_corner_guard {
                    base_w
                } else {
                    f64::from(MIC_WIDTH.1)
                };
                m.width =
                    (base_w * (a * 0.22 * z_stereo_eff).exp()).clamp(w_lo, w_hi) as f32;
            }

            let base_coh = f64::from(m.diffuse_coherence);
            let coh_lo = if low_corner_guard {
                base_coh
            } else {
                f64::from(MIC_DIFFUSE_COHERENCE.0)
            };
            m.diffuse_coherence =
                (base_coh * (a * (-0.15 * z_stereo_eff + 0.12 * z_mic_coh)).exp())
                    .clamp(coh_lo, f64::from(MIC_DIFFUSE_COHERENCE.1)) as f32;

            if let Some(ref mut uf) = m.unison_field {
                let base_depth = f64::from(uf.depth);
                if base_depth > 0.0 {
                    uf.depth = (base_depth * (a * 0.15 * z_mic_uf).exp()).clamp(
                        f64::from(MIC_UNISON_FIELD_DEPTH.0),
                        f64::from(MIC_UNISON_FIELD_DEPTH.1),
                    ) as f32;
                }
            }

            // Opt-in mic-position spectral coloration (domain-separated stream; exact 0 stays locked).
            let mut s_mic_color = Stream::new(ver, seed, "mic_coloration");
            let z_pc = s_mic_color.signed();
            let base_pc = f64::from(m.position_coloration);
            if base_pc > 0.0 {
                m.position_coloration = (base_pc
                    * (a * (0.08 * z_pc - 0.05 * z_mic_h + 0.03 * z_mic_sp + 0.03 * z_bright_eff))
                        .exp())
                .clamp(
                    f64::from(MIC_POSITION_COLORATION.0),
                    f64::from(MIC_POSITION_COLORATION.1),
                ) as f32;
            }
        }

        // -----------------------------------------------------------------
        // 6. Mechanism noise (respecting silent sentinel!)
        // -----------------------------------------------------------------
        let mut s_noise = Stream::new(ver, seed, "noise");
        let z_action = s_noise.signed();
        vary_event_noise(&mut out.noise.key_off, a, z_action, &mut s_noise);
        vary_event_noise(&mut out.noise.damper_lift, a, z_action, &mut s_noise);
        vary_event_noise(&mut out.noise.pedal_down, a, z_action, &mut s_noise);
        vary_event_noise(&mut out.noise.pedal_up, a, z_action, &mut s_noise);
        vary_strike_noise(&mut out.noise.strike, a, z_action, &mut s_noise);

        // -----------------------------------------------------------------
        // 7. Closed-form loudness & FF10 headroom calibration on
        //    `voicing.excitation_scale` + `hammer.velocity_curve`
        // -----------------------------------------------------------------
        // - `excitation_scale` never exceeds the base preset (strictly <= 1x),
        //   attenuating net upward EQ/hammer/sustain shifts to protect FF10.
        // - `velocity_curve` applies a smooth concave `fff` (`t^3`) crest-factor
        //   margin (`O(sqrt(a))`, continuous as `a -> 0+`) so simultaneous
        //   ten-note vel=127 chords never enter the safety limiter at any
        //   intermediate or full `amount`, while gentle `1 - t^3` makeup keeps
        //   dark/soft seeds well within +-3 dB active RMS at mezzo-forte.
        {
            let (eq_rms_db, stereo_crest_db) =
                match (&self.soundboard.open_plate, &out.soundboard.open_plate) {
                    (Some(b), Some(v)) => {
                        let d_body = f64::from(v.body_trim_db - b.body_trim_db);
                        let d_pres = f64::from(v.presence_db - b.presence_db);
                        let d_air = f64::from(v.air_shelf_db - b.air_shelf_db);
                        let d_lid = f64::from(v.lid_mix - b.lid_mix);
                        let d_sw = if b.stereo_width > 0.0 {
                            (f64::from(v.stereo_width) / f64::from(b.stereo_width)).ln()
                        } else {
                            0.0
                        };
                        let mut rms = 0.45 * d_body + 0.50 * d_pres + 0.15 * d_air;
                        let mut crest = 0.50 * d_sw.max(0.0) + 0.60 * d_lid.max(0.0);

                        // Account for realized opt-in upright cabinet + mic coloration
                        // transfer `g * C(f)` scaled by the wet radiator mix (zero when
                        // `board_mix == 0`, and bypassed completely on neutral bases so
                        // `VARIATION_VERSION = 1` replay remains bit-identical).
                        let wet_mix = f64::from(out.soundboard.board_mix.clamp(0.0, 1.0));
                        let c_base = ColorationTransfer::from_voicing(b, self.voicing.mics.as_ref());
                        let c_var = ColorationTransfer::from_voicing(v, out.voicing.mics.as_ref());
                        if wet_mix > 0.0 && (c_base.is_some() || c_var.is_some()) {
                            let mut num = 0.0_f64;
                            let mut den = 0.0_f64;
                            let mut max_local_db = f64::NEG_INFINITY;
                            for (&hz, &w) in COLORATION_PROBE_HZ.iter().zip(&COLORATION_PROBE_W) {
                                let pb = c_base.as_ref().map_or(1.0, |t| t.mag_sq_at(hz));
                                let pv = c_var.as_ref().map_or(1.0, |t| t.mag_sq_at(hz));
                                num += w * pv;
                                den += w * pb;
                                let local_db = 10.0 * (pv / pb.max(1.0e-30)).log10();
                                max_local_db = max_local_db.max(local_db);
                            }
                            let delta_level = 10.0 * (num / den.max(1.0e-30)).log10();
                            rms += wet_mix * delta_level;
                            crest += wet_mix * 0.25 * (max_local_db - delta_level).max(0.0);
                        }
                        (rms, crest)
                    }
                    _ => {
                        let d_shelf =
                            f64::from(out.soundboard.shelf_gain_db - self.soundboard.shelf_gain_db);
                        (0.25 * d_shelf, 0.0)
                    }
                };

            let ln_stiff = (0..NUM_KEYS)
                .map(|i| {
                    (f64::from(out.notes.hammer_stiffness[i])
                        / f64::from(self.notes.hammer_stiffness[i]))
                    .ln()
                })
                .sum::<f64>()
                / NUM_KEYS as f64;
            let ln_hyst = if self.hammer.felt_hysteresis > 0.0 {
                (f64::from(out.hammer.felt_hysteresis) / f64::from(self.hammer.felt_hysteresis))
                    .ln()
            } else {
                0.0
            };
            let ln_refl = (f64::from(out.hammer.reflection_gain)
                / f64::from(self.hammer.reflection_gain))
            .ln();
            let ln_s0 = (0..NUM_KEYS)
                .map(|i| (f64::from(out.notes.sigma0[i]) / f64::from(self.notes.sigma0[i])).ln())
                .sum::<f64>()
                / NUM_KEYS as f64;
            let ln_lf_rad = (f64::from(out.soundboard.lf_radiation_hz)
                / f64::from(self.soundboard.lf_radiation_hz))
            .ln();

            let signed_level_db = eq_rms_db
                + 1.2 * ln_stiff
                - 1.4 * ln_hyst
                + 1.4 * ln_refl
                - 1.5 * ln_s0
                - 0.6 * ln_lf_rad;

            // Never boost `excitation_scale` above base; only attenuate upward
            // level/crest shifts so FF10 headroom is never eroded.
            let exc_atten_db = if signed_level_db >= 0.0 {
                (0.70 * signed_level_db + stereo_crest_db).min(1.8 * a)
            } else {
                (0.50 * stereo_crest_db).min(0.8 * a)
            };
            let exc_gain = 10.0_f64.powf(-exc_atten_db / 20.0);
            out.voicing.excitation_scale =
                (f64::from(self.voicing.excitation_scale) * exc_gain) as f32;

            // Gentle `pp..mf` recovery for dark/soft seeds (`1 - t^3` vanishes
            // identically at `vel = 127`) paired with concave `t^3` `fff` crest margin.
            let mf_makeup_ln = if signed_level_db < 0.0 {
                (0.055 * (-signed_level_db)).min(0.09 * a)
            } else {
                0.0
            };
            let fff_margin_ln = 0.12 * a.sqrt() + 0.045 * a * z_felt_hard.max(0.0);

            let velocities = out.hammer.velocity_curve.velocities.clone();
            for reg in &mut out.hammer.velocity_curve.registers {
                let key_idx = usize::from(reg.key.saturating_sub(crate::types::LOWEST_KEY))
                    .min(NUM_KEYS - 1);
                let s_reg = key_slope(key_idx);
                let base_speeds = reg.speeds.clone();
                let mut scale = 1.0_f64;
                for _ in 0..16 {
                    let mut candidate = Vec::with_capacity(base_speeds.len());
                    for (&v, &bs) in velocities.iter().zip(&base_speeds) {
                        let t = ((f64::from(v) - 1.0) / 126.0).clamp(0.0, 1.0);
                        let t3 = t * t * t;
                        let delta_ln = scale
                            * (a * (0.07 * z_touch_curve * (1.0 - t)
                                + 0.04 * z_touch_mid * 4.0 * t * (1.0 - t)
                                + 0.03 * z_touch_reg_tilt * s_reg * (1.0 - t))
                                + mf_makeup_ln * (1.0 - t3)
                                - fff_margin_ln * t3);
                        let s_new = (f64::from(bs) * delta_ln.exp())
                            .clamp(f64::from(MIN_HAMMER_SPEED), f64::from(MAX_HAMMER_SPEED))
                            as f32;
                        candidate.push(s_new);
                    }
                    if candidate.windows(2).all(|w| w[1] > w[0]) {
                        reg.speeds = candidate;
                        break;
                    }
                    scale *= 0.5;
                }
            }
        }

        // -----------------------------------------------------------------
        // 8. Sympathetic coupling (computed AFTER final `excitation_scale`
        //    so realized bridge/duplex loop gain matches `Preset::validate()`)
        // -----------------------------------------------------------------
        {
            let base_res = f64::from(self.voicing.resonance_coupling);
            if base_res > 0.0 {
                // Use the exact realized ceiling (never introducing a finite
                // discontinuity at tiny `amount`), with a minimal ULP safety
                // margin only if rounding would cross `Preset::validate()`.
                let safe = out.max_safe_coupling().min(MAX_COUPLING);
                let res_mult = (a * (0.18 * z_sustain + 0.14 * z_res_resid)).exp();
                let mut cand = (base_res * res_mult).clamp(0.0, f64::from(safe)) as f32;
                if cand > safe {
                    cand = safe;
                }
                out.voicing.resonance_coupling = cand;
                if out.validate().is_err() && cand > 0.0 {
                    // Step just below exact boundary if f32 rounding in
                    // `coupling * max_b * duplex_response` crossed by 1 ULP.
                    out.voicing.resonance_coupling = (f64::from(safe) * (1.0 - 1.0e-5)) as f32;
                }
            }
        }

        // -----------------------------------------------------------------
        // 9. Provenance & validation
        // -----------------------------------------------------------------
        let tag = format!(
            "[variation v{} amount={} seed={}]",
            variation.version, variation.amount, variation.seed
        );
        if out.description.is_empty() {
            out.description = tag;
        } else {
            out.description = format!("{} {tag}", out.description);
        }

        out.validate()?;
        Ok(out)
    }
}

/// Checks `Preset::validate()`'s exact partial-series radicand and strict
/// frequency-ordering invariants for one key, reusing [`StringParams`] arithmetic
/// verbatim so floating-point rounding matches the renderer and validator.
fn partial_series_is_valid(base: &StringParams, f0: f32, b: f32, b4: f32) -> bool {
    if !(f0.is_finite() && f0 > 0.0 && b.is_finite() && b >= 0.0 && b4.is_finite()) {
        return false;
    }
    let probe = StringParams {
        f0,
        inharmonicity_b: b,
        inharmonicity_b4: b4,
        ..*base
    };
    let limit = MAX_PARTIAL_RATIO * SAMPLE_RATE;
    let mut previous = 0.0_f32;
    for k in 1..=MAX_PARTIALS {
        let radicand = probe.partial_radicand(k);
        if !(radicand.is_finite() && radicand > 0.0) {
            return false;
        }
        let f = probe.partial_freq(k);
        if !f.is_finite() || f <= previous {
            return false;
        }
        if f >= limit {
            return k != 1;
        }
        previous = f;
    }
    true
}

fn vary_event_noise(event: &mut EventNoise, a: f64, z_action: f64, stream: &mut Stream) {
    let z_lvl = stream.signed();
    let z_cent = stream.signed();
    let z_dec = stream.signed();

    let active = event.level_db.iter().any(|x| x.db > SILENT_ANCHOR_GUARD_DB);
    if !active {
        return;
    }
    let delta_db = a * (2.0 * z_action + 1.5 * z_lvl);
    for anchor in &mut event.level_db {
        if anchor.db <= SILENT_ANCHOR_GUARD_DB {
            continue;
        }
        let base_db = f64::from(anchor.db);
        let lo = base_db.min(-80.0);
        let hi = base_db.clamp(-6.0, 0.0);
        anchor.db = (base_db + delta_db).clamp(lo, hi) as f32;
    }
    let base_cent = f64::from(event.centroid_hz);
    let max_cent = base_cent
        .max(0.40 * f64::from(SAMPLE_RATE))
        .min(0.45 * f64::from(SAMPLE_RATE));
    event.centroid_hz = (base_cent * (a * 0.10 * z_cent).exp())
        .clamp(30.0_f64.min(base_cent), max_cent) as f32;
    event.decay_s = (f64::from(event.decay_s) * (a * 0.12 * z_dec).exp())
        .clamp(MIN_EVENT_NOISE_DECAY_S, MAX_EVENT_NOISE_DECAY_S) as f32;
}

fn vary_strike_noise(strike: &mut StrikeNoise, a: f64, z_action: f64, stream: &mut Stream) {
    let z_lvl = stream.signed();
    let z_cent = stream.signed();
    let z_dec = stream.signed();

    // Respect silent sentinel: if strike noise is disabled (including default
    // silent StrikeNoise), leave it completely untouched so serialization omits it.
    if *strike == StrikeNoise::default()
        || strike.level_db.iter().all(|x| x.db <= SILENT_ANCHOR_GUARD_DB)
    {
        return;
    }
    let delta_db = a * (1.8 * z_action + 1.2 * z_lvl);
    for anchor in &mut strike.level_db {
        if anchor.db <= SILENT_ANCHOR_GUARD_DB {
            continue;
        }
        let base_db = f64::from(anchor.db);
        let lo = base_db.min(-80.0);
        let hi = base_db.clamp(-12.0, 0.0);
        anchor.db = (base_db + delta_db).clamp(lo, hi) as f32;
    }
    let bw = f64::from(strike.bandwidth_hz);
    let max_cent = bw.min(0.45 * f64::from(SAMPLE_RATE));
    let min_cent = 100.0_f64.min(f64::from(strike.centroid_hz)).min(max_cent);
    strike.centroid_hz = (f64::from(strike.centroid_hz) * (a * 0.10 * z_cent).exp())
        .clamp(min_cent, max_cent) as f32;
    strike.decay_s = (f64::from(strike.decay_s) * (a * 0.10 * z_dec).exp()).clamp(
        f64::from(MIN_STRIKE_DECAY_S),
        f64::from(MAX_STRIKE_DECAY_S),
    ) as f32;
}
