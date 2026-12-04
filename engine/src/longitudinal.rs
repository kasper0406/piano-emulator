//! Longitudinal string modes and phantom partials (`PHYSICS.md` §1).
//!
//! Transverse vibration stretches the wire, modulating tension by a term
//! proportional to `(∂y/∂x)²` (Bank & Sujbert, JASA 117(4), 2005). This
//! one-way coupling drives longitudinal modes at `f'_k = k · c_L / (2 L)`
//! (~1–2.5 kHz in the bass, T60 ~ 0.14 s). Because the drive is quadratic in
//! transverse amplitude, it is negligible at pianissimo and adds the metallic
//! fortissimo growl characteristic of hard-struck bass strings.
//!
//! Simplification per `PHYSICS.md` §1: a single common excitation is formed
//! from the key's summed transverse bridge force via:
//! 1. A 2nd-order Butterworth anti-aliasing low-pass (`5.2 kHz`, >45 dB alias
//!    rejection at 19.1 kHz) strongly attenuates high transverse partials
//!    before squaring so fold-back into the longitudinal resonances stays
//!    negligible at 48 kHz.
//! 2. A first-order `+6 dB/oct` tilt (`∂/∂t`, standing in for `∂y/∂x`),
//!    squaring, a 250 Hz high-pass filter against DC and sub-audible difference
//!    terms, and smooth odd soft saturation.
//!
//! Output goes one-way to the soundboard and never feeds back into the
//! transverse banks or the sympathetic resonance bus. Activation is gated on
//! strike provenance (`notify_strike`) so sympathetic-only bass voices stay
//! idle at zero CPU cost, and all drive filter states are retired to exact zero
//! once the bank and input settle.

use crate::modal::ModalBank;
use crate::types::{interp_anchors, key_position, BLOCK, SAMPLE_RATE};

/// Highest key modelled with longitudinal modes (`A3`, MIDI 57), per
/// Bank & Lehtonen (JASA 128(3) EL117, 2010) and `PHYSICS.md` §1.
pub const LONGITUDINAL_MAX_KEY: u8 = 57;

/// Number of longitudinal modes per bass key.
const LONGITUDINAL_MODES: usize = 4;

/// Maximum permitted `voicing.longitudinal_gain`.
pub const MAX_LONGITUDINAL_GAIN: f32 = 1.0;

/// Anti-aliasing Butterworth pre-filter corner (Hz) before the squaring stage:
/// 2 × 5.2 kHz = 10.4 kHz << 24 kHz Nyquist, rejecting >12 kHz parent partials
/// that would otherwise fold into the longitudinal formants.
const DRIVE_AA_LP_HZ: f32 = 5_200.0;

/// High-pass corner on the squared bridge-force drive, Hz: removes DC and
/// sub-audible difference terms while passing the 1–2.5 kHz phantom band.
const DRIVE_HP_HZ: f32 = 250.0;

/// Soft saturation knee on the quadratic drive (in squared signal units),
/// ensuring extreme fortissimo chords remain strictly bounded and never clip
/// into distortion.
const DRIVE_SAT_KNEE: f32 = 0.08;

/// Base longitudinal T60, seconds (`PHYSICS.md` §1: ~0.15 s).
const LONGITUDINAL_T60_S: f32 = 0.14;

/// Retire the drive filter state to exact zero once the modal bank is idle and
/// both the transverse input and the drive filter state are below these floors.
const RETIRE_INPUT_PEAK: f32 = 1.0e-5;
const RETIRE_STATE_PEAK: f32 = 1.0e-6;

/// Direct-Form II Transposed 2nd-order Butterworth low-pass pre-filter.
#[derive(Clone, Copy, Debug)]
struct BiquadLp {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadLp {
    fn butterworth(fc_hz: f32) -> Self {
        let k = (std::f64::consts::PI * f64::from(fc_hz) / f64::from(SAMPLE_RATE)).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k2);
        let b0 = k2 * norm;
        let b1 = 2.0 * b0;
        let b2 = b0;
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - std::f64::consts::SQRT_2 * k + k2) * norm;
        BiquadLp {
            b0: b0 as f32,
            b1: b1 as f32,
            b2: b2 as f32,
            a1: a1 as f32,
            a2: a2 as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline(always)]
    fn step(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn state_peak(&self) -> f32 {
        self.z1.abs().max(self.z2.abs())
    }
}

/// One-way longitudinal resonator bank for a bass key (`<= A3`).
pub struct LongitudinalBank {
    bank: ModalBank,
    gain: f32,
    /// True from `notify_strike()` until the bank and drive filter history both
    /// settle to zero. Prevents sympathetic-only bass voices from activating
    /// the longitudinal stage and prevents frozen drive history on re-strike.
    active: bool,
    aa_lp: BiquadLp,
    prev_in: f32,
    hp_prev_x: f32,
    hp_prev_y: f32,
    hp_b0: f32,
    hp_a1: f32,
    drive_buf: [f32; BLOCK],
}

impl LongitudinalBank {
    /// Builds the longitudinal resonator bank for `key`. Keys above `A3` or
    /// presets with `gain <= 0.0` produce an empty bank that costs nothing on
    /// the audio path.
    pub fn new(key: u8, gain: f32) -> Self {
        let omega = (std::f32::consts::PI * DRIVE_HP_HZ / SAMPLE_RATE).tan();
        let hp_b0 = 1.0 / (1.0 + omega);
        let hp_a1 = (1.0 - omega) / (1.0 + omega);
        let aa_lp = BiquadLp::butterworth(DRIVE_AA_LP_HZ);

        if key > LONGITUDINAL_MAX_KEY || gain <= 0.0 {
            return LongitudinalBank {
                bank: ModalBank::with_capacity(0),
                gain: 0.0,
                active: false,
                aa_lp,
                prev_in: 0.0,
                hp_prev_x: 0.0,
                hp_prev_y: 0.0,
                hp_b0,
                hp_a1,
                drive_buf: [0.0; BLOCK],
            };
        }

        // Physical speaking length (m) and effective longitudinal wave speed
        // (m/s, rising from copper-wound bass ~3150 m/s toward plain steel
        // ~5050 m/s by A3).
        let pos = key_position(key);
        let length_m = interp_anchors(
            pos,
            &[
                (key_position(21), 1.95),
                (key_position(36), 1.45),
                (key_position(48), 1.05),
                (key_position(57), 0.78),
            ],
        );
        let c_l = interp_anchors(
            pos,
            &[
                (key_position(21), 3_150.0),
                (key_position(36), 3_550.0),
                (key_position(48), 4_300.0),
                (key_position(57), 5_050.0),
            ],
        );
        let f1 = c_l / (2.0 * length_m);
        let nyq_cap = 0.42 * SAMPLE_RATE;

        // Register taper: strongest in the bottom two octaves, tapering
        // smoothly to zero above A3 so there is no step across the break.
        let register_taper = interp_anchors(
            pos,
            &[
                (key_position(21), 1.0),
                (key_position(40), 1.0),
                (key_position(52), 0.55),
                (key_position(57), 0.25),
            ],
        );

        let mut bank = ModalBank::with_capacity(LONGITUDINAL_MODES);
        // Mode weights emphasize the 1st and 2nd longitudinal formants (1–2.5 kHz).
        const WEIGHTS: [f32; LONGITUDINAL_MODES] = [1.0, 0.72, 0.42, 0.22];
        for (idx, &w) in WEIGHTS.iter().enumerate() {
            let k = (idx + 1) as f32;
            let hz = k * f1;
            if hz >= nyq_cap {
                break;
            }
            // Slightly faster decay for higher longitudinal modes.
            let sigma = (6.91 / LONGITUDINAL_T60_S) * (1.0 + 0.25 * idx as f32);
            let r = (-sigma / SAMPLE_RATE).exp();
            // Mode gain normalized to the resonator bandwidth and scaled by
            // `gain` and register taper so fortissimo bass strikes add the
            // measured 1–2.5 kHz longitudinal growl while remaining strictly
            // bounded under `DRIVE_SAT_KNEE`.
            let mode_gain = 6.0 * (1.0 - r) * w * gain * register_taper;
            bank.push_mode(hz, sigma, mode_gain);
        }

        LongitudinalBank {
            bank,
            gain,
            active: false,
            aa_lp,
            prev_in: 0.0,
            hp_prev_x: 0.0,
            hp_prev_y: 0.0,
            hp_b0,
            hp_a1,
            drive_buf: [0.0; BLOCK],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.bank.is_empty()
    }

    pub fn is_idle(&self) -> bool {
        !self.active && self.bank.is_idle()
    }

    /// Arms the longitudinal bank on a hammer strike of this key.
    pub fn notify_strike(&mut self) {
        if !self.bank.is_empty() && self.gain > 0.0 {
            self.active = true;
        }
    }

    fn reset_drive_state(&mut self) {
        self.aa_lp.reset();
        self.prev_in = 0.0;
        self.hp_prev_x = 0.0;
        self.hp_prev_y = 0.0;
    }

    pub fn reset(&mut self) {
        self.bank.reset_state();
        self.active = false;
        self.reset_drive_state();
        self.drive_buf.fill(0.0);
    }

    /// Processes one block of transverse bridge force `transverse` and adds
    /// the longitudinal response into `out`.
    pub fn process_add(&mut self, transverse: &[f32], out: &mut [f32]) {
        debug_assert_eq!(transverse.len(), BLOCK);
        debug_assert_eq!(out.len(), BLOCK);
        if self.bank.is_empty() || self.gain <= 0.0 || (!self.active && self.bank.is_idle()) {
            return;
        }

        // Form band-limited, +6 dB/oct tilted, squared, high-passed, soft-bounded
        // drive. Scale the band-limited differentiator so typical fortissimo
        // bass bridge-force swings (<5.2 kHz) land cleanly in the quadratic
        // operating region before `DRIVE_SAT_KNEE`.
        const DIFF_SCALE: f32 = 110.0;
        let mut prev_in = self.prev_in;
        let mut hp_x = self.hp_prev_x;
        let mut hp_y = self.hp_prev_y;
        let b0 = self.hp_b0;
        let a1 = self.hp_a1;
        let mut input_peak = 0.0f32;
        let mut drive_peak = 0.0f32;

        for (i, &raw_x) in transverse.iter().enumerate() {
            input_peak = input_peak.max(raw_x.abs());
            let x = self.aa_lp.step(raw_x);
            let diff = (x - prev_in) * DIFF_SCALE;
            prev_in = x;
            let sq = diff * diff;
            let hp = b0 * (sq - hp_x) + a1 * hp_y;
            hp_x = sq;
            hp_y = hp;
            // Smooth odd soft-saturation: linear for small |hp|, bounded by DRIVE_SAT_KNEE.
            let sat = hp / (1.0 + hp.abs() / DRIVE_SAT_KNEE);
            drive_peak = drive_peak.max(sat.abs());
            self.drive_buf[i] = sat;
        }
        self.prev_in = prev_in;
        self.hp_prev_x = hp_x;
        self.hp_prev_y = hp_y;

        self.bank.process_add(&self.drive_buf, out);

        // Retire cleanly to exact zero once both the modal bank and the drive
        // filter history have decayed below audibility, leaving zero stale
        // state for the next strike.
        let state_peak = self
            .aa_lp
            .state_peak()
            .max(self.prev_in.abs())
            .max(self.hp_prev_x.abs())
            .max(self.hp_prev_y.abs())
            .max(drive_peak);
        if self.bank.is_idle() && input_peak < RETIRE_INPUT_PEAK && state_peak < RETIRE_STATE_PEAK {
            self.bank.reset_state();
            self.reset_drive_state();
            self.active = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft_mag(samples: &[f32], freq_hz: f32) -> f32 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        let w = std::f64::consts::TAU * f64::from(freq_hz) / f64::from(SAMPLE_RATE);
        for (i, &s) in samples.iter().enumerate() {
            let phase = w * i as f64;
            re += f64::from(s) * phase.cos();
            im -= f64::from(s) * phase.sin();
        }
        (re.hypot(im) * 2.0 / samples.len() as f64) as f32
    }

    #[test]
    fn treble_keys_and_zero_gain_stay_empty() {
        assert!(LongitudinalBank::new(60, 0.25).is_empty());
        assert!(LongitudinalBank::new(36, 0.0).is_empty());
        assert!(!LongitudinalBank::new(36, 0.25).is_empty());
    }

    #[test]
    fn sympathetic_input_without_strike_keeps_bank_idle() {
        let mut bank = LongitudinalBank::new(36, 0.5);
        let mut x = [0.0f32; BLOCK];
        for (i, v) in x.iter_mut().enumerate() {
            *v = 0.05 * (i as f32 * 0.2).sin();
        }
        let mut out = [0.0f32; BLOCK];
        bank.process_add(&x, &mut out);
        assert!(bank.is_idle());
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn longitudinal_drive_grows_quadratically_at_expected_phantom_peak() {
        // C2: length_m = 1.45, c_l = 3550 => f1 = 1224.14 Hz.
        // Drive with two in-band parent partials whose sum equals f1:
        // f_a = 424.14 Hz, f_b = 800.0 Hz => f_a + f_b = 1224.14 Hz.
        let f1 = 3550.0 / (2.0 * 1.45);
        let f_a = 424.14f32;
        let f_b = f1 - f_a;
        let measure_peak = |amp: f32| -> f32 {
            let mut bank = LongitudinalBank::new(36, 0.5);
            bank.notify_strike();
            let mut rendered = Vec::with_capacity(64 * BLOCK);
            let mut out = [0.0f32; BLOCK];
            for b in 0..64 {
                let mut x = [0.0f32; BLOCK];
                for (i, v) in x.iter_mut().enumerate() {
                    let t = (b * BLOCK + i) as f32 / SAMPLE_RATE;
                    *v = amp
                        * ((std::f32::consts::TAU * f_a * t).sin()
                            + (std::f32::consts::TAU * f_b * t).sin());
                }
                out.fill(0.0);
                bank.process_add(&x, &mut out);
                rendered.extend_from_slice(&out);
            }
            // Measure steady-state spectral magnitude right at f1 = f_a + f_b.
            dft_mag(&rendered[rendered.len() / 2..], f1)
        };
        let soft = measure_peak(0.00025);
        let loud = measure_peak(0.0010); // 4x input -> ~16x phantom amplitude at f1
        let ratio = loud / soft.max(1e-12);
        assert!(
            ratio > 12.0 && ratio < 18.0,
            "expected quadratic (~16x) phantom peak growth at {f1:.1} Hz, got {ratio:.2}x (soft={soft:e}, loud={loud:e})"
        );
    }

    #[test]
    fn high_transverse_partials_above_quarter_rate_do_not_alias_into_longitudinal_modes() {
        // A3 (key 57): f1 = 5050 / (2 * 0.78) = 3237.18 Hz; 3*f1 = 9711.5 Hz.
        // A transverse partial at 19.144 kHz has 2*f = 38.288 kHz, which without
        // pre-filtering aliases to 48 - 38.288 = 9.712 kHz right on top of 3*f1.
        let f3 = 3.0 * 5050.0 / (2.0 * 0.78);
        let alias_parent = (SAMPLE_RATE - f3) * 0.5; // ~19.144 kHz
        let inband_a = 1_500.0f32;
        let inband_b = (5050.0 / (2.0 * 0.78)) - inband_a; // sums to f1 = 3237.18 Hz

        let run_sine = |f_a: f32, f_b: Option<f32>| -> f32 {
            let mut bank = LongitudinalBank::new(57, 1.0);
            bank.notify_strike();
            let mut rendered = Vec::with_capacity(64 * BLOCK);
            let mut out = [0.0f32; BLOCK];
            for b in 0..64 {
                let mut x = [0.0f32; BLOCK];
                for (i, v) in x.iter_mut().enumerate() {
                    let t = (b * BLOCK + i) as f32 / SAMPLE_RATE;
                    let s = (std::f32::consts::TAU * f_a * t).sin()
                        + f_b.map_or(0.0, |fb| (std::f32::consts::TAU * fb * t).sin());
                    *v = 0.005 * s;
                }
                out.fill(0.0);
                bank.process_add(&x, &mut out);
                rendered.extend_from_slice(&out);
            }
            let tail = &rendered[rendered.len() / 2..];
            (tail.iter().map(|v| v * v).sum::<f32>() / tail.len() as f32).sqrt()
        };

        let inband_rms = run_sine(inband_a, Some(inband_b));
        let aliased_rms = run_sine(alias_parent, None);
        let rejection_db = 20.0 * (inband_rms / aliased_rms.max(1e-15)).log10();
        assert!(
            rejection_db > 45.0,
            "expected >45 dB alias rejection for {alias_parent:.0} Hz parent, got {rejection_db:.1} dB (inband={inband_rms:e}, aliased={aliased_rms:e})"
        );
    }

    #[test]
    fn longitudinal_output_stays_bounded_retires_cleanly_and_restrikes_identically() {
        let mut bank = LongitudinalBank::new(21, 1.0); // A0 at max gain
        bank.notify_strike();
        let mut out = [0.0f32; BLOCK];
        let mut burst = [0.0f32; BLOCK];
        for (i, v) in burst.iter_mut().enumerate() {
            *v = 5.0 * (i as f32 * 0.15).sin();
        }
        let mut peak = 0.0f32;
        for _ in 0..10 {
            out.fill(0.0);
            bank.process_add(&burst, &mut out);
            for &v in &out {
                assert!(v.is_finite());
                peak = peak.max(v.abs());
            }
        }
        assert!(peak > 0.0 && peak < 2.0, "unexpected peak {peak}");

        // Feed silence until retired to idle with zero drive state.
        let zero = [0.0f32; BLOCK];
        for _ in 0..600 {
            out.fill(0.0);
            bank.process_add(&zero, &mut out);
        }
        assert!(bank.is_idle(), "longitudinal bank should retire to idle");

        // Re-striking after idle retirement must match a fresh bank bit-for-bit.
        let mut fresh = LongitudinalBank::new(21, 1.0);
        bank.notify_strike();
        fresh.notify_strike();
        let (mut out_re, mut out_fresh) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        for _ in 0..5 {
            out_re.fill(0.0);
            out_fresh.fill(0.0);
            bank.process_add(&burst, &mut out_re);
            fresh.process_add(&burst, &mut out_fresh);
            assert_eq!(out_re, out_fresh, "stale drive history leaked into re-strike");
        }
    }
}
