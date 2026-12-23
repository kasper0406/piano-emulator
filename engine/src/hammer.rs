//! Lumped nonlinear felt hammer.
//!
//! At note-on the hammer/string collision is integrated forward into a short
//! force pulse, which the voice then streams into the string's modal banks.
//! Precomputing keeps the per-sample audio loop free of branches and lets the
//! unison strings read the same pulse at slightly different offsets.
//!
//! ```text
//! felt:   F = K c^p (1 + lambda dc/dt)   for compression c > 0
//! hammer: m v' = -F,                     c = x_hammer - y_contact
//! string: y_contact' = [F(t) - beta F(t - t_ref) - k_string y_contact] / (2 Z)
//! ```
//!
//! The string surrogate is the whole physics of the collision. A force applied
//! to a string launches velocity waves `F/(2Z)` both ways; the one travelling
//! to the agraffe comes back inverted after the round trip `t_ref` and stops
//! the contact point from running away from the hammer. That delayed term is
//! what makes a treble note (agraffe 30 us away, so the string stiffens almost
//! at once) have a short felt-dominated contact while a bass note (round trip
//! 4 ms, longer than the contact itself) rides on a purely resistive string for
//! milliseconds — and its arrivals *during* contact put the ripple in the force
//! pulse that gives a real piano tone its upper partials. The reflection from
//! the bridge side arrives long after any contact ends and is not modelled.
//!
//! The reflection is a delayed positive feedback path of gain
//! `k_felt t_ref / 2Z`, and beyond ~1 the lossless lumped model diverges — a
//! property of the model, not of the integrator. `beta` therefore carries as
//! much of it as is safe (all of it up to a hard mezzo-forte anywhere below the
//! top octave) and hands the rest to `k_string = (1 - beta) 2Z / t_ref`, the
//! spring the reflection is equivalent to once several round trips have passed.
//! The two have the same static effect on the contact; only the ripple differs.

use crate::types::{velocity_from_midi, SAMPLE_RATE};

/// Longest force pulse the scratch buffer can hold: 20 ms, far above the
/// 0.4-6 ms a real contact lasts, so the integration can never overrun.
pub const MAX_PULSE_SAMPLES: usize = 960;

/// Longest per-unison-string timing skew, 0.3 ms.
pub const MAX_SKEW_SAMPLES: usize = 15;

/// Physical hammer speed rails (m/s) supported by the contact integrator,
/// including under una corda. Real pianos span ~0.15 m/s (ppp) to ~6-8 m/s (fff);
/// these bounds leave ample room for character presets while preventing
/// subnormal silent strikes or integrator overflow.
pub const MIN_HAMMER_SPEED: f32 = 0.05;
pub const MAX_HAMMER_SPEED: f32 = 25.0;

/// Substeps per audio sample used when integrating the collision. The felt
/// spring is the fastest thing in the instrument (~20 krad/s at a fortissimo
/// C8) and needs several steps per cycle; it also sets the resolution of the
/// reflection delay line, which is only 1.6 audio samples long at the top of
/// the compass. A note-on costs 5-130 us of the audio thread's budget.
const OVERSAMPLE: usize = 8;

/// Largest delayed-reflection loop gain `k_felt t_ref / 2Z` the contact model
/// carries literally. The reflection is a delayed positive feedback path, and
/// once its gain passes ~1 the lossless lumped model diverges — which is a
/// property of the model, not of the integrator. Above the limit the surplus is
/// handed to the reflection's quasi-static equivalent, the string spring
/// `2Z / t_ref`, which has the same effect on the contact but no delay.
const MAX_REFLECTION_GAIN_MARGIN: f32 = 1.0;

/// Ceiling on the Hunt-Crossley factor. The felt cannot stiffen without bound,
/// and the returning reflection can make the compression rate jump.
const MAX_HYSTERESIS_FACTOR: f32 = 2.0;

#[derive(Clone, Copy, Debug)]
pub struct HammerParams {
    /// Hammer head mass, kg.
    pub mass: f32,
    /// Felt stiffness K, in N/m^p.
    pub stiffness: f32,
    /// Felt nonlinearity exponent p.
    pub exponent: f32,
    /// Transverse wave impedance of one string, kg/s.
    pub impedance: f32,
    /// Strings the hammer meets at once. They load it in parallel, so the
    /// driving-point impedance and stiffness it works against are this many
    /// times a single string's, and each string receives this fraction of the
    /// force. It is the main reason a bass note's contact lasts three times a
    /// treble note's. Under una corda the hammer meets one string fewer.
    pub strings: f32,
    /// Round trip from the strike point to the agraffe and back, in seconds.
    /// Sets where the string stops looking resistive and starts looking stiff.
    pub reflection_seconds: f32,
    /// Hunt-Crossley hysteresis coefficient, s/m: the felt is stiffer while
    /// being compressed than while relaxing, so it returns less energy than it
    /// stored. The loss grows with impact speed, which is the measured
    /// behaviour of felt (restitution ~0.9 at 1 m/s falling to ~0.6 at 4 m/s).
    pub hysteresis: f32,
    /// Stiffness multiplier applied under una corda.
    pub una_corda_stiffness: f32,
    /// Velocity reflection coefficient of the agraffe end of the speaking
    /// length. Below one because the termination is not perfectly rigid and,
    /// more importantly, string stiffness disperses the returning pulse.
    pub reflection_gain: f32,
    /// Precomputed per-key monotone hammer velocity table, m/s, indexed by
    /// integer MIDI velocity `1..=127` (`velocity_lut[0] = 0.0`). Built from
    /// the preset's register-anchored monotone cubic curve in log-speed.
    pub velocity_lut: [f32; 128],
}

/// Builds a strictly monotone 128-entry hammer-speed LUT (m/s) over MIDI
/// velocities `1..=127` using Fritsch–Carlson monotone cubic Hermite
/// interpolation (PCHIP) in `(velocity, ln(speed))`.
///
/// Precondition: `velocities.len() == speeds.len() >= 2`, `velocities` is
/// strictly ascending with `velocities[0] == 1.0` and
/// `*velocities.last() == 127.0`, and `speeds` is strictly ascending and
/// positive.
pub fn build_velocity_lut(velocities: &[f32], speeds: &[f32]) -> [f32; 128] {
    let m = velocities.len();
    assert!(m >= 2 && m == speeds.len());
    let xs: Vec<f64> = velocities.iter().map(|&v| f64::from(v)).collect();
    let ys: Vec<f64> = speeds.iter().map(|&s| f64::from(s).ln()).collect();

    let mut h = vec![0.0f64; m - 1];
    let mut delta = vec![0.0f64; m - 1];
    for i in 0..m - 1 {
        h[i] = xs[i + 1] - xs[i];
        delta[i] = (ys[i + 1] - ys[i]) / h[i];
    }

    let mut d = vec![0.0f64; m];
    if m == 2 {
        d[0] = delta[0];
        d[1] = delta[0];
    } else {
        for i in 1..m - 1 {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
        }
        let d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
        d[0] = d0.clamp(0.05 * delta[0], 3.0 * delta[0]);
        let dm = ((2.0 * h[m - 2] + h[m - 3]) * delta[m - 2] - h[m - 2] * delta[m - 3])
            / (h[m - 2] + h[m - 3]);
        d[m - 1] = dm.clamp(0.05 * delta[m - 2], 3.0 * delta[m - 2]);
    }

    let mut lut = [0.0f32; 128];
    let mut seg = 0usize;
    for vel in 1..=127usize {
        let x = vel as f64;
        while seg + 1 < m - 1 && x > xs[seg + 1] {
            seg += 1;
        }
        let t = ((x - xs[seg]) / h[seg]).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let log_s = h00 * ys[seg] + h10 * h[seg] * d[seg] + h01 * ys[seg + 1]
            + h11 * h[seg] * d[seg + 1];
        lut[vel] = log_s.exp() as f32;
    }
    lut
}

impl HammerParams {
    /// Length of the reflection delay line, in integration substeps.
    fn reflection_substeps(&self) -> usize {
        let steps = (self.reflection_seconds * SAMPLE_RATE * OVERSAMPLE as f32).round() as usize;
        steps.clamp(1, MAX_PULSE_SAMPLES * OVERSAMPLE)
    }

    pub fn velocity_min(&self) -> f32 {
        self.velocity_lut[1]
    }

    pub fn velocity_max(&self) -> f32 {
        self.velocity_lut[127]
    }

    /// MIDI velocity `1..=127` (including fine 16-bit MIDI 2.0 steps) to
    /// hammer velocity in m/s via the precomputed per-key monotone cubic LUT.
    pub fn hammer_velocity(&self, vel: u16) -> f32 {
        let v = velocity_from_midi(vel).clamp(1.0, 127.0);
        let lo = (v.floor() as usize).clamp(1, 126);
        let frac = v - lo as f32;
        let a = self.velocity_lut[lo];
        let b = self.velocity_lut[lo + 1];
        a + frac * (b - a)
    }
}

pub struct Hammer {
    params: HammerParams,
    una_corda: bool,
    pulse: Vec<f32>,
    /// Force applied over the last round trip to the agraffe, one entry per
    /// integration substep: the delay line the reflection comes back through.
    history: Vec<f32>,
    len: usize,
    cursor: usize,
    /// Speed of the hardest blow in the pulse, m/s.
    speed: f32,
    /// What was left of the pulse when the last strike took it over. Kept apart
    /// from it, because a further strike in the same block replaces that one and
    /// not the contact both interrupt.
    outstanding: Vec<f32>,
    outstanding_len: usize,
    outstanding_speed: f32,
}

impl Hammer {
    pub fn new(params: HammerParams) -> Self {
        Hammer {
            una_corda: false,
            pulse: vec![0.0; MAX_PULSE_SAMPLES],
            history: vec![0.0; params.reflection_substeps()],
            params,
            len: 0,
            cursor: 0,
            speed: 0.0,
            outstanding: vec![0.0; MAX_PULSE_SAMPLES],
            outstanding_len: 0,
            outstanding_speed: 0.0,
        }
    }

    pub fn params(&self) -> &HammerParams {
        &self.params
    }

    pub fn set_una_corda(&mut self, on: bool) {
        self.una_corda = on;
    }

    pub fn una_corda(&self) -> bool {
        self.una_corda
    }

    /// Integrates a strike at MIDI velocity `vel` through this hammer's own
    /// velocity mapping. Velocity 0 is a silent press (matching engine dispatch)
    /// and clears any active pulse without exciting the string.
    pub fn strike_midi(&mut self, vel: u16) {
        if vel == 0 {
            self.reset();
            return;
        }
        self.strike(self.params.hammer_velocity(vel));
    }

    /// Integrates a strike at `velocity` m/s into the pulse buffer and rewinds
    /// the read cursor. Allocation-free: both buffers are sized at construction.
    ///
    /// A strike during contact does not cut the blow it interrupts: what is
    /// left of the old pulse runs on under the new one, and the string feels
    /// the larger of the two forces, since there is one hammer.
    pub fn strike(&mut self, velocity: f32) {
        if self.cursor > 0 {
            let left = self.cursor.min(self.len)..self.len;
            self.outstanding_len = left.len();
            self.outstanding[..left.len()].copy_from_slice(&self.pulse[left]);
            self.outstanding_speed = self.speed;
        }
        self.len = 0;
        self.cursor = 0;
        self.speed = 0.0;
        if !velocity.is_finite() || velocity <= 0.0 {
            return;
        }
        let k = if self.una_corda {
            self.params.stiffness * self.params.una_corda_stiffness
        } else {
            self.params.stiffness
        };
        let m = self.params.mass;
        let p = self.params.exponent;
        let hysteresis = self.params.hysteresis;
        let met = if self.una_corda {
            (self.params.strings - 1.0).max(1.0)
        } else {
            self.params.strings
        };
        let two_z = 2.0 * self.params.impedance * met;
        let dt = 1.0 / (SAMPLE_RATE * OVERSAMPLE as f32);

        // How much of the reflection the model can carry as a delay: estimate
        // the felt stiffness at the deepest compression this strike will reach
        // (all the hammer's energy stored in the felt) and cap the loop gain.
        let c_max = ((p + 1.0) * m * velocity * velocity / (2.0 * k)).powf(1.0 / (p + 1.0));
        let felt_stiffness_max = p * k * c_max.powf(p - 1.0);
        let loop_gain = felt_stiffness_max * self.params.reflection_seconds / two_z;
        if !c_max.is_finite() || !felt_stiffness_max.is_finite() || !loop_gain.is_finite() {
            return;
        }
        // Fraction of the reflection the delay line may carry; the rest goes to
        // the spring it is equivalent to once several round trips have passed.
        let carried = (MAX_REFLECTION_GAIN_MARGIN / loop_gain).min(1.0);
        let delayed = self.params.reflection_gain * carried;
        let string_stiffness = (1.0 - carried) * two_z / self.params.reflection_seconds;

        // Hammer and contact-point displacement, both zero at first touch.
        let mut x = 0.0f32;
        let mut y = 0.0f32;
        let mut v = velocity;
        let mut touched = false;

        self.history.fill(0.0);
        let mut read = 0usize;
        for n in 0..MAX_PULSE_SAMPLES {
            let mut acc = 0.0f32;
            let mut separated = false;
            for _ in 0..OVERSAMPLE {
                let c = x - y;
                // What the string pushes back with: the inverted reflection on
                // its way home, plus the stiffness standing in for the rest of it.
                let string_reaction = delayed * self.history[read] + string_stiffness * y;

                // The force sets the rate it depends on, `dc/dt = v - (F -
                // reaction) / 2Z`, so the two are solved together. Taking the
                // rate from the substep before closes that loop one step late
                // with a gain of `felt lambda / 2Z`; past 1, on a hard treble
                // strike, the force then alternates however short the step.
                let felt = if c > 0.0 { k * c.powf(p) } else { 0.0 };
                let resistance = two_z + felt * hysteresis;
                let compression_rate = (two_z * v + string_reaction - felt) / resistance;
                // Hysteresis may not pull the felt into tension, hence the zero.
                let f = felt * (1.0 + hysteresis * compression_rate).clamp(0.0, MAX_HYSTERESIS_FACTOR);
                touched |= f > 0.0;
                acc += f;

                self.history[read] = f;
                read += 1;
                if read == self.history.len() {
                    read = 0;
                }

                // Semi-implicit step for the contact point: the felt's local
                // stiffness dF/dc = p F / c passes 1e6 N/m at a hard treble
                // strike, so solving the step for y instead of stepping it
                // explicitly is what keeps the integration bounded without
                // paying for 100x oversampling. The felt's own loss takes up
                // part of that stiffness, as it does of the force (not when the
                // factor is at its ceiling; ignored, it is 0.04 % of the peak).
                let felt_stiffness =
                    if c > 0.0 { p * f * two_z / (c * resistance) } else { 0.0 };
                let contact_velocity = (f - string_reaction) / (two_z + felt_stiffness * dt);
                v -= f / m * dt;
                x += v * dt;
                y += contact_velocity * dt;
                if !f.is_finite() || !x.is_finite() || !y.is_finite() || !v.is_finite() {
                    self.len = 0;
                    self.cursor = 0;
                    return;
                }
                separated |= touched && x - y <= 0.0;
            }
            // The banks are driven per string, so the force is shared out: over
            // the whole group, because una corda's redistribution of it over
            // the strings the hammer meets is `string::strike_vector`'s.
            let sample = acc / (OVERSAMPLE as f32 * self.params.strings);
            if !sample.is_finite() {
                self.len = 0;
                self.cursor = 0;
                return;
            }
            self.pulse[n] = sample;
            self.len = n + 1;
            if separated {
                break;
            }
        }
        self.speed = velocity;
        let tail = self.outstanding_len;
        if tail > 0 {
            if tail > self.len {
                self.pulse[self.len..tail].fill(0.0);
                self.len = tail;
            }
            for (f, &old) in self.pulse.iter_mut().zip(&self.outstanding[..tail]) {
                *f = f.max(old);
            }
            self.speed = velocity.max(self.outstanding_speed);
        }
    }

    /// Speed of the hardest blow whose pulse the string has not had all of, in
    /// m/s; zero once the contact is over.
    pub fn contact_speed(&self) -> f32 {
        if self.cursor < self.len {
            self.speed
        } else {
            0.0
        }
    }

    /// Force pulse computed by the last `strike`, in newtons.
    pub fn pulse(&self) -> &[f32] {
        &self.pulse[..self.len]
    }

    /// True while any unison string still has pulse left to read.
    pub fn is_active(&self) -> bool {
        self.len > 0 && self.cursor < self.len + MAX_SKEW_SAMPLES
    }

    /// Adds this block's slice of the force pulse into `out`, delayed by `skew`
    /// samples. Does not move the cursor, so every unison string can call it.
    pub fn add_pulse(&self, out: &mut [f32], skew: usize, gain: f32) {
        for (i, o) in out.iter_mut().enumerate() {
            let idx = self.cursor + i;
            if idx >= skew {
                if let Some(&f) = self.pulse().get(idx - skew) {
                    *o += gain * f;
                }
            }
        }
    }

    /// Advances the read cursor once all strings have been fed this block.
    pub fn advance(&mut self, frames: usize) {
        self.cursor += frames;
    }

    /// Abandons any pulse still in flight.
    pub fn reset(&mut self) {
        self.outstanding_len = 0;
        self.len = 0;
        self.cursor = 0;
        self.una_corda = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset::Preset;
    use crate::types::{HIGHEST_KEY, LOWEST_KEY};

    fn hammer_for(key: u8) -> Hammer {
        Hammer::new(Preset::default().hammer_params(key))
    }

    fn struck(key: u8, vel: u16) -> Hammer {
        let mut h = hammer_for(key);
        h.strike_midi(vel);
        h
    }

    fn peak(h: &Hammer) -> f32 {
        h.pulse().iter().fold(0.0f32, |m, &v| m.max(v))
    }

    fn duration_ms(h: &Hammer) -> f32 {
        h.pulse().len() as f32 / SAMPLE_RATE * 1000.0
    }

    /// Fraction of the pulse's energy above `edge` Hz, by direct DFT of the
    /// force pulse — the measure of how bright the strike is.
    fn high_energy_fraction(h: &Hammer, edge: f32) -> f32 {
        let pulse = h.pulse();
        let bin = |f: f32| -> f32 {
            let w = std::f32::consts::TAU * f / SAMPLE_RATE;
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for (n, &s) in pulse.iter().enumerate() {
                let phase = w * n as f32;
                re += s * phase.cos();
                im -= s * phase.sin();
            }
            re * re + im * im
        };
        let mut total = 0.0;
        let mut high = 0.0;
        // 100 Hz .. 8 kHz in 100 Hz steps: the band the strike's colour lives in.
        for i in 1..=80 {
            let f = 100.0 * i as f32;
            let e = bin(f);
            total += e;
            if f >= edge {
                high += e;
            }
        }
        high / total
    }

    #[test]
    fn velocity_mapping_is_monotonic_and_bounded() {
        let params = Preset::default().hammer_params(60);
        assert!((params.hammer_velocity(1) - params.velocity_min()).abs() < 1e-6);
        assert!((params.hammer_velocity(127) - params.velocity_max()).abs() < 1e-4);
        let mut prev = 0.0;
        for vel in 1..=127u16 {
            let v = params.hammer_velocity(vel);
            assert!(v > prev, "non-monotone at vel {vel}: {v} <= {prev}");
            prev = v;
        }
        // PCHIP in log-speed on a 2-knot curve reproduces exact exponential.
        let exp_lut = build_velocity_lut(&[1.0, 127.0], &[0.2, 6.0]);
        for vel in 1..=127usize {
            let want = 0.2f32 * (6.0f32 / 0.2f32).powf((vel as f32 - 1.0) / 126.0);
            assert!(
                (exp_lut[vel] / want - 1.0).abs() < 1e-5,
                "vel {vel}: got {}, want {want}",
                exp_lut[vel]
            );
        }
    }

    #[test]
    fn contact_time_is_physical_across_the_compass() {
        for key in [21u8, 40, 60, 84, 108] {
            for vel in [20u16, 80, 127] {
                let h = struck(key, vel);
                let ms = duration_ms(&h);
                // The spec's 0.5-3 ms is the typical range; a pianissimo bass
                // strike genuinely stays in contact for twice that.
                assert!(
                    (0.35..6.0).contains(&ms),
                    "key {key} vel {vel}: contact {ms} ms"
                );
            }
        }
    }

    #[test]
    fn contact_shortens_towards_the_treble() {
        let bass = duration_ms(&struck(21, 80));
        let middle = duration_ms(&struck(60, 80));
        let treble = duration_ms(&struck(96, 80));
        assert!(bass > middle, "bass {bass} ms vs middle {middle} ms");
        assert!(middle > treble, "middle {middle} ms vs treble {treble} ms");
    }

    #[test]
    fn no_strike_anywhere_runs_away() {
        // The delayed reflection is a positive feedback path, so this is the
        // load-bearing test of the whole contact model: over the entire
        // key/velocity plane the pulse must stay a passive collision. Impulse
        // is `m v (1 + e)`, and the restitution `e` of a felt hammer against a
        // string that carries energy away cannot reach 1.
        for key in LOWEST_KEY..=HIGHEST_KEY {
            for vel in [1u16, 20, 48, 80, 110, 127] {
                let h = struck(key, vel);
                let m = h.params().mass;
                let v = h.params().hammer_velocity(vel);
                let impulse: f32 =
                    h.pulse().iter().sum::<f32>() * h.params().strings / SAMPLE_RATE;
                assert!(
                    h.pulse().iter().all(|f| f.is_finite() && *f >= 0.0),
                    "key {key} vel {vel}: pulse is not a positive finite force"
                );
                assert!(
                    impulse > m * v * 0.9 && impulse < m * v * 2.0,
                    "key {key} vel {vel}: impulse {impulse} vs m v {}",
                    m * v
                );
            }
        }
    }

    /// The pulse is a smooth function of the hammer's speed: a change in its
    /// last digits does not show in the force, and a harder strike never peaks
    /// lower.
    #[test]
    fn a_strike_does_not_depend_on_the_last_digits_of_its_speed() {
        for key in LOWEST_KEY..=HIGHEST_KEY {
            let mut h = hammer_for(key);
            for una_corda in [false, true] {
                h.set_una_corda(una_corda);
                let mut softer = 0.0;
                for vel in 1..=127u16 {
                    let speed = h.params().hammer_velocity(vel);
                    h.strike(speed);
                    let (pulse, top) = (h.pulse().to_vec(), peak(&h));
                    let at = format!("key {key} vel {vel} una corda {una_corda}");
                    assert!(top > softer, "{at}: peak {top} N after {softer} N");
                    softer = top;
                    if vel % 3 == 1 {
                        h.strike(speed * (1.0 + 1e-6));
                        for n in 0..pulse.len().max(h.pulse().len()) {
                            let f = |p: &[f32]| p.get(n).copied().unwrap_or(0.0);
                            let moved = (f(h.pulse()) - f(&pulse)).abs() / top;
                            assert!(moved < 1e-3, "{at}: sample {n} moved {moved} of the peak");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn harder_strikes_are_shorter_stronger_and_brighter() {
        let soft = struck(60, 30);
        let hard = struck(60, 120);
        assert!(peak(&hard) > peak(&soft) * 4.0);
        assert!(
            hard.pulse().len() < soft.pulse().len(),
            "hard {} ms vs soft {} ms",
            duration_ms(&hard),
            duration_ms(&soft)
        );
        let (b_soft, b_hard) = (
            high_energy_fraction(&soft, 1000.0),
            high_energy_fraction(&hard, 1000.0),
        );
        assert!(b_hard > b_soft * 1.2, "brightness {b_soft} -> {b_hard}");
    }

    /// A strike during contact runs on over what is left of the one before it:
    /// the force is never under either, nor over the harder one's peak.
    #[test]
    fn a_strike_during_contact_does_not_cut_the_blow_it_interrupts() {
        const READ: usize = crate::types::BLOCK;
        for (first, second) in [(10u16, 30u16), (100, 20), (60, 64)] {
            let (before, alone) = (struck(28, first), struck(28, second));
            let mut h = struck(28, first);
            h.advance(READ);
            h.strike_midi(second);
            let at = |p: &[f32], n: usize| p.get(n).copied().unwrap_or(0.0);
            let (left, ceiling) = (&before.pulse()[READ..], peak(&before).max(peak(&alone)));
            assert!(left.iter().any(|&f| f > 0.0), "the contact was already over");
            for n in 0..MAX_PULSE_SAMPLES {
                let want = at(left, n).max(at(alone.pulse(), n));
                assert_eq!(at(h.pulse(), n), want, "{first} then {second}, sample {n}");
                assert!(want <= ceiling);
            }
        }
    }

    /// Two harder strikes in one block, both into the same contact: the second
    /// replaces the first and neither cuts what the string was being given.
    #[test]
    fn two_strikes_in_one_block_keep_the_contact_they_interrupt() {
        const READ: usize = crate::types::BLOCK;
        let before = struck(28, 80);
        let alone = struck(28, 100);
        let mut h = struck(28, 80);
        h.advance(READ);
        h.strike_midi(90);
        h.strike_midi(100);
        let at = |p: &[f32], n: usize| p.get(n).copied().unwrap_or(0.0);
        for n in 0..MAX_PULSE_SAMPLES {
            let want = at(before.pulse(), READ + n).max(at(alone.pulse(), n));
            assert_eq!(at(h.pulse(), n), want, "sample {n}");
        }
        h.advance(MAX_PULSE_SAMPLES);
        h.strike_midi(100);
        assert_eq!(h.pulse(), alone.pulse(), "a contact that was over came back");
    }

    #[test]
    fn una_corda_softens_the_blow() {
        let mut normal = hammer_for(60);
        let mut soft = hammer_for(60);
        soft.set_una_corda(true);
        normal.strike(2.0);
        soft.strike(2.0);
        assert!(peak(&soft) < peak(&normal));
        assert!(soft.pulse().len() > normal.pulse().len());
        assert!(high_energy_fraction(&soft, 1000.0) < high_energy_fraction(&normal, 1000.0));
    }

    #[test]
    fn skew_delays_the_pulse() {
        let mut h = hammer_for(60);
        h.strike(2.0);
        let mut a = [0.0f32; 64];
        let mut b = [0.0f32; 64];
        h.add_pulse(&mut a, 0, 1.0);
        h.add_pulse(&mut b, 10, 1.0);
        assert_eq!(&a[..54], &b[10..]);
        assert!(b[..10].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn restriking_reuses_the_buffers() {
        let mut h = hammer_for(60);
        let pulse_ptr = h.pulse.as_ptr();
        for vel in [1u16, 64, 127] {
            h.strike_midi(vel);
            assert!(h.is_active());
        }
        assert_eq!(h.pulse.as_ptr(), pulse_ptr);
    }

    #[test]
    fn fortissimo_encodings_and_zero_silent_press_and_nonfinite_guard() {
        let mut h = hammer_for(60);
        // Velocity 0 is a silent press, matching engine dispatch.
        h.strike_midi(90);
        assert!(h.is_active());
        h.strike_midi(0);
        assert!(!h.is_active());
        assert!(h.pulse().is_empty());

        // All fortissimo encodings (MIDI 1 127, MIDI 2 65024/65535, legacy 255)
        // must map to the exact same hammer speed and pulse, una corda up/down.
        for una in [false, true] {
            h.set_una_corda(una);
            h.strike_midi(127);
            let expected = h.pulse().to_vec();
            for vel in [255u16, 65_024, 65_535] {
                assert_eq!(h.params().hammer_velocity(vel), h.params().hammer_velocity(127));
                h.strike_midi(vel);
                assert_eq!(h.pulse(), expected.as_slice(), "una={una} vel={vel}");
            }
        }

        // Non-finite or absurd direct velocity never publishes non-finite samples.
        for bad in [f32::NAN, f32::INFINITY, -1.0, 3.0e38] {
            h.strike(bad);
            assert!(
                h.pulse().iter().all(|v| v.is_finite()),
                "bad velocity {bad} published non-finite pulse"
            );
        }

        // Fractional knots, register interpolation/clamping, and fine MIDI 2.0 lane.
        let lut = build_velocity_lut(&[1.0, 32.5, 96.5, 127.0], &[0.2, 0.8, 2.5, 5.0]);
        assert!((lut[1] - 0.2).abs() < 1e-5);
        assert!((lut[127] - 5.0).abs() < 1e-5);
        for v in 2..=127 {
            assert!(lut[v] >= lut[v - 1], "LUT decreased at {v}");
        }
        let p = Preset::default();
        let params_lo = p.hammer_params(LOWEST_KEY);
        let params_hi = p.hammer_params(HIGHEST_KEY);
        let fine_a = params_lo.hammer_velocity(64 * 512);
        let fine_b = params_lo.hammer_velocity(64 * 512 + 256);
        let fine_c = params_lo.hammer_velocity(65 * 512);
        assert!(fine_b > fine_a && fine_b < fine_c);
        assert!(params_hi.hammer_velocity(127) > params_hi.hammer_velocity(1));
    }
}


