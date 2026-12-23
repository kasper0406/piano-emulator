//! Felt hammer parameters, and the velocity map of a sample library, from the
//! excitation spectra of one note played at every velocity layer.
//!
//! # What is being inverted
//!
//! The collision between hammer and string is a two-state ODE — the felt is a
//! nonlinear spring `F = K c^p`, the hammer is a mass, and the string end is a
//! resistance `2 Z n` with the agraffe's reflection arriving back after
//! `t_ref`. Integrating it forward gives a force pulse a millisecond or two
//! long, and the magnitude spectrum of that pulse is the excitation each
//! partial receives.
//!
//! The pulse is reimplemented here in `f64` rather than borrowed from the
//! engine, deliberately: an estimator has to invert exactly the forward model
//! its output will be played through, so this is a copy of `engine/src/hammer.rs`'s
//! contact integration with the same semi-implicit step, the same
//! Hunt-Crossley hysteresis and the same reflection loop-gain limit. If that
//! model changes, this must follow it.
//!
//! # What is fitted
//!
//! Only the differences between the layers. Whatever stands between the pulse
//! and a partial's measured level and is the same for every layer - the strike
//! comb, the microphone, the error of extrapolating the decay back to the
//! strike - is one free offset per partial. That extrapolation is wrong by up
//! to 10 dB, and differently for each layer, so the differences are read off
//! the tracks at equal times after the strike (`DECISIONS.md` 640).
//!
//! # What is identifiable, and what is not
//!
//! With an offset per partial, scaling every length and speed by `a`, `K` by
//! `a^(1-p)` and the forces by `a` changes nothing except the hysteresis term
//! `lambda v`. So `K` and the absolute speeds hang on that one term and on the
//! hysteresis coefficient, which is assumed; the **exponent** is in how the
//! shape moves from layer to layer, the ratios between the speeds in how the
//! level does, and the **mass** in how long the pulses are. The fit states a
//! standard error for each ([`HammerError`]). With half a decibel of noise on
//! five layers, 99 of 100 exponents are within 15 % (the worst 20 %), and `K`
//! is uncertain by a factor of 10 at the median and 2.5 to 230 over the
//! compass. Those errors take the model and the minimum to be the right ones.
//! On recordings of a real piano, disjoint halves of the layers disagree by
//! more (`DECISIONS.md` 641), so the survey reports the halves too.
//!
//! # The velocity map
//!
//! A sample library's layers are an unknown monotone function of hammer speed.
//! Each layer's velocity is fitted freely and the sequence is then projected
//! onto the monotone cone by isotonic regression, which is exact rather than
//! penalized: the fit can put two layers at the same speed, but never in the
//! wrong order.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Error, Result};
use crate::estimate::decay::DecayReport;
use crate::estimate::strike::StrikeFit;
use crate::numeric::{isotonic, median, solve_in_place, weighted_least_squares};
use crate::trajectory::NoteTrajectories;

/// The felt: the three per-note numbers a preset stores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeltParams {
    /// Hammer head mass, kg.
    pub mass: f64,
    /// Felt stiffness `K`, N/m^p.
    pub stiffness: f64,
    /// Felt nonlinearity exponent `p`.
    pub exponent: f64,
}

/// Everything about the collision that is known before the fit starts: the
/// string the hammer meets and the felt constants shared by the whole compass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactConfig {
    /// Transverse wave impedance of one string, kg/s.
    pub impedance: f64,
    /// Strings the hammer meets at once. They load it in parallel.
    pub strings: f64,
    /// Round trip from the strike point to the agraffe and back, seconds.
    pub reflection_seconds: f64,
    /// Velocity reflection coefficient of the agraffe.
    pub reflection_gain: f64,
    /// Hunt-Crossley hysteresis coefficient, s/m.
    pub hysteresis: f64,
    pub sample_rate: f64,
    /// Integration substeps per audio sample. The felt spring is the fastest
    /// thing in the instrument and needs several steps per cycle.
    pub oversample: usize,
    /// Longest contact the integration will follow, seconds.
    pub max_contact_s: f64,
}

impl Default for ContactConfig {
    fn default() -> Self {
        Self {
            impedance: 2.2,
            strings: 3.0,
            reflection_seconds: 0.115 / 261.6256,
            reflection_gain: 0.85,
            hysteresis: 0.15,
            sample_rate: 48_000.0,
            oversample: 8,
            max_contact_s: 0.02,
        }
    }
}

impl ContactConfig {
    /// The contact a note's own geometry implies. The wave reaches the agraffe
    /// in `x L / c` and `L / c` is `1 / (2 f0)`, so the round trip is
    /// `x / f0` — the same identity the engine builds its hammer with.
    pub fn for_note(&self, f0_hz: f64, strike_position: f64, strings: f64, impedance: f64) -> Self {
        Self {
            impedance,
            strings,
            reflection_seconds: strike_position / f0_hz,
            ..*self
        }
    }
}

/// A hammer/string contact force, sampled at the integrator's substep rate.
#[derive(Clone, Debug)]
pub struct ForcePulse {
    pub dt: f64,
    /// Total force on the string group, newtons.
    pub force: Vec<f64>,
}

impl ForcePulse {
    pub fn duration_s(&self) -> f64 {
        self.force.len() as f64 * self.dt
    }

    /// The impulse the hammer delivered, N s.
    pub fn impulse(&self) -> f64 {
        self.force.iter().sum::<f64>() * self.dt
    }

    pub fn peak(&self) -> f64 {
        self.force.iter().copied().fold(0.0, f64::max)
    }

    /// Magnitude of the pulse's Fourier transform at `hz`, N s.
    ///
    /// Evaluated directly rather than through an FFT: the estimator needs it at
    /// a few dozen partial frequencies, which are not on any convenient grid,
    /// and a direct sum over a pulse this short costs less than the transform
    /// it would replace. The sum advances a unit phasor by one complex multiply
    /// per sample instead of calling a transcendental — the fit evaluates this
    /// tens of thousands of times — and renormalizes it often enough that the
    /// accumulated drift stays far below the measurement it is compared with.
    pub fn magnitude_at(&self, hz: f64) -> f64 {
        const RENORMALIZE: usize = 256;
        let omega = -2.0 * std::f64::consts::PI * hz * self.dt;
        let (step_re, step_im) = (omega.cos(), omega.sin());
        let (mut phase_re, mut phase_im) = (1.0f64, 0.0f64);
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &f) in self.force.iter().enumerate() {
            re += f * phase_re;
            im += f * phase_im;
            let next_re = phase_re * step_re - phase_im * step_im;
            phase_im = phase_re * step_im + phase_im * step_re;
            phase_re = next_re;
            if i % RENORMALIZE == RENORMALIZE - 1 {
                let scale = (phase_re * phase_re + phase_im * phase_im).sqrt();
                phase_re /= scale;
                phase_im /= scale;
            }
        }
        (re * re + im * im).sqrt() * self.dt
    }
}

/// Integrates one strike into its force pulse.
pub fn contact_pulse(felt: &FeltParams, velocity: f64, contact: &ContactConfig) -> ForcePulse {
    let dt = 1.0 / (contact.sample_rate * contact.oversample as f64);
    let steps = (contact.max_contact_s / dt).round() as usize;
    let mut force = Vec::with_capacity(steps.min(1 << 16));
    if velocity <= 0.0 || felt.mass <= 0.0 || felt.stiffness <= 0.0 {
        return ForcePulse { dt, force };
    }
    let (m, k, p) = (felt.mass, felt.stiffness, felt.exponent);
    let two_z = 2.0 * contact.impedance * contact.strings;

    // Deepest compression this strike can reach, from the energy balance
    // `(1/2) m v^2 = K c^(p+1) / (p+1)`, and the felt stiffness there. The
    // reflection is a delayed positive feedback path of gain
    // `k_felt t_ref / 2Z`; past unity the lossless lumped model diverges, so
    // the surplus is handed to the spring the reflection is equivalent to once
    // several round trips have passed.
    let c_max = ((p + 1.0) * m * velocity * velocity / (2.0 * k)).powf(1.0 / (p + 1.0));
    let loop_gain = p * k * c_max.powf(p - 1.0) * contact.reflection_seconds / two_z;
    let carried = (1.0 / loop_gain).min(1.0);
    let delayed = contact.reflection_gain * carried;
    let string_stiffness = (1.0 - carried) * two_z / contact.reflection_seconds;

    let history_len = ((contact.reflection_seconds / dt).round() as usize).clamp(1, steps.max(1));
    let mut history = vec![0.0f64; history_len];
    let mut read = 0usize;

    let (mut x, mut y, mut v) = (0.0f64, 0.0f64, velocity);
    let mut touched = false;
    for _ in 0..steps {
        let c = x - y;
        let string_reaction = delayed * history[read] + string_stiffness * y;

        // The force and the compression rate it sets, solved together.
        let felt = if c > 0.0 { k * c.powf(p) } else { 0.0 };
        let resistance = two_z + felt * contact.hysteresis;
        let compression_rate = (two_z * v + string_reaction - felt) / resistance;
        let f = felt * (1.0 + contact.hysteresis * compression_rate).clamp(0.0, 2.0);
        touched |= f > 0.0;
        force.push(f);

        history[read] = f;
        read = (read + 1) % history_len;

        // Semi-implicit in the contact point: the felt's local stiffness
        // `dF/dc = p F / c` passes 1e6 N/m at a hard treble strike, and solving
        // the step for the contact velocity is what keeps the integration
        // bounded without paying for ten times the substeps.
        let felt_stiffness = if c > 0.0 { p * f * two_z / (c * resistance) } else { 0.0 };
        let contact_velocity = (f - string_reaction) / (two_z + felt_stiffness * dt);
        v -= f / m * dt;
        x += v * dt;
        y += contact_velocity * dt;
        if touched && x - y <= 0.0 {
            break;
        }
    }
    ForcePulse { dt, force }
}

/// One point of an excitation spectrum: what the hammer put into one partial.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectrumPoint {
    /// Partial number: what pairs this point with the other layers' points.
    pub k: u32,
    pub frequency_hz: f64,
    /// Time-zero amplitude with the strike comb divided out.
    pub amplitude: f64,
}

/// One velocity layer's excitation spectrum.
#[derive(Clone, Debug)]
pub struct LayerSpectrum {
    /// Index of the layer in the source library, ascending with loudness.
    pub layer: u8,
    pub points: Vec<SpectrumPoint>,
}

impl LayerSpectrum {
    /// The spectra of one note's layers, softest first.
    ///
    /// The layers' differences are read off the tracks: the median, over
    /// [`RATIO_SECONDS`] from the first full frame, of each layer's level over
    /// the loudest layer's at the same time after the strike. What the layers
    /// share is the median of their decays extrapolated to the strike, over the
    /// comb; the first full frame is up to a third of a second late, and that
    /// extrapolation is wrong by up to 10 dB.
    pub fn ladder(layers: &[(&NoteTrajectories, &DecayReport)], strike: &StrikeFit) -> Vec<Self> {
        let mut spectra: Vec<Self> = (0..layers.len())
            .map(|i| Self { layer: i as u8, points: Vec::new() })
            .collect();
        let Some(&(loudest, reference)) = layers.last() else {
            return spectra;
        };
        for fit in &reference.partials {
            let comb = strike.comb_at(fit.k);
            if comb < MIN_COMB {
                continue;
            }
            // (layer, log ratio to the loudest, log extrapolated amplitude)
            let seen: Vec<(usize, f64, f64)> = layers
                .iter()
                .enumerate()
                .filter_map(|(i, (tracks, decays))| {
                    let start = decays.fit(fit.k)?.initial_amplitude();
                    let ratio = track_ratio(tracks, loudest, fit.k)?;
                    (start > 0.0).then(|| (i, ratio, start.ln()))
                })
                .collect();
            let Some(common) = median(&seen.iter().map(|s| s.2 - s.1).collect::<Vec<_>>()) else {
                continue;
            };
            for (i, ratio, _) in seen {
                spectra[i].points.push(SpectrumPoint {
                    k: fit.k,
                    frequency_hz: fit.frequency_hz,
                    amplitude: (common + ratio).exp() / comb,
                });
            }
        }
        spectra
    }

    /// A spectrum that is already corrected and vetted: `(Hz, amplitude)` of
    /// partials 1, 2, 3...
    pub fn uniform(layer: u8, points: &[(f64, f64)]) -> Self {
        let points = (1..)
            .zip(points)
            .map(|(k, &(frequency_hz, amplitude))| SpectrumPoint { k, frequency_hz, amplitude })
            .collect();
        Self { layer, points }
    }
}

/// Partials whose comb factor is below this are dropped: what stands in a comb
/// null is the analysis window's leakage, not the partial.
const MIN_COMB: f64 = 0.1;

/// How long after the first full frame two layers are compared, seconds.
const RATIO_SECONDS: f64 = 0.3;

/// Median of `ln(a / b)` for partial `k` at equal times after the strike.
fn track_ratio(a: &NoteTrajectories, b: &NoteTrajectories, k: u32) -> Option<f64> {
    let (points, start) = (&a.track(k)?.points, 0.5 * b.window_s);
    let ratios: Vec<f64> = b
        .track(k)?
        .points
        .iter()
        .filter(|p| (start..start + RATIO_SECONDS).contains(&(p.time_s - b.onset_s)))
        .filter_map(|p| {
            let time = p.time_s - b.onset_s + a.onset_s;
            let next = points.partition_point(|q| q.time_s < time);
            let (q0, q1) = (points.get(next.checked_sub(1)?)?, points.get(next)?);
            let u = (time - q0.time_s) / (q1.time_s - q0.time_s);
            let level = (1.0 - u) * q0.amplitude.ln() + u * q1.amplitude.ln() - p.amplitude.ln();
            (q1.time_s - q0.time_s < 1.5 * a.hop_s && level.is_finite()).then_some(level)
        })
        .collect();
    (ratios.len() >= 5).then(|| median(&ratios))?
}

/// How far below a layer's strongest partial a level counts half. The pulse's
/// own spectrum is lobed down there, which no recording measures and which
/// would fill the fit with false minima.
const LEVEL_FLOOR_DB: f64 = 40.0;

/// The least error a track's level is credited with. Layers that agree better
/// than this, such as one recording used twice, are not better evidence.
const TRACK_ACCURACY_DB: f64 = 0.05;

/// `20 / ln 10`.
const NEPERS_TO_DB: f64 = 8.685_889_638_065_035;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HammerConfig {
    pub contact: ContactConfig,
    /// Bounds on hammer speed, m/s. A real hammer runs from a whisper at
    /// ~0.2 m/s to ~6 m/s fortissimo.
    pub min_velocity: f64,
    pub max_velocity: f64,
}

impl Default for HammerConfig {
    fn default() -> Self {
        Self {
            contact: ContactConfig::default(),
            min_velocity: 0.1,
            max_velocity: 8.0,
        }
    }
}

/// One standard error of each fitted number, from the residual the fit leaves
/// (at least [`TRACK_ACCURACY_DB`]):
/// of the exponent itself, and of the logarithm of the others. Infinite when
/// the spectra do not determine it. It is the error within the minimum that was
/// found, and says nothing of the others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HammerError {
    pub mass: f64,
    pub stiffness: f64,
    pub exponent: f64,
    /// Of the loudest layer's speed. The ratios between the speeds are known
    /// far better than this.
    pub velocity: f64,
}

#[derive(Clone, Debug)]
pub struct HammerFit {
    pub felt: FeltParams,
    pub error: HammerError,
    /// Hammer speed fitted for each layer, m/s, nondecreasing and in the order
    /// the layers were given.
    pub velocities: Vec<f64>,
    /// RMS over every partial of every layer, in dB, of the measured spectra
    /// over the model's at one common gain.
    pub residual_db: f64,
    /// The same with each partial's offset taken out: what the fit minimizes.
    pub shape_residual_db: f64,
}

/// Every layer's points in one list, as the fit sees them. A parameter vector
/// `x` is `ln K, p, ln m`, then `ln v` of each layer.
struct Ladder<'a> {
    points: Vec<(usize, &'a SpectrumPoint)>,
    weights: Vec<f64>,
    config: &'a HammerConfig,
}

impl Ladder<'_> {
    fn dot(&self, a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).zip(&self.weights).map(|((a, b), w)| w * a * b).sum()
    }

    /// A column with each partial's mean over the layers taken out, which is
    /// what fitting a free offset per partial leaves of it.
    fn profile(&self, column: &[f64]) -> Vec<f64> {
        let mut sums = BTreeMap::new();
        for (((_, point), value), w) in self.points.iter().zip(column).zip(&self.weights) {
            let (sum, weight) = sums.entry(point.k).or_insert((0.0, 0.0));
            *sum += w * value;
            *weight += w;
        }
        let mean = |k: u32| sums[&k].0 / sums[&k].1;
        self.points.iter().zip(column).map(|((_, point), value)| value - mean(point.k)).collect()
    }

    /// `ln(measured / model)` at every point.
    fn errors(&self, x: &[f64]) -> Vec<f64> {
        let felt = felt_at(x);
        let pulses: Vec<ForcePulse> =
            x[3..].iter().map(|v| contact_pulse(&felt, v.exp(), &self.config.contact)).collect();
        self.points
            .iter()
            .map(|(i, p)| (p.amplitude / pulses[*i].magnitude_at(p.frequency_hz)).ln())
            .collect()
    }

    fn cost(&self, errors: &[f64]) -> f64 {
        let left = self.profile(errors);
        let cost = self.dot(&left, &left);
        if cost.is_finite() { cost } else { f64::MAX }
    }

    /// The normal matrix and the descent direction at `x`, from differences
    /// over `step`.
    fn normal(&self, x: &[f64], errors: &[f64], step: f64) -> (Vec<f64>, Vec<f64>) {
        let n = x.len();
        let slope = |range: std::ops::Range<usize>| -> Vec<f64> {
            let mut moved = x.to_vec();
            moved[range].iter_mut().for_each(|v| *v += step);
            self.errors(&moved).iter().zip(errors).map(|(a, b)| (b - a) / step).collect()
        };
        // A layer's points depend on no other layer's speed, so one step moves
        // every speed.
        let speeds = slope(3..n);
        let of_layer = |i: usize| -> Vec<f64> {
            let own = |((layer, _), &s): (&(usize, _), &f64)| if *layer == i { s } else { 0.0 };
            self.points.iter().zip(&speeds).map(own).collect()
        };
        let columns: Vec<Vec<f64>> =
            (0..n).map(|j| if j < 3 { slope(j..j + 1) } else { of_layer(j - 3) }).collect();
        let profiled: Vec<Vec<f64>> = columns.iter().map(|c| self.profile(c)).collect();
        let matrix = (0..n * n).map(|ij| self.dot(&columns[ij / n], &profiled[ij % n])).collect();
        (matrix, profiled.iter().map(|c| self.dot(c, errors)).collect())
    }

    /// Levenberg-Marquardt from one start. The felt is kept physical: outside
    /// an exponent of 1 to 6 the contact model stops describing felt.
    fn descend(&self, mut x: Vec<f64>) -> (Vec<f64>, f64) {
        let n = x.len();
        let speeds = (self.config.min_velocity.ln(), self.config.max_velocity.ln());
        let mut errors = self.errors(&x);
        let (mut cost, mut damping) = (self.cost(&errors), 1e-2);
        for _ in 0..60 {
            // Wide enough to look past the ripple of the pulse's own lobes.
            let (matrix, gradient) = self.normal(&x, &errors, 1e-2);
            let before = cost;
            while damping < 1e8 {
                let mut damped = matrix.clone();
                for j in 0..n {
                    damped[j * n + j] += damping * damped[j * n + j] + 1e-9;
                }
                let step = solve_in_place(&mut damped, &mut gradient.clone(), n);
                let mut next = x.clone();
                next.iter_mut().zip(step.unwrap_or_default()).for_each(|(a, b)| *a += b);
                next[1] = next[1].clamp(1.0, 6.0);
                next[2] = next[2].clamp(1e-4f64.ln(), 0.2f64.ln());
                next[3..].iter_mut().for_each(|v| *v = v.clamp(speeds.0, speeds.1));
                let tried = self.errors(&next);
                let value = self.cost(&tried);
                if value < cost {
                    (x, errors, cost) = (next, tried, value);
                    damping *= 0.1;
                    break;
                }
                damping *= 10.0;
            }
            if before - cost <= 1e-7 * before {
                break;
            }
        }
        (x, cost)
    }
}

fn felt_at(x: &[f64]) -> FeltParams {
    FeltParams { mass: x[2].exp(), stiffness: x[0].exp(), exponent: x[1] }
}

/// Fits the felt parameters and the layer velocities jointly, with one free
/// offset per partial that all layers share.
pub fn fit_hammer(layers: &[LayerSpectrum], config: &HammerConfig) -> Result<HammerFit> {
    // Fitted as logarithms.
    let (low, high) = (config.min_velocity, config.max_velocity);
    if !(low > 0.0 && low < high && high.is_finite()) {
        return Err(Error::Config("hammer velocity range is empty or not positive".into()));
    }
    let usable = |p: &&SpectrumPoint| p.frequency_hz > 0.0 && p.amplitude > 0.0;
    if layers.iter().any(|layer| !layer.points.iter().any(|p| usable(&p))) {
        return Err(Error::Estimate("hammer fit got a layer with no usable partials".into()));
    }
    if layers.len() < 3 {
        return Err(Error::Estimate(
            "hammer fit needs three velocity layers: the one difference between two does not \
             separate the exponent from the mass"
                .into(),
        ));
    }
    let (mut points, mut weights) = (Vec::new(), Vec::new());
    for (i, layer) in layers.iter().enumerate() {
        let peak = layer.points.iter().map(|p| p.amplitude).fold(0.0, f64::max);
        let floor = peak * 10f64.powf(-LEVEL_FLOOR_DB / 20.0);
        for point in layer.points.iter().filter(usable) {
            points.push((i, point));
            weights.push(1.0 / (1.0 + (floor / point.amplitude).powi(2)));
        }
    }
    let partials = points.iter().map(|(_, p)| p.k).collect::<BTreeSet<_>>().len();
    let n = 3 + layers.len();
    let freedom = points.len() as f64 - (n + partials) as f64;
    if freedom < 1.0 {
        return Err(Error::Estimate("hammer fit has fewer points than unknowns".into()));
    }
    let ladder = Ladder { points, weights, config };

    // Many starts, because a wrong felt can sit in a minimum of its own: soft
    // to hard and light to heavy, each stated as the compression a strike at
    // 1.5 m/s reaches, with ten to one between the softest and loudest layers.
    let mut best = (Vec::new(), f64::MAX);
    for exponent in [2.0, 3.0, 4.0] {
        for compression in [0.5e-3f64, 0.8e-3, 1.3e-3] {
            for mass in [3e-3f64, 6e-3, 12e-3] {
                let energy = 0.5 * mass * 1.5 * 1.5;
                let power = exponent + 1.0;
                let mut x = vec![(energy * power / compression.powf(power)).ln(), exponent, mass.ln()];
                x.extend((0..layers.len()).map(|i| {
                    let place = (i as f64 + 0.5) / layers.len() as f64;
                    let speed = 0.4 * 10f64.powf(place);
                    speed.clamp(config.min_velocity, config.max_velocity).ln()
                }));
                let found = ladder.descend(x);
                if found.1 < best.1 {
                    best = found;
                }
            }
        }
    }
    let (mut x, _) = best;
    if x.is_empty() {
        return Err(Error::Estimate("hammer fit matched no partials".into()));
    }
    // What is returned is the monotone speeds, so what is reported of the fit
    // is what those leave.
    let counts: Vec<f64> = layers.iter().map(|layer| layer.points.len() as f64).collect();
    let speeds = isotonic(&x[3..], &counts);
    x.splice(3.., speeds);
    let errors = ladder.errors(&x);
    let cost = ladder.cost(&errors);
    // The scale of the speeds moves the spectra so little that a wide step's
    // curvature would pass for information.
    let (matrix, _) = ladder.normal(&x, &errors, 1e-5);
    let variance = (cost / freedom).max((TRACK_ACCURACY_DB / NEPERS_TO_DB).powi(2));
    let error = |j: usize| {
        let mut unit = vec![0.0; n];
        unit[j] = 1.0;
        solve_in_place(&mut matrix.clone(), &mut unit, n)
            .filter(|column| column[j] > 0.0)
            .map_or(f64::INFINITY, |column| (column[j] * variance).sqrt())
    };
    let one = vec![1.0; errors.len()];
    let total = ladder.dot(&one, &one);
    let gain = ladder.dot(&one, &errors) / total;
    let square = ladder.dot(&errors, &errors) - total * gain * gain;
    let db = |square: f64| NEPERS_TO_DB * (square / total).max(0.0).sqrt();
    // Without hysteresis nothing at all fixes the scale of the speeds.
    let scale = |error: f64| if config.contact.hysteresis > 0.0 { error } else { f64::INFINITY };
    Ok(HammerFit {
        felt: felt_at(&x),
        error: HammerError {
            mass: error(2),
            stiffness: scale(error(0)),
            exponent: error(1),
            velocity: scale(error(n - 1)),
        },
        velocities: x[3..].iter().map(|v| v.exp()).collect(),
        residual_db: db(square),
        shape_residual_db: db(cost),
    })
}

/// The engine's MIDI-velocity-to-hammer-speed map: exponential between
/// `velocity_min` at MIDI 1 and `velocity_max` at MIDI 127.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelocityMap {
    pub velocity_min: f64,
    pub velocity_max: f64,
    /// RMS residual of the fitted layer speeds, in the log domain.
    pub residual: f64,
}

impl VelocityMap {
    pub fn velocity_at(&self, midi: u8) -> f64 {
        let v = f64::from(midi.clamp(1, 127));
        self.velocity_min * (self.velocity_max / self.velocity_min).powf((v - 1.0) / 126.0)
    }
}

/// Fits the engine's two-point exponential velocity map to the speeds measured
/// for a library's layers, given where each layer sits in MIDI velocity.
///
/// The fit is a straight line in `ln v` against MIDI velocity, which is what
/// "exponential map" means; the two endpoints are read off the fitted line
/// rather than off the extreme layers, so a library whose loudest layer is not
/// at 127 still extrapolates the way the engine will.
pub fn fit_velocity_map(layers: &[(u8, f64)]) -> Result<VelocityMap> {
    let usable: Vec<(f64, f64)> = layers
        .iter()
        .filter(|&&(_, v)| v > 0.0 && v.is_finite())
        .map(|&(midi, v)| ((f64::from(midi.clamp(1, 127)) - 1.0) / 126.0, v.ln()))
        .collect();
    if usable.len() < 2 {
        return Err(Error::Estimate(
            "a velocity map needs two layers at different velocities".into(),
        ));
    }
    let basis: Vec<f64> = usable.iter().flat_map(|&(x, _)| [1.0, x]).collect();
    let y: Vec<f64> = usable.iter().map(|&(_, y)| y).collect();
    let weights = vec![1.0; usable.len()];
    let solution = weighted_least_squares(&basis, &y, &weights, 2)
        .ok_or_else(|| Error::Estimate("velocity map fit is singular".into()))?;
    let residual = (usable
        .iter()
        .map(|&(x, y)| (y - (solution[0] + solution[1] * x)).powi(2))
        .sum::<f64>()
        / usable.len() as f64)
        .sqrt();
    Ok(VelocityMap {
        velocity_min: solution[0].exp(),
        velocity_max: (solution[0] + solution[1]).exp(),
        residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c4_contact() -> ContactConfig {
        ContactConfig::default()
    }

    fn c4_felt() -> FeltParams {
        // The default preset's C4 hammer, to within the precision it is written
        // with: 6 g, p = 2.65, K from the reference-compression derivation.
        FeltParams {
            mass: 0.0062,
            stiffness: 4.3e9,
            exponent: 2.65,
        }
    }

    /// The spectra a known hammer would produce at a set of speeds, sampled at
    /// the partials of a C4-like string.
    fn layers_from(felt: &FeltParams, velocities: &[f64], contact: &ContactConfig) -> Vec<LayerSpectrum> {
        velocities
            .iter()
            .enumerate()
            .map(|(index, &velocity)| {
                let pulse = contact_pulse(felt, velocity, contact);
                let points: Vec<(f64, f64)> = (1..=24)
                    .map(|k| {
                        let hz = 261.6256 * f64::from(k) * (1.0 + 4e-4 * f64::from(k * k)).sqrt();
                        (hz, pulse.magnitude_at(hz))
                    })
                    .collect();
                LayerSpectrum::uniform(index as u8, &points)
            })
            .collect()
    }

    #[test]
    fn the_contact_pulse_behaves_like_a_hammer() {
        let contact = c4_contact();
        let felt = c4_felt();
        let soft = contact_pulse(&felt, 0.5, &contact);
        let hard = contact_pulse(&felt, 5.0, &contact);
        // Contact lasts a millisecond or two, and a harder strike is shorter
        // and stronger: the felt stiffens as it is compressed.
        assert!(
            (0.4e-3..4.0e-3).contains(&soft.duration_s()),
            "{} s",
            soft.duration_s()
        );
        assert!(hard.duration_s() < soft.duration_s(), "{hard:?}");
        assert!(hard.peak() > 10.0 * soft.peak());
        // Momentum in, momentum out: the impulse cannot exceed what the hammer
        // carried, and a lively strike returns a good part of it.
        let momentum = felt.mass * 5.0;
        assert!(hard.impulse() > momentum && hard.impulse() < 2.0 * momentum, "{}", hard.impulse());
        // The spectrum is low-pass: a 1 ms pulse cannot excite 10 kHz as
        // strongly as it excites 200 Hz.
        assert!(hard.magnitude_at(10_000.0) < 0.5 * hard.magnitude_at(200.0));
    }

    #[test]
    fn a_harder_strike_has_a_brighter_spectrum() {
        // The one qualitative fact the whole velocity fit rests on: loudness
        // and brightness are not independent, so a layer's spectrum tells the
        // fit which speed produced it.
        let contact = c4_contact();
        let felt = c4_felt();
        let ratio = |velocity: f64| {
            let pulse = contact_pulse(&felt, velocity, &contact);
            pulse.magnitude_at(3_000.0) / pulse.magnitude_at(262.0)
        };
        assert!(ratio(4.0) > 2.0 * ratio(0.5), "{} vs {}", ratio(4.0), ratio(0.5));
    }

    #[test]
    fn the_felt_and_the_layer_velocities_come_back_out_of_their_own_spectra() {
        let contact = c4_contact();
        let truth = c4_felt();
        let velocities = [0.4, 0.7, 1.2, 2.0, 3.2, 5.0];
        let layers = layers_from(&truth, &velocities, &contact);
        let config = HammerConfig {
            contact,
            ..HammerConfig::default()
        };
        let fit = fit_hammer(&layers, &config).unwrap();
        assert!(
            (fit.felt.mass / truth.mass - 1.0).abs() < 0.1,
            "mass {} vs {}",
            fit.felt.mass,
            truth.mass
        );
        assert!(
            (fit.felt.exponent / truth.exponent - 1.0).abs() < 0.1,
            "p {} vs {}",
            fit.felt.exponent,
            truth.exponent
        );
        assert!(
            (fit.felt.stiffness / truth.stiffness - 1.0).abs() < 0.1,
            "K {:e} vs {:e}",
            fit.felt.stiffness,
            truth.stiffness
        );
        for (fitted, &truth) in fit.velocities.iter().zip(&velocities) {
            assert!(
                (fitted / truth - 1.0).abs() < 0.1,
                "velocities {:?} vs {velocities:?}",
                fit.velocities
            );
        }
        assert!(fit.residual_db < 1.0, "{fit:?}");
    }

    #[test]
    fn a_common_gain_changes_nothing() {
        let contact = c4_contact();
        let config = HammerConfig { contact, ..HammerConfig::default() };
        for gain in [1e-6, 0.01, 100.0] {
            let mut layers = layers_from(&c4_felt(), &[0.4, 0.7, 1.2, 2.0, 3.2, 5.0], &contact);
            layers.iter_mut().flat_map(|l| &mut l.points).for_each(|p| p.amplitude *= gain);
            let fit = fit_hammer(&layers, &config).unwrap();
            assert!((fit.felt.exponent / c4_felt().exponent - 1.0).abs() < 0.01, "{fit:?}");
            let HammerError { mass, stiffness, exponent, velocity } = fit.error;
            assert!(mass < 0.1 && exponent < 0.1, "{fit:?}");
            assert!(stiffness < 1.0 && velocity < 1.0, "{fit:?}");
        }
    }

    #[test]
    fn layers_that_are_all_one_recording_determine_nothing() {
        let contact = c4_contact();
        let layers = layers_from(&c4_felt(), &[1.0; 8], &contact);
        let fit =
            fit_hammer(&layers, &HammerConfig { contact, ..HammerConfig::default() }).unwrap();
        let HammerError { mass, stiffness, exponent, velocity } = fit.error;
        assert!([mass, stiffness, exponent, velocity].iter().all(|e| *e > 10.0), "{fit:?}");
    }

    #[test]
    fn a_trace_of_hysteresis_barely_determines_the_speeds() {
        let contact = ContactConfig { hysteresis: 0.001, ..c4_contact() };
        let mut layers = layers_from(&c4_felt(), &[0.4, 0.7, 1.2, 2.0, 3.2, 5.0], &contact);
        for (i, point) in layers.iter_mut().flat_map(|l| &mut l.points).enumerate() {
            point.amplitude *= 10f64.powf(0.01 * (i as f64).sin() / 20.0);
        }
        let fit =
            fit_hammer(&layers, &HammerConfig { contact, ..HammerConfig::default() }).unwrap();
        assert!((fit.felt.exponent / c4_felt().exponent - 1.0).abs() < 0.05, "{fit:?}");
        assert!(fit.error.velocity > 0.3 && fit.error.stiffness > 0.3, "{fit:?}");
        assert!((fit.velocities[5] / 5.0).ln().abs() < 3.0 * fit.error.velocity, "{fit:?}");
    }

    #[test]
    fn without_hysteresis_the_stiffness_and_the_speeds_are_not_determined() {
        let contact = ContactConfig { hysteresis: 0.0, ..c4_contact() };
        let layers = layers_from(&c4_felt(), &[0.4, 0.7, 1.2, 2.0, 3.2, 5.0], &contact);
        let fit =
            fit_hammer(&layers, &HammerConfig { contact, ..HammerConfig::default() }).unwrap();
        assert!((fit.felt.exponent / c4_felt().exponent - 1.0).abs() < 0.01, "{fit:?}");
        assert!((fit.velocities[5] / fit.velocities[0] / 12.5 - 1.0).abs() < 0.01, "{fit:?}");
        assert!(fit.error.stiffness.is_infinite() && fit.error.velocity.is_infinite(), "{fit:?}");
    }

    #[test]
    fn a_heavy_and_a_light_felt_are_found_as_well() {
        let contact = c4_contact();
        for (mass, stiffness, exponent) in [(0.025, 3.0e11, 3.5), (0.003, 3.0e8, 2.2)] {
            let truth = FeltParams { mass, stiffness, exponent };
            let layers = layers_from(&truth, &[0.4, 0.7, 1.2, 2.0, 3.2, 5.0], &contact);
            let fit = fit_hammer(&layers, &HammerConfig { contact, ..HammerConfig::default() })
                .unwrap();
            assert!((fit.felt.exponent / exponent - 1.0).abs() < 0.02, "{truth:?}: {fit:?}");
            assert!((fit.felt.mass / mass - 1.0).abs() < 0.02, "{truth:?}: {fit:?}");
        }
    }

    #[test]
    fn two_layers_are_refused() {
        let contact = c4_contact();
        let layers = layers_from(&c4_felt(), &[0.7, 4.0], &contact);
        let error = fit_hammer(&layers, &HammerConfig { contact, ..HammerConfig::default() })
            .unwrap_err();
        assert!(error.to_string().contains("three velocity layers"), "{error}");
    }

    #[test]
    fn a_silent_layer_or_a_speed_range_without_logarithms_is_refused() {
        let contact = c4_contact();
        let mut layers = layers_from(&c4_felt(), &[1.0, 2.0, 4.0], &contact);
        let config = HammerConfig { contact, ..HammerConfig::default() };
        for (min_velocity, max_velocity) in [(-0.1, 8.0), (0.0, 8.0), (f64::NAN, 8.0), (0.1, f64::NAN)] {
            let config = HammerConfig { min_velocity, max_velocity, ..config.clone() };
            assert!(matches!(fit_hammer(&layers, &config), Err(Error::Config(_))));
        }
        layers[2].points.iter_mut().for_each(|p| p.amplitude = 0.0);
        assert!(matches!(fit_hammer(&layers, &config), Err(Error::Estimate(_))));
    }

    #[test]
    fn the_fitted_velocity_map_is_monotone_even_when_the_data_is_not() {
        // Two layers recorded in the wrong order, as a mislabelled library
        // would give: the fit may not reproduce the inversion.
        let contact = c4_contact();
        let truth = c4_felt();
        let mut layers = layers_from(&truth, &[0.5, 1.0, 2.0, 4.0], &contact);
        layers.swap(1, 2);
        for (index, layer) in layers.iter_mut().enumerate() {
            layer.layer = index as u8;
        }
        let fit = fit_hammer(
            &layers,
            &HammerConfig {
                contact,
                ..HammerConfig::default()
            },
        )
        .unwrap();
        assert!(
            fit.velocities.windows(2).all(|w| w[0] <= w[1]),
            "{:?}",
            fit.velocities
        );
        // Speeds in the right order do not explain spectra in the wrong one,
        // and the fit does not claim that they do.
        assert!(fit.shape_residual_db > 1.0, "{fit:?}");
    }

    #[test]
    fn the_layer_to_midi_map_is_an_exponential_through_the_layers() {
        let truth = VelocityMap {
            velocity_min: 0.2,
            velocity_max: 6.0,
            residual: 0.0,
        };
        let layers: Vec<(u8, f64)> = (0..16)
            .map(|i| {
                let midi = 8 + i * 8;
                (midi as u8, truth.velocity_at(midi as u8))
            })
            .collect();
        let fit = fit_velocity_map(&layers).unwrap();
        assert!((fit.velocity_min / truth.velocity_min - 1.0).abs() < 1e-9, "{fit:?}");
        assert!((fit.velocity_max / truth.velocity_max - 1.0).abs() < 1e-9, "{fit:?}");
        assert!(fit.residual < 1e-12);
    }
}
