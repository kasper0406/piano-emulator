//! **A key's presence**: how its partials share the note's energy in the strike
//! and how much of each is still there in the sustain and the tail, read **per
//! channel** against the recording of the same key over several velocities, and
//! the row corrections that close the difference (`DECISIONS.md` 560-563).
//!
//! # Why the earlier fits left it open
//!
//! `fit --stage partial_gains` writes `notes.partial_gains` as the ratio of the
//! recording's *time-zero* amplitude (`a_k(0)`, a decay fit extrapolated back to
//! the strike) to the engine's own, read on the **mono fold-down** `(L + R) / 2`
//! of both, at the layers around velocity 88; `tail` writes the decay on the
//! mono fold-down too. Salamander's microphones are a spaced pair and its
//! channels are far from coherent per partial: the fold-down cancels F#3's
//! fundamental by **18 dB**, C5's by **12**, A3's third partial by 17, against
//! well under a decibel on the engine, whose pair is nearly coherent. A fit
//! aimed at the fold-down folds that cancellation into the source: on
//! `fafbb0e` C5's partials 2-4 stood **15-22 dB** too strong against its
//! fundamental per channel in the first 100 ms (7-13 dB on the fold-down,
//! where `a_k(0)` and a rising fundamental disagree as well), F#3's 18-24 dB.
//! What a listener hears from each loudspeaker is that loudspeaker's spectrum;
//! the mean of the two channels' power is that, and the fold-down is not.
//!
//! # What is read
//!
//! Each partial's power within ±f0/4 of the engine's own frequency for it
//! (the preset's measured `f0` and inharmonicity, so the recording's partials
//! sit there too), Hann-windowed over three windows from the note's own onset —
//! [`WINDOWS_S`]: the strike (0-100 ms), the sustain (200-1000 ms) and the
//! tail (1-2 s) — **each channel's power spectrum summed**, as dB of the
//! strike window's whole mean power above [`TOTAL_FLOOR_HZ`]. In the strike
//! window that is the partial's share; in the two later windows it carries the
//! note's decay as well, so a closure there closes how long each partial
//! lasts and not only how it shares a window.
//!
//! # The correction
//!
//! Two fields, two quantities. A row cell of `notes.partial_gains` multiplies a
//! partial's excitation, so `10^(-e/20)` moves its strike share by `-e` to
//! first order: the gain closes the strike. A cell of
//! `notes.partial_sigma_scale` multiplies its decay rate, and the engine's own
//! drop from the strike window to a later one is close to proportional to that
//! rate, so a mismatch `d` in how much of the partial is left in that window
//! (render minus target, after the strike error is taken off) asks for
//! `ln(scale)` to move by `d / drop`. One rate cannot follow a decay whose
//! shape differs from the engine's, so the sustain and the tail each ask and
//! the step is their mean; the residual between them, and inside each window,
//! is the engine's shape, reported by the stage and not fitted away
//! (`DECISIONS.md` 562 measures it, and what a six-window least squares did
//! instead).
//!
//! Every quantity is the mean over [`VELOCITIES`] of the per-velocity error:
//! one row serves every velocity, so what is left per velocity is the engine's
//! velocity law of colour, which the stage does not touch.

use rustfft::{num_complex::Complex64, FftPlanner};

/// The windows read, seconds from the onset: the strike, the sustain, the tail.
pub const WINDOWS_S: [(f64, f64); 3] = [(0.0, 0.1), (0.2, 1.0), (1.0, 2.0)];

/// Where `fit --stage ring` hears what is left of a held note, seconds from the
/// onset: past everything [`WINDOWS_S`] closes, and long enough to average the
/// beats a low partial has.
pub const RING_WINDOW_S: (f64, f64) = (4.0, 8.0);

/// Where the same stage hears whether a partial went too soon. Not in
/// [`RING_WINDOW_S`], where a treble recording is down to its noise.
pub const HOLD_WINDOW_S: (f64, f64) = (2.0, 4.0);

/// How far over its recording a partial may ring in [`RING_WINDOW_S`], and how
/// far under it may be in [`HOLD_WINDOW_S`], dB. Two takes of one beating
/// partial differ by about this.
pub const RING_SLACK_DB: f64 = 3.0;

/// The slowest decay `fit --stage ring` leaves, as a share of the string's own.
/// A partial slower than this was read at the top of its beat, or before the
/// slow start of its fall was over: on `upright-parlour` they were 6 to 10 dB
/// over the recordings from 14 s on, where no window is.
pub const MIN_RING_SCALE: f32 = 0.6;

/// A recorded partial has to fall this much, dB, from [`HOLD_WINDOW_S`] to
/// [`RING_WINDOW_S`] for the first to be read as the note: noise does not fall.
pub const MIN_HOLD_FALL_DB: f64 = 6.0;

/// Number of windows.
pub const WINDOWS: usize = WINDOWS_S.len();

/// The velocities every target and every render is read at: four, spread evenly
/// from `pp` (35) to `f` (95) so the row closes the musical dynamic mean
/// without biasing soft treble layers upward.
pub const VELOCITIES: [u8; 4] = [35, 55, 75, 95];

/// Below this, dB of the strike window's total, a partial is the recording's
/// noise rather than the note's, per window. Where both sides are under it
/// nothing is closed; where only the engine is over it, it is closed down to
/// it and no further.
pub const FLOORS_DB: [f64; WINDOWS] = [-65.0, -80.0, -90.0];

/// Energy below this is not counted in the strike window's total.
pub const TOTAL_FLOOR_HZ: f64 = 30.0;

/// The highest partial a row is closed at. 8-16 kHz is the top band any
/// board here reads; above it the recordings are noise at every velocity.
pub const MAX_PARTIAL_HZ: f64 = 16_000.0;

/// The lowest key closed: A1. Under it a partial's ±f0/4 is narrower than the
/// strike window's 100 ms can resolve.
pub const LOWEST_CLOSED_KEY: u8 = 33;

/// Share of a pass's error applied, to both fields.
pub const DAMPING: f64 = 0.7;

/// Number of closures.
pub const PASSES: usize = 8;

/// The smallest drop a decay step divides by, dB, for the sustain and the tail:
/// a partial that barely decays on the engine would otherwise ask for an
/// unbounded step.
pub const MIN_DROP_DB: [f64; 2] = [3.0, 6.0];

/// The largest change of `ln(partial_sigma_scale)` one pass may make: a factor
/// of two.
pub const MAX_LOG_SIGMA_STEP: f64 = 0.7;

/// Minimum local SNR (dB above the median non-modal flanking noise power) for
/// a recorded partial window to be treated as resolved rather than room noise.
pub const MIN_PARTIAL_SNR_DB: f64 = 6.0;

/// Minimum local 3-bin tonal peak SNR (dB above local flanking bin density)
/// that also qualifies a partial as resolved on long analysis windows where
/// integrating `±f0/4` spans hundreds of bins.
pub const MIN_PEAK3_SNR_DB: f64 = 10.0;

/// Maximum fitted fundamental decay rate (`partial_sigma(1) * partial_sigma_scale[0]`,
/// 1/s) for the top octave (`MIDI >= 96`, C7–C8), guarding against crossing
/// `IDLE_ENERGY` before 3 s (`DECISIONS.md` 574) while leaving upper partials
/// (`p2..p4`, 8–16 kHz) free to decay rapidly.
pub const MAX_TOP_OCTAVE_P1_SIGMA: f32 = 4.9;

/// Clamp a top-octave fundamental `partial_sigma_scale[0]` so its `f64` product
/// with `p1_sigma` never exceeds `f64::from(MAX_TOP_OCTAVE_P1_SIGMA)` even when
/// the `f32` quotient rounds upward.
pub fn clamp_top_octave_p1_sigma_scale(scale: f32, p1_sigma: f32) -> f32 {
    if !(p1_sigma.is_finite() && p1_sigma > 0.0) {
        return scale;
    }
    let limit = f64::from(MAX_TOP_OCTAVE_P1_SIGMA);
    let mut ceiling = (limit / f64::from(p1_sigma)) as f32;
    while f64::from(p1_sigma) * f64::from(ceiling) > limit && ceiling > 0.0 {
        ceiling = f32::from_bits(ceiling.to_bits() - 1);
    }
    scale.min(ceiling)
}

/// Frequency above which flanking-bin noise screening is applied (Hz).
/// Below this frequency, dense lower-register partials and body/sympathetic
/// skirts populate the flanking bands while the recording's room hiss lies
/// well below `FLOORS_DB`; above it, microphone hiss sits at -55..-75 dB and
/// would otherwise drag top-octave `partial_sigma_scale` down to 0.25.
pub const SCREEN_MIN_HZ: f64 = 3800.0;

/// Per-window partial powers and local-SNR resolution flags read from a recording.
#[derive(Clone, Debug)]
pub struct ScreenedPowers {
    pub powers_db: [Vec<f64>; WINDOWS],
    pub resolved: [Vec<bool>; WINDOWS],
}

/// Like [`partial_powers_db`], plus a per-partial, per-window `resolved` flag
/// estimated from the median power density in the non-modal flanking bands
/// `[hz - 0.55*f0, hz - 0.30*f0]` and `[hz + 0.30*f0, hz + 0.55*f0]`.
///
/// Unresolved (noise-dominated) cells are treated as upper bounds only by
/// [`errors_screened`], preventing top-octave microphone hiss from dragging
/// `partial_sigma_scale` down to `0.25`.
pub fn partial_powers_screened_db(
    channels: &[&[f32]],
    partial_hz: &[f64],
    f0: f64,
    sample_rate: f64,
) -> Option<ScreenedPowers> {
    if f0 <= 0.0 || channels.is_empty() {
        return None;
    }
    let mut planner = FftPlanner::<f64>::new();
    let mut total_strike = f64::NAN;
    let mut powers_db: [Vec<f64>; WINDOWS] = Default::default();
    let mut resolved: [Vec<bool>; WINDOWS] = Default::default();
    for (w, &(t0, t1)) in WINDOWS_S.iter().enumerate() {
        let a = (t0 * sample_rate).round() as usize;
        let n = ((t1 - t0) * sample_rate).round() as usize;
        if n < 64 || channels.iter().any(|c| c.len() < a + n) {
            return None;
        }
        let fft_len = (4 * n).next_power_of_two();
        let fft = planner.plan_fft_forward(fft_len);
        let window: Vec<f64> = (0..n)
            .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos())
            .collect();
        let norm: f64 = window.iter().map(|w| w * w).sum();
        let half = fft_len / 2;
        let mut power = vec![0.0f64; half + 1];
        for channel in channels {
            let mut buf: Vec<Complex64> = (0..fft_len)
                .map(|i| {
                    if i < n {
                        Complex64::new(window[i] * f64::from(channel[a + i]), 0.0)
                    } else {
                        Complex64::new(0.0, 0.0)
                    }
                })
                .collect();
            fft.process(&mut buf);
            for (p, z) in power.iter_mut().zip(&buf[..=half]) {
                *p += z.norm_sqr() / (norm * fft_len as f64);
            }
        }
        let bin_hz = sample_rate / fft_len as f64;
        let floor_bin = ((TOTAL_FLOOR_HZ / bin_hz).ceil() as usize).min(half);
        if w == 0 {
            total_strike = power[floor_bin..].iter().sum();
            if total_strike <= 0.0 || !total_strike.is_finite() {
                return None;
            }
        }
        let reach = f0 / 4.0;
        let mut p_row = Vec::with_capacity(partial_hz.len());
        let mut r_row = Vec::with_capacity(partial_hz.len());
        for &hz in partial_hz {
            let lo = ((((hz - reach) / bin_hz).ceil().max(0.0)) as usize).max(floor_bin);
            let hi = (((hz + reach) / bin_hz).floor() as usize).min(half);
            let bins = if lo <= hi { hi - lo + 1 } else { 0 };
            let energy: f64 = if bins > 0 {
                power[lo..=hi].iter().sum()
            } else {
                0.0
            };
            let db = if energy.is_finite() {
                10.0 * (energy.max(1e-30) / total_strike).log10()
            } else {
                f64::NAN
            };
            // Local non-modal noise estimate from median flanking bin density.
            let mut flank: Vec<f64> = Vec::new();
            for (fa, fb) in [
                (hz - 0.55 * f0, hz - 0.30 * f0),
                (hz + 0.30 * f0, hz + 0.55 * f0),
            ] {
                if fb <= TOTAL_FLOOR_HZ {
                    continue;
                }
                let flo = (((fa.max(TOTAL_FLOOR_HZ) / bin_hz).ceil().max(0.0)) as usize).max(floor_bin);
                let fhi = (((fb / bin_hz).floor()) as usize).min(half);
                if flo <= fhi {
                    flank.extend_from_slice(&power[flo..=fhi]);
                }
            }
            let is_resolved = if !db.is_finite() || db < FLOORS_DB[w] || bins == 0 {
                false
            } else if hz < SCREEN_MIN_HZ {
                true
            } else if flank.len() >= 4 {
                flank.sort_by(|a, b| a.total_cmp(b));
                let med_bin = flank[flank.len() / 2];
                let mean_bin = (med_bin / std::f64::consts::LN_2).max(1e-30);
                let noise_energy = med_bin * bins as f64;
                let noise_db = 10.0 * (noise_energy.max(1e-30) / total_strike).log10();
                let band_snr = db - noise_db;
                let peak3_mean = if bins >= 3 {
                    power[lo..=hi]
                        .windows(3)
                        .map(|w3| (w3[0] + w3[1] + w3[2]) / 3.0)
                        .fold(0.0f64, f64::max)
                } else {
                    energy / bins as f64
                };
                let peak3_snr = 10.0 * (peak3_mean.max(1e-30) / mean_bin).log10();
                band_snr >= MIN_PARTIAL_SNR_DB || peak3_snr >= MIN_PEAK3_SNR_DB
            } else {
                true
            };
            p_row.push(db);
            r_row.push(is_resolved);
        }
        powers_db[w] = p_row;
        resolved[w] = r_row;
    }
    Some(ScreenedPowers {
        powers_db,
        resolved,
    })
}

/// Interpolates screened recording targets onto an unsampled key in linear
/// partial power (`10^(dB/10)`), avoiding the Jensen log-domain dip when one
/// bracketing key sits on a strike-comb or bridge notch, and requiring both
/// existing brackets to be resolved before marking the interpolated cell
/// resolved.
pub fn interpolated_screened(
    key: u8,
    lo: (u8, &ScreenedPowers),
    hi: (u8, &ScreenedPowers),
    cells: usize,
) -> ScreenedPowers {
    let a = if hi.0 == lo.0 {
        0.0
    } else {
        f64::from(key.saturating_sub(lo.0)) / f64::from(hi.0 - lo.0)
    };
    let powers_db = std::array::from_fn(|w| {
        (0..cells)
            .map(|i| {
                let below = lo.1.powers_db[w].get(i).copied().filter(|x| x.is_finite());
                let above = hi.1.powers_db[w].get(i).copied().filter(|x| x.is_finite());
                match (below, above) {
                    (Some(b), Some(c)) => {
                        let pwr = (1.0 - a) * 10f64.powf(b / 10.0) + a * 10f64.powf(c / 10.0);
                        10.0 * pwr.max(1e-30).log10()
                    }
                    (Some(b), None) => b,
                    (None, Some(c)) => c,
                    (None, None) => f64::NAN,
                }
            })
            .collect()
    });
    let resolved = std::array::from_fn(|w| {
        (0..cells)
            .map(|i| {
                let b = lo.1.powers_db[w].get(i).copied().filter(|x| x.is_finite());
                let c = hi.1.powers_db[w].get(i).copied().filter(|x| x.is_finite());
                let rb = lo.1.resolved[w].get(i).copied().unwrap_or(false);
                let rc = hi.1.resolved[w].get(i).copied().unwrap_or(false);
                match (b, c) {
                    (Some(_), Some(_)) => rb && rc,
                    (Some(_), None) => rb,
                    (None, Some(_)) => rc,
                    (None, None) => false,
                }
            })
            .collect()
    });
    ScreenedPowers {
        powers_db,
        resolved,
    }
}

/// Like [`errors`], but treats unresolved (noise-floor) recording cells as
/// upper bounds only: an engine partial louder than the recording's noise
/// ceiling is pulled down, while a quieter engine partial returns `NaN` so
/// microphone hiss never boosts gain or slows decay.
pub fn errors_screened(
    rendered: &[Vec<f64>; WINDOWS],
    target: &ScreenedPowers,
) -> [Vec<f64>; WINDOWS] {
    std::array::from_fn(|w| {
        let floor = FLOORS_DB[w];
        rendered[w]
            .iter()
            .zip(&target.powers_db[w])
            .zip(&target.resolved[w])
            .map(|((&r, &t), &is_res)| {
                if !(r.is_finite() && t.is_finite()) || (r < floor && t < floor) {
                    f64::NAN
                } else if is_res {
                    r - t.max(floor)
                } else {
                    let ceiling = t.max(floor);
                    if r > ceiling {
                        r - ceiling
                    } else {
                        f64::NAN
                    }
                }
            })
            .collect()
    })
}

/// Per-velocity strike-adjusted decay residuals for the two late windows
/// (`[sustain, tail]`), applying the one-sided noise-ceiling constraint
/// **after** subtracting the strike error and **before** averaging across
/// velocities.
///
/// For a resolved late cell, returns `(r_w - t_w.max(floor)) - strike_err`
/// (two-sided). For an unresolved (noise-floor) late cell, returns that
/// residual only when strictly positive — if correcting the strike error
/// already puts the late window below the recording's noise ceiling, returns
/// `NaN` so microphone hiss can never slow decay.
pub fn decay_residuals_screened(
    rendered: &[Vec<f64>; WINDOWS],
    target: &ScreenedPowers,
) -> [Vec<f64>; 2] {
    let strike_errs = errors_screened(rendered, target);
    let strike = &strike_errs[0];
    std::array::from_fn(|i| {
        let w = i + 1;
        let floor = FLOORS_DB[w];
        rendered[w]
            .iter()
            .zip(&target.powers_db[w])
            .zip(&target.resolved[w])
            .enumerate()
            .map(|(k, ((&r, &t), &is_res))| {
                let s = strike.get(k).copied().unwrap_or(f64::NAN);
                if !(s.is_finite() && r.is_finite() && t.is_finite()) || (r < floor && t < floor) {
                    return f64::NAN;
                }
                let resid = (r - t.max(floor)) - s;
                if is_res || resid > 0.0 {
                    resid
                } else {
                    f64::NAN
                }
            })
            .collect()
    })
}

/// Like [`corrected_rows`], but accepts pre-subtracted, per-velocity-screened
/// late decay residuals (`decay_residual[0]` = sustain, `decay_residual[1]` =
/// tail) from [`decay_residuals_screened`] averaged across velocities.
pub fn corrected_rows_screened(
    gains: &[f32],
    sigma: &[f32],
    strike_error: &[f64],
    decay_residual: &[Vec<f64>; 2],
    drop: &[Vec<f64>; 2],
    cells: usize,
) -> (Vec<f32>, Vec<f32>) {
    let extend = |row: &[f32]| -> Vec<f32> {
        let mut r = row.to_vec();
        if r.len() < cells {
            r.resize(cells, 1.0);
        }
        r
    };
    let mut g = extend(gains);
    let mut s = extend(sigma);
    for k in 0..cells.min(strike_error.len()) {
        let strike = strike_error[k];
        if !strike.is_finite() {
            continue;
        }
        g[k] = (f64::from(g[k]) * 10f64.powf(-DAMPING * strike / 20.0)) as f32;
        let ask = |w: usize| -> Option<f64> {
            let resid = *decay_residual.get(w - 1)?.get(k)?;
            let d = *drop.get(w - 1)?.get(k)?;
            (resid.is_finite() && d.is_finite()).then(|| resid / d.max(MIN_DROP_DB[w - 1]))
        };
        let asks: Vec<f64> = [1, 2].iter().filter_map(|&w| ask(w)).collect();
        if !asks.is_empty() {
            let step = DAMPING * asks.iter().sum::<f64>() / asks.len() as f64;
            let step = step.clamp(-MAX_LOG_SIGMA_STEP, MAX_LOG_SIGMA_STEP);
            s[k] = (f64::from(s[k]) * step.exp()) as f32;
        }
    }
    (g, s)
}

/// The partials' power, dB of the strike window's total, in each of
/// [`WINDOWS_S`], from a stereo note whose frame 0 is its onset.
///
/// `channels` are the note's channels (one or two; each is read and the powers
/// summed). `partial_hz[k - 1]` is partial `k`'s frequency and `f0` the reach's
/// scale. Returns `None` if a window runs past the note, the first window is
/// silent, or `f0` is not positive.
pub fn partial_powers_db(
    channels: &[&[f32]],
    partial_hz: &[f64],
    f0: f64,
    sample_rate: f64,
) -> Option<[Vec<f64>; WINDOWS]> {
    powers_in(&WINDOWS_S, channels, partial_hz, f0, sample_rate)
}

/// [`partial_powers_db`] in the strike, in [`HOLD_WINDOW_S`] and in
/// [`RING_WINDOW_S`].
pub fn ring_powers_db(
    channels: &[&[f32]],
    partial_hz: &[f64],
    f0: f64,
    sample_rate: f64,
) -> Option<[Vec<f64>; 3]> {
    let windows = [WINDOWS_S[0], HOLD_WINDOW_S, RING_WINDOW_S];
    powers_in(&windows, channels, partial_hz, f0, sample_rate)
}

fn powers_in<const N: usize>(
    windows: &[(f64, f64); N],
    channels: &[&[f32]],
    partial_hz: &[f64],
    f0: f64,
    sample_rate: f64,
) -> Option<[Vec<f64>; N]> {
    if f0 <= 0.0 || channels.is_empty() {
        return None;
    }
    let mut planner = FftPlanner::<f64>::new();
    let mut total_strike = f64::NAN;
    let mut out: [Vec<f64>; N] = std::array::from_fn(|_| Vec::new());
    for (w, &(t0, t1)) in windows.iter().enumerate() {
        let a = (t0 * sample_rate).round() as usize;
        let n = ((t1 - t0) * sample_rate).round() as usize;
        if n < 64 || channels.iter().any(|c| c.len() < a + n) {
            return None;
        }
        let fft_len = (4 * n).next_power_of_two();
        let fft = planner.plan_fft_forward(fft_len);
        let window: Vec<f64> = (0..n)
            .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos())
            .collect();
        let norm: f64 = window.iter().map(|w| w * w).sum();
        let half = fft_len / 2;
        let mut power = vec![0.0f64; half + 1];
        for channel in channels {
            let mut buf: Vec<Complex64> = (0..fft_len)
                .map(|i| {
                    if i < n {
                        Complex64::new(window[i] * f64::from(channel[a + i]), 0.0)
                    } else {
                        Complex64::new(0.0, 0.0)
                    }
                })
                .collect();
            fft.process(&mut buf);
            for (p, z) in power.iter_mut().zip(&buf[..=half]) {
                // Parseval: the zero-padded transform carries fft_len x the
                // window's energy, so this is the mean power whatever the length.
                *p += z.norm_sqr() / (norm * fft_len as f64);
            }
        }
        let bin_hz = sample_rate / fft_len as f64;
        let floor_bin = ((TOTAL_FLOOR_HZ / bin_hz).ceil() as usize).min(half);
        if w == 0 {
            total_strike = power[floor_bin..].iter().sum();
            if total_strike <= 0.0 || !total_strike.is_finite() {
                return None;
            }
        }
        let reach = f0 / 4.0;
        out[w] = partial_hz
            .iter()
            .map(|&hz| {
                let lo = ((((hz - reach) / bin_hz).ceil().max(0.0)) as usize).max(floor_bin);
                let hi = (((hz + reach) / bin_hz).floor() as usize).min(half);
                let energy: f64 = if lo <= hi {
                    power[lo..=hi].iter().sum()
                } else {
                    0.0
                };
                if energy.is_finite() {
                    10.0 * (energy.max(1e-30) / total_strike).log10()
                } else {
                    // a corrupt window is not read, not read as silence
                    f64::NAN
                }
            })
            .collect();
    }
    Some(out)
}

/// The target of an unsampled key: each window's powers on the two recorded
/// keys either side, **by partial number**, interpolated linearly in key. A
/// partial one neighbour did not read (it lies past [`MAX_PARTIAL_HZ`] or that
/// key's bank there) is the other neighbour's alone: a cut-off is not a
/// measured silence. One neither read is NaN, a cell not closed.
pub fn interpolated<const N: usize>(
    key: u8,
    lo: (u8, &[Vec<f64>; N]),
    hi: (u8, &[Vec<f64>; N]),
    cells: usize,
) -> [Vec<f64>; N] {
    let a = if hi.0 == lo.0 {
        0.0
    } else {
        f64::from(key.saturating_sub(lo.0)) / f64::from(hi.0 - lo.0)
    };
    std::array::from_fn(|w| {
        (0..cells)
            .map(|i| {
                let below = lo.1[w].get(i).copied().filter(|x| x.is_finite());
                let above = hi.1[w].get(i).copied().filter(|x| x.is_finite());
                match (below, above) {
                    (Some(b), Some(c)) => (1.0 - a) * b + a * c,
                    (Some(b), None) => b,
                    (None, Some(c)) => c,
                    (None, None) => f64::NAN,
                }
            })
            .collect()
    })
}

/// Render minus target per window and partial, dB, with each window's floor
/// applied: where both are under it, or either side was not read, the cell is
/// NaN and closes nothing; a target under it is read as the floor.
pub fn errors(rendered: &[Vec<f64>; WINDOWS], target: &[Vec<f64>; WINDOWS]) -> [Vec<f64>; WINDOWS] {
    std::array::from_fn(|w| {
        rendered[w]
            .iter()
            .zip(&target[w])
            .map(|(&r, &t)| {
                let floor = FLOORS_DB[w];
                if !(r.is_finite() && t.is_finite()) || (r < floor && t < floor) {
                    f64::NAN
                } else {
                    r - t.max(floor)
                }
            })
            .collect()
    })
}

/// The engine's own drop per partial from the strike window to the sustain
/// and to the tail, dB (positive when the partial decays).
pub fn drops(rendered: &[Vec<f64>; WINDOWS]) -> [Vec<f64>; 2] {
    std::array::from_fn(|w| {
        rendered[0]
            .iter()
            .zip(&rendered[w + 1])
            .map(|(&a, &b)| a - b)
            .collect()
    })
}

/// Element-wise mean of rows, over the rows that read each cell (a NaN is a
/// cell not read); NaN where none did. Empty input gives an empty row.
pub fn mean_rows(rows: &[Vec<f64>]) -> Vec<f64> {
    let Some(first) = rows.first() else {
        return Vec::new();
    };
    let n = rows.iter().map(Vec::len).min().unwrap_or(first.len());
    (0..n)
        .map(|i| {
            let (sum, count) = rows
                .iter()
                .map(|r| r[i])
                .filter(|x| x.is_finite())
                .fold((0.0, 0usize), |(s, c), x| (s + x, c + 1));
            if count == 0 {
                f64::NAN
            } else {
                sum / count as f64
            }
        })
        .collect()
}

/// One pass's correction of a key's two rows, for its first `cells` partials.
///
/// `error[w]` and `drop[w]` are the velocity means. The gain cell moves by the
/// strike error; the decay cell by the mean of what the sustain and the tail
/// still ask once the strike error is taken off, divided by the engine's own
/// drop to that window. Both damped by [`DAMPING`]; the rows are extended with
/// ones to `cells` and never shortened. Rails are the caller's.
pub fn corrected_rows(
    gains: &[f32],
    sigma: &[f32],
    error: &[Vec<f64>; WINDOWS],
    drop: &[Vec<f64>; 2],
    cells: usize,
) -> (Vec<f32>, Vec<f32>) {
    let extend = |row: &[f32]| -> Vec<f32> {
        let mut r = row.to_vec();
        if r.len() < cells {
            r.resize(cells, 1.0);
        }
        r
    };
    let mut g = extend(gains);
    let mut s = extend(sigma);
    for k in 0..cells.min(error[0].len()) {
        let strike = error[0][k];
        if !strike.is_finite() {
            continue;
        }
        g[k] = (f64::from(g[k]) * 10f64.powf(-DAMPING * strike / 20.0)) as f32;
        let ask = |w: usize| -> Option<f64> {
            let e = *error.get(w)?.get(k)?;
            let d = *drop.get(w - 1)?.get(k)?;
            (e.is_finite() && d.is_finite()).then(|| (e - strike) / d.max(MIN_DROP_DB[w - 1]))
        };
        let asks: Vec<f64> = [1, 2].iter().filter_map(|&w| ask(w)).collect();
        if !asks.is_empty() {
            let step = DAMPING * asks.iter().sum::<f64>() / asks.len() as f64;
            let step = step.clamp(-MAX_LOG_SIGMA_STEP, MAX_LOG_SIGMA_STEP);
            s[k] = (f64::from(s[k]) * step.exp()) as f32;
        }
    }
    (g, s)
}

/// Render minus recording in [`HOLD_WINDOW_S`], dB, where the recording's
/// partial is still falling there ([`MIN_HOLD_FALL_DB`]); NaN where it is not.
pub fn hold_error(rendered: &[f64], hold: &[f64], ring: &[f64]) -> Vec<f64> {
    rendered
        .iter()
        .zip(hold.iter().zip(ring))
        .map(|(r, (h, g))| if h - g >= MIN_HOLD_FALL_DB { r - h } else { f64::NAN })
        .collect()
}

/// One pass of `fit --stage ring` over a key's `partial_sigma_scale`. `hold` and
/// `ring` are render minus recording in [`HOLD_WINDOW_S`] and [`RING_WINDOW_S`],
/// and `drop` the render's own fall to each from the strike, dB.
///
/// A partial more than [`RING_SLACK_DB`] over in `ring` is shortened. One that
/// is not, and is more than that under in `hold`, is lengthened, and never by
/// enough to put it over in `ring`. A NaN in `ring` moves nothing, and one in
/// `hold` lengthens nothing.
pub fn ring_row(sigma: &[f32], hold: &[f64], ring: &[f64], drop: &[Vec<f64>; 2]) -> Vec<f32> {
    let mut row = sigma.to_vec();
    if row.len() < ring.len() {
        row.resize(ring.len(), 1.0);
    }
    for (k, s) in row.iter_mut().enumerate().take(ring.len()) {
        let [to_hold, to_ring] = [0, 1].map(|w| drop[w][k].max(MIN_DROP_DB[1]));
        // The share of its own fall the partial has to gain, or may lose.
        let room = (ring[k] - RING_SLACK_DB) / to_ring;
        let step = if !(room <= 0.0) {
            // Over, or not read: then nothing says that longer is not too long.
            room
        } else {
            ((hold[k] + RING_SLACK_DB) / to_hold).min(0.0).max(room)
        };
        if step.is_finite() {
            *s = (f64::from(*s) * step.clamp(-MAX_LOG_SIGMA_STEP, MAX_LOG_SIGMA_STEP).exp()) as f32;
        }
    }
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f64 = 48_000.0;

    /// A note of decaying partials, `amp[k]` at onset and `sigma[k]` 1/s.
    fn note(f0: f64, amp: &[f64], sigma: &[f64], seconds: f64, phase: f64) -> Vec<f32> {
        let n = (seconds * SR) as usize;
        (0..n)
            .map(|i| {
                let t = i as f64 / SR;
                amp.iter()
                    .zip(sigma)
                    .enumerate()
                    .map(|(k, (&a, &s))| {
                        let f = f0 * (k + 1) as f64;
                        a * (-s * t).exp()
                            * (std::f64::consts::TAU * f * t + phase * k as f64).sin()
                    })
                    .sum::<f64>() as f32
            })
            .collect()
    }

    fn hz(f0: f64, n: usize) -> Vec<f64> {
        (1..=n).map(|k| f0 * k as f64).collect()
    }

    #[test]
    fn a_partials_strike_share_and_decay_are_read_as_built() {
        let f0 = 220.0;
        let amp = [1.0, 0.5, 0.25];
        let sigma = [1.0, 2.0, 4.0];
        let x = note(f0, &amp, &sigma, 2.2, 0.0);
        let p = partial_powers_db(&[&x], &hz(f0, 3), f0, SR).expect("reads");
        // first-window shares: amplitude ratios squared, against the total,
        // each partial's power taken at the Hann window's centre (25 ms), where
        // the faster partials have already lost exp(-2 (sigma_k - sigma_1) t)
        let centre = 0.5 * (WINDOWS_S[0].0 + WINDOWS_S[0].1);
        let at_centre = |k: usize| {
            20.0 * amp[k].log10() + 10.0 * (-2.0 * (sigma[k] - sigma[0]) * centre).exp().log10()
        };
        assert!(
            ((p[0][1] - p[0][0]) - at_centre(1)).abs() < 0.1,
            "{:?}",
            p[0]
        );
        assert!(
            ((p[0][2] - p[0][0]) - at_centre(2)).abs() < 0.1,
            "{:?}",
            p[0]
        );
        // each window's drop is the decay of the Hann-weighted mean power
        let weighted = |w: usize, sigma: f64| -> f64 {
            let (a, b) = WINDOWS_S[w];
            let n = ((b - a) * SR) as usize;
            let (mut num, mut den) = (0.0, 0.0);
            for i in 0..n {
                let h = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos();
                let t = a + i as f64 / SR;
                num += h * h * (-2.0 * sigma * t).exp();
                den += h * h;
            }
            10.0 * (num / den).log10()
        };
        let d = drops(&p);
        for w in 1..WINDOWS {
            for k in 0..3 {
                let want = weighted(0, sigma[k]) - weighted(w, sigma[k]);
                assert!(
                    (d[w - 1][k] - want).abs() < 0.2,
                    "{w} {k}: {} vs {want}",
                    d[w - 1][k]
                );
            }
        }
    }

    #[test]
    fn the_two_channels_are_summed_in_power_and_not_folded() {
        let f0 = 300.0;
        // different partial powers on each side, and the right channel's
        // fundamental in antiphase: a fold-down would cancel it, a reader of
        // one channel would read that channel's balance, and the per-channel
        // read must give the mean of the two powers
        let left = note(f0, &[1.0, 0.3], &[1.0, 1.0], 2.2, 0.0);
        let right: Vec<f32> = note(f0, &[-0.5, 0.6], &[1.0, 1.0], 2.2, 0.0);
        let both = partial_powers_db(&[&left, &right], &hz(f0, 2), f0, SR).expect("reads");
        // partial 2 against partial 1, as the sum of the two channels' powers
        let want = 10.0 * ((0.3f64.powi(2) + 0.6f64.powi(2)) / (1.0f64 + 0.25)).log10();
        for w in 0..WINDOWS {
            assert!(
                (both[w][1] - both[w][0] - want).abs() < 0.2,
                "{w}: {:?} vs {want}",
                both[w]
            );
        }
        let only_left = partial_powers_db(&[&left], &hz(f0, 2), f0, SR).expect("reads");
        assert!((only_left[0][1] - only_left[0][0] - want).abs() > 5.0);
        let folded: Vec<f32> = left
            .iter()
            .zip(&right)
            .map(|(l, r)| 0.5 * (l + r))
            .collect();
        let mono = partial_powers_db(&[&folded], &hz(f0, 2), f0, SR).expect("reads");
        assert!(
            (mono[0][1] - mono[0][0] - want).abs() > 5.0,
            "the fold-down reads otherwise: {:?}",
            mono[0]
        );
    }

    #[test]
    fn a_window_past_the_end_is_not_read() {
        let x = note(200.0, &[1.0], &[1.0], 1.5, 0.0);
        assert!(partial_powers_db(&[&x], &hz(200.0, 1), 200.0, SR).is_none());
        assert!(partial_powers_db(&[&x], &hz(200.0, 1), 0.0, SR).is_none());
    }

    #[test]
    fn under_the_floor_on_both_sides_nothing_is_closed() {
        let r = [vec![-60.0, -10.0], vec![-85.0, -20.0], vec![-95.0, -30.0]];
        let t = [vec![-90.0, -12.0], vec![-100.0, -25.0], vec![-120.0, -20.0]];
        let e = errors(&r, &t);
        // over the floor on the render only: closed down to the floor
        assert_eq!(e[0][0], -60.0 - FLOORS_DB[0]);
        assert!(e[1][0].is_nan() && e[2][0].is_nan());
        assert_eq!(e[0][1], 2.0);
        assert_eq!(e[2][1], -10.0);
    }

    #[test]
    fn the_correction_moves_each_field_the_way_its_error_asks() {
        // partial 1 too loud at the strike, partial 2 lasting too long
        let error = [vec![6.0, 0.0], vec![6.0, 8.0], vec![6.0, 12.0]];
        let drop = [vec![10.0, 10.0], vec![20.0, 20.0]];
        let (g, s) = corrected_rows(&[1.0], &[], &error, &drop, 2);
        assert_eq!(g.len(), 2);
        assert!(g[0] < 1.0 && (g[1] - 1.0).abs() < 1e-6, "{g:?}");
        // partial 1's later windows only repeat its strike error: no decay step
        assert!((s[0] - 1.0).abs() < 1e-6, "{s:?}");
        assert!(
            s[1] > 1.0,
            "a partial that lasts too long decays faster: {s:?}"
        );
        let (_, s) = corrected_rows(
            &[],
            &[],
            &[vec![0.0], vec![-50.0], vec![-50.0]],
            &[vec![1.0], vec![1.0]],
            1,
        );
        assert!(
            (f64::from(s[0]).ln() + MAX_LOG_SIGMA_STEP).abs() < 1e-6,
            "{s:?}"
        );
        // a partial too loud at the strike and not read later takes no decay
        // step: nothing later asked for one
        let nan = f64::NAN;
        let (g, s) = corrected_rows(
            &[],
            &[],
            &[vec![6.0], vec![nan], vec![nan]],
            &[vec![10.0], vec![20.0]],
            1,
        );
        assert!(g[0] < 1.0 && (s[0] - 1.0).abs() < 1e-6, "{g:?} {s:?}");
    }

    #[test]
    fn an_unsampled_key_is_read_between_its_neighbours_by_partial_number() {
        let lo = [vec![0.0, -10.0], vec![-5.0, -20.0], vec![-10.0, -30.0]];
        let hi = [vec![-6.0], vec![-11.0], vec![-16.0]];
        let t = interpolated(70, (69, &lo), (72, &hi), 2);
        assert!((t[0][0] - -2.0).abs() < 1e-9);
        assert!((t[1][0] - -7.0).abs() < 1e-9);
        // partial 2 the upper neighbour did not read: the lower one's alone
        assert!((t[0][1] - -10.0).abs() < 1e-9);
        // a partial neither read is not a target
        let t = interpolated(70, (69, &lo), (72, &hi), 3);
        assert!(t[0][2].is_nan());
    }

    #[test]
    fn noise_dominated_late_window_never_slows_decay() {
        // Recording partial at -55 dB in sustain/tail, but marked unresolved (room noise).
        // Engine partial has already decayed to -85 dB (quieter than noise): error must be NaN,
        // leaving sigma_scale untouched rather than dragging it down toward 0.25.
        let target = ScreenedPowers {
            powers_db: [vec![-10.0], vec![-55.0], vec![-55.0]],
            resolved: [vec![true], vec![false], vec![false]],
        };
        let rendered_quiet = [vec![-10.0], vec![-85.0], vec![-95.0]];
        let err_quiet = errors_screened(&rendered_quiet, &target);
        assert!(err_quiet[1][0].is_nan());
        assert!(err_quiet[2][0].is_nan());
        let (_, s_quiet) = corrected_rows(&[1.0], &[1.0], &err_quiet, &[vec![75.0], vec![85.0]], 1);
        assert!((s_quiet[0] - 1.0).abs() < 1e-6);

        // Conversely, an engine partial sticking 15 dB ABOVE the noise ceiling (-40 vs -55)
        // produces a positive error (+15 dB) that speeds up decay.
        let rendered_loud = [vec![-10.0], vec![-40.0], vec![-45.0]];
        let err_loud = errors_screened(&rendered_loud, &target);
        assert!((err_loud[1][0] - 15.0).abs() < 1e-6);
        assert!((err_loud[2][0] - 10.0).abs() < 1e-6);
        let (_, s_loud) = corrected_rows(&[1.0], &[1.0], &err_loud, &[vec![30.0], vec![35.0]], 1);
        assert!(s_loud[0] > 1.0, "expected faster decay, got {}", s_loud[0]);
    }

    #[test]
    fn screened_interpolation_averages_linear_power_and_propagates_resolution() {
        // Two bracketing recorded keys where partial 1 has a deep 20 dB dip at the
        // upper neighbour (e.g. a bridge notch) and partial 2 is resolved only on
        // the lower neighbour. Linear-power interpolation should stay well above
        // the log-domain midpoint (-10 dB) and mark partial 2 unresolved.
        let lo = ScreenedPowers {
            powers_db: [vec![0.0, -6.0], vec![-10.0, -20.0], vec![-20.0, -30.0]],
            resolved: [vec![true, true], vec![true, false], vec![false, false]],
        };
        let hi = ScreenedPowers {
            powers_db: [vec![-20.0, -6.0], vec![-10.0, -20.0], vec![-20.0, -30.0]],
            resolved: [vec![true, false], vec![true, false], vec![true, false]],
        };
        let mid = interpolated_screened(61, (60, &lo), (62, &hi), 2);
        // Halfway between 0 dB (power 1.0) and -20 dB (power 0.01): power = 0.505 -> -2.97 dB.
        let expected_db = 10.0 * (0.5 * (1.0 + 0.01f64)).log10();
        assert!(
            (mid.powers_db[0][0] - expected_db).abs() < 1e-6,
            "got {}, expected {expected_db}",
            mid.powers_db[0][0]
        );
        assert!(mid.powers_db[0][0] > -4.0, "must avoid -10 dB log-domain dip");
        assert!(mid.resolved[0][0], "both neighbours resolved");
        assert!(
            !mid.resolved[0][1],
            "upper neighbour unresolved -> interpolated cell must be unresolved"
        );
        assert!(
            !mid.resolved[2][0],
            "lower neighbour unresolved -> interpolated cell must be unresolved"
        );
    }

    #[test]
    fn unresolved_tail_never_slows_decay_even_with_large_positive_strike_error() {
        // Strike is +12 dB too loud; unresolved late window is +3 dB above noise ceiling.
        // After removing the +12 dB strike error, the tail sits -9 dB below the noise
        // ceiling, so decay_residuals_screened must emit NaN and never lower sigma_scale.
        let target = ScreenedPowers {
            powers_db: [vec![-20.0], vec![-55.0], vec![-55.0]],
            resolved: [vec![true], vec![false], vec![false]],
        };
        let rendered_excess_covered_by_strike = [vec![-8.0], vec![-52.0], vec![-52.0]];
        let strike_errs = errors_screened(&rendered_excess_covered_by_strike, &target);
        let decay_res = decay_residuals_screened(&rendered_excess_covered_by_strike, &target);
        assert!((strike_errs[0][0] - 12.0).abs() < 1e-6);
        assert!(decay_res[0][0].is_nan(), "got {}", decay_res[0][0]);
        assert!(decay_res[1][0].is_nan(), "got {}", decay_res[1][0]);
        let (g, s) = corrected_rows_screened(
            &[1.0],
            &[1.0],
            &strike_errs[0],
            &decay_res,
            &[vec![44.0], vec![44.0]],
            1,
        );
        assert!(g[0] < 1.0, "gain should drop for +12 dB strike error");
        assert!(
            (s[0] - 1.0).abs() < 1e-6,
            "unresolved tail must not slow decay, got {}",
            s[0]
        );

        // If the unresolved tail is +18 dB above ceiling while strike is +12 dB too loud,
        // +6 dB excess remains after strike correction -> speeds up decay.
        let rendered_still_over = [vec![-8.0], vec![-37.0], vec![-37.0]];
        let strike_errs2 = errors_screened(&rendered_still_over, &target);
        let decay_res2 = decay_residuals_screened(&rendered_still_over, &target);
        assert!((decay_res2[0][0] - 6.0).abs() < 1e-6);
        let (_, s2) = corrected_rows_screened(
            &[1.0],
            &[1.0],
            &strike_errs2[0],
            &decay_res2,
            &[vec![29.0], vec![29.0]],
            1,
        );
        assert!(s2[0] > 1.0, "expected faster decay, got {}", s2[0]);

        // Velocity averaging: velocity 1 is resolved (-4 dB residual), velocity 2 is
        // unresolved (+3 dB raw, +12 dB strike -> NaN). Mean residual must equal -4 dB
        // (purely from the resolved velocity) rather than being dragged to -6.5 dB.
        let target_v1 = ScreenedPowers {
            powers_db: [vec![-20.0], vec![-40.0], vec![-50.0]],
            resolved: [vec![true], vec![true], vec![true]],
        };
        let rendered_v1 = [vec![-20.0], vec![-44.0], vec![-54.0]];
        let res_v1 = decay_residuals_screened(&rendered_v1, &target_v1);
        let mean_sustain = mean_rows(&[res_v1[0].clone(), decay_res[0].clone()]);
        assert!(
            (mean_sustain[0] - (-4.0)).abs() < 1e-6,
            "got {}",
            mean_sustain[0]
        );
    }

    #[test]
    fn top_octave_ceiling_steps_down_upward_f32_quotient_rounding() {
        // Shipped MIDI 106 partial_sigma(1): f32 quotient 4.9 / p1_sigma rounds upward so
        // f64(p1_sigma) * f64(quotient) exceeds f64(4.9_f32). The helper must step down
        // by one ULP so the stored f32 value satisfies the register guard.
        let p1_sigma: f32 = 4.621_057;
        let naive = MAX_TOP_OCTAVE_P1_SIGMA / p1_sigma;
        assert!(
            f64::from(p1_sigma) * f64::from(naive) > f64::from(MAX_TOP_OCTAVE_P1_SIGMA),
            "expected naive f32 quotient to round above the f64 limit"
        );
        let clamped = clamp_top_octave_p1_sigma_scale(1.5, p1_sigma);
        assert!(
            f64::from(p1_sigma) * f64::from(clamped) <= f64::from(MAX_TOP_OCTAVE_P1_SIGMA),
            "clamped rate {} exceeds limit {}",
            f64::from(p1_sigma) * f64::from(clamped),
            f64::from(MAX_TOP_OCTAVE_P1_SIGMA)
        );
        assert!(
            f64::from(p1_sigma) * f64::from(clamped) > f64::from(MAX_TOP_OCTAVE_P1_SIGMA) - 1e-5,
            "clamped value stepped down too far"
        );
        // Below-ceiling scales stay untouched.
        assert_eq!(clamp_top_octave_p1_sigma_scale(0.8, p1_sigma), 0.8);
    }

    #[test]
    fn a_partial_that_rings_on_is_shortened_and_one_that_went_is_lengthened() {
        let drop = [vec![12.0; 5], vec![24.0; 5]];
        // Over; inside the slack on both sides; gone too soon; gone too soon with
        // 3 dB of room left at the end; the one window not read, and the other.
        let drop = drop.map(|d| [d, vec![12.0]].concat());
        let hold = [-9.0, -2.9, -6.0, -9.0, f64::NAN, -9.0];
        let ring = [15.0, 2.9, -20.0, 0.0, -20.0, f64::NAN];
        let row = ring_row(&[0.25; 4], &hold, &ring, &drop);
        assert_eq!(row.len(), 6);
        let step = |k: usize, was: f64| (f64::from(row[k]) / was).ln();
        // 12 dB more over a fall of 24, 3 less over 12, and 3 less over 24.
        for (k, was, expected) in [
            (0, 0.25, 0.5), (1, 0.25, 0.0), (2, 0.25, -0.25), (3, 0.25, -0.125), (4, 1.0, 0.0),
            (5, 1.0, 0.0),
        ] {
            assert!((step(k, was) - expected).abs() < 1e-6, "{k}: {row:?}");
        }
    }

    #[test]
    fn noise_does_not_lengthen_a_partial() {
        let e = hold_error(&[-60.0, -60.0], &[-50.0, -50.0], &[-56.0, -51.0]);
        assert_eq!(e[0], -10.0);
        assert!(e[1].is_nan());
    }

    #[test]
    fn the_ring_is_read_against_the_strike() {
        let (f0, amp, sigma) = (110.0, [0.3, 0.1], [0.5, 0.2]);
        let x = note(f0, &amp, &sigma, 8.2, 0.0);
        let [strike, hold, ring] = ring_powers_db(&[&x], &hz(f0, 2), f0, SR).expect("reads");
        for k in 0..2 {
            // exp(-2 sigma t) over a Hann window about 3 s and 6 s, from 0.05 s.
            for (row, at) in [(&hold, 3.0), (&ring, 6.0)] {
                let fall = 8.686 * sigma[k] * (at - 0.05);
                let read = strike[k] - row[k];
                assert!((read - fall).abs() < 1.0, "{k}: {read:.1} against {fall:.1}");
            }
        }
        assert!(ring_powers_db(&[&x[..7 * 48_000]], &hz(f0, 2), f0, SR).is_none());
    }
}
