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

/// Number of windows.
pub const WINDOWS: usize = WINDOWS_S.len();

/// The velocities every target and every render is read at: four, spread over
/// the range the reference piece's notes use (velocity 40 to 104), so the row
/// closes the velocity mean and not one dynamic.
pub const VELOCITIES: [u8; 4] = [40, 60, 80, 100];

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

/// How far over the recording's own noise **between** its partials a partial
/// has to stand to be read as the partial, dB. Under it the cell is the noise
/// (the room, the preamp) and is read as that noise's ceiling, exactly as a
/// cell under [`FLOORS_DB`] is read as the floor: the render is pulled down to
/// it and never up to it. Six decibels: a partial that far over the noise
/// beside it is over-read by at most 1 dB. The fixed floors alone let the top
/// octave's tail be closed on room noise (`DECISIONS.md` 574): C7's partials
/// 2-3 at velocity 80 read -73 and -80 dB of the strike over 1-2 s on the
/// recording, against -79 and -80 between the partials.
pub const NOISE_MARGIN_DB: f64 = 6.0;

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
    if f0 <= 0.0 || channels.is_empty() {
        return None;
    }
    let mut planner = FftPlanner::<f64>::new();
    let mut total_strike = f64::NAN;
    let mut out: [Vec<f64>; WINDOWS] = Default::default();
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

/// Where the noise beside each partial is read: half way to the next partial,
/// or half a fundamental above the last. The ±f0/4 read there touches neither
/// partial's own ±f0/4.
pub fn gap_hz(partial_hz: &[f64], f0: f64) -> Vec<f64> {
    partial_hz
        .iter()
        .enumerate()
        .map(|(i, &hz)| {
            partial_hz
                .get(i + 1)
                .map_or(hz + 0.5 * f0, |&next| 0.5 * (hz + next))
        })
        .collect()
}

/// The target of an unsampled key: each window's powers on the two recorded
/// keys either side, **by partial number**, interpolated linearly in key. A
/// partial one neighbour did not read (it lies past [`MAX_PARTIAL_HZ`] or that
/// key's bank there) is the other neighbour's alone: a cut-off is not a
/// measured silence. One neither read is NaN, a cell not closed.
pub fn interpolated(
    key: u8,
    lo: (u8, &[Vec<f64>; WINDOWS]),
    hi: (u8, &[Vec<f64>; WINDOWS]),
    cells: usize,
) -> [Vec<f64>; WINDOWS] {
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

/// Render minus target per window and partial, dB, with each cell's floor
/// applied: the window's [`FLOORS_DB`], or [`NOISE_MARGIN_DB`] over the
/// target's own noise beside the partial (`noise`, read like the target)
/// where that is higher. Where both sides are under it, or either side was not
/// read, the cell is NaN and closes nothing; a target under it is read as the
/// floor.
pub fn errors(
    rendered: &[Vec<f64>; WINDOWS],
    target: &[Vec<f64>; WINDOWS],
    noise: &[Vec<f64>; WINDOWS],
) -> [Vec<f64>; WINDOWS] {
    std::array::from_fn(|w| {
        rendered[w]
            .iter()
            .zip(&target[w])
            .enumerate()
            .map(|(k, (&r, &t))| {
                let beside = noise[w].get(k).copied().unwrap_or(f64::NAN);
                let floor = if beside.is_finite() {
                    FLOORS_DB[w].max(beside + NOISE_MARGIN_DB)
                } else {
                    FLOORS_DB[w]
                };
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
        let none = [vec![f64::NAN; 2], vec![f64::NAN; 2], vec![f64::NAN; 2]];
        let e = errors(&r, &t, &none);
        // over the floor on the render only: closed down to the floor
        assert_eq!(e[0][0], -60.0 - FLOORS_DB[0]);
        assert!(e[1][0].is_nan() && e[2][0].is_nan());
        assert_eq!(e[0][1], 2.0);
        assert_eq!(e[2][1], -10.0);
    }

    #[test]
    fn a_target_no_higher_than_the_noise_beside_it_is_read_as_that_noise() {
        // The tail's partial 1 stands 20 dB over its noise and is a target;
        // partial 2 stands 3 dB over it, under the margin: the render is not
        // pulled up to it, only down to the noise's ceiling.
        let t = [vec![-10.0, -20.0], vec![-30.0, -60.0], vec![-50.0, -73.0]];
        let noise = [vec![f64::NAN; 2], vec![f64::NAN; 2], vec![-70.0, -76.0]];
        let quiet = [vec![-10.0, -20.0], vec![-30.0, -60.0], vec![-60.0, -85.0]];
        let e = errors(&quiet, &t, &noise);
        assert_eq!(e[2][0], -10.0);
        assert!(e[2][1].is_nan(), "{:?}", e[2]);
        let loud = [vec![-10.0, -20.0], vec![-30.0, -60.0], vec![-50.0, -60.0]];
        let e = errors(&loud, &t, &noise);
        assert_eq!(e[2][1], -60.0 - (-76.0 + NOISE_MARGIN_DB));
        // and the gaps sit half way between the partials
        assert_eq!(gap_hz(&[100.0, 210.0], 100.0), vec![155.0, 260.0]);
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
}
