//! **An unsampled key's colour**: how its first 100 ms divides between the
//! octaves above 1 kHz, against what the recorded keys either side of it say,
//! and the row correction that closes the difference (`DECISIONS.md` 543-544).
//!
//! # Why the texture draw needs this
//!
//! `estimate::texture` draws the unsampled keys' `notes.partial_gains` rows as a
//! **roughness**: an AR(1) series with the recorded rows' spread, with the tilt
//! projected out of every row of eight cells or more (`DECISIONS.md` 286) and
//! only the level projected out of the shorter ones. Either way a drawn row
//! carries no *measured* tilt — the long ones none, the short ones (most of
//! them above C5) only the draw's random one — so the draw leaves the engine's
//! own excitation tilt standing — and from about G#6 up that tilt is **9-15 dB too
//! bright at 4-8 kHz in the first 30 ms**, the half of the error the measured
//! rows at the recorded keys correct and the drawn rows cannot, because a draw
//! that measured nothing about this key's colour carries none of it. Measured on
//! the reference piece (`fixture.mid`), the drawn treble keys hold **85 %** of
//! the engine's 4-8 kHz energy and read **+14.0 dB** over the sampled library
//! there, where the recorded treble keys read +0.0.
//!
//! # What is measured, and against what
//!
//! A key's partials are grouped by **their own frequency** into the octaves
//! [`BAND_EDGES_HZ`] bound, and a group's level is the summed energy of its
//! partials (each read within ±f0/4 of its frequency over the first
//! [`WINDOW_S`] after the strike) as a share of the window's whole energy above
//! 30 Hz. The target for a group is the **same partial numbers'** share on the
//! two recorded keys that bracket this one, interpolated linearly in key number.
//! Partial numbers and not frequencies, because a group's share read through a
//! fixed band edge is a step function of the key: a partial straddling 4 kHz
//! moves a whole partial's energy across the edge between two keys a semitone
//! apart, and a closure aimed at that does not converge (it did not, in the
//! prototype that tried it). A share and not a level, because the key's level
//! is the level stage's (`DECISIONS.md` 457) and this stage pins it.
//!
//! # The correction
//!
//! Each group's error, damped by [`DAMPING`], is placed at the group's centre
//! and the correction is drawn **smoothly** through them in log frequency,
//! from zero at [`ANCHOR_HZ`] ([`correction_db`]): the row is a vector of
//! multipliers on the engine's own excitation, so a cell scaled by
//! `10^(-e/20)` moves its partial's share by `-e` to first order, and a
//! continuous curve adds no step at a group's edge, where a step per group
//! would add one to the texture draw's partial-to-partial roughness at every
//! edge. Continuous is not small: between two partials an octave apart the
//! curve moves them as differently as their groups' targets ask, and the
//! roughness of a closed row can rise (`DECISIONS.md` 544). The row is extended
//! to every partial of the key's bank, but never past
//! [`MAX_ROW_CELLS`](crate::estimate::shaping::MAX_ROW_CELLS), and nothing
//! under [`ANCHOR_HZ`] is touched.

use rustfft::{num_complex::Complex64, FftPlanner};

use crate::audio::Signal;

/// The octaves a key's partials are grouped into, in hertz: 1-2, 2-4, 4-8 and
/// 8-16 kHz. The three upper ones are where the error was found and the lowest
/// is where the correction has to stop moving energy *to*; nothing below 1 kHz
/// is a group, because that is the fundamental's region of the tenor and the
/// row's level is not this stage's to set.
pub const BAND_EDGES_HZ: [f64; 5] = [1000.0, 2000.0, 4000.0, 8000.0, 16000.0];

/// Number of groups [`BAND_EDGES_HZ`] defines.
pub const BANDS: usize = BAND_EDGES_HZ.len() - 1;

/// The window a key's colour is read over, seconds from the strike.
///
/// The first 100 ms: the 0-10, 10-30 and 30-100 ms windows the piece breakdown
/// read +6.8, +12.4 and +14.8 dB of 4-8 kHz excess in. Later than that a
/// partial's share is its decay rate as much as its excitation, and the decay is
/// `notes.partial_sigma_scale`'s and the tail stage's.
pub const WINDOW_S: f64 = 0.100;

/// Transform length: the 100 ms window zero-padded to 2.7 s, so a partial's
/// ±f0/4 band is read on a grid of 0.37 Hz.
pub const FFT_LEN: usize = 1 << 17;

/// Energy below this is not counted in the window's total: the render's DC and
/// the recording's rumble are not part of the note.
pub const TOTAL_FLOOR_HZ: f64 = 30.0;

/// Share of a pass's error applied. Same value and same reason as the level
/// stage's: a cell's response is near one and not one (the share is
/// renormalised by what it moves), and damping turns that into convergence.
pub const DAMPING: f64 = 0.8;

/// Number of closures: eight. The correction is a smooth curve through a
/// group's centre, so a group's own partials are not all moved by its error and
/// the closure converges more slowly than a per-group step would; four passes
/// left 3-5 dB at some keys and eight leave a few tenths for most groups (`DECISIONS.md` 544).
pub const PASSES: usize = 8;

/// The lowest key the stage closes: C5, the treble, where the piece's 4-8 kHz
/// excess was (`DECISIONS.md` 543). The tenor's drawn rows read *darker* than
/// the recordings at 2-4 kHz, not brighter, and closing them moved the melody
/// board's wobble at E4 and the comb falsification's splitting out of their
/// bars (`DECISIONS.md` 544): that is a different change with its own costs.
pub const LOWEST_CLOSED_KEY: u8 = 72;

/// Partial numbers (1-based) in each group, read from each partial's own
/// frequency: `partial_hz[k - 1]` is partial `k`'s.
pub fn partial_groups(partial_hz: &[f64]) -> [Vec<usize>; BANDS] {
    let mut groups: [Vec<usize>; BANDS] = Default::default();
    for (i, &hz) in partial_hz.iter().enumerate() {
        if let Some(g) = (0..BANDS).find(|&g| BAND_EDGES_HZ[g] <= hz && hz < BAND_EDGES_HZ[g + 1]) {
            groups[g].push(i + 1);
        }
    }
    groups
}

/// Each partial's energy over the first [`WINDOW_S`] of `signal` (frame 0 is
/// the strike), as dB of the window's whole energy above [`TOTAL_FLOOR_HZ`].
///
/// Hann-windowed, read within ±`f0`/4 of each frequency in `partial_hz`, so two
/// neighbouring partials never share a bin. Returns one value per entry of
/// `partial_hz`, or an empty vector for a window that is silent, shorter than
/// [`WINDOW_S`], or of a non-positive `f0`. A partial's reach never extends
/// under [`TOTAL_FLOOR_HZ`], so every share is a part of the total it is read
/// against.
pub fn partial_shares_db(
    signal: &(impl Signal + ?Sized),
    partial_hz: &[f64],
    f0: f64,
    sample_rate: f64,
) -> Vec<f64> {
    let n = ((WINDOW_S * sample_rate) as usize).min(FFT_LEN);
    if f0 <= 0.0 || signal.frames() < n || n < 2 {
        return Vec::new();
    }
    let fft = FftPlanner::<f64>::new().plan_fft_forward(FFT_LEN);
    let half = FFT_LEN / 2;
    let mut power = vec![0.0f64; half + 1];
    for channel in signal.channels() {
        let mut buf = vec![Complex64::new(0.0, 0.0); FFT_LEN];
        for (i, (slot, &x)) in buf.iter_mut().zip(&channel[..n]).enumerate() {
            let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos();
            slot.re = w * f64::from(x);
        }
        fft.process(&mut buf);
        for (p, bin) in power.iter_mut().zip(&buf) {
            *p += bin.norm_sqr();
        }
    }
    let bin_hz = sample_rate / FFT_LEN as f64;
    let floor_bin = (TOTAL_FLOOR_HZ / bin_hz).ceil() as usize;
    let total: f64 = power[floor_bin.min(half)..].iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return Vec::new();
    }
    let reach = f0 / 4.0;
    partial_hz
        .iter()
        .map(|&hz| {
            let lo = ((((hz - reach) / bin_hz).ceil().max(0.0)) as usize).max(floor_bin);
            let hi = (((hz + reach) / bin_hz).floor() as usize).min(half);
            let energy: f64 = if lo <= hi {
                power[lo..=hi].iter().sum()
            } else {
                0.0
            };
            10.0 * (energy.max(1e-30) / total).log10()
        })
        .collect()
}

/// A group's share, dB: the summed energy of its partials. `None` if the group
/// is empty or names a partial `shares_db` did not measure.
pub fn group_db(shares_db: &[f64], group: &[usize]) -> Option<f64> {
    if group.is_empty() || group.iter().any(|&k| k == 0 || k > shares_db.len()) {
        return None;
    }
    let energy: f64 = group
        .iter()
        .map(|&k| 10f64.powf(shares_db[k - 1] / 10.0))
        .sum();
    Some(10.0 * energy.log10())
}

/// The recorded keys either side of `key`: the highest at or below it and the
/// lowest at or above it. `None` if `key` is outside the recorded range.
/// `recorded` need not be sorted.
pub fn bracketing(recorded: &[u8], key: u8) -> Option<(u8, u8)> {
    let lo = recorded.iter().copied().filter(|&k| k <= key).max()?;
    let hi = recorded.iter().copied().filter(|&k| k >= key).min()?;
    Some((lo, hi))
}

/// The target for each of `groups` (the unsampled key's own partial numbers),
/// interpolated linearly in key between the two recorded keys' measured
/// shares. A group either neighbour cannot measure has no target.
pub fn interpolated_target(
    key: u8,
    lo: (u8, &[f64]),
    hi: (u8, &[f64]),
    groups: &[Vec<usize>; BANDS],
) -> [Option<f64>; BANDS] {
    let a = if hi.0 == lo.0 {
        0.0
    } else {
        f64::from(key.saturating_sub(lo.0)) / f64::from(hi.0 - lo.0)
    };
    std::array::from_fn(|g| {
        let below = group_db(lo.1, &groups[g])?;
        let above = group_db(hi.1, &groups[g])?;
        Some((1.0 - a) * below + a * above)
    })
}

/// Each group's error, rendered minus target, dB.
pub fn group_errors(
    rendered_db: &[f64],
    target: &[Option<f64>; BANDS],
    groups: &[Vec<usize>; BANDS],
) -> [Option<f64>; BANDS] {
    std::array::from_fn(|g| Some(group_db(rendered_db, &groups[g])? - target[g]?))
}

/// Where the correction is anchored at zero, Hz: an octave under the lowest
/// band edge. Below it no cell is touched.
pub const ANCHOR_HZ: f64 = 500.0;

/// The correction each partial gets, dB (already damped, sign to apply):
/// `-damping x error` at each group's centre (the geometric mean of its
/// partials' frequencies), zero at [`ANCHOR_HZ`], linear in log frequency
/// between them and held past the last centre. A group with no error is not an
/// anchor; nothing under [`ANCHOR_HZ`] moves.
///
/// Smooth and not one step per group, because a step at a group's edge is a
/// step between two neighbouring partials, and that is exactly what
/// `Series::irregularity` — the roughness every drawn row was closed on
/// (`DECISIONS.md` 287) and the melody board's `roughness` column — counts.
pub fn correction_db(
    partial_hz: &[f64],
    groups: &[Vec<usize>; BANDS],
    errors: &[Option<f64>; BANDS],
    damping: f64,
) -> Vec<f64> {
    let mut knots: Vec<(f64, f64)> = vec![(ANCHOR_HZ.ln(), 0.0)];
    for g in 0..BANDS {
        let Some(error) = errors[g] else { continue };
        let logs: Vec<f64> = groups[g]
            .iter()
            .filter_map(|&k| partial_hz.get(k - 1))
            .map(|hz| hz.ln())
            .collect();
        if logs.is_empty() {
            continue;
        }
        let centre = logs.iter().sum::<f64>() / logs.len() as f64;
        knots.push((centre, -damping * error));
    }
    knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    partial_hz
        .iter()
        .map(|&hz| {
            let x = hz.ln();
            if knots.len() < 2 || x <= knots[0].0 {
                return 0.0;
            }
            let last = knots[knots.len() - 1];
            if x >= last.0 {
                return last.1;
            }
            let i = knots
                .windows(2)
                .position(|w| x < w[1].0)
                .expect("inside the knots");
            let (a, b) = (knots[i], knots[i + 1]);
            a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
        })
        .collect()
}

/// The row with each group's error taken out of it, damped, along
/// [`correction_db`].
///
/// When any group has an error, the row is extended (with ones, the engine's
/// own excitation) to every partial in `partial_hz`, but never past
/// `max_cells`: the correction is held past the last group's centre, and a
/// partial above 16 kHz left at the engine's own gain next to a corrected one
/// under it would be a step of the whole correction between two neighbours.
/// A row with no error anywhere is returned unchanged.
pub fn corrected_row(
    row: &[f32],
    partial_hz: &[f64],
    groups: &[Vec<usize>; BANDS],
    errors: &[Option<f64>; BANDS],
    damping: f64,
    max_cells: usize,
) -> Vec<f32> {
    let mut out = row.to_vec();
    if errors.iter().all(Option::is_none) {
        return out;
    }
    let reach = partial_hz.len().min(max_cells);
    if out.len() < reach {
        out.resize(reach, 1.0);
    }
    let correction = correction_db(partial_hz, groups, errors, damping);
    for (cell, db) in out.iter_mut().zip(correction) {
        *cell *= 10f64.powf(db / 20.0) as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f64 = 48_000.0;

    fn tone(partials: &[(f64, f64)], seconds: f64) -> Vec<f32> {
        (0..(seconds * SR) as usize)
            .map(|n| {
                let t = n as f64 / SR;
                partials
                    .iter()
                    .map(|&(hz, amp)| amp * (2.0 * std::f64::consts::PI * hz * t).sin())
                    .sum::<f64>() as f32
            })
            .collect()
    }

    #[test]
    fn partials_are_grouped_by_their_own_frequency() {
        let hz: Vec<f64> = (1..=10).map(|k| 1500.0 * f64::from(k)).collect();
        let groups = partial_groups(&hz);
        assert_eq!(groups[0], vec![1]);
        assert_eq!(groups[1], vec![2]);
        assert_eq!(groups[2], vec![3, 4, 5]);
        assert_eq!(groups[3], vec![6, 7, 8, 9, 10]);
        // A partial on an edge belongs to the band above it, and one at or past
        // the top edge to none.
        let edge = partial_groups(&[2000.0, 16_000.0]);
        assert_eq!(edge[1], vec![1]);
        assert!(edge.iter().all(|g| !g.contains(&2)));
    }

    #[test]
    fn shares_recover_the_partials_relative_levels() {
        let f0 = 1100.0;
        let amps = [1.0, 0.5, 0.25, 0.1];
        let partials: Vec<(f64, f64)> = amps
            .iter()
            .enumerate()
            .map(|(i, &a)| (f0 * (i + 1) as f64, a))
            .collect();
        let signal = tone(&partials, 0.2);
        let hz: Vec<f64> = partials.iter().map(|p| p.0).collect();
        let shares = partial_shares_db(&signal, &hz, f0, SR);
        assert_eq!(shares.len(), 4);
        let total: f64 = amps.iter().map(|a| a * a).sum();
        for (share, amp) in shares.iter().zip(amps) {
            let expected = 10.0 * (amp * amp / total).log10();
            assert!((share - expected).abs() < 0.1, "{share} against {expected}");
        }
        // Read past the window: a silent tail adds nothing.
        let mut padded = signal.clone();
        padded.extend(std::iter::repeat(0.0).take(48_000));
        assert_eq!(partial_shares_db(&padded, &hz, f0, SR), shares);
    }

    #[test]
    fn a_silent_or_short_window_measures_nothing() {
        assert!(partial_shares_db(&vec![0.0; 9600], &[1000.0], 1000.0, SR).is_empty());
        assert!(partial_shares_db(&[0.1; 10], &[1000.0], 100.0, SR).is_empty());
        // Shorter than the window is not a 100 ms measurement.
        let half = tone(&[(1000.0, 1.0)], WINDOW_S / 2.0);
        assert!(partial_shares_db(&half, &[1000.0], 1000.0, SR).is_empty());
        assert!(!partial_shares_db(&tone(&[(1000.0, 1.0)], WINDOW_S), &[1000.0], 1000.0, SR).is_empty());
    }

    #[test]
    fn a_group_sums_energy_and_refuses_what_was_not_measured() {
        let shares = [-3.0103, -3.0103, -20.0];
        assert!((group_db(&shares, &[1, 2]).unwrap() - 0.0).abs() < 1e-3);
        assert_eq!(group_db(&shares, &[3]), Some(-20.0));
        assert_eq!(group_db(&shares, &[3, 4]), None);
        assert_eq!(group_db(&shares, &[]), None);
    }

    #[test]
    fn the_target_is_interpolated_in_key_between_the_bracketing_recordings() {
        assert_eq!(bracketing(&[72, 75, 78], 74), Some((72, 75)));
        assert_eq!(bracketing(&[78, 72, 75], 75), Some((75, 75)));
        assert_eq!(bracketing(&[72, 75], 80), None);
        let groups: [Vec<usize>; BANDS] = [vec![1], vec![2], vec![3, 4], vec![]];
        let lo = [-1.0, -10.0, -20.0, -20.0];
        let hi = [-1.0, -13.0, -30.0];
        let t = interpolated_target(74, (72, &lo), (75, &hi), &groups);
        assert!((t[0].unwrap() + 1.0).abs() < 1e-12);
        assert!((t[1].unwrap() + 12.0).abs() < 1e-12);
        // The upper neighbour measured only partial 3 of the group: no target.
        assert_eq!(t[2], None);
        assert_eq!(t[3], None);
        // On a recorded key the target is that key's own.
        let own = interpolated_target(72, (72, &lo), (72, &lo), &groups);
        assert!((own[1].unwrap() + 10.0).abs() < 1e-12);
    }

    #[test]
    fn the_correction_is_smooth_in_log_frequency_and_respects_the_bank() {
        // Partials at 1, 2, ..., 10 kHz: groups 1-2 [1], 2-4 [2, 3], 4-8 [4..7],
        // 8-16 [8..10].
        let hz: Vec<f64> = (1..=10).map(|k| 1000.0 * f64::from(k)).collect();
        let groups = partial_groups(&hz);
        let errors = [None, Some(6.0), None, Some(-6.0)];
        let c = correction_db(&hz, &groups, &errors, 1.0);
        // Zero at and under the anchor, the full step at each centre, linear in
        // log frequency between, held past the last centre.
        let centre = |g: usize| {
            (groups[g].iter().map(|&k| hz[k - 1].ln()).sum::<f64>() / groups[g].len() as f64).exp()
        };
        // The correction at an arbitrary frequency: the same partials, and one
        // more at `f` that belongs to no group.
        let at = |f: f64| {
            let mut with = hz.clone();
            with.push(f);
            *correction_db(&with, &groups, &errors, 1.0).last().unwrap()
        };
        assert_eq!(at(400.0), 0.0);
        assert!((at(centre(1)) + 6.0).abs() < 1e-9 && (at(centre(3)) - 6.0).abs() < 1e-9);
        assert!((at(15_000.0) - 6.0).abs() < 1e-9);
        let mid = (centre(1).ln() + centre(3).ln()) / 2.0;
        assert!(at(mid.exp()).abs() < 1e-9);
        // Monotone between knots: no partial-to-partial step larger than the
        // knots' own.
        assert!(c.windows(2).all(|w| (w[1] - w[0]).abs() <= 12.0));
        let row = [2.0f32];
        let out = corrected_row(&row, &hz, &groups, &errors, 1.0, 9);
        assert_eq!(out.len(), 9, "extended to every partial, capped by the bank");
        // A partial above the last band, in the bank and in no group, gets the
        // correction held past the last centre and not the engine's own gain.
        let mut wide = hz.clone();
        wide.push(17_000.0);
        let out = corrected_row(&row, &wide, &groups, &errors, 1.0, 48);
        assert_eq!(out.len(), 11);
        assert!((f64::from(out[10]) - 10f64.powf(6.0 / 20.0)).abs() < 1e-5);
        assert!((f64::from(out[0]) - 2.0 * 10f64.powf(c[0] / 20.0)).abs() < 1e-5);
        // Nothing to correct: nothing written, not even the extension.
        assert_eq!(
            corrected_row(&row, &hz, &groups, &[None; BANDS], 0.8, 48),
            row.to_vec()
        );
        // Damping scales the step.
        let damped = correction_db(&hz, &groups, &errors, 0.8);
        assert!(damped
            .iter()
            .zip(&c)
            .all(|(d, c)| (d - 0.8 * c).abs() < 1e-9));
    }
}
