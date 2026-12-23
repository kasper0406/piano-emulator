//! **The register board**: engine against recording, by register and by
//! velocity, in the three places the recalibration of `DECISIONS.md` 535-542
//! found the instrument wrong and nothing in this crate was looking.
//!
//! Every board before this one reads one loud velocity (the melody's 88, the
//! level stage's 88, the compass's 90), starts its spectral windows at 100 ms
//! or later (`brilliance`) or reads the whole note (`level`'s 450 ms), and none
//! of them looks under a note's fundamental once it is sounding. PR 7
//! (`bf6ccb7`) moved all three of the quantities below by several decibels on
//! every measured preset and every standing gate stayed green, because each of
//! them is exactly what no gate measured:
//!
//! * **level by register, across velocities** — the energy of the first
//!   [`LEVEL_S`] of the note, engine minus recording, with each velocity's
//!   common offset (the two instruments' master gains *and* velocity laws,
//!   nobody's error — [`Board::dynamics`] reports it) taken out as the median
//!   over that velocity's cells. A register that reads −5 dB here is a
//!   register the player hears as weak at *every* dynamic, which a per-key
//!   level fit at one velocity can also see but a level *tilt* across the
//!   compass is what the bridge table moved;
//! * **the strike's share above [`STRIKE_SPLIT_HZ`] in its first 50 ms**
//!   ([`STRIKE_S`]): the energy above 4 kHz as a share of the whole band, in dB,
//!   engine minus recording. A share, so the level cancels and the velocity law
//!   of the reference player cancels with it; at soft velocities as well as
//!   loud, because the hammer's speed law is a function of velocity and a
//!   board that reads one velocity cannot see its *shape*;
//! * **the body band under the note while it sounds**: the share of
//!   [`body_band`] — 50-250 Hz, stopped a third of an octave under the note's
//!   own fundamental — in the [`BODY_S`] window (200-500 ms), engine minus
//!   recording. That band holds no partial of the struck string; what is in it
//!   on the recording is the board and the case ringing, and on the engine it
//!   is the soundboard's FDN and its body modes — `soundboard.fdn_t60_lf`,
//!   which was hand-set at 0.4 s and never fitted, and `[[soundboard.body_modes]]`.
//!
//! # The floor
//!
//! Every column carries the reference's own **take-to-take** distance: the
//! same statistic read off the neighbouring velocity layer of the same key
//! ([`VelocityLayers::alternate`]), which is a second recording of the same
//! piano playing very nearly the same note — the floor every bar on `bench`,
//! `compass` and `melody` is built from (`DECISIONS.md` 527). For the level
//! column the take is treated exactly like the engine — its own common offset
//! out first — so the floor says how far the piano's own neighbouring layer
//! sits from it *by register*, not by how much louder the next layer is.
//!
//! # What gates and what reports
//!
//! [`Board::verdicts`] is what `tuner/tests/register.rs` asserts. It gates the
//! register means over all velocities, because that is the quantity the
//! complaint was about and the one that is stable: a single velocity of a
//! single register is 5-9 keys, and a strike share read off them moves by a
//! decibel or two with the take. Each bar is [`BAR_FACTOR`] times the
//! register's own floor, with [`MIN_BAR_DB`] under it. The per-velocity rows
//! are printed by `piano-tuner register` and not gated. Which registers each
//! column gates is [`GATED`]; the body band is a [`KNOWN_GAP`], measured
//! against the same bars and reported, because its one number cannot tell the
//! board's shape from its level (see there).
//!
//! A register mean over velocities can pass while one velocity of it does not
//! (Salamander's tenor strike share is +1.5 dB overall and +5.0 at velocity
//! 90), and the bar compares that signed mean with the mean *absolute*
//! per-cell take distance — the generous of the two possible pairings. A
//! per-velocity gate needs a floor built on the same aggregation; until it
//! has one, the per-velocity rows are printed for a reader and not asserted.

use std::path::Path;

use piano_emulator::preset::Preset;
use rustfft::{num_complex::Complex, FftPlanner};

use crate::audio::Audio;
use crate::cache::{self, Fingerprint};
use crate::estimate::melody::Taper;
use crate::realism::VelocityLayers;
use crate::renders::{EngineRenders, NoteSpec};
use crate::sampler::{Sampler, SamplerEvent, TimedEvent, SAMPLER_VERSION};
use crate::{detect_onset, Error, Result, SampleLibrary, SAMPLE_RATE};

/// The velocities every recorded key is read at: two soft ones, the middle,
/// and the two the transcription material lives at most. `DECISIONS.md` 534's
/// "transcribed material has a median velocity near 65" is the reason the
/// middle of this list is where it is.
pub const VELOCITIES: [u8; 5] = [30, 45, 60, 75, 90];

/// The level window, from the note's own onset.
pub const LEVEL_S: (f64, f64) = (0.0, 0.5);
/// The strike window, read with [`Taper::Onset`]: through a Hann window, its
/// first 10 ms — where the band above 4 kHz is loudest against the note —
/// would count at −9 dB and less.
pub const STRIKE_S: (f64, f64) = (0.0, 0.05);
/// The sustain window the body band is read in.
pub const BODY_S: (f64, f64) = (0.2, 0.5);
/// Where the strike's "high" share starts.
pub const STRIKE_SPLIT_HZ: f64 = 4_000.0;
/// The widest band the body column reads: 50-250 Hz, cut for each note at
/// [`body_band`] so that it is always *under* the note's fundamental.
pub const BODY_BAND: (f64, f64) = (50.0, 250.0);
/// How far under the fundamental the body band stops: a third of an octave,
/// clear of the fundamental's own window main lobe at every key the column
/// reads (the 300 ms Hann window's lobe is ±7 Hz; a third of an octave under
/// C3 is 27 Hz).
pub const BODY_CLEARANCE_OCTAVES: f64 = 1.0 / 3.0;
/// A body band narrower than this many octaves is not read at all (the note's
/// fundamental is too close to 50 Hz for anything under it to be the board).
pub const BODY_MIN_OCTAVES: f64 = 0.5;

/// The band the body column reads under `key`: [`BODY_BAND`], with its top
/// moved down to [`BODY_CLEARANCE_OCTAVES`] under the key's equal-tempered
/// fundamental, so that no partial of the struck string is in it. `None`
/// when what is left is narrower than [`BODY_MIN_OCTAVES`] — every key below
/// F#2, where there is no "under the note" in this band.
pub fn body_band(key: u8) -> Option<(f64, f64)> {
    let f0 = 440.0 * 2f64.powf((f64::from(key) - 69.0) / 12.0);
    let hi = BODY_BAND.1.min(f0 * 2f64.powf(-BODY_CLEARANCE_OCTAVES));
    ((hi / BODY_BAND.0).log2() >= BODY_MIN_OCTAVES).then_some((BODY_BAND.0, hi))
}
/// The bottom of "the whole band" a share is taken of: under it is room rumble
/// on the recording and nothing at all on the engine.
pub const FLOOR_HZ: f64 = 30.0;

/// Seconds of note rendered and read on each side, after the onset; the
/// longest window ends at 0.5 s and the rest is slack for the onset search.
pub const RENDER_S: f64 = 0.8;
/// Silence in front of the engine's strike, dropped from what is read. The
/// engine starts a note at the head of a block, so this is a whole number of
/// blocks — `realism`'s 3840 — or the strike would land before the cut and its
/// first milliseconds would be thrown away.
const PREROLL: usize = crate::realism::STEREO_PREROLL_SAMPLES;
const _: () = assert!(PREROLL % piano_emulator::types::BLOCK == 0);
/// Seconds of the reference player's output kept: the recordings carry a
/// lead-in of their own before the hammer, which the onset search removes.
const REFERENCE_S: f64 = RENDER_S + 0.3;

/// The bar is this many times the register's own take-to-take distance — the
/// melody board's factor (`tuner/tests/melody.rs`), for the same reason: a
/// finding has to beat the piano's disagreement with itself, by a margin.
pub const BAR_FACTOR: f64 = 1.25;
/// No bar is tighter than this, dB. It binds only on the level column, whose
/// take floor is 0.4-0.5 dB on Salamander, and it is this log's own oldest
/// level criterion: `DECISIONS.md` 44 voiced the compass flat by asking that
/// its registers "peak within 1.0 dB of each other". A register-mean level
/// inside a decibel of the recording's is that criterion met against a piano
/// rather than against the engine itself.
pub const MIN_BAR_DB: f64 = 1.0;

/// The four registers, by MIDI key, as `DECISIONS.md` 292 and the brilliance
/// audit already divide the compass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Register {
    Bass,
    Tenor,
    Treble,
    Top,
}

impl Register {
    pub const ALL: [Register; 4] = [
        Register::Bass,
        Register::Tenor,
        Register::Treble,
        Register::Top,
    ];

    pub fn of(key: u8) -> Register {
        match key {
            0..=47 => Register::Bass,
            48..=71 => Register::Tenor,
            72..=95 => Register::Treble,
            _ => Register::Top,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Register::Bass => "bass A0-B2",
            Register::Tenor => "tenor C3-B4",
            Register::Treble => "treble C5-B6",
            Register::Top => "top C7-C8",
        }
    }
}

/// The three columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Statistic {
    /// Energy over [`LEVEL_S`], the mean of the channels', dB, common offset
    /// removed.
    Level,
    /// Share of the band above [`STRIKE_SPLIT_HZ`] over [`STRIKE_S`], dB.
    StrikeHf,
    /// Share of [`body_band`] (50-250 Hz, under the note's fundamental) over
    /// [`BODY_S`], dB; not read where that band is empty.
    Body,
}

impl Statistic {
    pub const ALL: [Statistic; 3] = [Statistic::Level, Statistic::StrikeHf, Statistic::Body];

    pub fn name(self) -> &'static str {
        match self {
            Statistic::Level => "level 0-500 ms",
            Statistic::StrikeHf => ">4 kHz share 0-50 ms",
            Statistic::Body => "50-250 Hz under f0, 200-500 ms",
        }
    }

    fn of(self, r: &Reading) -> f64 {
        match self {
            Statistic::Level => r.level_db,
            Statistic::StrikeHf => r.strike_hf_db,
            Statistic::Body => r.body_db,
        }
    }
}

/// Which registers each column is *gated* on; every register is reported.
///
/// * **Level**: bass, tenor and treble. The top octave is five recorded keys,
///   two of which (A7, C8) measured nothing (`DECISIONS.md` 275-276), and its
///   level is the treble partial envelope's question, which this board does not
///   answer (item 542).
/// * **Strike share**: tenor and treble. In the bass the band above 4 kHz is
///   strike noise and longitudinal modes rather than string, both fitted or
///   voiced elsewhere; the top octave is again the envelope's.
///
/// The body band is in [`KNOWN_GAP`] instead, and why is a measurement.
pub const GATED: [(Statistic, &[Register]); 2] = [
    (
        Statistic::Level,
        &[Register::Bass, Register::Tenor, Register::Treble],
    ),
    (Statistic::StrikeHf, &[Register::Tenor, Register::Treble]),
];

/// The columns that are measured against the same bars and reported, but that
/// the shipped instrument does not pass and that are not a fair gate on it.
///
/// **The band under the note, tenor and treble.** Under those notes the
/// recording keeps the board's low band ringing for a second and more. The
/// fitted `soundboard.fdn_t60_lf` is the best single value over the low octave
/// bands and windows of `DECISIONS.md` 538's grid, and on that grid the
/// residual is a *shape*: at 200-500 ms the engine's 31-125 Hz is 6-12 dB short
/// of the recording while 125-500 Hz is 3-4 dB over, and a longer decay trades
/// one for the other. So the treble reads about 6 dB short of a 1.6 dB bar and
/// the tenor about 4 dB short of 1.5 at the fitted 0.65 s. At 0.8 s this column
/// reads inside both bars, but only because it averages a 31-125 Hz still
/// short with a 125-250 Hz about 9 dB over: a mean of 50-250 Hz cannot tell
/// the board's shape from its level, which is why it is not gated. Whether the
/// body modes' Q and gain or the FDN's low-band crossover close the shape is
/// item 542's follow-up.
/// `tuner/tests/register.rs` asserts the gap as an `#[ignore]`d known gap, the
/// convention of `tuner/tests/melody.rs`'s D488 gate, and guards the fit itself
/// with a comparison and a ratchet instead: with only `fdn_t60_lf` put back to
/// the 0.4 s `ab057c7` shipped, the board must read further from the recording
/// by more than its own floor, and the shipped preset must read no further out
/// than it did at the fit plus that floor.
pub const KNOWN_GAP: [(Statistic, &[Register]); 1] =
    [(Statistic::Body, &[Register::Tenor, Register::Treble])];

/// What one note reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub level_db: f64,
    pub strike_hf_db: f64,
    pub body_db: f64,
}

fn db(x: f64) -> f64 {
    10.0 * x.max(1e-30).log10()
}

/// Every channel over a window in seconds, or `None` when the clip ends before
/// the window does: a short window is not read rather than read short.
fn window<C: AsRef<[f32]>>(
    channels: &[C],
    sample_rate: f64,
    (a, b): (f64, f64),
) -> Option<Vec<&[f32]>> {
    let lo = (a * sample_rate) as usize;
    let hi = (b * sample_rate) as usize;
    let n = channels.iter().map(|c| c.as_ref().len()).min()?;
    (hi <= n).then(|| channels.iter().map(|c| &c.as_ref()[lo..hi]).collect())
}

/// The tapered power spectrum of a window, DC first, with the bin spacing:
/// **each channel's** power spectrum, summed. Never the fold-down, which
/// cancels a spaced pair's partials (`DECISIONS.md` 560, 571).
fn power(channels: &[&[f32]], sample_rate: f64, taper: Taper) -> (Vec<f64>, f64) {
    let n = channels.iter().map(|c| c.len()).max().unwrap_or(0).max(2);
    let fft = FftPlanner::new().plan_fft_forward(n);
    let half = n / 2 + 1;
    let mut p = vec![0.0f64; half];
    for x in channels {
        let mut buf: Vec<Complex<f64>> = (0..n)
            .map(|i| {
                let v = f64::from(x.get(i).copied().unwrap_or(0.0));
                Complex::new(v * taper.weight(i, n), 0.0)
            })
            .collect();
        fft.process(&mut buf);
        for (acc, c) in p.iter_mut().zip(&buf[..half]) {
            *acc += c.norm_sqr();
        }
    }
    (p, sample_rate / n as f64)
}

/// Where a note starts, in frames: the crate's detector on the RMS of every
/// channel's energy, so that a partial one channel cancels still counts, and
/// the same detector whichever side is read.
fn onset_frames<C: AsRef<[f32]>>(channels: &[C], sample_rate: f64) -> usize {
    let n = channels.iter().map(|c| c.as_ref().len()).min().unwrap_or(0);
    if n == 0 {
        return 0;
    }
    let rms: Vec<f32> = (0..n)
        .map(|i| {
            let e: f32 = channels.iter().map(|c| c.as_ref()[i] * c.as_ref()[i]).sum();
            (e / channels.len() as f32).sqrt()
        })
        .collect();
    ((detect_onset(&rms, sample_rate) * sample_rate).round() as usize).min(n)
}

/// Every channel from frame `skip` on.
fn from<C: AsRef<[f32]>>(channels: &[C], skip: usize) -> Vec<&[f32]> {
    channels
        .iter()
        .map(|c| &c.as_ref()[skip.min(c.as_ref().len())..])
        .collect()
}

fn band(p: &[f64], spacing: f64, lo: f64, hi: f64) -> f64 {
    p.iter()
        .enumerate()
        .filter(|(i, _)| {
            let f = *i as f64 * spacing;
            f >= lo && f < hi
        })
        .map(|(_, v)| v)
        .sum()
}

/// The share of `lo..hi` in the whole band of a window, dB; NaN for a window
/// that is missing or silent, which is a cell not read and not a reading of
/// minus infinity.
fn share(x: Option<Vec<&[f32]>>, sample_rate: f64, lo: f64, hi: f64, taper: Taper) -> f64 {
    let Some(x) = x else {
        return f64::NAN;
    };
    let (p, spacing) = power(&x, sample_rate, taper);
    let whole = band(&p, spacing, FLOOR_HZ, sample_rate / 2.0 + 1.0);
    if whole > 0.0 {
        db(band(&p, spacing, lo, hi) / whole)
    } else {
        f64::NAN
    }
}

/// Reads one note of `key` whose onset is the first frame of `channels`, **per
/// channel**: the level is the mean of the channels' energies and a share is
/// taken of the sum of their power spectra, never of the fold-down
/// (`DECISIONS.md` 571). A statistic whose window runs past the clip, or is
/// silent, reads NaN and is left out of every mean and count.
pub fn read<C: AsRef<[f32]>>(channels: &[C], sample_rate: f64, key: u8) -> Reading {
    let level = window(channels, sample_rate, LEVEL_S).map_or(f64::NAN, |head| {
        let energy = head
            .iter()
            .map(|c| {
                c.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / c.len().max(1) as f64
            })
            .sum::<f64>()
            / head.len().max(1) as f64;
        if energy > 0.0 {
            db(energy)
        } else {
            f64::NAN
        }
    });
    let nyquist = sample_rate / 2.0 + 1.0;
    Reading {
        level_db: level,
        strike_hf_db: share(
            window(channels, sample_rate, STRIKE_S),
            sample_rate,
            STRIKE_SPLIT_HZ,
            nyquist,
            Taper::Onset,
        ),
        body_db: body_band(key).map_or(f64::NAN, |(lo, hi)| {
            share(
                window(channels, sample_rate, BODY_S),
                sample_rate,
                lo,
                hi,
                Taper::Sustain,
            )
        }),
    }
}

/// Reads one note from wherever its onset is, by the crate's own detector
/// ([`detect_onset`]) on the channels' RMS, applied the same way to both sides.
pub fn read_from_onset<C: AsRef<[f32]>>(channels: &[C], sample_rate: f64, key: u8) -> Reading {
    let skip = onset_frames(channels, sample_rate);
    read(&from(channels, skip), sample_rate, key)
}

/// One recorded key at one velocity: the engine, the recording, and the
/// recording's neighbouring layer.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub key: u8,
    pub velocity: u8,
    pub engine: Reading,
    pub recording: Reading,
    pub take: Reading,
}

/// One gated number and its bar.
#[derive(Clone, Copy, Debug)]
pub struct Verdict {
    pub statistic: Statistic,
    pub register: Register,
    /// Register mean over every velocity, engine minus recording, dB.
    pub value: f64,
    /// The register's own mean take-to-take distance, dB.
    pub floor: f64,
    pub bar: f64,
    pub pass: bool,
}

/// Every cell of a run, with the arithmetic the report and the gate share.
#[derive(Clone, Debug)]
pub struct Board {
    pub cells: Vec<Cell>,
    /// The common level offset at each velocity, engine minus recording: the
    /// median over that velocity's cells, `(velocity, dB)`.
    pub offset_db: Vec<(u8, f64)>,
    /// The same for the neighbouring layer against the recording.
    pub take_offset_db: Vec<(u8, f64)>,
}

/// The median of the finite values; NaN when there are none. A render that is
/// short or silent reads NaN (see [`read`]) and must not panic the sort.
fn median(v: Vec<f64>) -> f64 {
    let mut v: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).expect("filtered to finite"));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// The mean of the finite values; `None` when there are none. A NaN is a cell
/// the statistic does not read (the body band under a bass note).
fn mean(v: impl Iterator<Item = f64>) -> Option<f64> {
    let (s, n) = v
        .filter(|x| x.is_finite())
        .fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    (n > 0).then(|| s / n as f64)
}

impl Board {
    pub fn new(cells: Vec<Cell>) -> Board {
        let mut velocities: Vec<u8> = cells.iter().map(|c| c.velocity).collect();
        velocities.sort_unstable();
        velocities.dedup();
        let per_velocity = |side: fn(&Cell) -> f64| -> Vec<(u8, f64)> {
            velocities
                .iter()
                .map(|&v| {
                    let at: Vec<f64> = cells
                        .iter()
                        .filter(|c| c.velocity == v)
                        .map(|c| side(c) - c.recording.level_db)
                        .collect();
                    (v, median(at))
                })
                .collect()
        };
        let offset_db = per_velocity(|c| c.engine.level_db);
        let take_offset_db = per_velocity(|c| c.take.level_db);
        Board {
            cells,
            offset_db,
            take_offset_db,
        }
    }

    fn offset_at(table: &[(u8, f64)], velocity: u8) -> f64 {
        table
            .iter()
            .find(|(v, _)| *v == velocity)
            .map_or(f64::NAN, |(_, o)| *o)
    }

    /// Engine minus recording for one cell; the level with its velocity's
    /// common offset out, so that what is left is the register's tilt against
    /// the rest of the compass at that dynamic and not the two instruments'
    /// velocity laws (see [`Board::dynamics`]).
    pub fn error(&self, cell: &Cell, statistic: Statistic) -> f64 {
        let d = statistic.of(&cell.engine) - statistic.of(&cell.recording);
        if statistic == Statistic::Level {
            d - Self::offset_at(&self.offset_db, cell.velocity)
        } else {
            d
        }
    }

    /// The neighbouring layer minus the recording for one cell, treated the
    /// same way as the engine.
    pub fn take_error(&self, cell: &Cell, statistic: Statistic) -> f64 {
        let d = statistic.of(&cell.take) - statistic.of(&cell.recording);
        if statistic == Statistic::Level {
            d - Self::offset_at(&self.take_offset_db, cell.velocity)
        } else {
            d
        }
    }

    /// The common offset at each velocity relative to their mean, dB: how much
    /// louder the engine gets from one velocity to the next than **the
    /// reference player** does. Reported and never gated, because the player's
    /// side of it is a convention and not the piano — the repo's sampler reads
    /// Salamander's `amp_veltrack=73` as `(v/127)^1.46` (`sampler.rs`), sfizz
    /// reads the same opcode as `1 - 0.73 (1 - (v/127)^2)`, and between
    /// velocity 30 and 90 the two disagree by 7.7 dB.
    pub fn dynamics(&self) -> Vec<(u8, f64)> {
        let m = mean(self.offset_db.iter().map(|(_, o)| *o)).unwrap_or(0.0);
        self.offset_db.iter().map(|&(v, o)| (v, o - m)).collect()
    }

    fn of(&self, register: Register, velocity: Option<u8>) -> impl Iterator<Item = &Cell> {
        self.cells.iter().filter(move |c| {
            Register::of(c.key) == register && velocity.map_or(true, |v| c.velocity == v)
        })
    }

    /// Whether a cell reads a statistic on all three sides, so that the
    /// register mean and its floor are taken over the same cells.
    pub fn reads(&self, cell: &Cell, statistic: Statistic) -> bool {
        self.error(cell, statistic).is_finite() && self.take_error(cell, statistic).is_finite()
    }

    /// Register mean, engine minus recording, at one velocity or over all.
    pub fn mean(
        &self,
        register: Register,
        velocity: Option<u8>,
        statistic: Statistic,
    ) -> Option<f64> {
        mean(
            self.of(register, velocity)
                .filter(|c| self.reads(c, statistic))
                .map(|c| self.error(c, statistic)),
        )
    }

    /// The register's mean take-to-take distance for a statistic.
    pub fn floor(&self, register: Register, statistic: Statistic) -> Option<f64> {
        mean(
            self.of(register, None)
                .filter(|c| self.reads(c, statistic))
                .map(|c| self.take_error(c, statistic).abs()),
        )
    }

    pub fn velocities(&self) -> Vec<u8> {
        let mut v: Vec<u8> = self.cells.iter().map(|c| c.velocity).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    fn judge(&self, columns: &[(Statistic, &[Register])]) -> Vec<Verdict> {
        let mut out = Vec::new();
        for &(statistic, registers) in columns {
            for &register in registers {
                let (Some(value), Some(floor)) = (
                    self.mean(register, None, statistic),
                    self.floor(register, statistic),
                ) else {
                    continue;
                };
                let bar = (BAR_FACTOR * floor).max(MIN_BAR_DB);
                out.push(Verdict {
                    statistic,
                    register,
                    value,
                    floor,
                    bar,
                    pass: value.abs() <= bar,
                });
            }
        }
        out
    }

    /// The gate: every (column, register) of [`GATED`] that has cells.
    pub fn verdicts(&self) -> Vec<Verdict> {
        self.judge(&GATED)
    }

    /// The same bars on [`KNOWN_GAP`]'s columns, reported and not gated.
    pub fn known_gaps(&self) -> Vec<Verdict> {
        self.judge(&KNOWN_GAP)
    }

    /// The whole board as text: per-velocity rows, register means, floors and
    /// the verdicts.
    pub fn report(&self) -> String {
        use std::fmt::Write;
        let vels = self.velocities();
        let mut s = String::new();
        let _ = writeln!(
            s,
            "engine minus recording, dB; the level column has each velocity's common offset \
             removed (the two instruments' gains and velocity laws, nobody's error)"
        );
        let _ = write!(
            s,
            "common level offset by velocity, re its mean (not gated):"
        );
        for (v, o) in self.dynamics() {
            let _ = write!(s, "  v{v} {o:+.2}");
        }
        let _ = writeln!(s);
        for statistic in Statistic::ALL {
            let _ = writeln!(s, "\n{}", statistic.name());
            let _ = write!(s, "{:>14}", "register");
            for v in &vels {
                let _ = write!(s, "{:>8}", format!("v{v}"));
            }
            let _ = writeln!(s, "{:>8}{:>8}{:>8}", "all", "floor", "keys");
            for register in Register::ALL {
                // The keys that contribute to this statistic, not the keys
                // recorded: the band under the note is not read in the low bass.
                let keys = {
                    let mut k: Vec<u8> = self
                        .of(register, None)
                        .filter(|c| self.reads(c, statistic))
                        .map(|c| c.key)
                        .collect();
                    k.sort_unstable();
                    k.dedup();
                    k.len()
                };
                if keys == 0 {
                    continue;
                }
                let _ = write!(s, "{:>14}", register.name());
                for &v in &vels {
                    match self.mean(register, Some(v), statistic) {
                        Some(x) => {
                            let _ = write!(s, "{x:>+8.2}");
                        }
                        None => {
                            let _ = write!(s, "{:>8}", "-");
                        }
                    }
                }
                let all = self.mean(register, None, statistic).unwrap_or(f64::NAN);
                let floor = self.floor(register, statistic).unwrap_or(f64::NAN);
                let _ = writeln!(s, "{all:>+8.2}{floor:>8.2}{keys:>8}");
            }
        }
        let _ = writeln!(
            s,
            "\nverdicts (register mean over all velocities, bar = {BAR_FACTOR} x floor, at least {MIN_BAR_DB} dB):"
        );
        let line = |s: &mut String, v: &Verdict, fail: &str| {
            let _ = writeln!(
                s,
                "  {:<28} {:<14} {:>+7.2}  bar {:>5.2} (floor {:>4.2})  {}",
                v.statistic.name(),
                v.register.name(),
                v.value,
                v.bar,
                v.floor,
                if v.pass { "pass" } else { fail }
            );
        };
        for v in self.verdicts() {
            line(&mut s, &v, "FAIL");
        }
        let _ = writeln!(
            s,
            "known gaps (same bars, reported and not gated; see register::KNOWN_GAP):"
        );
        for v in self.known_gaps() {
            line(&mut s, &v, "over");
        }
        s
    }
}

/// Renders and reads every recorded key of `sfz` at every one of `velocities`,
/// on the engine with `preset` and on the reference player, and returns the
/// board.
///
/// Reference renders are cached under [`cache::reference_dir`] of the
/// library's own directory, keyed like `piano-tuner level`'s — on the
/// instrument definition's bytes, not on the sample files it names, so a
/// library whose recordings were replaced under the same names needs
/// [`measure_uncached`]; engine renders go through `engine_cache`. Both are
/// optional speed: a miss renders, and the board is the same bytes either way.
pub fn measure(
    preset: &Preset,
    sfz: &Path,
    velocities: &[u8],
    engine_cache: &EngineRenders,
) -> Result<Board> {
    measure_with(preset, sfz, velocities, engine_cache, true)
}

/// [`measure`] with the reference cache neither read nor written, and the
/// engine's renders taken fresh: `piano-tuner register --no-cache`.
pub fn measure_uncached(preset: &Preset, sfz: &Path, velocities: &[u8]) -> Result<Board> {
    measure_with(preset, sfz, velocities, &EngineRenders::off(), false)
}

fn measure_with(
    preset: &Preset,
    sfz: &Path,
    velocities: &[u8],
    engine_cache: &EngineRenders,
    reference_cached: bool,
) -> Result<Board> {
    check_velocities(velocities)?;
    let library = SampleLibrary::from_sfz(sfz)?;
    let keys: Vec<u8> = library.keys().collect();
    let cells = render_cells(
        preset,
        sfz,
        &library,
        &keys,
        velocities,
        engine_cache,
        reference_cached,
        (RENDER_S, REFERENCE_S),
        |audio, sr, key| read_from_onset(&audio.channels, sr, key),
    )?
    .into_iter()
    .map(|(key, velocity, [engine, recording, take])| Cell {
        key,
        velocity,
        engine,
        recording,
        take,
    })
    .collect();
    Ok(Board::new(cells))
}

fn check_velocities(velocities: &[u8]) -> Result<()> {
    if velocities.is_empty() || velocities.iter().any(|&v| v == 0 || v > 127) {
        return Err(Error::Config(format!(
            "the register board needs velocities in 1..=127, got {velocities:?}"
        )));
    }
    Ok(())
}

/// Renders every `(key, velocity)` of `keys` x `velocities` on the engine, on
/// the reference player at that velocity and on the reference player at the
/// neighbouring layer ([`VelocityLayers::alternate`]), and reads each of the
/// three with `reader`. A key the library did not record is played by the
/// reference player the way any sampler plays it: the nearest recording,
/// transposed.
#[allow(clippy::too_many_arguments)]
fn render_cells<R: Send>(
    preset: &Preset,
    sfz: &Path,
    library: &SampleLibrary,
    keys: &[u8],
    velocities: &[u8],
    engine_cache: &EngineRenders,
    reference_cached: bool,
    (engine_s, reference_s): (f64, f64),
    reader: fn(&Audio, f64, u8) -> R,
) -> Result<Vec<(u8, u8, [R; 3])>> {
    check_velocities(velocities)?;
    let mut velocities = velocities.to_vec();
    velocities.sort_unstable();
    velocities.dedup();
    let layers = VelocityLayers::from_library(library)?;
    let mut keys = keys.to_vec();
    keys.sort_unstable();
    keys.dedup();
    let data = sfz.parent().unwrap_or_else(|| Path::new("data/salamander"));
    let reference_cache = cache::reference_dir(data);
    let mut base = Fingerprint::new();
    base.str("register/reference")
        .u64(u64::from(SAMPLER_VERSION))
        .file(sfz)?
        .u64(u64::from(SAMPLE_RATE))
        .f64(reference_s);

    let jobs: Vec<(u8, u8)> = keys
        .iter()
        .flat_map(|&k| velocities.iter().map(move |&v| (k, v)))
        .collect();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(jobs.len().max(1));
    let chunk = jobs.len().div_ceil(threads).max(1);
    let sr = f64::from(SAMPLE_RATE);

    let results: Vec<Result<Vec<(u8, u8, [R; 3])>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .chunks(chunk)
            .map(|part| {
                let base = base;
                let reference_cache = &reference_cache;
                let layers = &layers;
                scope.spawn(move || -> Result<Vec<(u8, u8, [R; 3])>> {
                    let mut sampler = Sampler::new(sfz)?;
                    let mut out = Vec::with_capacity(part.len());
                    for &(key, velocity) in part {
                        let mut reference = |vel: u8| -> Result<R> {
                            let mut print = base;
                            print.u64(u64::from(key)).u64(u64::from(vel));
                            let path = reference_cache.join(format!(
                                "register-key{key:03}-v{vel:03}-{}.wav",
                                print.hex()
                            ));
                            let mut render = || {
                                sampler.render(
                                    &[TimedEvent::new(0.0, SamplerEvent::NoteOn { key, vel })],
                                    reference_s,
                                )
                            };
                            let audio = if reference_cached {
                                cache::audio(&path, render)?
                            } else {
                                render()?
                            };
                            if sampler.cached_buffers() > 8 {
                                sampler.clear_cache();
                            }
                            Ok(reader(&audio, sr, key))
                        };
                        let recording = reference(velocity)?;
                        let take = reference(layers.alternate(velocity))?;
                        let engine: Audio = engine_cache
                            .note(preset, NoteSpec::new(key, velocity, engine_s, PREROLL));
                        out.push((key, velocity, [reader(&engine, sr, key), recording, take]));
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a register worker panicked"))
            .collect()
    });
    let mut cells = Vec::with_capacity(jobs.len());
    for r in results {
        cells.extend(r?);
    }
    Ok(cells)
}

// ---------------------------------------------------------------------------
// The strike's velocity law, fitted on the strike column
// ---------------------------------------------------------------------------

/// How far either way of the preset's own `[noise.strike] velocity_db` the
/// law is searched, dB per unit of drive. The fitted value moved by 9 on
/// Salamander (`DECISIONS.md` 584); a slope that needs more than this is not
/// a velocity law the event's one field can carry, and nothing is written.
pub const LAW_REACH_DB: f64 = 30.0;

/// One recorded key at one velocity, split the way `piano-tuner noise` splits
/// a render: the engine with `[noise.strike]` silenced, and the sample-wise
/// difference of the engine as given from that, which **is** the event through
/// the board, the master gain and the microphone pair (`DECISIONS.md` 338).
/// Every channel, never the fold-down.
#[derive(Clone, Debug)]
pub struct LawCell {
    pub key: u8,
    pub velocity: u8,
    /// The recording's [`Statistic::StrikeHf`], dB.
    pub recording: f64,
    /// The engine with the event silenced.
    pub tone: Vec<Vec<f32>>,
    /// The engine as given, minus [`LawCell::tone`].
    pub burst: Vec<Vec<f32>>,
}

impl LawCell {
    /// The engine's [`Statistic::StrikeHf`] with `velocity_db` moved by
    /// `delta_db`: the event's amplitude is `db_to_amp(velocity_db · (drive −
    /// nominal))` (`engine/src/noise.rs`), so moving the slope multiplies this
    /// velocity's burst by `db_to_amp(delta_db · (drive − nominal))` and leaves
    /// the nominal velocity where it was. Read exactly as the board reads a
    /// render — from the onset the board's own detector finds in it. NaN where
    /// the re-levelled render would reach the safety limiter: there the sum
    /// stands for no render the engine makes.
    pub fn engine_at(&self, delta_db: f64) -> f64 {
        let mixed = self.mixed(delta_db);
        if peak(&mixed) >= piano_emulator::soundboard::LIMIT_THRESHOLD {
            return f64::NAN;
        }
        read_from_onset(&mixed, f64::from(SAMPLE_RATE), self.key).strike_hf_db
    }

    /// The largest sample of any channel with `velocity_db` moved by
    /// `delta_db`. The re-levelling is exact only while no render it stands
    /// for reaches the safety limiter, which bends everything over
    /// [`LIMIT_THRESHOLD`](piano_emulator::soundboard::LIMIT_THRESHOLD).
    pub fn peak_at(&self, delta_db: f64) -> f32 {
        peak(&self.mixed(delta_db))
    }

    /// Whether the cell can stand for renders at all: the event sounds in it
    /// (a burst under the engine's trigger floor renders as nothing, and no
    /// gain on nothing predicts what a louder law would trigger), and neither
    /// render it was split from reached the limiter.
    fn usable(&self) -> bool {
        let limit = piano_emulator::soundboard::LIMIT_THRESHOLD;
        self.burst.iter().flatten().any(|&x| x != 0.0)
            && peak(&self.tone) < limit
            && self.peak_at(0.0) < limit
    }

    fn mixed(&self, delta_db: f64) -> Vec<Vec<f32>> {
        let drive = (f64::from(self.velocity)
            - f64::from(piano_emulator::preset::NOMINAL_STRIKE_VELOCITY))
            / 127.0;
        let gain = 10f64.powf(delta_db * drive / 20.0) as f32;
        self.tone
            .iter()
            .zip(&self.burst)
            .map(|(t, b)| t.iter().zip(b).map(|(&x, &y)| x + gain * y).collect())
            .collect()
    }
}

/// The largest |sample| over every channel.
fn peak(channels: &[Vec<f32>]) -> f32 {
    channels
        .iter()
        .flatten()
        .fold(0.0f32, |m, &x| m.max(x.abs()))
}

/// Why [`fit_law`] wrote nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LawRefusal {
    /// No cell to fit on.
    NoCells,
    /// A cell's event is silent, or a render it was split from reached the
    /// limiter, so re-levelling it stands for no render.
    UnusableCell,
    /// Every law in the reach reads the same: the column cannot see the slope.
    Flat,
    /// The best law is at the edge of ±[`LAW_REACH_DB`].
    AtTheEdge,
}

impl std::fmt::Display for LawRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LawRefusal::NoCells => "no recorded cell to fit on",
            LawRefusal::UnusableCell => {
                "a cell's event is silent or its render reached the limiter, so re-levelling \
                 it stands for no render"
            }
            LawRefusal::Flat => "every law in the reach reads the same: the slope is not seen",
            LawRefusal::AtTheEdge => "the best law is at the edge of the reach",
        })
    }
}

/// The registers the law is fitted over: the bass, the tenor and the treble.
///
/// The tenor and the treble are where [`GATED`] gates the strike column. The
/// bass is the register that column is *not* gated in, and for the reason that
/// makes it the law's best witness: above 4 kHz a bass note's strike is the
/// event and the longitudinal modes rather than string, so there the event's
/// velocity law is read with the least of the felt's under it. Fitted on the
/// tenor and treble alone, the law fills the tenor's mid-velocity dip, which
/// is the felt's (item 577), from the soft end, and puts the bass's velocity
/// 30 strike about 3.4 dB over the recording's (`DECISIONS.md` 583). The top
/// octave is left out as [`GATED`] leaves it out: its band is the partial
/// envelope's.
pub const LAW_REGISTERS: [Register; 3] = [Register::Bass, Register::Tenor, Register::Treble];

/// Engine minus recording on the strike column at each velocity, the mean of
/// the [`LAW_REGISTERS`]' own register means, with the event's slope moved by
/// `delta_db`: `(velocity, dB)`. Empty when any cell does not read at this
/// `delta_db`: a candidate that loses a cell is not scored on the rest.
pub fn law_errors(cells: &[LawCell], delta_db: f64) -> Vec<(u8, f64)> {
    let mut velocities: Vec<u8> = cells.iter().map(|c| c.velocity).collect();
    velocities.sort_unstable();
    velocities.dedup();
    let errors: Vec<(u8, u8, f64)> = cells
        .iter()
        .map(|c| (c.key, c.velocity, c.engine_at(delta_db) - c.recording))
        .collect();
    if errors.iter().any(|(_, _, e)| !e.is_finite()) {
        return Vec::new();
    }
    velocities
        .into_iter()
        .filter_map(|v| {
            let per_register: Vec<f64> = LAW_REGISTERS
                .iter()
                .filter_map(|&r| {
                    mean(
                        errors
                            .iter()
                            .filter(|(k, vel, _)| *vel == v && Register::of(*k) == r)
                            .map(|(_, _, e)| *e),
                    )
                })
                .collect();
            mean(per_register.into_iter()).map(|e| (v, e))
        })
        .collect()
}

/// The least-squares slope of [`law_errors`] over drive, dB per unit of drive:
/// how much brighter the engine's strike gets from soft to loud than the
/// recording's does. Reported beside the fit; see [`fit_law`] for why it is
/// not what is fitted.
pub fn law_slope(cells: &[LawCell], delta_db: f64) -> f64 {
    let points: Vec<(f64, f64)> = law_errors(cells, delta_db)
        .into_iter()
        .map(|(v, e)| (f64::from(v) / 127.0, e))
        .collect();
    let n = points.len() as f64;
    if n < 2.0 {
        return f64::NAN;
    }
    let mx = points.iter().map(|p| p.0).sum::<f64>() / n;
    let my = points.iter().map(|p| p.1).sum::<f64>() / n;
    let sxy: f64 = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let sxx: f64 = points.iter().map(|p| (p.0 - mx) * (p.0 - mx)).sum();
    sxy / sxx
}

/// The mean square of [`law_errors`] over velocity, dB²: what the fit
/// minimises. NaN where [`law_errors`] is empty.
pub fn law_cost(cells: &[LawCell], delta_db: f64) -> f64 {
    let errors = law_errors(cells, delta_db);
    if errors.is_empty() {
        return f64::NAN;
    }
    errors.iter().map(|(_, e)| e * e).sum::<f64>() / errors.len() as f64
}

/// The change to `velocity_db` that minimises [`law_cost`] within
/// ±[`LAW_REACH_DB`]: a whole-decibel scan, then a golden-section search
/// around the best step, keeping the best point it evaluated; on a tie the
/// smaller change wins. A law under which any cell's render would reach the
/// safety limiter is not a candidate ([`LawCell::engine_at`]). Refused
/// ([`LawRefusal`]) when there are no cells, when a cell cannot stand for
/// renders, when the column reads the same under every law, or when the
/// answer is at the edge of the reach (a law the event's one field cannot
/// carry).
///
/// **Least squares over the velocities, not a flat line through them.** The
/// event moves every velocity under the nominal one in one direction, and the
/// engine's strike column is not a line in velocity: on the instrument this
/// was written for it reads high at velocity 30, lowest at 60 and high again
/// at 90 (`DECISIONS.md` 583). The dip is the felt's (item 577), and a law
/// fitted to a zero slope fills it from the soft end, putting velocity 30 over
/// the recording by as much as velocity 60 is under. The least-squares law
/// weighs each velocity's own error and stops where the next decibel of event
/// costs the soft end what it gives the middle.
pub fn fit_law(cells: &[LawCell]) -> std::result::Result<f64, LawRefusal> {
    if cells.is_empty() {
        return Err(LawRefusal::NoCells);
    }
    if !cells.iter().all(LawCell::usable) {
        return Err(LawRefusal::UnusableCell);
    }
    let cost = |d: f64| {
        let c = law_cost(cells, d);
        if c.is_finite() { c } else { f64::INFINITY }
    };
    let reach = LAW_REACH_DB.round() as i32;
    let scan: Vec<(f64, f64)> = (-reach..=reach)
        .map(|d| (f64::from(d), cost(f64::from(d))))
        .collect();
    let mut best = *scan
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.abs().total_cmp(&b.0.abs())))
        .ok_or(LawRefusal::NoCells)?;
    if !best.1.is_finite() {
        return Err(LawRefusal::UnusableCell);
    }
    let worst = scan
        .iter()
        .map(|p| p.1)
        .filter(|c| c.is_finite())
        .fold(best.1, f64::max);
    if worst - best.1 <= 1e-9 {
        return Err(LawRefusal::Flat);
    }
    let ratio = 0.5 * (5f64.sqrt() - 1.0);
    let (mut lo, mut hi) = (
        (best.0 - 1.0).max(-LAW_REACH_DB),
        (best.0 + 1.0).min(LAW_REACH_DB),
    );
    for _ in 0..40 {
        let a = hi - ratio * (hi - lo);
        let b = lo + ratio * (hi - lo);
        let (ca, cb) = (cost(a), cost(b));
        for point in [(a, ca), (b, cb)] {
            if point.1 < best.1 {
                best = point;
            }
        }
        if ca <= cb {
            hi = b;
        } else {
            lo = a;
        }
    }
    // At the edge only when the search ran into the bound itself (the
    // golden-section points close on it to well inside a thousandth).
    if best.0.abs() >= LAW_REACH_DB - 1e-3 {
        return Err(LawRefusal::AtTheEdge);
    }
    Ok(best.0)
}

/// The same preset with `[noise.strike]` silenced outright: every anchor at
/// [`SILENT_LEVEL_DB`](piano_emulator::preset::SILENT_LEVEL_DB) and no
/// velocity slope, so no velocity can lift the event back over the engine's
/// trigger floor.
pub fn without_strike(preset: &Preset) -> Preset {
    let mut out = preset.clone();
    out.noise.strike.level_db = vec![piano_emulator::preset::NoiseAnchor {
        key: 21,
        db: piano_emulator::preset::SILENT_LEVEL_DB,
    }];
    out.noise.strike.velocity_db = 0.0;
    out
}

/// Renders the cells [`fit_law`] reads: every recorded key of the
/// [`LAW_REGISTERS`] at every velocity `board` read, on `preset` and on the
/// same preset [`without_strike`], with the recording's strike share taken
/// from `board`, which must be the register board of `preset` ([`measure`] or
/// [`measure_uncached`]).
pub fn measure_law(board: &Board, preset: &Preset, engine_cache: &EngineRenders) -> Vec<LawCell> {
    let quiet = &without_strike(preset);
    let wanted: Vec<(u8, u8, f64)> = board
        .cells
        .iter()
        .filter(|c| LAW_REGISTERS.contains(&Register::of(c.key)))
        .filter(|c| board.reads(c, Statistic::StrikeHf))
        .map(|c| (c.key, c.velocity, c.recording.strike_hf_db))
        .collect();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(wanted.len().max(1));
    let chunk = wanted.len().div_ceil(threads).max(1);
    let cells: Vec<LawCell> = std::thread::scope(|scope| {
        let handles: Vec<_> = wanted
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|&(key, velocity, recording)| {
                            let spec = NoteSpec::new(key, velocity, RENDER_S, PREROLL);
                            let engine = engine_cache.note(preset, spec);
                            let tone = engine_cache.note(quiet, spec).channels;
                            let burst = engine
                                .channels
                                .iter()
                                .zip(&tone)
                                .map(|(e, t)| e.iter().zip(t).map(|(&a, &b)| a - b).collect())
                                .collect();
                            LawCell {
                                key,
                                velocity,
                                recording,
                                tone,
                                burst,
                            }
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a strike-law worker panicked"))
            .collect()
    });
    cells
}

// ---------------------------------------------------------------------------
// The upper bands, by time, at every key
// ---------------------------------------------------------------------------

/// The upper bands the time-resolved column reads, Hz: the three octaves above
/// 2 kHz, where `DECISIONS.md` 543 found the unsampled treble 12.5 dB over the
/// library on the reference piece while every board here stayed green.
pub const UPPER_BANDS_HZ: [(f64, f64); 3] =
    [(2_000.0, 4_000.0), (4_000.0, 8_000.0), (8_000.0, 16_000.0)];

/// The windows, seconds from the note's own onset: the strike, the 30-100 ms
/// where the piece's excess was largest, and the early sustain.
pub const UPPER_WINDOWS_S: [(f64, f64); 3] = [(0.0, 0.03), (0.03, 0.1), (0.1, 0.5)];

/// The lowest key the upper-band board reads: C3. Under it the bands above
/// 2 kHz are strike noise and longitudinal modes, as [`GATED`] says of the
/// strike share.
pub const UPPER_LOWEST_KEY: u8 = 48;

/// One note's upper-band shares: `share_db[band][window]`, the share of
/// [`UPPER_BANDS_HZ`]`[band]` in the whole band of
/// [`UPPER_WINDOWS_S`]`[window]`, dB; NaN where the window is missing or
/// silent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UpperReading {
    pub share_db: [[f64; 3]; 3],
}

/// Reads one note's upper bands from wherever its onset is, by the same
/// detector as the strike column and Hann-windowed: per channel, each channel's
/// power spectrum summed.
pub fn read_upper<C: AsRef<[f32]>>(channels: &[C], sample_rate: f64, _key: u8) -> UpperReading {
    let skip = onset_frames(channels, sample_rate);
    let channels = from(channels, skip);
    UpperReading {
        share_db: std::array::from_fn(|b| {
            let (lo, hi) = UPPER_BANDS_HZ[b];
            std::array::from_fn(|w| {
                share(
                    window(&channels, sample_rate, UPPER_WINDOWS_S[w]),
                    sample_rate,
                    lo,
                    hi,
                    Taper::Sustain,
                )
            })
        }),
    }
}

/// One key at one velocity on the upper-band board. `recorded` is whether the
/// library holds a recording of this key: where it does not, the reference is
/// the reference player's transposition of the nearest one, which is what any
/// sampler plays there and what a listener comparing the two instruments hears.
#[derive(Clone, Copy, Debug)]
pub struct UpperCell {
    pub key: u8,
    pub velocity: u8,
    pub recorded: bool,
    pub engine: UpperReading,
    pub recording: UpperReading,
    pub take: UpperReading,
}

/// Which keys a register mean is taken over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keys {
    All,
    Recorded,
    Unsampled,
}

/// One block of (register, band, window) cells: every combination of the three.
pub type UpperCells = (&'static [Register], &'static [usize], &'static [usize]);

/// Which cells the upper-band column gates, as register means over every key
/// and velocity — the strike column's aggregation, for its reason: one velocity
/// of one register is noisy with the take. The per-velocity rows are printed,
/// with their own floors, and not gated; every other cell is reported.
///
/// * **The treble, 2-4 and 4-8 kHz, 0-30 and 30-100 ms**: where the piece's
///   excess was (`DECISIONS.md` 543), in the bands that carried it, over the
///   windows the drawn rows' colour lives in. The 100-500 ms window is the
///   decay's, and 8-16 kHz under C7 carries a few per cent of the piece's
///   energy above 2 kHz; both are reported.
/// * **The tenor's 4-8 kHz** over the same windows: the band the piece's
///   excess was in, and in its bar on the drawn rows the colour stage does not
///   touch. The tenor's 2-4 kHz is a known gap ([`UPPER_KNOWN_GAPS`]).
/// * **Not the top octave**: its upper bands are its partial *decay*, which
///   [`UPPER_KNOWN_GAPS`] reports.
pub const UPPER_GATED: &[UpperCells] = &[
    (&[Register::Treble], &[0, 1], &[0, 1]),
    (&[Register::Tenor], &[1], &[0, 1]),
];

/// Measured against the same bars, reported and not gated (`DECISIONS.md`
/// 545):
///
/// * **The top octave's 8-16 kHz over 30-500 ms.** The recordings' partials 2-3
///   fall 15-25 dB in the first 100 ms there and the engine's 5-10; the tail
///   stage writes no decay row above F#6 and refuses the top octave.
/// * **The tenor's 2-4 kHz over 0-100 ms**, which reads 5-6 dB *darker* than
///   the recordings on recorded and unsampled keys alike, the opposite sign of
///   the treble's error; closing it on the drawn rows moves the melody board
///   out of its bars (`DECISIONS.md` 544).
pub const UPPER_KNOWN_GAPS: &[UpperCells] = &[
    (&[Register::Top], &[2], &[1, 2]),
    (&[Register::Tenor], &[0], &[0, 1]),
];

/// One gated upper-band number and its bar.
#[derive(Clone, Copy, Debug)]
pub struct UpperVerdict {
    pub register: Register,
    pub band: usize,
    pub window: usize,
    /// Register mean over every key and every velocity, engine minus recording.
    pub value: f64,
    /// The mean absolute take-to-take distance over the same cells.
    pub floor: f64,
    pub bar: f64,
    /// How many of the register's cells the mean read, and how many there are:
    /// a verdict that did not read every one of them does not pass, so a key
    /// that rendered or recorded nothing cannot drop out of a passing mean.
    pub read: usize,
    pub cells: usize,
    pub pass: bool,
}

/// The upper-band board: every key from [`UPPER_LOWEST_KEY`] up, recorded or
/// not, at every velocity.
#[derive(Clone, Debug)]
pub struct UpperBoard {
    pub cells: Vec<UpperCell>,
}

impl UpperBoard {
    fn select(
        &self,
        register: Register,
        velocity: Option<u8>,
        keys: Keys,
    ) -> impl Iterator<Item = &UpperCell> {
        self.cells.iter().filter(move |c| {
            Register::of(c.key) == register
                && velocity.map_or(true, |v| c.velocity == v)
                && match keys {
                    Keys::All => true,
                    Keys::Recorded => c.recorded,
                    Keys::Unsampled => !c.recorded,
                }
        })
    }

    /// Engine minus recording for one cell.
    pub fn error(cell: &UpperCell, band: usize, window: usize) -> f64 {
        cell.engine.share_db[band][window] - cell.recording.share_db[band][window]
    }

    /// The neighbouring layer minus the recording for one cell.
    pub fn take_error(cell: &UpperCell, band: usize, window: usize) -> f64 {
        cell.take.share_db[band][window] - cell.recording.share_db[band][window]
    }

    fn reads(cell: &UpperCell, band: usize, window: usize) -> bool {
        Self::error(cell, band, window).is_finite()
            && Self::take_error(cell, band, window).is_finite()
    }

    /// Register mean, engine minus recording.
    pub fn mean(
        &self,
        register: Register,
        velocity: Option<u8>,
        keys: Keys,
        band: usize,
        window: usize,
    ) -> Option<f64> {
        mean(
            self.select(register, velocity, keys)
                .filter(|c| Self::reads(c, band, window))
                .map(|c| Self::error(c, band, window)),
        )
    }

    /// How many cells a [`UpperBoard::mean`] over the same selection reads:
    /// both the engine-recording and the take-recording distances finite.
    pub fn count(
        &self,
        register: Register,
        velocity: Option<u8>,
        keys: Keys,
        band: usize,
        window: usize,
    ) -> usize {
        self.select(register, velocity, keys)
            .filter(|c| Self::reads(c, band, window))
            .count()
    }

    /// The register's mean absolute take-to-take distance over the same cells.
    pub fn floor(
        &self,
        register: Register,
        velocity: Option<u8>,
        band: usize,
        window: usize,
    ) -> Option<f64> {
        mean(
            self.select(register, velocity, Keys::All)
                .filter(|c| Self::reads(c, band, window))
                .map(|c| Self::take_error(c, band, window).abs()),
        )
    }

    pub fn velocities(&self) -> Vec<u8> {
        let mut v: Vec<u8> = self.cells.iter().map(|c| c.velocity).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    fn judge(&self, blocks: &[UpperCells]) -> Vec<UpperVerdict> {
        let mut out = Vec::new();
        for &(registers, bands, windows) in blocks {
            for &register in registers {
                for &band in bands {
                    for &window in windows {
                        let cells = self.select(register, None, Keys::All).count();
                        if cells == 0 {
                            // Not on this board (a library that starts above
                            // the register): nothing to judge.
                            continue;
                        }
                        let read = self.count(register, None, Keys::All, band, window);
                        // A register on the board that read nothing is a
                        // failing verdict, not a missing one.
                        let value = self
                            .mean(register, None, Keys::All, band, window)
                            .unwrap_or(f64::NAN);
                        let floor = self.floor(register, None, band, window).unwrap_or(f64::NAN);
                        let bar = (BAR_FACTOR * floor).max(MIN_BAR_DB);
                        out.push(UpperVerdict {
                            register,
                            band,
                            window,
                            value,
                            floor,
                            bar,
                            read,
                            cells,
                            pass: read == cells && value.abs() <= bar,
                        });
                    }
                }
            }
        }
        out
    }

    /// The gate: [`UPPER_GATED`], register means over every velocity.
    pub fn verdicts(&self) -> Vec<UpperVerdict> {
        self.judge(UPPER_GATED)
    }

    /// [`UPPER_KNOWN_GAPS`] against the same bars, reported and not gated.
    pub fn known_gaps(&self) -> Vec<UpperVerdict> {
        self.judge(UPPER_KNOWN_GAPS)
    }

    /// The board as text.
    pub fn report(&self) -> String {
        use std::fmt::Write;
        let band_name = |b: usize| {
            let (lo, hi) = UPPER_BANDS_HZ[b];
            format!("{}-{} kHz", lo / 1000.0, hi / 1000.0)
        };
        let window_name = |w: usize| {
            let (a, b) = UPPER_WINDOWS_S[w];
            format!("{:.0}-{:.0} ms", a * 1000.0, b * 1000.0)
        };
        let vels = self.velocities();
        let mut s = String::new();
        let _ = writeln!(
            s,
            "upper bands by time: share of the band in the window's whole band, engine minus \
             recording, dB; every key from {UPPER_LOWEST_KEY} up, unsampled keys against the \
             reference player's transposition; floor = mean |take - recording| at that velocity"
        );
        for b in 0..UPPER_BANDS_HZ.len() {
            for w in 0..UPPER_WINDOWS_S.len() {
                let _ = writeln!(s, "\n{} over {}", band_name(b), window_name(w));
                let _ = write!(s, "{:>14} {:>10}", "register", "keys");
                for v in &vels {
                    let _ = write!(s, "{:>14}", format!("v{v} (floor)"));
                }
                let _ = writeln!(s, "{:>14}", "all (floor)");
                for register in [Register::Tenor, Register::Treble, Register::Top] {
                    for keys in [Keys::All, Keys::Recorded, Keys::Unsampled] {
                        if self.select(register, None, keys).next().is_none() {
                            continue;
                        }
                        let _ = write!(
                            s,
                            "{:>14} {:>10}",
                            if keys == Keys::All {
                                register.name()
                            } else {
                                ""
                            },
                            format!("{keys:?}").to_lowercase()
                        );
                        for v in vels.iter().map(|&v| Some(v)).chain([None]) {
                            let m = self.mean(register, v, keys, b, w);
                            let f = self.floor(register, v, b, w);
                            match (m, keys) {
                                (Some(m), Keys::All) => {
                                    let _ = write!(
                                        s,
                                        "{:>14}",
                                        format!("{m:+.2} ({:.2})", f.unwrap_or(f64::NAN))
                                    );
                                }
                                (Some(m), _) => {
                                    let _ = write!(s, "{:>14}", format!("{m:+.2}      "));
                                }
                                (None, _) => {
                                    let _ = write!(s, "{:>14}", "-");
                                }
                            }
                        }
                        let _ = writeln!(s);
                    }
                }
            }
        }
        let line = |s: &mut String, v: &UpperVerdict, fail: &str| {
            let _ = writeln!(
                s,
                "  {:<14} {:<10} {:<10} {:>+7.2}  bar {:>5.2} (floor {:>4.2})  {}{}",
                v.register.name(),
                band_name(v.band),
                window_name(v.window),
                v.value,
                v.bar,
                v.floor,
                if v.pass { "pass" } else { fail },
                if v.read < v.cells {
                    format!("  (read {} of {} cells)", v.read, v.cells)
                } else {
                    String::new()
                }
            );
        };
        let _ = writeln!(
            s,
            "\nverdicts (register mean over every key and velocity, bar = {BAR_FACTOR} x its floor, at least {MIN_BAR_DB} dB; the rows above are reported and not gated):"
        );
        for v in self.verdicts() {
            line(&mut s, &v, "FAIL");
        }
        let _ = writeln!(
            s,
            "known gaps (same bars, reported and not gated; see register::UPPER_KNOWN_GAPS):"
        );
        for v in self.known_gaps() {
            line(&mut s, &v, "over");
        }
        s
    }
}

/// Renders and reads every key from [`UPPER_LOWEST_KEY`] up at every one of
/// `velocities`, recorded or not; caching as [`measure`].
pub fn measure_upper(
    preset: &Preset,
    sfz: &Path,
    velocities: &[u8],
    engine_cache: &EngineRenders,
) -> Result<UpperBoard> {
    measure_upper_with(preset, sfz, velocities, engine_cache, true)
}

/// [`measure_upper`] with nothing cached.
pub fn measure_upper_uncached(
    preset: &Preset,
    sfz: &Path,
    velocities: &[u8],
) -> Result<UpperBoard> {
    measure_upper_with(preset, sfz, velocities, &EngineRenders::off(), false)
}

fn measure_upper_with(
    preset: &Preset,
    sfz: &Path,
    velocities: &[u8],
    engine_cache: &EngineRenders,
    reference_cached: bool,
) -> Result<UpperBoard> {
    check_velocities(velocities)?;
    let library = SampleLibrary::from_sfz(sfz)?;
    let recorded: Vec<u8> = library.keys().collect();
    let keys: Vec<u8> = (UPPER_LOWEST_KEY..=piano_emulator::types::HIGHEST_KEY).collect();
    let cells = render_cells(
        preset,
        sfz,
        &library,
        &keys,
        velocities,
        engine_cache,
        reference_cached,
        (RENDER_S, REFERENCE_S),
        |audio, sr, key| read_upper(&audio.channels, sr, key),
    )?
    .into_iter()
    .map(|(key, velocity, [engine, recording, take])| UpperCell {
        key,
        velocity,
        recorded: recorded.contains(&key),
        engine,
        recording,
        take,
    })
    .collect();
    Ok(UpperBoard { cells })
}

// ---------------------------------------------------------------------------
// Each recorded key's presence, per channel
// ---------------------------------------------------------------------------

/// The presence board's bands, Hz: the four the per-key complaint of
/// `DECISIONS.md` 560 was stated in.
pub const PRESENCE_BANDS_HZ: [(f64, f64); 4] = [
    (1_000.0, 2_000.0),
    (2_000.0, 5_000.0),
    (5_000.0, 8_000.0),
    (8_000.0, 16_000.0),
];

/// The windows, seconds from the note's own onset: the strike and the sustain.
pub const PRESENCE_WINDOWS_S: [(f64, f64); 2] = [(0.0, 0.1), (0.2, 1.0)];

/// The low partials whose level re the fundamental is read: partials 2-4.
pub const PRESENCE_RATIOS: usize = 3;

/// Columns per window: the bands, then partials 2-4 re partial 1.
pub const PRESENCE_PER_WINDOW: usize = PRESENCE_BANDS_HZ.len() + PRESENCE_RATIOS;

/// Every column of the board: `window * PRESENCE_PER_WINDOW + i`.
pub const PRESENCE_COLUMNS: usize = PRESENCE_WINDOWS_S.len() * PRESENCE_PER_WINDOW;

/// The lowest key read: A1, the presence stage's own lowest key.
pub const PRESENCE_LOWEST_KEY: u8 = 33;

/// Under this share of its window, dB, a band or a partial on the
/// **recording** is the recording's own noise (the room, the preamp) rather
/// than the note: Salamander's sustain above 8 kHz reads -65 to -79 dB at
/// nearly every key. A cell where the recording or its neighbouring layer is
/// under it is not read.
pub const PRESENCE_NOISE_DB: f64 = -60.0;

/// How far a partial is looked for around `k` times the key's equal-tempered
/// fundamental, as a fraction of that fundamental: just under half the
/// spacing of the partials, so the stretch and inharmonicity of partials 1-4
/// anywhere on the compass are inside it (F#7's fourth partial sits 9 % over
/// `4 f0`, 160 cents; a 50-cent search missed it by 10 dB), and
/// preset-independent, so the board does not look where the preset under test
/// says to.
const PRESENCE_SEARCH_F0: f64 = 0.45;

/// Render lengths, seconds after the strike: the sustain window ends at 1 s
/// from the onset, and the recording's onset can sit up to a few tens of
/// milliseconds into its file.
const PRESENCE_RENDER_S: f64 = 1.15;
const PRESENCE_REFERENCE_S: f64 = 1.4;

/// The name of one column.
pub fn presence_column_name(column: usize) -> String {
    let (a, b) = PRESENCE_WINDOWS_S[column / PRESENCE_PER_WINDOW];
    let i = column % PRESENCE_PER_WINDOW;
    let what = if i < PRESENCE_BANDS_HZ.len() {
        let (lo, hi) = PRESENCE_BANDS_HZ[i];
        format!("{}-{} kHz", lo / 1000.0, hi / 1000.0)
    } else {
        format!("p{} re p1", i - PRESENCE_BANDS_HZ.len() + 2)
    };
    format!("{what} {:.0}-{:.0} ms", a * 1000.0, b * 1000.0)
}

/// One note's presence: per column, the value (dB) and the share of the
/// window that decides whether the cell is the note or the noise (dB; for a
/// ratio, the weaker of its two partials).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PresenceReading {
    pub value_db: [f64; PRESENCE_COLUMNS],
    pub level_db: [f64; PRESENCE_COLUMNS],
}

/// Reads one note's presence **per channel**: every channel's Hann-windowed
/// power spectrum summed, never the fold-down, which cancels a spaced pair's
/// partials by up to 18 dB on Salamander (`DECISIONS.md` 560). The onset is
/// the crate's detector on the two channels' RMS.
pub fn read_presence(audio: &Audio, sample_rate: f64, key: u8) -> PresenceReading {
    let channels: Vec<&[f32]> = audio.channels.iter().map(Vec::as_slice).collect();
    read_presence_channels(&channels, sample_rate, key)
}

/// [`read_presence`] on bare channels.
pub fn read_presence_channels(channels: &[&[f32]], sample_rate: f64, key: u8) -> PresenceReading {
    let nan = PresenceReading {
        value_db: [f64::NAN; PRESENCE_COLUMNS],
        level_db: [f64::NAN; PRESENCE_COLUMNS],
    };
    let n = channels.iter().map(|c| c.len()).min().unwrap_or(0);
    if n == 0 {
        return nan;
    }
    let rms: Vec<f32> = (0..n)
        .map(|i| {
            let e: f32 = channels.iter().map(|c| c[i] * c[i]).sum::<f32>();
            (e / channels.len() as f32).sqrt()
        })
        .collect();
    let onset = detect_onset(&rms, sample_rate);
    let skip = ((onset * sample_rate).round() as usize).min(n);
    let f0 = 440.0 * 2f64.powf((f64::from(key) - 69.0) / 12.0);
    let mut out = nan;
    let mut planner = FftPlanner::<f64>::new();
    for (w, &(a, b)) in PRESENCE_WINDOWS_S.iter().enumerate() {
        let lo = skip + (a * sample_rate) as usize;
        let len = ((b - a) * sample_rate) as usize;
        if lo + len > n || len < 64 {
            continue;
        }
        // Hann, zero-padded four times, each channel's power summed.
        let fft_len = (4 * len).next_power_of_two();
        let fft = planner.plan_fft_forward(fft_len);
        let half = fft_len / 2;
        let mut p = vec![0.0f64; half + 1];
        for c in channels {
            let mut buf: Vec<Complex<f64>> = (0..fft_len)
                .map(|i| {
                    let x = if i < len {
                        let hann =
                            0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / len as f64).cos();
                        f64::from(c[lo + i]) * hann
                    } else {
                        0.0
                    };
                    Complex::new(x, 0.0)
                })
                .collect();
            fft.process(&mut buf);
            for (acc, z) in p.iter_mut().zip(&buf[..=half]) {
                *acc += z.norm_sqr();
            }
        }
        let spacing = sample_rate / fft_len as f64;
        let whole = band(&p, spacing, FLOOR_HZ, sample_rate / 2.0 + 1.0);
        // silent or corrupt (NaN): not read
        if !(whole > 0.0 && whole.is_finite()) {
            continue;
        }
        let base = w * PRESENCE_PER_WINDOW;
        for (i, &(blo, bhi)) in PRESENCE_BANDS_HZ.iter().enumerate() {
            let share = db(band(&p, spacing, blo, bhi) / whole);
            out.value_db[base + i] = share;
            out.level_db[base + i] = share;
        }
        // Partial k: the strongest bin within the search of k f0, then the
        // power within f0/4 of it.
        let partial = |k: f64| -> f64 {
            let centre = k * f0;
            let reach = PRESENCE_SEARCH_F0 * f0;
            let bin = |f: f64| ((f / spacing).round().max(0.0) as usize).min(half);
            let (s0, s1) = (
                bin(centre - reach),
                bin(centre + reach).max(bin(centre - reach)),
            );
            let peak = (s0..=s1)
                .max_by(|&x, &y| p[x].partial_cmp(&p[y]).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(s0);
            let fp = peak as f64 * spacing;
            db(band(&p, spacing, fp - f0 / 4.0, fp + f0 / 4.0 + spacing * 0.5) / whole)
        };
        let p1 = partial(1.0);
        for r in 0..PRESENCE_RATIOS {
            let pk = partial(r as f64 + 2.0);
            let column = base + PRESENCE_BANDS_HZ.len() + r;
            out.value_db[column] = pk - p1;
            out.level_db[column] = pk.min(p1);
        }
    }
    out
}

/// One recorded key at one velocity on the presence board.
#[derive(Clone, Copy, Debug)]
pub struct PresenceCell {
    pub key: u8,
    pub velocity: u8,
    pub engine: PresenceReading,
    pub recording: PresenceReading,
    pub take: PresenceReading,
}

/// Which (registers, columns) the presence board gates: **the 2-5 kHz share in
/// the strike, tenor and treble** — the band and the window the per-key
/// complaint of `DECISIONS.md` 560 was made in, over the registers whose
/// partials carry it. Every other cell is measured against the same bars and
/// reported (`DECISIONS.md` 564 says why each is not gated: the sustain is the
/// engine's decay shape and its velocity law of colour, the bass's upper bands
/// are strike noise, and the low partials' take floor is under half a
/// decibel).
pub const PRESENCE_GATED: &[(&[Register], &[usize])] =
    &[(&[Register::Tenor, Register::Treble], &[1])];

/// One gated presence number and its bar.
#[derive(Clone, Copy, Debug)]
pub struct PresenceVerdict {
    pub register: Register,
    pub column: usize,
    /// Mean over the register's cells of |engine - recording|, dB: per key and
    /// velocity, so that a key too bright cannot cancel one too dark.
    pub value: f64,
    /// The same cells' signed mean, for the direction.
    pub signed: f64,
    /// Mean |take - recording| over the same cells.
    pub floor: f64,
    pub bar: f64,
    pub read: usize,
    /// The cells the recording and its neighbouring layer read
    /// ([`PresenceBoard::eligible`]); the verdict passes only when the engine
    /// read every one of them, as the upper-band board's does.
    pub cells: usize,
    pub pass: bool,
}

/// The presence board: every recorded key from [`PRESENCE_LOWEST_KEY`] up.
#[derive(Clone, Debug)]
pub struct PresenceBoard {
    pub cells: Vec<PresenceCell>,
}

impl PresenceBoard {
    /// Whether a cell is on the board in a column, decided by the recording
    /// and its neighbouring layer alone: both finite and over
    /// [`PRESENCE_NOISE_DB`]. Never by the engine, so that a render that reads
    /// nothing there cannot take its cell out of the verdict.
    pub fn eligible(cell: &PresenceCell, column: usize) -> bool {
        cell.recording.value_db[column].is_finite()
            && cell.take.value_db[column].is_finite()
            && cell.recording.level_db[column] >= PRESENCE_NOISE_DB
            && cell.take.level_db[column] >= PRESENCE_NOISE_DB
    }

    /// Whether a cell is read in a column: eligible, and the engine finite.
    pub fn reads(cell: &PresenceCell, column: usize) -> bool {
        Self::eligible(cell, column) && cell.engine.value_db[column].is_finite()
    }

    pub fn error(cell: &PresenceCell, column: usize) -> f64 {
        cell.engine.value_db[column] - cell.recording.value_db[column]
    }

    pub fn take_error(cell: &PresenceCell, column: usize) -> f64 {
        cell.take.value_db[column] - cell.recording.value_db[column]
    }

    fn select<'a>(
        &'a self,
        register: Register,
        key: Option<u8>,
        column: usize,
    ) -> impl Iterator<Item = &'a PresenceCell> + 'a {
        self.cells.iter().filter(move |c| {
            Register::of(c.key) == register
                && key.map_or(true, |k| c.key == k)
                && Self::reads(c, column)
        })
    }

    /// (mean |error|, signed mean, mean |take error|, cells read).
    pub fn stats(
        &self,
        register: Register,
        key: Option<u8>,
        column: usize,
    ) -> (f64, f64, f64, usize) {
        let cells: Vec<&PresenceCell> = self.select(register, key, column).collect();
        let n = cells.len();
        if n == 0 {
            return (f64::NAN, f64::NAN, f64::NAN, 0);
        }
        let m =
            |f: &dyn Fn(&PresenceCell) -> f64| cells.iter().map(|c| f(c)).sum::<f64>() / n as f64;
        (
            m(&|c| Self::error(c, column).abs()),
            m(&|c| Self::error(c, column)),
            m(&|c| Self::take_error(c, column).abs()),
            n,
        )
    }

    fn judge(&self, blocks: &[(&[Register], &[usize])]) -> Vec<PresenceVerdict> {
        let mut out = Vec::new();
        for &(registers, columns) in blocks {
            for &register in registers {
                for &column in columns {
                    if !self.cells.iter().any(|c| Register::of(c.key) == register) {
                        continue;
                    }
                    let (value, signed, floor, read) = self.stats(register, None, column);
                    let bar = (BAR_FACTOR * floor).max(MIN_BAR_DB);
                    let cells = self
                        .cells
                        .iter()
                        .filter(|c| Register::of(c.key) == register && Self::eligible(c, column))
                        .count();
                    out.push(PresenceVerdict {
                        register,
                        column,
                        value,
                        signed,
                        floor,
                        bar,
                        read,
                        cells,
                        // a register on the board that read nothing fails, and
                        // so does one whose engine left an eligible cell unread
                        pass: read > 0 && read == cells && value <= bar,
                    });
                }
            }
        }
        out
    }

    /// The gate: [`PRESENCE_GATED`].
    pub fn verdicts(&self) -> Vec<PresenceVerdict> {
        self.judge(PRESENCE_GATED)
    }

    /// Every (register, column) against the same bars, gated or not.
    pub fn all(&self) -> Vec<PresenceVerdict> {
        let columns: Vec<usize> = (0..PRESENCE_COLUMNS).collect();
        Register::ALL
            .iter()
            .flat_map(|&r| self.judge(&[(&[r], &columns)]))
            .collect()
    }

    /// The board as text: per key (signed mean over velocities, engine minus
    /// recording), then every register against its bar.
    pub fn report(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let mut keys: Vec<u8> = self.cells.iter().map(|c| c.key).collect();
        keys.sort_unstable();
        keys.dedup();
        let _ = writeln!(
            s,
            "presence, per channel (each channel's power summed; never the fold-down): engine \
             minus recording, dB, mean over velocities; '.' = the recording is under \
             {PRESENCE_NOISE_DB} dB there (its noise)"
        );
        for (w, &(a, b)) in PRESENCE_WINDOWS_S.iter().enumerate() {
            let _ = write!(s, "\n{:.0}-{:.0} ms   key", a * 1000.0, b * 1000.0);
            for i in 0..PRESENCE_PER_WINDOW {
                let name = presence_column_name(w * PRESENCE_PER_WINDOW + i);
                let _ = write!(s, "{:>10}", name.split(' ').next().unwrap_or(""));
            }
            let _ = writeln!(s);
            for &key in &keys {
                let _ = write!(s, "{:>15}", key);
                for i in 0..PRESENCE_PER_WINDOW {
                    let column = w * PRESENCE_PER_WINDOW + i;
                    let (_, signed, _, n) = self.stats(Register::of(key), Some(key), column);
                    if n == 0 {
                        let _ = write!(s, "{:>10}", ".");
                    } else {
                        let _ = write!(s, "{signed:>+10.1}");
                    }
                }
                let _ = writeln!(s);
            }
        }
        let gated: Vec<(Register, usize)> = self
            .verdicts()
            .iter()
            .map(|v| (v.register, v.column))
            .collect();
        let _ = writeln!(
            s,
            "\nby register: mean |engine - recording| over keys and velocities (signed mean), \
             bar = {BAR_FACTOR} x mean |take - recording|, at least {MIN_BAR_DB} dB; \
             gated cells marked *"
        );
        for v in self.all() {
            let gate = gated.contains(&(v.register, v.column));
            let _ = writeln!(
                s,
                "  {:<14} {:<22} {:>6.2} ({:>+6.2})  bar {:>5.2} (floor {:>4.2}, {:>3} cells)  {}{}{}",
                v.register.name(),
                presence_column_name(v.column),
                v.value,
                v.signed,
                v.bar,
                v.floor,
                v.read,
                if v.pass { "inside" } else { "over" },
                if gate {
                    if v.pass { "  * pass" } else { "  * FAIL" }
                } else {
                    ""
                },
                if v.read < v.cells {
                    format!("  (engine read {} of {} cells)", v.read, v.cells)
                } else {
                    String::new()
                }
            );
        }
        s
    }
}

/// Renders and reads every recorded key from [`PRESENCE_LOWEST_KEY`] up at
/// every one of `velocities`; caching as [`measure`].
pub fn measure_presence(
    preset: &Preset,
    sfz: &Path,
    velocities: &[u8],
    engine_cache: &EngineRenders,
) -> Result<PresenceBoard> {
    measure_presence_with(preset, sfz, velocities, engine_cache, true)
}

/// [`measure_presence`] with nothing cached.
pub fn measure_presence_uncached(
    preset: &Preset,
    sfz: &Path,
    velocities: &[u8],
) -> Result<PresenceBoard> {
    measure_presence_with(preset, sfz, velocities, &EngineRenders::off(), false)
}

fn measure_presence_with(
    preset: &Preset,
    sfz: &Path,
    velocities: &[u8],
    engine_cache: &EngineRenders,
    reference_cached: bool,
) -> Result<PresenceBoard> {
    check_velocities(velocities)?;
    let library = SampleLibrary::from_sfz(sfz)?;
    let keys: Vec<u8> = library
        .keys()
        .filter(|&k| k >= PRESENCE_LOWEST_KEY)
        .collect();
    let cells = render_cells(
        preset,
        sfz,
        &library,
        &keys,
        velocities,
        engine_cache,
        reference_cached,
        (PRESENCE_RENDER_S, PRESENCE_REFERENCE_S),
        read_presence,
    )?
    .into_iter()
    .map(|(key, velocity, [engine, recording, take])| PresenceCell {
        key,
        velocity,
        engine,
        recording,
        take,
    })
    .collect();
    Ok(PresenceBoard { cells })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f64 = 48_000.0;

    fn tone(hz: &[(f64, f64)], seconds: f64) -> Vec<f32> {
        (0..(seconds * SR) as usize)
            .map(|n| {
                let t = n as f64 / SR;
                hz.iter()
                    .map(|&(f, a)| a * (2.0 * std::f64::consts::PI * f * t).sin())
                    .sum::<f64>() as f32
            })
            .collect()
    }

    #[test]
    fn the_strike_share_is_the_energy_above_the_split() {
        // Equal amplitudes at 1 kHz and 8 kHz: half the energy is above 4 kHz.
        let r = read(&[tone(&[(1_000.0, 0.5), (8_000.0, 0.5)], 0.6)], SR, 72);
        assert!((r.strike_hf_db - db(0.5)).abs() < 0.1, "{r:?}");
        // Nothing above the split reads as a very small share, not as zero. The
        // tone swells in, because one that starts at once does so with a click
        // (-49 dB of it above 4 kHz), and the strike is what the share reads.
        let mut swell = tone(&[(1_000.0, 0.5)], 0.6);
        for (i, v) in swell.iter_mut().take((0.010 * SR) as usize).enumerate() {
            *v *= (std::f64::consts::FRAC_PI_2 * i as f64 / (0.010 * SR)).sin().powi(2) as f32;
        }
        let r = read(&[&swell[..]], SR, 72);
        assert!(r.strike_hf_db < -60.0, "{r:?}");
    }

    #[test]
    fn a_spaced_pair_is_read_per_channel_and_not_on_its_fold_down() {
        // 1 kHz in antiphase on the two channels, 6 kHz in phase at the same
        // amplitude: each loudspeaker carries half its energy above 4 kHz,
        // while the fold-down cancels the 1 kHz and reads all of it there.
        let left = tone(&[(1_000.0, 0.5), (6_000.0, 0.5)], 0.6);
        let right = tone(&[(1_000.0, -0.5), (6_000.0, 0.5)], 0.6);
        let pair = read(&[&left[..], &right[..]], SR, 72);
        assert!((pair.strike_hf_db - db(0.5)).abs() < 0.1, "{pair:?}");
        let fold: Vec<f32> = left
            .iter()
            .zip(&right)
            .map(|(l, r)| 0.5 * (l + r))
            .collect();
        assert!(read(&[fold], SR, 72).strike_hf_db > -0.5);
        // The level is the mean of the channels' energies: the pair reads the
        // energy of either channel, the fold-down half of it.
        let one = read(&[&left[..]], SR, 72);
        assert!(
            (pair.level_db - one.level_db).abs() < 1e-6,
            "{pair:?} {one:?}"
        );
        let upper = read_upper(&[&left[..], &right[..]], SR, 72);
        assert!((upper.share_db[1][0] - db(0.5)).abs() < 0.5, "{upper:?}");
    }

    #[test]
    fn the_body_share_is_the_band_under_the_note() {
        // 100 Hz at a tenth of the amplitude of 500 Hz: -20 dB of the energy.
        let r = read(&[tone(&[(100.0, 0.05), (500.0, 0.5)], 0.6)], SR, 72);
        assert!((r.body_db - (db(0.01) - db(1.01))).abs() < 0.1, "{r:?}");
    }

    #[test]
    fn a_window_past_the_clip_or_a_silent_one_is_not_read() {
        // 0.3 s: the strike window is there, the level and body windows are not.
        let r = read(&[tone(&[(1_000.0, 0.5), (8_000.0, 0.5)], 0.3)], SR, 72);
        assert!(r.strike_hf_db.is_finite() && r.level_db.is_nan() && r.body_db.is_nan());
        let r = read(&[vec![0.0; (0.6 * SR) as usize]], SR, 72);
        assert!(r.level_db.is_nan() && r.strike_hf_db.is_nan() && r.body_db.is_nan());
    }

    #[test]
    fn a_silent_render_drops_out_of_the_board_without_a_panic() {
        let heard = read(&[tone(&[(1_000.0, 0.5), (8_000.0, 0.1)], 0.6)], SR, 72);
        let silent = read(&[vec![0.0; (0.6 * SR) as usize]], SR, 72);
        let cell = |key, engine| Cell {
            key,
            velocity: 60,
            engine,
            recording: heard,
            take: heard,
        };
        let board = Board::new(vec![cell(72, heard), cell(74, silent), cell(76, heard)]);
        assert_eq!(board.offset_db, vec![(60, 0.0)]);
        assert!(!board.reads(&board.cells[1], Statistic::Level));
        // The mean and the floor are both over the two cells that read.
        assert_eq!(
            board.mean(Register::Treble, None, Statistic::Level),
            Some(0.0)
        );
        assert_eq!(board.floor(Register::Treble, Statistic::Level), Some(0.0));
    }

    #[test]
    fn the_body_band_never_holds_the_notes_own_fundamental() {
        // E3 (164.8 Hz): the band stops a third of an octave under it, so the
        // fundamental is not counted and 100 Hz is.
        let (lo, hi) = body_band(52).expect("E3 has a band under it");
        assert!(lo == BODY_BAND.0 && (hi - 164.81 * 2f64.powf(-1.0 / 3.0)).abs() < 0.1);
        let r = read(&[tone(&[(164.81, 0.5)], 0.6)], SR, 52);
        assert!(r.body_db < -40.0, "{r:?}");
        let r = read(&[tone(&[(100.0, 0.05), (164.81, 0.5)], 0.6)], SR, 52);
        assert!((r.body_db - (db(0.01) - db(1.01))).abs() < 0.1, "{r:?}");
        // From E4 up the whole 50-250 Hz band is under the note; at C4 it
        // stops at 208 Hz.
        assert_eq!(body_band(64), Some(BODY_BAND));
        assert!((body_band(60).unwrap().1 - 207.6).abs() < 0.1);
        // In the low bass there is no band under the note, and the cell is
        // not read rather than read as something.
        assert_eq!(body_band(33), None);
        assert!(read(&[tone(&[(55.0, 0.5)], 0.6)], SR, 33).body_db.is_nan());
    }

    /// The strike share counts the strike: 6 kHz at a fifth of the note's
    /// amplitude for the first 10 ms reads as its energy's share of the window.
    #[test]
    fn the_strike_share_counts_the_first_ten_milliseconds() {
        let x: Vec<f32> = (0..(0.6 * SR) as usize)
            .map(|i| {
                let t = i as f64 / SR;
                let sine = |hz: f64| (2.0 * std::f64::consts::PI * hz * t).sin();
                (0.5 * sine(500.0) + if t < 0.010 { 0.1 * sine(6_000.0) } else { 0.0 }) as f32
            })
            .collect();
        let r = read(&[&x[..]], SR, 71);
        // The window's 50 ms less what its fade-out takes.
        let burst = db(0.04 * 0.010 / 0.047);
        assert!((r.strike_hf_db - burst).abs() < 0.5, "{r:?} against {burst:.1}");
    }

    #[test]
    fn the_level_is_scale_equivariant_and_the_shares_are_scale_invariant() {
        let x = tone(&[(220.0, 0.3), (5_000.0, 0.05), (120.0, 0.02)], 0.6);
        let y: Vec<f32> = x.iter().map(|v| v * 0.5).collect();
        let (a, b) = (read(&[&x[..]], SR, 60), read(&[&y[..]], SR, 60));
        assert!((a.level_db - b.level_db - db(4.0)).abs() < 1e-6);
        assert!((a.strike_hf_db - b.strike_hf_db).abs() < 1e-9);
        assert!((a.body_db - b.body_db).abs() < 1e-9);
    }

    fn cell(key: u8, velocity: u8, e: (f64, f64, f64), r: (f64, f64, f64)) -> Cell {
        let reading = |(level_db, strike_hf_db, body_db)| Reading {
            level_db,
            strike_hf_db,
            body_db,
        };
        Cell {
            key,
            velocity,
            engine: reading(e),
            recording: reading(r),
            take: reading((r.0 - 1.0, r.1 + 0.4, r.2 - 0.4)),
        }
    }

    #[test]
    fn the_common_offset_is_nobodys_error_and_a_tilt_is() {
        // The engine is 15 dB hotter everywhere, plus a bass deficit of 5 dB.
        let mut cells = Vec::new();
        for key in [36u8, 60, 61, 62, 84, 85] {
            let tilt = if key < 48 { -5.0 } else { 0.0 };
            cells.push(cell(
                key,
                60,
                (-10.0 + tilt, -20.0, -30.0),
                (-25.0, -20.0, -30.0),
            ));
        }
        let board = Board::new(cells);
        assert!((board.offset_db[0].1 - 15.0).abs() < 1e-9);
        assert!((board.mean(Register::Bass, None, Statistic::Level).unwrap() + 5.0).abs() < 1e-9);
        assert!(
            board
                .mean(Register::Tenor, None, Statistic::Level)
                .unwrap()
                .abs()
                < 1e-9
        );
        // The take's own offset is removed the same way, so its floor is the
        // take's scatter and not the next layer's loudness.
        assert!((board.take_offset_db[0].1 + 1.0).abs() < 1e-9);
        assert!(board.floor(Register::Tenor, Statistic::Level).unwrap() < 1e-9);
    }

    #[test]
    fn a_register_past_its_bar_fails_and_one_inside_passes() {
        let mut cells = Vec::new();
        for key in [60u8, 62, 64, 84, 86, 88] {
            let hf = if key < 72 { -14.0 } else { -20.0 + 0.5 };
            cells.push(cell(key, 45, (-20.0, hf, -30.0), (-20.0, -20.0, -30.0)));
        }
        let board = Board::new(cells);
        let v = board.verdicts();
        let find = |s, r| {
            *v.iter()
                .find(|x| x.statistic == s && x.register == r)
                .unwrap()
        };
        // Floor 0.4 -> bar max(0.5, 1.0) = 1.0.
        let tenor = find(Statistic::StrikeHf, Register::Tenor);
        assert!(
            (tenor.bar - MIN_BAR_DB).abs() < 1e-9 && !tenor.pass,
            "{tenor:?}"
        );
        assert!(find(Statistic::StrikeHf, Register::Treble).pass);
    }

    fn upper_cell(key: u8, recorded: bool, e: f64, r: f64, t: f64) -> UpperCell {
        let reading = |x: f64| UpperReading {
            share_db: [[x; 3]; 3],
        };
        UpperCell {
            key,
            velocity: 90,
            recorded,
            engine: reading(e),
            recording: reading(r),
            take: reading(t),
        }
    }

    #[test]
    fn the_upper_shares_are_read_per_band_and_per_window_from_the_onset() {
        // 1 kHz throughout, 5 kHz at a tenth of its amplitude for the first
        // 30 ms only, after 0.1 s of silence the onset search must skip.
        let mut x = vec![0.0f32; (0.1 * SR) as usize];
        let n = (0.6 * SR) as usize;
        x.extend((0..n).map(|i| {
            let t = i as f64 / SR;
            let hf = if t < 0.03 {
                0.05 * (2.0 * std::f64::consts::PI * 5_000.0 * t).sin()
            } else {
                0.0
            };
            (0.5 * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin() + hf) as f32
        }));
        let r = read_upper(&[&x[..]], SR, 72);
        // 4-8 kHz in 0-30 ms: -20 dB of the window, within the Hann's taper.
        assert!((r.share_db[1][0] - db(0.01 / 1.01)).abs() < 1.0, "{r:?}");
        // Nothing there after 30 ms, and nothing in 2-4 kHz at any time.
        assert!(
            r.share_db[1][2] < -60.0 && r.share_db[0][0] < -40.0,
            "{r:?}"
        );
    }

    #[test]
    fn the_upper_board_means_by_provenance_and_judges_against_the_take() {
        let board = UpperBoard {
            cells: vec![
                upper_cell(72, true, -20.0, -20.0, -21.0),
                upper_cell(73, false, -10.0, -20.0, -19.0),
                upper_cell(74, false, -14.0, -20.0, -21.0),
            ],
        };
        let at = |keys| board.mean(Register::Treble, None, keys, 1, 0).unwrap();
        assert!((at(Keys::Recorded) - 0.0).abs() < 1e-12);
        assert!((at(Keys::Unsampled) - 8.0).abs() < 1e-12);
        assert!((at(Keys::All) - 16.0 / 3.0).abs() < 1e-12);
        assert!((board.floor(Register::Treble, None, 1, 0).unwrap() - 1.0).abs() < 1e-12);
        let v = board.verdicts();
        // Tenor has no cells and is not judged; the treble's four cells fail.
        assert_eq!(v.len(), 4);
        assert!(v
            .iter()
            .all(|v| v.register == Register::Treble && !v.pass && (v.bar - 1.25).abs() < 1e-12));
        assert!(board.mean(Register::Tenor, None, Keys::All, 1, 0).is_none());
    }

    #[test]
    fn an_upper_verdict_that_did_not_read_every_cell_does_not_pass() {
        // The recorded key is on its recording; the unsampled one rendered
        // nothing. The mean over what was read is 0 dB, inside any bar, and the
        // verdict must still not pass.
        let mut silent = upper_cell(73, false, f64::NEG_INFINITY, -20.0, -19.0);
        silent.engine.share_db = [[f64::NAN; 3]; 3];
        let board = UpperBoard {
            cells: vec![upper_cell(72, true, -20.0, -20.0, -21.0), silent],
        };
        let v = board.verdicts();
        assert_eq!(v.len(), 4);
        for v in &v {
            assert!(v.value.abs() < 1e-12 && v.value.abs() <= v.bar);
            assert_eq!((v.read, v.cells), (1, 2));
            assert!(!v.pass);
        }
        // A register that read nothing at all still gets its verdicts, failing.
        let mut dark = upper_cell(73, false, -10.0, -20.0, -19.0);
        dark.engine.share_db = [[f64::NAN; 3]; 3];
        let v = UpperBoard { cells: vec![dark] }.verdicts();
        assert_eq!(v.len(), 4);
        assert!(v.iter().all(|v| !v.pass && v.read == 0 && v.cells == 1));
    }

    #[test]
    fn a_presence_verdict_whose_engine_left_a_cell_unread_does_not_pass() {
        // Two tenor cells the recording and its layer both read. The engine
        // reads the first on the recording and nothing in the second: the
        // mean over what it read is 0 dB, inside any bar, and the gate must
        // still not pass.
        let reading = |v: f64| PresenceReading {
            value_db: [v; PRESENCE_COLUMNS],
            level_db: [-10.0; PRESENCE_COLUMNS],
        };
        let cell = |key: u8, engine: f64| PresenceCell {
            key,
            velocity: 80,
            engine: reading(engine),
            recording: reading(-20.0),
            take: reading(-21.0),
        };
        let both = PresenceBoard {
            cells: vec![cell(60, -20.0), cell(62, -20.0)],
        };
        let one = PresenceBoard {
            cells: vec![cell(60, -20.0), cell(62, f64::NAN)],
        };
        for v in both.verdicts() {
            assert_eq!((v.read, v.cells), (2, 2));
            assert!(v.pass, "{v:?}");
        }
        for v in one.verdicts() {
            assert!(v.value.abs() < 1e-12 && v.value <= v.bar);
            assert_eq!((v.read, v.cells), (1, 2));
            assert!(!v.pass, "{v:?}");
        }
    }
}
