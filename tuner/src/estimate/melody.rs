//! The listener's test, made permanent: is any one note of a melody textured
//! unlike the rest of the line?
//!
//! This module exists because of the complaint that opened `DECISIONS.md` 284.
//! A listener played the Ode to Joy excerpt and heard **one note** — C4 — as
//! textured differently from the notes either side of it. The diagnosis was the
//! opposite of the complaint: C4 was the only key in the phrase carrying a
//! *measured* `notes.partial_gains` row and *measured* `notes.false_beat`
//! splits, and D4/E4/F4/G4 carried none at all. The seam was the defect and the
//! fitted note was the correct one.
//!
//! Item 284 closed that seam and item 288 measured it — but every statistic it
//! was measured with is a **compass** statistic: 88 keys struck alone at one
//! velocity, scored against their own neighbours. None of them is the thing the
//! listener actually did, which was to play a tune and hear one note of it stick
//! out. So the milestone's own trigger had no standing gate, and this is it.
//!
//! # What is rendered
//!
//! [`soprano`] is the melody line of [`realism::excerpt`] **alone**: the same
//! thirty notes at the same onsets and the same velocity, with the harmony and
//! the sustain pedal taken away. Both are built from
//! [`realism::ODE_MELODY`], so the gate cannot end up testing a line the
//! scoreboard does not play. The pedal goes because a pedalled line rings every
//! note into the next one, and a per-note measurement then reads the phrase
//! rather than the note; the harmony goes for the same reason and one more —
//! keys 36-55 would put their own texture into the window.
//!
//! # The numbers, per note
//!
//! Measured identically on the engine's render and on the recordings', over the
//! same window of the same note, which is what lets the two lines be quoted
//! against each other.
//!
//! | metric | definition | what the milestone put into it |
//! |---|---|---|
//! | `roughness` | [`Series::irregularity`] over the note's own partials, dB | the drawn `notes.partial_gains` row — a jagged series is a *table* by construction, `COMPASS.md`'s own argument |
//! | `wobble` | median over partials of the RMS of that partial's dB envelope about its own straight-line decay | the drawn `notes.false_beat` splits — a split makes one partial's envelope oscillate where nothing else in the engine can |
//! | `hf` | 2-6 kHz share of the note's total power, dB | brilliance, at absolute frequency (`DECISIONS.md` 292), because texture that changed a note's colour would be heard as one note being brighter |
//! | `strike` | attack tonality of the first 30 ms, dB — how loud the mechanism is against the note (`DECISIONS.md` 340-341) | a **balance**, scored against the recording rather than against the line's own trend |
//! | `channel` | [`pair_over_mono_db`]: `10 log10((E_L + E_R) / 2 E_M)` over the note's window | **the only column here that is not a mono fold-down** (`DECISIONS.md` 392-394) — what the two loudspeakers put in the room against what this note's own mono sum says they do |
//! | `balance` | [`fundamental_balance_db`]: `10 log10(E_L / E_R)` at the note's **own `f0`**, heterodyned | *which* loudspeaker the note's fundamental comes out of, and by how much (`DECISIONS.md` 446) |
//! | `splitting` | [`image_split_db`]: that same image position at `f0`, **minus** the energy-weighted mean of it over the note's own partials 2-4 | whether the note arrives from **one** place in the image or comes apart across it (`DECISIONS.md` 451) |
//!
//! `channel` exists because the other four cannot exist without it. All four
//! are computed on `(L+R)/2`, as is every other board in this repository, and
//! so is every number the factory closes on — which means a stereo stage can
//! make one note of a melody **four decibels louder in the room than its
//! neighbours** and leave all of them unmoved. That is not hypothetical: the
//! virtual microphone pair's mode-controlled lobe read +6.42 dB at C4 against
//! +2.41 at F4, a listener picked C4 out of this very line three milestones
//! running, and 696 tests were green throughout.
//!
//! `balance` exists because `channel` cannot see the defect of `DECISIONS.md`
//! 446 either, and for a reason of exactly the same shape. `channel` is a
//! **sum**, `(E_L + E_R) / 2 E_M`: it is invariant under swapping the two
//! loudspeakers, so a stage that puts every fundamental of a tune seven
//! decibels into the *left* channel — against a recording that leans one and a
//! half decibels *right* — moves it by nothing at all. Two capsules over a real
//! soundboard do hear a note at two levels and the recording's own number is not
//! zero; what makes it a defect is that the engine's is not the recording's, and
//! `10 log10(E_L / E_R)` at the note's own fundamental is the statistic the
//! session measured it with. It is `channel`'s missing half — where the energy
//! is, not how much of it there is — read in the band a listener attributes a
//! pitch from.
//!
//! `splitting` exists because `balance` cannot see the *other* half of the same
//! session's complaint, and the reason is one register wide. `balance` reads one
//! frequency per note — the fundamental — and asks which loudspeaker it comes
//! from. A stage that is a **band** does not move a note; it moves the part of
//! a note that lies inside its edges. `[voicing.mics.modal]` spanned
//! 174.3-456.5 Hz on the instrument item 422 shipped, which contains every
//! fundamental of the Ode line (261.6 to 392.0 Hz) and **none** of those notes'
//! second partials (523 Hz and up) — so every note of the tune had its pitch
//! panned one way and its own colour left where it was, and the ear was handed
//! a note arriving from two places at once, with zero cents of tuning error
//! anywhere — the complaint that opened `DECISIONS.md` 451, whose C4 half was
//! later traced to item 453's mono-domain pair; the split is real at every note
//! of the tune and largest at F4 and G4, and the preset's `f0` table was
//! verified consistent to 0.3 cents at the seam while this column was made.
//!
//! Both columns are needed and neither is the other. A stage that panned a
//! whole note — fundamental and overtones together — would move `balance` and
//! leave `splitting` at zero; a stage that panned the fundamental left and the
//! overtones right by the same amount would leave `balance` near zero and take
//! `splitting` to twice the lean. The shipped instrument is the first of those
//! at the ladder's ends and the second across the tune.
//!
//! `wobble` is not [`motion::Motion::beat_depth_db`], which `COMPASS.md` uses,
//! and it cannot be: `motion.rs` measures over 0.3-3.0 s and a melody gives one
//! note 0.4 s before the next strike. It is the same physical quantity read in
//! the window a *tune* leaves, which is the window the complaint was made in.
//!
//! # Two windows
//!
//! Since `DECISIONS.md` 330 each of the three is measured twice: over
//! [`NOTE_WINDOW_S`], the prompt sound, and over [`TAIL_WINDOW_S`], what is left
//! of the note afterwards. The tail columns exist because the first regression
//! this gate failed to catch was a *decay* one — C4's `partial_sigma_scale` row
//! against drawn neighbours, and specifically its cells **under 2 kHz**, which
//! `estimate::tail`'s correction curve holds at one and which therefore existed
//! at the recorded keys and at none of the others until `DECISIONS.md` 335 —
//! and a window that closes at 0.40 s cannot see a decay. They are measured on [`slow_line`] — the melody's own pitches at its
//! own velocity, played slowly and legato — because at the melody's tempo the
//! late window of a note contains three later strikes, two of which on this
//! tune are that note's own third and fifth harmonics. [`TAIL_BEAT_S`] carries
//! the measurement that settles it.
//!
//! # The score, and which reference notes are allowed into it
//!
//! Five distinct pitches (C4, D4, E4, F4, G4). What is gated is the listener's
//! own act: they played the melody on the engine and heard one note that did
//! not belong. So the first gate is the largest departure of any note from the
//! **engine line's own** register trend. The engine renders all five from its
//! own tables, so all five are its own work and all five are scored.
//!
//! The bar it is held against is not. `DECISIONS.md` 328: the library records
//! one key every minor third, and in this line **only C4 is a recording**. D4
//! and E4 are both the D#4 take resampled a semitone down and up; F4 and G4 are
//! both the F#4 take. The reference line is therefore four clones and one note,
//! and how far its notes scatter about their own trend is a fact about a
//! resampler. Bars measured off it are not the piano's — they are far too
//! small, because two transpositions of one recording agree with each other far
//! better than two notes of a piano do.
//!
//! So every bar here is rebuilt from a **recorded-key population**: [`ladder`]
//! plays the recorded keys of the melody's own register as a line, at the same
//! tempo, the same velocity and through the same window, and the bar is
//!
//! * how far *those* notes go from *their* trend — a real instrument's
//!   note-to-note scatter in this register — held against
//! * the **per-take scatter**, `|reference − neighbouring velocity layer|` at
//!   the same recorded key, which is the same device `REALISM.md`'s noise floor
//!   is, generalised from a phrase distance to a per-note metric: below it, two
//!   recordings of one key disagree by that much and nothing can be concluded.
//!
//! The larger of the two, times [`ALLOWANCE`].
//!
//! Both terms are read at the **same order statistic** the gate's own number
//! is — the median of the largest of five draws, not the largest of nine — so
//! the comparison is between instruments and not between sample sizes. See
//! [`worst_of_n`], which on the column that matters takes the bar from 8.44 dB
//! to 5.32 and is the difference between passing C4 and failing it.
//!
//! Reported beside it, and **not** gated, is the **seam**: `error = engine −
//! reference` and its departure from the register's median error. Item 297
//! could not set a bar for it because the melody holds exactly one key whose
//! reference is that key; on the recorded-key ladder every note is that key, so
//! half of that objection is answered, and the other half is not — the engine's
//! absolute distance from the piano moves by several dB across a register for
//! reasons no per-note floor covers. It carries its own floor
//! ([`Column::seam_floor`]: the same statistic with the neighbouring velocity
//! layer standing in for the engine) so a reader can see how far above it the
//! number is. What the line itself contributes is the one number it honestly
//! can: C4's own error, reported as [`Column::line_error`]. Its other four
//! notes are marked `transposed — unscored`, rendered and listened to and never
//! scored.

use crate::audio::{Audio, Signal};
use crate::estimate::brilliance::{band, FULL, HF1};
use crate::realism::{self, Phrase, RecordedKeys};
use crate::sampler::{SamplerEvent, TimedEvent};
use crate::series::Series;
use crate::stft::{Stft, StftConfig};

/// The window one note is measured over, seconds from its own onset.
///
/// Starts past the hammer's noise and the attack transient, and ends before the
/// key is released — the melody's quarter notes are held 0.45 s, so 0.40 s is
/// entirely inside the sounding note and none of it is a damper falling.
pub const NOTE_WINDOW_S: (f64, f64) = (0.03, 0.40);

/// The **late** window, seconds from the same onset: what is left of the note
/// after the prompt sound has gone.
///
/// `DECISIONS.md` 330. Everything above measures the first 0.40 s of a note,
/// which is where a `partial_gains` row lives and where a hammer's colour is
/// decided. It is not where a *decay* lives. The C4 the listener called "quite
/// off the rest" of the M8 melody carries a fitted `partial_sigma_scale` row
/// 41 partials deep while D4/E4/F4/G4 carry drawn ones (`notes.synthesized_decay`
/// names all four), and a row that only changes how fast a partial dies changes
/// nothing a 0.03-0.40 s window can see. The gate windowed the attack and the
/// seam lived in the tail, which is exactly how a regression walks past a gate
/// nobody widened.
pub const TAIL_WINDOW_S: (f64, f64) = (0.5, 2.0);

/// Notes shorter than this are not measured at all.
///
/// The line has two half-beat passing notes (0.20 s of held key). Measuring
/// them over a shorter window than everything else would put a different
/// frequency resolution into the same column; leaving them out costs nothing,
/// because both of their pitches sound five more times in the line at full
/// length.
pub const MIN_NOTE_S: f64 = 0.42;

/// Partials `wobble` is taken over.
///
/// The splits `notes.false_beat` writes live on k1-k8 (`DECISIONS.md` 285), and
/// by k6 a melody note's partial is far enough down that its envelope is mostly
/// the note's neighbours; six is where both of those stop being true.
pub const WOBBLE_PARTIALS: usize = 6;

/// Milliseconds trimmed from each end of a partial's envelope before its
/// residual is taken: the heterodyne's boxcar is still filling at the start and
/// running out at the end, and neither is the note moving.
pub const WOBBLE_TRIM_MS: usize = 20;

/// The band `hf` reads, and the band the whole note's power is measured over.
pub const HF_BAND: (f64, f64) = HF1;

/// FFT the `hf` band powers are summed over. 2048 at 48 kHz is 23.4 Hz per bin
/// and 43 ms per frame — fine enough to place a band edge, short enough that
/// several frames fit inside [`NOTE_WINDOW_S`].
pub const HF_WINDOW: usize = 2048;

/// Where a note's own strike is looked for, seconds either side of the onset
/// the phrase gives it.
///
/// Not a nicety: the sampler plays each recording from its own start, and every
/// recording begins with however much silence there was between the engineer's
/// trigger and the hammer. That offset is a property of one *sample file*, so in
/// a phrase it differs from note to note — and a per-note window that ignored it
/// would measure one key 40 ms into its decay and the next one 10 ms before its
/// attack. The engine's own offset is zero and it is searched anyway, because a
/// gate whose two sides are windowed by different rules is not comparing them.
///
/// The window is anchored to the **grid** — the time the line itself gives this
/// note — and never to a time found on the other side, so the two sides are
/// searched independently and by one rule. It reaches 50 ms back (a strike is
/// never early, but the detector's own convention can report a span that begins
/// before it) and 120 ms forward, which covers the whole distribution of
/// per-file lead-ins `DECISIONS.md` 338 measured. **Not 150 ms forward**, which
/// was tried: the extra 30 ms is past the last lead-in there is, and it is
/// where the engine's E4 at 11.2 s hands the search a louder rise than its own
/// hammer (`forensics/src/bin/onset_choice.rs`, item 452).
pub const ONSET_SEARCH_S: (f64, f64) = (-0.05, 0.12);

/// The block length of the envelope [`note_onset`] searches, in milliseconds.
///
/// Two, not one. One millisecond is 0.26 of a period at C4 and 0.19 at D#3, so
/// a 1 ms RMS is the waveform rather than its envelope; three is enough to blur
/// the attack and biases every note 8-11 ms early. Graded against the hammer
/// itself over both sides of the melody render, two is the only length whose
/// worst miss is inside one block (item 452).
pub const ONSET_BLOCK_MS: f64 = 2.0;

/// The high-pass the onset envelope is taken through, Hz — 24 dB/octave, two
/// Butterworth sections (see [`realism::strike_near_banded`]).
///
/// The hammer is the only broadband event on the line and a sounding note's
/// tail has almost nothing here, so this band contains the attack and none of
/// the low-frequency ripple the shipped detector was maximising. It sits inside
/// [`HF_BAND`] on purpose: that band is already where this module draws the
/// line between a note's pitch and its noise.
///
/// **3 kHz and two sections is the one cell of the sweep that is clean
/// everywhere**, and the sweep is the reason it is not 2 kHz (item 452,
/// `forensics/src/bin/onset_choice.rs`). Graded against the hammer over both of
/// this board's lines and both of their sides — 84 note-sides — 3 kHz x2 places
/// every one of them inside 8 ms at every block length from 1 to 3 ms and at
/// both forward windows. 2 kHz misses one note at *some* order at every one of
/// those settings: at one section the engine's D4 by +14 ms with 1 ms blocks,
/// at two the engine's E4 at 0.70 s by +116 with 2 ms blocks, at three the
/// engine's D4 by −11 with 3 ms. A choice that is only right at its own
/// coordinates is not a choice, it is a coincidence.
pub const ONSET_BAND_HZ: f64 = 3000.0;

/// Seconds of the soprano line. The last note is three beats and starts at beat
/// 30, so the line is over at 16.7 s.
pub const SOPRANO_S: f64 = 17.5;

/// Seconds between strikes on the line the tail is read off, and how long each
/// of its notes is held.
///
/// The tail cannot be read at the melody's own tempo and this is not a
/// preference, it is arithmetic. At 0.5 s a beat, the window 0.5-2.0 s after a
/// note's strike contains three later strikes; two of them, on this tune, are
/// the note's own third and fifth harmonics (G4 is C4's third partial to within
/// a hertz, E4 sits under its fifth), so a metric that reads C4's partial
/// levels in that window is reading G4 and E4. Measured: on the line played at
/// tempo with the pedal held, the five pitches' tail `hf` spans 2.7 dB where
/// the same five keys struck alone span 15, because the number is the *chord*
/// and not the note.
///
/// So the tail is read off the same tune played slowly and legato — the line's
/// own pitches, at the line's own velocity, in the order the tune introduces
/// them, each held long enough to have a tail and struck after the one before
/// it has been let go. No pedal: a pedal would put the previous notes back.
pub const TAIL_BEAT_S: f64 = 2.5;
/// How long a note of the slow line is held: past [`TAIL_WINDOW_S`], so no
/// damper is inside the window.
pub const TAIL_HOLD_S: f64 = 2.2;
/// How many times the slow line goes through the melody's pitches. Two, so
/// [`per_key`]'s median has something to be a median of.
pub const TAIL_PASSES: usize = 2;

/// How far either side of the line's own span the recorded-key population that
/// sets the bars is drawn from, in semitones.
///
/// The line spans C4-G4, seven semitones, and holds exactly **one** recorded
/// key. A bar has to be measured off more than one note, so it is measured off
/// the register: nine semitones each way reaches D#3 to D#5, which on a library
/// that samples every minor third is nine takes. Wider would start comparing
/// the melody's register against the bass's, and every one of these three
/// metrics has a register trend.
pub const LADDER_REACH: u8 = 9;

/// How much of the measured bar a note is allowed to stand out by.
///
/// One, plus a quarter, because the bar is itself a measurement off five notes
/// and a gate that tripped whenever a measurement landed a hair over its own
/// noise floor would be a coin flip rather than a gate. It is not a tolerance
/// on the defect and nothing here is near it: on the shipped preset the six
/// columns read 0.64, 0.32, 0.51, 0.26, 0.80 and **0.71** of their bars, and on
/// the instrument of `DECISIONS.md` 331 — the same preset with the drawn rows'
/// sub-2 kHz cells put back to one — the tail `hf` column alone read **1.02**
/// (items 298, 336).
pub const ALLOWANCE: f64 = 1.25;

/// How many columns this board carries. Every per-metric table below is this
/// long and [`NoteTexture::values`] returns this many numbers.
pub const METRIC_COUNT: usize = 11;

/// Names in the order [`NoteTexture::values`] returns them.
pub const METRICS: [&str; METRIC_COUNT] = [
    "roughness",
    "wobble",
    "hf",
    "strike",
    "channel",
    "balance",
    "splitting",
    "comb",
    "cue",
    "loudness",
    "gradient",
];

/// Which of [`METRICS`] is a **balance**: scored against the recording's own
/// value at the same note, over the recorded ladder, in the head window only.
///
/// `DECISIONS.md` 341, 394, 446. The first three ask *does one note of the line
/// stand out from the rest*, which is the listener's complaint of item 284 and
/// needs no recording of the note to answer. `strike` asks *is the mechanism as
/// loud against the note as the piano's is*, `channel` asks *do the two
/// loudspeakers play this note as the piano's two channels do*, and `balance`
/// asks *does the note's own fundamental come out of the loudspeaker the
/// piano's comes out of* — all three are comparisons with a recording and only
/// mean anything at a key the library recorded, so all three are scored on the
/// recorded ladder and not on the line, and their bar is built out of two takes
/// of one recorded key rather than out of the scatter of the register.
///
/// `splitting` is the fourth, and it is scored on the **line** rather than on
/// the ladder — see [`METRIC_ON_LINE`], which is what `DECISIONS.md` 448(d)
/// asked a successor for. `comb` and `cue` are the fifth and sixth and are
/// scored there too, and neither takes its **verdict** on a median at all
/// (`METRIC_IS_SLOPE`, `METRIC_IS_SWING`, `METRIC_IS_BOUND`,
/// `METRIC_IS_AGREEMENT`): a median over five notes is exactly the statistic a
/// *ramp* across those five notes cancels out of, which is what item 459 is
/// about. They are marked here because they are still comparisons with a
/// recording — the engine's overtone image is scored against the recording's
/// own and never against nought — and because that is what makes the reference
/// and layer rows be measured at all.
pub const METRIC_IS_BALANCE: [bool; METRIC_COUNT] = [
    false, false, false, true, true, true, true, true, true, true, true,
];

/// Which of [`METRICS`] takes its **balance** over the line's own five pitches
/// instead of over the recorded ladder.
///
/// `DECISIONS.md` 448(d) is the request and item 451 is the answer: *"what a
/// successor needs is a statistic scored on the tune's own register rather than
/// on the whole recorded ladder"*. Every other balance here obeys item 328 —
/// only a key the library recorded may be scored, because a transposed
/// reference note's inharmonicity, decay and brightness are a neighbour's run
/// through a resampler, and scoring the engine against them measures the
/// resampler.
///
/// **For an image ratio that argument inverts, exactly, and it is arithmetic
/// rather than a concession.** Resampling multiplies every frequency of a take
/// by one factor and touches neither channel's amplitude, so the transposed
/// note's `E_L/E_R` at its own `k`-th partial **is** the take's `E_L/E_R` at
/// the take's own `k`-th partial — the same number, not an approximation of
/// one. A split between the fundamental's image and the overtones' is a
/// difference of two such ratios, so it transposes exactly too. Item 446
/// already leans on this for the clone floor; here it is what makes the line
/// itself scoreable, and it is why this is the one column of the board whose
/// balance is a median over C4-G4.
///
/// Why it has to be: the defect is a **band**, and which notes it splits is
/// decided by where their partials fall against that band's two edges. Over the
/// recorded ladder D#3 has its fundamental *below* the band and its second
/// partial inside it — so it splits the other way — while C5 and D#5 are clear
/// of the band altogether and split by nothing. A median over the ladder mixes
/// three regimes and reports the smallest. The melodic register is **one**
/// regime: every fundamental inside the band, every overtone above it, which is
/// the session's own finding and the reason a listener hears the whole tune
/// come apart rather than one note of it.
///
/// **`comb` and `cue` are here for the same arithmetic, and `cue`'s case has a
/// stated size rather than an exactness** (`DECISIONS.md` 459). `comb` is an
/// image ratio at the note's own partials, so the argument above is verbatim: a
/// transposed take's `E_L/E_R` at its `k`-th partial *is* the donor take's at
/// the donor's `k`-th partial. `cue` is an interchannel **time**, and time is
/// the one thing a resampler does move: it maps `t → t/ρ` and `f → ρf`, so the
/// interchannel *phase* at a partial transposes exactly and the delay that
/// phase implies transposes as `1/ρ`. The library samples every minor third, so
/// no reference note is more than 1.5 semitones from its donor and `ρ` is
/// inside `[0.917, 1.091]` — the reference ITD at a transposed note is the
/// donor's within **+9.1 / −8.4 %**, which on the largest value this
/// recording's line carries is tens of microseconds and is well inside the
/// take-to-take floor the bars are built on. That is a bound, not an
/// approximation of unknown size, and it is why the column is scored on the
/// tune at all.
pub const METRIC_ON_LINE: [bool; METRIC_COUNT] = [
    false, false, false, false, false, false, true, true, true, false, false,
];

/// Which of [`METRICS`] is additionally gated on the **line's own spread**: how
/// far the engine's worst note stands from the engine line's own register
/// trend, against how far the recorded keys of that register stand from theirs.
///
/// `balance` is the one metric that carries both verdicts, and `DECISIONS.md`
/// 446 is why: the finding it was written for has two halves that are two
/// different defects. A **uniform** lean — every fundamental of the tune seven
/// decibels into the left channel where the recording leans one and a half
/// right — is a wrong instrument and only a recorded key can convict it, which
/// is the balance half. **Note-to-note jumps** — +10 dB at one pitch and −2 at
/// the next — are what the listener actually reports as "wobbly", they are a
/// property of the engine's own line that needs no recording of any note to
/// see, and a median over nine keys cannot see them at all. A column that
/// carried only the first would pass an instrument whose lean averaged to zero
/// by alternating sides, and one that carried only the second would pass the
/// uniform lean that is measured today.
///
/// `splitting` carries both halves for the same two reasons, read one register
/// lower: the balance half convicts a whole line pulled apart the same way (the
/// engine splits every note of the tune where the recording splits none of
/// them) and the spread half convicts a line pulled apart *unevenly*, which is
/// what a band edge landing between two pitches of the tune does and what item
/// 448's four green frontier points bought their median with.
///
/// **`comb` is deliberately not here and that is the whole of item 459's first
/// lesson.** A residual about the line's own Theil-Sen trend is blind to the
/// trend, and the defect `comb` was written for *is* a trend: an overtone image
/// that walks 24 dB from the bottom of the tune to the top has small residuals
/// and a ruinous slope. It takes [`METRIC_IS_SLOPE`] and [`METRIC_IS_SWING`]
/// instead, which are the two halves of "the line's slope and swing against the
/// recording's own".
pub const METRIC_IS_SPREAD: [bool; METRIC_COUNT] = [
    true, true, true, false, false, true, true, false, false, false, false,
];

/// Which of [`METRICS`] is scored against a **neutral image** — flat, centred,
/// the same at every pitch — instead of against the image the recording has.
///
/// **`DECISIONS.md` 466, and it is a re-bar of three columns' target and of
/// nothing else: every bar stays where it was measured and every falsification
/// stays red on the instrument it was built from.** The three are `balance`
/// (the fundamental's place), `splitting` (the fundamental's place against its
/// own overtones') and `comb` (the overtones' place across the tune, whose
/// [`METRIC_IS_SLOPE`] half takes the neutral target and whose
/// [`METRIC_IS_SWING`] half already had one).
///
/// The reason is item 417 and it has been in `CONTEXT.md`'s unscored-dimensions
/// list since. The recording's own image is **not a piano's**: its C4 puts the
/// fundamental 16.86 dB into the right capsule against −1.0 at its neighbours
/// and carries −949 µs of interchannel time with it, its ladder median leans
/// −5.73 dB, and the whole of that is one session's microphone stand — the
/// capsule-placement asymmetry item 417 measured, named, and accepted as
/// *unscored* rather than modelled. A column whose target is that image asks
/// this engine to reproduce a mic-placement accident, and the two things it can
/// answer with are a lean nothing in the schema can build (the feasible set
/// reaches −2.0 dB against the −5.73 asked) or a band edge parked between two
/// notes of the tune (item 448's four green frontier points, which take D4 to
/// +23 dB). Both were measured and both were refused.
///
/// So the target moves to the one image a listener has no complaint about and
/// an instrument can actually hold: **flat with pitch, cues in agreement,
/// neither loudspeaker favoured.** What does *not* move is the bar: it is still
/// the recording's own take-to-take repeatability of the same statistic, or the
/// register's own scatter, whichever is larger, times [`ALLOWANCE`] — measured
/// off the library exactly as before, because the question "how well can this
/// be resolved" is answered by the recording whatever the target is.
///
/// **What this is not**: it is not a widened bar (every bar is unchanged), it is
/// not a target the engine already meets (on the instrument that ships all three
/// columns stay red under it), and it does not make the recording's own image
/// unmeasured — `Column::balance` against the reference is still computed,
/// still printed on every line of the report, and still what
/// `the_recordings_own_line_passes_the_balance_column` reads.
pub const METRIC_IS_NEUTRAL: [bool; METRIC_COUNT] = [
    false, false, false, false, false, true, true, true, false, false, true,
];

/// What `DECISIONS.md` 340's refit moved `[noise.strike]` by, kept here so that
/// the instrument the `strike` column fails on can be built from the shipped
/// preset without a hand-edited file — `melody --before-noise` and
/// `tests/melody.rs`'s falsification are the same two numbers.
///
/// Added to every anchor: the level the event carried before the refit is the
/// shipped one plus this.
pub const STRIKE_REFIT_LEVEL_DB: f32 = 7.292_264;
/// And the velocity law it carried before it.
pub const STRIKE_VELOCITY_DB_BEFORE: f32 = 24.401_855;

/// The index of `strike` in [`METRICS`].
pub const STRIKE_METRIC: usize = 3;

/// The index of `channel` in [`METRICS`].
pub const CHANNEL_METRIC: usize = 4;

/// The index of `balance` in [`METRICS`].
pub const BALANCE_METRIC: usize = 5;

/// The index of `splitting` in [`METRICS`].
pub const SPLITTING_METRIC: usize = 6;

/// The index of `comb` in [`METRICS`].
pub const COMB_METRIC: usize = 7;

/// The index of `cue` in [`METRICS`].
pub const CUE_METRIC: usize = 8;

/// The index of `loudness` in [`METRICS`].
pub const LOUDNESS_METRIC: usize = 9;

/// The index of `gradient` in [`METRICS`].
pub const GRADIENT_METRIC: usize = 10;

/// Which of [`METRICS`] takes its verdict on the **seam** — how far the
/// engine's distance from one recorded key departs from the register's median
/// distance — rather than on that median itself.
///
/// **This is the column the four unscored-dimension failures of `CONTEXT.md`
/// have in common, written as a rule.** Every column of this board already
/// carries a [`Column::seam`] and a [`Column::seam_floor`], and until
/// `DECISIONS.md` 456 not one of them was gated on either: the board's balance
/// verdict is a **median** over the recorded keys, which is exactly the
/// statistic a per-key error cancels out of. `loudness` is the column where
/// that is not a detail but the whole defect. A key's absolute level against the
/// recording of the same key contains a large common offset — the engine's
/// master gain against the library's mastering, ~15 dB, which is nobody's error
/// — plus a per-key part, which is the piano's own voicing plus the engine's
/// own mistakes. The median is the first; the seam is the second; and
/// `DECISIONS.md` 272 decided to write neither, so the only surface that could
/// have flagged C4 was the compass, whose `z` divides the per-key part by the
/// 3.34 dB rms of key-to-key scatter that same decision accepted.
///
/// The bar is [`Column::seam_floor`] — the same statistic with the *neighbouring
/// velocity layer* standing in for the engine, which is two takes of one piano
/// and therefore the smallest per-key level difference this library can resolve
/// — times [`ALLOWANCE`]. It is not a bar anyone chose.
pub const METRIC_IS_SEAM: [bool; METRIC_COUNT] = [
    false, false, false, false, false, false, false, false, false, true, false,
];

/// Which of [`METRICS`] takes a verdict on the **slope of the line** —
/// `DECISIONS.md` 459, and it is `comb`'s.
///
/// The statistic is `|slope(engine) − slope(recording)|` in dB per semitone,
/// each slope being the Theil-Sen line through that side's own five pitches, on
/// the same material and at the same partials. It is the one verdict on this
/// board that is a function of *pitch* rather than of a note: a stage that
/// walks a note's overtone image steadily across the loudspeakers as the melody
/// rises leaves every median, every seam and every residual about its own trend
/// exactly where it found them, and moves this by the whole of itself.
///
/// The bar is the recording's own slope plus how much that slope moves between
/// **two takes of the same recording**, times [`ALLOWANCE`]. Both terms are
/// necessary: a bar of the take floor alone would ask the engine to reproduce a
/// tilt the piano itself does not hold to, and a bar of the recording's own
/// slope alone would go to nothing wherever the recording happened to be flat.
pub const METRIC_IS_SLOPE: [bool; METRIC_COUNT] = [
    false, false, false, false, false, false, false, true, false, false, false,
];

/// Which of [`METRICS`] takes a verdict on the **swing of the line**: the
/// engine's own largest-minus-smallest over the five pitches, against the
/// recording's own.
///
/// The slope's companion and not a duplicate of it (`DECISIONS.md` 459). A
/// slope of nothing bought by alternating +12 and −12 dB from note to note is
/// an image no listener would call still, and the slope verdict passes it; a
/// large slope with no swing is arithmetically impossible over five notes, so
/// the pair brackets the defect from both sides. Neither is a residual about a
/// trend, which is what [`METRIC_IS_SPREAD`] already is and what cannot see a
/// ramp at all.
pub const METRIC_IS_SWING: [bool; METRIC_COUNT] = [
    false, false, false, false, false, false, false, true, false, false, false,
];

/// Which of [`METRICS`] takes a verdict on a **physical bound**: the largest
/// magnitude the engine's line reaches, against what a head can produce and
/// against the recording's own largest.
///
/// `DECISIONS.md` 459, and it is `cue`'s. An interchannel time difference is
/// the one number on this board that has an answer from outside the recording:
/// a head is about 0.18 m across, so no source anywhere in a room produces more
/// than about [`HEAD_ITD_US`] microseconds of it, and a pair that hands the ear
/// more than that is not placing a source at the edge of the image — it is
/// handing the ear an interval it has no place for.
///
/// **The bar is that bound, per note, and `DECISIONS.md` 469 is where it stopped
/// being anything else.** Item 460 wrote it as `max(660, the recording's own
/// worst note) × 1.25`, on the argument that the recording is a pair of real
/// capsules and if *it* exceeds the head bound the engine may too. On this
/// library that argument imports one number: the recording's C4 carries −949 µs,
/// it is the same note whose fundamental sits 16.86 dB into the right capsule,
/// and item 417 already decided that note's image is a microphone stand rather
/// than a piano. Carrying it made the bar **1186 µs** and let 950 µs at two more
/// notes pass a gate whose entire content is *no source in a room hands the ears
/// this much*. Item 460 carried that as its own caveat — "a successor tightening
/// the bound should bar each note against the recording's own note rather than
/// the line's worst" — and under a neutral target the answer is simpler than
/// what it asked for: **every note, against 660 µs, with nothing else in it.**
/// No [`ALLOWANCE`] either: 660 is not measured off this library and has no
/// measurement noise to allow for. Because the bar is now a constant per note
/// rather than a statistic of the line, the largest `|value|` over the scored
/// notes *is* the per-note test.
pub const METRIC_IS_BOUND: [bool; METRIC_COUNT] = [
    false, false, false, false, false, false, false, false, true, false, false,
];

/// Which of [`METRICS`] takes a verdict on **agreement with the level cue**:
/// how much less the engine's two localisation cues agree with each other over
/// the line than the recording's do.
///
/// `DECISIONS.md` 459, and it is `cue`'s second half. A listener places a
/// source from two cues at once — which loudspeaker it is louder in
/// ([`BALANCE_METRIC`]) and which one it arrives at first (this one) — and what
/// a spaced pair with a filter in it can do that no real pair does is make the
/// two disagree: the level says left, the time says right, at the same note, and
/// the image comes apart in a way neither cue alone reports. The statistic is
/// `corr(ILD, ITD)` over the line's pitches and the verdict is the recording's
/// minus the engine's — one-sided, because an engine whose two cues agree
/// *better* than the recording's is not the defect.
///
/// **The verdict is `corr > 0`, and `DECISIONS.md` 469 is why it is not "as
/// well as the recording's".** Item 460's statistic was `reference_corr −
/// engine_corr` against the larger of that correlation's take-to-take movement
/// and its own sampling standard error over five points, `(1 − r²)/√(n − 1)`,
/// times [`ALLOWANCE`] — 0.193 on this library. Both terms are still computed
/// and printed ([`Column::agreement`], [`Column::agreement_bar`]) and neither is
/// the gate any more, because under a neutral target the statistic degenerates:
/// a neutral image has **no level cue to correlate with**. Over five notes
/// inside 0.7 dB of ILD and 173 µs of ITD the correlation is a correlation of
/// two noise vectors, its sampling error is about 0.5 against a bar of 0.193,
/// and — worse — it is monotone in the very gradient `comb` asks to have
/// removed (+0.635 at the shipped pan law, +0.414 with a line source, +0.066
/// with the pair moved out to 0.50 m). Scoring it would be scoring the engine's
/// rounding and charging `comb` for the privilege.
///
/// What survives is the half a listener can be handed wrongly at all: the louder
/// side and the earlier side must not be **opposite** sides. That is one-sided,
/// it has no bar on how positive, and it is asserted only where there is a level
/// cue to disagree with — [`Column::ild_swing`] over
/// [`Column::ild_floor`], the swing of the line's own `balance` against how far
/// the recording's own swing moves between two takes. Below that floor the half
/// is printed and not gated, which is the honest reading of a line whose notes
/// are all in the middle.
pub const METRIC_IS_AGREEMENT: [bool; METRIC_COUNT] = [
    false, false, false, false, false, false, false, false, true, false, false,
];

/// Which of [`METRICS`] takes a verdict on the **gradient**: the slope of the
/// note's own image position against **key**, over the recorded ladder.
///
/// **`DECISIONS.md` 485, and it is the owner's own statistic.** Shown a width
/// ladder rendered from the neutral base, the owner named the effect and sized
/// it: *"It should be 0.3 or less for sure. This effect shouldn't be dominating
/// at all."* The effect is the pan law read through a spaced pair — a key's
/// position along the string band becomes an interchannel level difference, so
/// the bass comes out of the left loudspeaker and the treble out of the right,
/// steadily, all the way up the compass. Nothing on this board read it.
///
/// **Why nothing read it, in the shape `CONTEXT.md`'s standing rule keeps
/// taking.** `balance` is a median magnitude over the recorded ladder, and a
/// *ramp* about the ladder's own centre has median zero — the same arithmetic
/// item 459 wrote `comb`'s slope for, one register lower and at the
/// fundamental rather than at the overtones. `comb`'s slope *is* a slope, and
/// it is taken over the **tune**: five semitones, which at the recording's own
/// gradient is 1.4 dB and inside every bar on the board. `cue` is a time and
/// `channel` is a sum. So the one statistic that reads what the owner heard is
/// a slope in key over the **compass**, and this is it: `comb` and `balance`
/// read the tune, this reads the ladder.
///
/// The statistic is the Theil-Sen slope of [`NoteTexture::lean_db`] — the
/// note's whole broadband `10 log10(E_L / E_R)` — against that key's MIDI
/// number, in dB per semitone, over the nine keys of the recorded ladder (D#3
/// to D#5, two octaves). Pairwise-median for the reason [`theil_sen`] is used
/// everywhere on this board: one key sitting on a nodal line must not tilt the
/// line through the other eight. Its target is **zero**, with the rest of the
/// image columns ([`METRIC_IS_NEUTRAL`], item 466): a neutral image does not
/// walk across the loudspeakers as the pitch rises.
///
/// **It is broadband and not at the fundamental, and that is a measurement
/// rather than a preference.** The obvious reading — the same slope of
/// `balance`, which is this ratio at the note's own `f0` — was built first and
/// refused: it is not monotone in `width`, because at one frequency the ratio
/// is a function of the interchannel *phase* the path difference put there and
/// of whatever band-shaped mechanism the preset carries at that pitch. See
/// [`NoteTexture::lean_db`] for the six-point ladder that refused it. A gate on
/// a mechanism has to be monotone in that mechanism, and this one is.
///
/// **The bar is the recording's own gradient plus how far that gradient moves
/// between two takes of it**, times [`ALLOWANCE`] — the two-term form
/// [`METRIC_IS_SLOPE`] already uses and for its reasons verbatim: a bar of the
/// take floor alone would ask the engine to be flatter than the instrument the
/// target was read off, and a bar of the recording's own gradient alone would
/// go to nothing wherever the recording happened to be level.
///
/// **And the owner's number is a schema rail rather than a bar**
/// ([`piano_emulator::soundboard::MIC_WIDTH`]): `width > 0.3` is a preset
/// `Preset::validate` refuses, so no fit can propose one and no hand-edit can
/// install one. A bar says *this instrument is too far off*; a rail says *that
/// instrument is not one this repository builds*, which is what a verdict from
/// the owner about how loud a mechanism may be actually is.
pub const METRIC_IS_GRADIENT: [bool; METRIC_COUNT] = [
    false, false, false, false, false, false, false, false, false, false, true,
];

/// The largest interchannel time difference a head can produce, in microseconds
/// — the outside answer [`METRIC_IS_BOUND`] holds `cue` against.
///
/// A head is about 0.18 m across and diffraction round it makes the path
/// difference at the far ear rather more than the straight chord: the standard
/// figure for a source at the side is `(r/c)(θ + sin θ)` with `r = 0.0875 m`,
/// which at `θ = π/2` is 660 µs. Every account of lateralisation this
/// repository could cite puts the usable range inside it, and nothing about the
/// piano is in the number — it is the one bar on this board that is not
/// measured off the library.
pub const HEAD_ITD_US: f64 = 660.0;

/// **The `[voicing.mics.modal]` band `DECISIONS.md` 418 shipped and 446
/// convicted**, as `(lo_hz, hi_hz, lift)` — kept here so that the instrument
/// the `balance` column fails on can be built from whatever preset ships
/// without a hand-edited file, exactly as [`STRIKE_REFIT_LEVEL_DB`] is kept for
/// `strike`.
///
/// Its two edges bracket every fundamental of the Ode line (261.6 to 392.0 Hz)
/// and that is the whole of the defect: `L = m(1 + B)` and `R = m(1 − B)`, so
/// wherever `Re B > 0` the band is not a widener but a **pan**, and over this
/// span it pans the tune's fundamentals into the left loudspeaker.
pub const M17_MODAL_BAND: (f32, f32, f32) = (174.264_39, 456.491_46, 0.99);

/// **The `voicing.mics.width` the measured preset carried from `DECISIONS.md`
/// 418 to 484**, kept here for the reason [`M17_MODAL_BAND`] and
/// [`STRIKE_REFIT_LEVEL_DB`] are: so that the instrument the `gradient` column
/// fails on can be built from whatever preset ships, without a hand-edited
/// file.
///
/// It is above `soundboard::MIC_WIDTH`'s ceiling since item 485, so an
/// instrument built from it is one `Preset::validate` **refuses** — which is
/// the other half of what
/// `the_gradient_gate_fails_on_the_width_that_shipped` asserts.
pub const WIDTH_BEFORE_D485: f32 = 1.631_911_9;

/// **The `voicing.polarization_pan_spread` the measured preset carried from
/// `DECISIONS.md` 279 to 486**, kept for [`WIDTH_BEFORE_D485`]'s reason: item
/// 487 retired it, so the instrument item 467's falsification convicts has to
/// be built by putting it *back*.
///
/// Unlike the width it is still a legal value — the mechanism is not railed
/// away, only unused by the preset that ships — so the falsification's
/// instrument passes `Preset::validate`.
pub const SPREAD_BEFORE_D487: f32 = 0.4;

// ---------------------------------------------------------------------------
// The line
// ---------------------------------------------------------------------------

/// One note of the line: which key, when it is struck, and how long it is held.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineNote {
    pub key: u8,
    pub onset_s: f64,
    pub held_s: f64,
}

impl LineNote {
    /// Whether this note is long enough to measure ([`MIN_NOTE_S`]).
    pub fn measurable(&self) -> bool {
        self.held_s >= MIN_NOTE_S
    }
}

/// The melody line of [`realism::excerpt`], on its own: no harmony, no pedal.
pub fn soprano() -> Phrase {
    Phrase {
        name: "ode_soprano",
        description: "the Ode to Joy melody line of `excerpt`, alone and unpedalled",
        duration_s: SOPRANO_S,
        events: line_events(&line_notes()),
    }
}

/// The line the tail is read off: the melody's own pitches, at the melody's own
/// velocity, in the order the tune introduces them, played slowly and legato.
///
/// [`soprano`] is the tune at tempo and it is the right material for everything
/// measured over [`NOTE_WINDOW_S`]. It is also why the gate could not see the
/// C4 the listener heard, and it fails in two ways at once: with the dampers
/// working the melody's 0.45 s notes are *over* before [`TAIL_WINDOW_S`] opens,
/// and with the pedal held instead they are not over but they are not alone
/// either. See [`TAIL_BEAT_S`] for the measurement that settles it.
pub fn slow_line() -> Phrase {
    let notes = slow_line_notes();
    Phrase {
        name: "ode_pitches_slow",
        description: "the melody's own pitches at its own velocity, slowly and legato",
        duration_s: line_duration(&notes),
        events: line_events(&notes),
    }
}

/// The notes [`slow_line`] plays: the line's distinct pitches, ordered by where
/// the tune first sounds them, [`TAIL_PASSES`] times through.
pub fn slow_line_notes() -> Vec<LineNote> {
    let mut order: Vec<u8> = Vec::new();
    for note in line_notes() {
        if note.measurable() && !order.contains(&note.key) {
            order.push(note.key);
        }
    }
    spaced(&order.repeat(TAIL_PASSES), TAIL_BEAT_S, TAIL_HOLD_S)
}

/// The recorded keys of the melody's register, played as a line in the same
/// material the window they set the bar for is measured in.
///
/// This is the population every bar in this module is now measured off
/// (`DECISIONS.md` 328-329). The line's own five pitches cannot set one: four
/// of them are the *same two recordings* resampled — D4 and E4 are both the
/// D#4 take, F4 and G4 are both the F#4 take — so the reference line is four
/// clones and one note, and its scatter about its own trend is a property of a
/// resampler rather than of a piano. Nine takes of nine different keys, played
/// in the same music and measured through the same window, are what a real
/// instrument's note-to-note scatter looks like.
///
/// At the melody's tempo it goes up and back down, so that every key is
/// measured in two different contexts — the same reason [`per_key`] takes a
/// median over a pitch's occurrences. Slowly, every note is alone and there is
/// no context to average over, so it goes up once.
pub fn ladder(keys: &[u8], window: Window) -> Phrase {
    let notes = ladder_notes(keys, window);
    Phrase {
        name: match window {
            Window::Head => "recorded_ladder",
            Window::Tail => "recorded_ladder_slow",
        },
        description: "the recorded keys of the melody's register, played as a line",
        duration_s: line_duration(&notes),
        events: line_events(&notes),
    }
}

/// The notes [`ladder`] plays, in time order.
pub fn ladder_notes(keys: &[u8], window: Window) -> Vec<LineNote> {
    let mut ascending: Vec<u8> = keys.to_vec();
    ascending.dedup();
    match window {
        Window::Head => {
            let order: Vec<u8> = ascending
                .iter()
                .copied()
                .chain(ascending.iter().rev().skip(1).copied())
                .collect();
            spaced(&order, realism::ODE_BEAT, realism::ODE_BEAT - 0.05)
        }
        Window::Tail => spaced(&ascending, TAIL_BEAT_S, TAIL_HOLD_S),
    }
}

/// The line one column of the gate is measured on.
pub fn line_for(window: Window) -> Phrase {
    match window {
        Window::Head => soprano(),
        Window::Tail => slow_line(),
    }
}

/// The notes of [`line_for`], which is what [`measure_line`] windows.
pub fn line_notes_for(window: Window) -> Vec<LineNote> {
    match window {
        Window::Head => line_notes(),
        Window::Tail => slow_line_notes(),
    }
}

fn spaced(keys: &[u8], beat_s: f64, held_s: f64) -> Vec<LineNote> {
    keys.iter()
        .enumerate()
        .map(|(i, &key)| LineNote {
            key,
            onset_s: realism::ODE_START + i as f64 * beat_s,
            held_s,
        })
        .collect()
}

fn line_duration(notes: &[LineNote]) -> f64 {
    notes
        .last()
        .map_or(0.0, |n| n.onset_s + n.held_s.max(TAIL_WINDOW_S.1))
        + 0.5
}

/// The recorded keys [`ladder`] is played on, for a library and a line.
pub fn ladder_keys(recorded: &RecordedKeys, line: &[u8]) -> Vec<u8> {
    let lo = line.iter().copied().min().unwrap_or(60).saturating_sub(LADDER_REACH);
    let hi = line.iter().copied().max().unwrap_or(60).saturating_add(LADDER_REACH);
    recorded.in_range(lo, hi)
}

/// Note-ons and note-offs, and nothing else: no pedal on any line here.
///
/// The tail line does without one for the same reason `soprano` does. A pedal
/// would put every note that has already sounded back into the window the next
/// note's tail is read in, which is the contamination [`TAIL_BEAT_S`] exists to
/// avoid; holding the key instead keeps the damper off this note's own strings
/// and nothing else's.
fn line_events(notes: &[LineNote]) -> Vec<TimedEvent> {
    let mut events = Vec::with_capacity(2 * notes.len());
    for note in notes {
        events.push(TimedEvent::new(
            note.onset_s,
            SamplerEvent::NoteOn {
                key: note.key,
                vel: realism::ODE_MELODY_VEL,
            },
        ));
        events.push(TimedEvent::new(
            note.onset_s + note.held_s,
            SamplerEvent::NoteOff {
                key: note.key,
                vel: 64,
            },
        ));
    }
    events
}

/// The line's notes in time order, with the same onsets and lengths
/// [`realism::excerpt`] gives them.
pub fn line_notes() -> Vec<LineNote> {
    realism::ODE_MELODY
        .iter()
        .map(|&(at, key, len)| LineNote {
            key,
            onset_s: realism::ODE_START + at * realism::ODE_BEAT,
            held_s: (len * realism::ODE_BEAT - 0.05).max(0.08),
        })
        .collect()
}

/// The distinct pitches of the line, ascending.
pub fn line_keys() -> Vec<u8> {
    let mut keys: Vec<u8> = line_notes()
        .iter()
        .filter(|n| n.measurable())
        .map(|n| n.key)
        .collect();
    keys.sort_unstable();
    keys.dedup();
    keys
}

// ---------------------------------------------------------------------------
// The numbers, per note
// ---------------------------------------------------------------------------

/// What one note of the line sounds like, in the three ways this gate reads.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NoteTexture {
    pub key: u8,
    pub onset_s: f64,
    /// Mean absolute step between adjacent partial levels, dB.
    pub roughness_db: f64,
    /// Median over partials of the RMS deviation of that partial's dB envelope
    /// from its own straight line, dB.
    pub wobble_db: f64,
    /// 2-6 kHz share of the note's total power, dB.
    pub hf_db: f64,
    /// The note's **noise-to-tone ratio**: the attack tonality of the first
    /// [`realism::ATTACK_WINDOW_S`] from its own strike
    /// ([`crate::estimate::attack::noise_to_tone_db`]), in dB. Large is a line
    /// spectrum, zero is a continuum, so a hammer that is too loud against its
    /// own note reads *low*.
    ///
    /// Read from the strike itself and not from the window the other three use:
    /// [`NOTE_WINDOW_S`] starts at 0.03 s precisely because that is "past the
    /// hammer's noise", so the one span the three texture metrics deliberately
    /// exclude is the only span this one is about. It is therefore the same
    /// number in both windows and only the head column is scored — a tail has
    /// no strike in it.
    pub strike_db: f64,
    /// **What the two loudspeakers do with this note, against what its own mono
    /// sum does**: `10 log10((E_L + E_R) / 2 E_M)` over the note's window,
    /// where `E_M` is the energy of `(L+R)/2`.
    ///
    /// `DECISIONS.md` 392-394. Zero for any signal whose two channels are its
    /// mono sum scaled — a pan-potted note reads 0.00 at every key — and the
    /// recording's own is not zero, because two capsules over a real
    /// soundboard hear a note at two levels. It is the **loudness** column the
    /// other four do not have: `roughness`, `wobble` and `hf` are shapes and
    /// `strike` is a ratio, all four are computed on the mono fold-down, and
    /// "that note stands out" is a statement about level in the room. On the
    /// instrument this column was written for it read **+6.42 dB at C4 against
    /// +2.41 at F4** where the recording's own five pitches sit inside a
    /// decibel of each other.
    pub channel_db: f64,
    /// **Which loudspeaker this note's own fundamental comes out of**:
    /// `10 log10(E_L / E_R)` at the note's `f0`, heterodyned
    /// ([`fundamental_balance_db`]). Positive is a left lean.
    ///
    /// `DECISIONS.md` 446. Zero for a centred pan-pot note and *not* zero for
    /// the recording, whose two capsules stood where they stood. It is the half
    /// of the pair's behaviour [`NoteTexture::channel_db`] is blind to by
    /// construction: `E_L + E_R` is symmetric under swapping the two channels,
    /// so a stage that moves a whole melody into one loudspeaker moves that
    /// column by nothing at all.
    pub balance_db: f64,
    /// **How far this note's fundamental sits from its own overtones in the
    /// stereo image**: [`NoteTexture::balance_db`] minus the energy-weighted
    /// mean of the same reading over partials 2-4 ([`image_split_db`]).
    ///
    /// `DECISIONS.md` 451. Zero means the whole note arrives from one place;
    /// large means the pitch comes from one loudspeaker and the colour from the
    /// other, which is what a band that contains a note's fundamental and none
    /// of its overtones does to every note of a tune at once. The recording's
    /// own value is not zero — a spaced pair over a real soundboard puts a
    /// note's partials at slightly different places, because they radiate from
    /// different parts of the plate — so this is a **balance** against the
    /// recording's number and never against nought.
    pub split_db: f64,
    /// **How loud this note is**: the A-weighted energy of the note, the mean
    /// over its **channels** (`DECISIONS.md` 671), in dB — in the head from its
    /// own strike to the end of [`NOTE_WINDOW_S`], the attack counted
    /// ([`Taper::Onset`]); in the tail over the tail's own window.
    ///
    /// `DECISIONS.md` 456, and it is the column `CONTEXT.md`'s standing warning
    /// predicts: every other column here is a *shape* (`roughness`, `wobble`,
    /// `hf`), a *ratio* (`strike`, `channel`, `splitting`) or a *position*
    /// (`balance`), and not one of them is a function of how loud the note is.
    /// A note eight decibels under the piano's own at the same key moves none of
    /// them.
    ///
    /// A-weighted, because that is what makes a level comparable *across* keys
    /// at all: 261.6 Hz and 392.0 Hz are 2.3 dB apart on that curve before
    /// anything about the piano is considered, so an unweighted column would
    /// read the tune's own melodic shape as a defect. Per channel, where the
    /// level stage solves a per-key gain (`DECISIONS.md` 571, 671): the fold-down
    /// of a spaced pair loses partials that both channels carry.
    ///
    /// Its verdict is on the **seam** and not on the median: see
    /// [`METRIC_IS_SEAM`].
    pub loudness_db: f64,
    /// **Where the note's own overtones sit in the stereo image**: the
    /// energy-weighted mean of `10 log10(E_L / E_R)` over partials 2-4
    /// ([`overtone_image_db`]), in dB. Positive is a left lean.
    ///
    /// `DECISIONS.md` 459, and it is the term [`NoteTexture::split_db`]
    /// **subtracts**. That is the whole reason it had to be written: `splitting`
    /// is `balance_db − comb_db` exactly, so a pair that moved a note's
    /// fundamental and its overtones the same way — which is what the pair
    /// *geometry* does, because a comb is a function of frequency and both
    /// readings move with it — cancels out of `splitting` completely, and
    /// `balance` reads only the fundamental. The board scored the difference of
    /// two positions and one of the two positions, and this is the other one.
    ///
    /// Partials 2-4 for [`SPLIT_PARTIALS`]' own reasons, which is also what
    /// makes the two columns readings of one thing: over the Ode line they span
    /// 523 to 1568 Hz, which is above every band `[voicing.mics.modal]` may be
    /// declared in and inside the octave where a spaced pair's first
    /// interference null falls.
    pub comb_db: f64,
    /// **When the note's own fundamental arrives at each loudspeaker**: the
    /// interchannel time difference the pair implies at `f0`, in microseconds,
    /// read off the interchannel phase of the same heterodyne
    /// [`NoteTexture::balance_db`] reads a level with ([`fundamental_itd_us`]).
    /// Positive means the **left** channel leads.
    ///
    /// `DECISIONS.md` 459. Every other column of every board in this repository
    /// is a function of two magnitudes; this is the first that is a function of
    /// an interchannel *phase*, and it is the other half of where a listener
    /// puts a note. A pan-pot reads exactly 0.00 at every key — its two channels
    /// are one signal scaled — and a real spaced pair does not, which is why it
    /// is scored against the recording's own values and against physics
    /// ([`HEAD_ITD_US`]) rather than against nought.
    pub cue_us: f64,
    /// **Which loudspeaker the *note* comes out of**: `10 log10(E_L / E_R)`
    /// over the note's whole window, broadband, in dB. Positive is a left lean.
    ///
    /// `DECISIONS.md` 485, and it is the eleventh reading on this board because
    /// it is the one the owner's complaint is about. [`NoteTexture::balance_db`]
    /// is this ratio at **one frequency** — the note's own fundamental — and
    /// that frequency is where every band-shaped mechanism in the tree lives:
    /// on the instrument that ships, `[voicing.mics.modal]`'s 174.3-456.5 Hz
    /// brackets six of the nine recorded ladder keys' fundamentals and none of
    /// the other three's, so the ladder's `balance` is a scramble whose
    /// key-slope moves **±0.2 dB per semitone with nothing but the band's comb
    /// phase** and is not monotone in `width` at all (measured: −0.161, −0.184,
    /// −0.286, −0.112, −0.075, −0.083 at widths 1.632 down to 0.1). A statistic
    /// that is not monotone in the mechanism it is meant to bound is not a gate
    /// on that mechanism, whatever it is a good measurement of.
    ///
    /// Broadband it is monotone by construction and the arithmetic says why.
    /// `L = mid + side` and `R = mid − side` with `side` scaled by `width`, so
    /// at any one frequency the ratio depends on the interchannel *phase* the
    /// path difference put there — a comb — while summed over a note's whole
    /// spectrum the comb averages and what is left is the pan law: the key's
    /// own position along the string band, times `width`. That is the effect
    /// the owner named and the one `width` scales.
    ///
    /// It is not [`NoteTexture::channel_db`] read another way: `channel` is
    /// `E_L + E_R` against the mono fold-down, symmetric under swapping the two
    /// loudspeakers, and it cannot see a lean at all — which is
    /// `DECISIONS.md` 446's finding, one register wider.
    pub lean_db: f64,
}

impl NoteTexture {
    pub fn values(&self) -> [f64; METRIC_COUNT] {
        [
            self.roughness_db,
            self.wobble_db,
            self.hf_db,
            self.strike_db,
            self.channel_db,
            self.balance_db,
            self.split_db,
            self.comb_db,
            self.cue_us,
            self.loudness_db,
            self.lean_db,
        ]
    }
}

/// Which part of a note a column reads.
///
/// The same metrics, the same code, two windows. [`Window::Head`] is the
/// prompt sound — where a `partial_gains` row and a hammer's colour live.
/// [`Window::Tail`] is what is left of the note afterwards, which is where a
/// `partial_sigma_scale` row lives and where the C4 of `DECISIONS.md` 330 was
/// hiding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    Head,
    Tail,
}

impl Window {
    pub fn span_s(self) -> (f64, f64) {
        match self {
            Window::Head => NOTE_WINDOW_S,
            Window::Tail => TAIL_WINDOW_S,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Window::Head => "head",
            Window::Tail => "tail",
        }
    }

}

/// Measures every measurable note of the line off one rendered signal.
///
/// `partial_hz` gives each note's partial frequencies — the same table for both
/// signals, taken from the preset, exactly as `compass` does it: the
/// recording is measured at the frequencies the model says the note has, so a
/// difference between the two columns is never a difference in where they
/// looked.
pub fn measure_line(
    audio: &Audio,
    sample_rate: f64,
    notes: &[LineNote],
    partial_hz: &dyn Fn(u8) -> Vec<f64>,
    window: Window,
) -> Vec<NoteTexture> {
    let mono = audio.fold_down();
    let stereo = (audio.channel_count() >= 2)
        .then(|| (&audio.channels[0], &audio.channels[1]));
    let (from_s, to_s) = window.span_s();
    let stft = Stft::new(StftConfig::new(HF_WINDOW, HF_WINDOW / 4, HF_WINDOW).expect("valid"))
        .expect("valid");
    notes
        .iter()
        .filter(|n| n.measurable())
        .map(|note| {
            let strike = note_onset(&mono, sample_rate, note.onset_s);
            let lo = ((strike + from_s) * sample_rate) as usize;
            let hi = (((strike + to_s) * sample_rate) as usize).min(mono.len());
            let (lo, hi) = (lo.min(hi), hi);
            let slice = &mono[lo..hi];
            let hz = partial_hz(note.key);
            let series = Series::measure(slice, &hz, sample_rate);
            NoteTexture {
                key: note.key,
                onset_s: strike,
                roughness_db: series.irregularity(),
                wobble_db: wobble(slice, sample_rate, &hz, &series),
                hf_db: hf_share_db(&stft, slice, sample_rate),
                strike_db: crate::estimate::attack::noise_to_tone_db(&mono, strike, sample_rate),
                channel_db: match stereo {
                    // A signal with one channel *is* its own mono sum, so the
                    // column is zero rather than absent: it is the same
                    // statement a pan-pot makes.
                    None => 0.0,
                    Some((left, right)) => pair_over_mono_db(
                        &left[lo.min(left.len())..hi.min(left.len())],
                        &right[lo.min(right.len())..hi.min(right.len())],
                        slice,
                    ),
                },
                balance_db: match (stereo, hz.first()) {
                    // Same convention as `channel`: one channel is its own
                    // pair, and a pair that is one signal twice leans nowhere.
                    (None, _) | (_, None) => 0.0,
                    (Some((left, right)), Some(&f0)) => fundamental_balance_db(
                        &left[lo.min(left.len())..hi.min(left.len())],
                        &right[lo.min(right.len())..hi.min(right.len())],
                        f0,
                        sample_rate,
                    ),
                },
                // Per channel, as the level stage reads a key: the fold-down of
                // the recorded C5 is 7 dB under its two channels.
                loudness_db: {
                    let (from, taper) = match window {
                        // From the strike and not from `from_s`: the other head
                        // metrics start past the hammer on purpose, and how loud a
                        // note is is mostly its attack.
                        Window::Head => {
                            (((strike * sample_rate) as usize).min(hi), Taper::Onset)
                        }
                        Window::Tail => (lo, Taper::Sustain),
                    };
                    let cut: Vec<&[f32]> = audio
                        .channels
                        .iter()
                        .map(|c| &c[from.min(c.len())..hi.min(c.len())])
                        .collect();
                    a_weighted_channels_db(&cut, sample_rate, taper)
                },
                split_db: match stereo {
                    // A mono signal puts every partial in the same place, which
                    // is the same statement the two columns above make.
                    None => 0.0,
                    Some((left, right)) => image_split_db(
                        &left[lo.min(left.len())..hi.min(left.len())],
                        &right[lo.min(right.len())..hi.min(right.len())],
                        &hz,
                        sample_rate,
                    ),
                },
                comb_db: match stereo {
                    None => 0.0,
                    Some((left, right)) => overtone_image_db(
                        &left[lo.min(left.len())..hi.min(left.len())],
                        &right[lo.min(right.len())..hi.min(right.len())],
                        &hz,
                        sample_rate,
                    ),
                },
                lean_db: match stereo {
                    // One channel is its own pair and leans nowhere, which is
                    // the convention every other stereo reading here takes.
                    None => 0.0,
                    Some((left, right)) => broadband_lean_db(
                        &left[lo.min(left.len())..hi.min(left.len())],
                        &right[lo.min(right.len())..hi.min(right.len())],
                    ),
                },
                cue_us: match (stereo, hz.first()) {
                    // One channel is its own pair, and a pair that is one
                    // signal twice arrives at both loudspeakers at once — the
                    // same convention `channel` and `balance` take.
                    (None, _) | (_, None) => 0.0,
                    (Some((left, right)), Some(&f0)) => fundamental_itd_us(
                        &left[lo.min(left.len())..hi.min(left.len())],
                        &right[lo.min(right.len())..hi.min(right.len())],
                        f0,
                        sample_rate,
                    ),
                },
            }
        })
        .collect()
}

/// How a span is tapered before its spectrum is read.
///
/// A Hann window weights power by `sin^4(pi t / T)`, so over a note's first
/// 450 ms it counts the energy at 20 ms at −34 dB and at 50 ms at −19: a span
/// that starts **at the strike** and is read through one is read without its
/// attack, which in the treble is most of the note.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taper {
    /// For a span that starts at the strike: flat, with a raised-cosine fade
    /// over its last [`ONSET_FADE`]. No fade-in, because the signal's own onset
    /// is not an edge the window made; the fade-out is what keeps cutting a
    /// sounding note off from putting its low partials' leakage in the treble.
    ///
    /// Flat because that is how a level is integrated: ITU-R BS.1770's
    /// momentary loudness is the mean square of a rectangular 400 ms block. It
    /// is also what the ear's own time constant agrees with: over the recorded
    /// keys of Salamander and the Knight at v50-110, engine minus recording
    /// read this way is within 0.3-0.6 dB RMS (worst key 1.6) of the maximum
    /// IEC 61672 "fast" (125 ms) A-weighted level, and through a Hann 1.4-2.7
    /// (worst 8.5) (`DECISIONS.md` 630).
    Onset,
    /// Hann, for a span inside the sounding note, whose two ends are both edges
    /// the window made.
    Sustain,
}

/// Share of a [`Taper::Onset`] span its fade-out takes. A tenth of the level
/// stage's 450 ms leaves 405 flat, BS.1770's block; a tenth of the strike
/// window's 50 ms is 5, long enough that a 1 kHz partial's cut leaves nothing
/// over −100 dB of it above 4 kHz.
pub const ONSET_FADE: f64 = 0.1;

impl Taper {
    /// The weight of sample `i` of `n`.
    pub fn weight(self, i: usize, n: usize) -> f64 {
        let t = i as f64 / n as f64;
        match self {
            Taper::Onset => {
                let into_fade = ((t - (1.0 - ONSET_FADE)) / ONSET_FADE).max(0.0);
                0.5 + 0.5 * (std::f64::consts::PI * into_fade).cos()
            }
            Taper::Sustain => 0.5 - 0.5 * (std::f64::consts::TAU * t).cos(),
        }
    }
}

/// The A-weighted energy of one window, in dB — the column
/// [`NoteTexture::loudness_db`] carries.
///
/// Taken in the frequency domain over the whole window rather than through a
/// filter, because a filter's settling time is comparable with the window and
/// the window *is* the measurement. Normalised by the taper's own power, so
/// that a steady tone reads the same through either taper and over any length.
pub fn a_weighted_db(window: &[f32], sample_rate: f64, taper: Taper) -> f64 {
    if window.len() < 64 || sample_rate <= 0.0 {
        return f64::NAN;
    }
    let n = window.len().next_power_of_two();
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let mut power = 0.0;
    let mut buf = vec![rustfft::num_complex::Complex::new(0.0f64, 0.0); n];
    for (i, (slot, &v)) in buf.iter_mut().zip(window).enumerate() {
        let w = taper.weight(i, window.len());
        power += w * w;
        slot.re = f64::from(v) * w;
    }
    fft.process(&mut buf);
    let bin = sample_rate / n as f64;
    let mut sum = 0.0;
    for (k, c) in buf.iter().take(n / 2).enumerate().skip(1) {
        sum += c.norm_sqr() * a_weight(k as f64 * bin);
    }
    10.0 * (sum / (n as f64 * power)).max(1e-30).log10()
}

/// [`a_weighted_db`] **per channel**: the mean of the channels' A-weighted
/// energies over the same window, dB — what the loudspeakers radiate between
/// them, which a spaced pair's fold-down misreads by the partials it cancels
/// (`DECISIONS.md` 560, 571). NaN if any channel's window is not read: too
/// short, or carrying a sample that is not finite (which [`a_weighted_db`]
/// alone would floor to -300 dB).
pub fn a_weighted_channels_db(channels: &[&[f32]], sample_rate: f64, taper: Taper) -> f64 {
    if channels.is_empty() || channels.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        return f64::NAN;
    }
    let mean = channels
        .iter()
        .map(|c| 10f64.powf(a_weighted_db(c, sample_rate, taper) / 10.0))
        .sum::<f64>()
        / channels.len() as f64;
    if !mean.is_finite() {
        return f64::NAN;
    }
    10.0 * mean.max(1e-30).log10()
}

/// IEC 61672 A-weighting as a power gain, normalised to unity at 1 kHz.
fn a_weight(f: f64) -> f64 {
    let f2 = f * f;
    let num = 12194.0f64.powi(2) * f2 * f2;
    let den = (f2 + 20.6f64.powi(2))
        * ((f2 + 107.7f64.powi(2)) * (f2 + 737.9f64.powi(2))).sqrt()
        * (f2 + 12194.0f64.powi(2));
    let a = num / den.max(1e-30);
    a * a * 10.0f64.powf(0.2)
}

/// `10 log10((E_L + E_R) / 2 E_M)` over one window — the column
/// [`NoteTexture::channel_db`] carries.
///
/// The factor of two is what makes a mono-equivalent pair read **0.00**:
/// `E_L = E_R = E_M` there, so the ratio is one. Above zero the two
/// loudspeakers between them are radiating more than the mono fold-down says
/// they are, which is what a side signal is; and every mono board in this
/// repository is a function of that fold-down, so this is precisely the part
/// none of them can see.
/// `10 log10(E_L / E_R)` over the whole window: **which loudspeaker the note
/// comes out of**, broadband, positive for a left lean.
///
/// [`NoteTexture::lean_db`], `DECISIONS.md` 485. Deliberately not heterodyned
/// and deliberately not weighted: [`fundamental_balance_db`] and
/// [`overtone_image_db`] already read this ratio at a frequency and over a set
/// of partials, and both of them are functions of the interchannel *phase* the
/// pair's path difference puts at that frequency — a comb. This one is the
/// energy a loudspeaker actually radiates for this note against the energy the
/// other one does, which is the quantity a per-key pan law writes and the one a
/// listener localises a whole note by.
pub fn broadband_lean_db(left: &[f32], right: &[f32]) -> f64 {
    let energy = |s: &[f32]| s.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
    let (l, r) = (energy(left), energy(right));
    if !l.is_finite() || !r.is_finite() || l <= 0.0 || r <= 0.0 {
        return f64::NAN;
    }
    10.0 * (l / r).log10()
}

pub fn pair_over_mono_db(left: &[f32], right: &[f32], mono: &[f32]) -> f64 {
    let energy = |s: &[f32]| s.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
    let (pair, mid) = (energy(left) + energy(right), energy(mono));
    if mid.is_nan() || pair.is_nan() || mid <= 0.0 || pair <= 0.0 {
        return f64::NAN;
    }
    10.0 * (pair / (2.0 * mid)).log10()
}

/// **`10 log10(E_L / E_R)` in the note's own fundamental band** — the column
/// [`NoteTexture::balance_db`] carries, and the statistic the session of
/// `DECISIONS.md` 446 measured the defect with.
///
/// The band is the same complex heterodyne every other narrowband reading in
/// this crate uses ([`crate::estimate::brilliance::narrowband_db`]): a
/// band-pass a quarter of `f0` wide, centred on the frequency the *preset* says
/// this key's first partial has, so the engine and the recording are read at
/// one frequency and a difference between them is never a difference in where
/// they looked. The two channels go through one filter, so anything the filter
/// does to a note it does to both sides of the ratio.
///
/// **Why the fundamental and not the whole note.** A listener attributes a
/// pitch — and an image — from the partial that carries it, and the mechanism
/// this column was written for is a *band*: `[voicing.mics.modal]` acts over
/// 174-456 Hz and every fundamental of the Ode line falls inside it while most
/// of each note's energy does not. Read broadband, the same defect is diluted
/// by the partials the band never touched; read at `f0`, it is the number the
/// ear is given.
///
/// Positive is a **left** lean. `NaN` when either channel has no measurable
/// energy at `f0`, which the callers drop rather than score.
pub fn fundamental_balance_db(left: &[f32], right: &[f32], f0: f64, sample_rate: f64) -> f64 {
    partial_balance_db(left, right, f0, sample_rate).0
}

/// The same reading at **any** partial, with the pair energy that was read
/// beside it: `(10 log10(E_L / E_R), E_L + E_R)`.
///
/// [`fundamental_balance_db`] is this at `k = 1` with the second half dropped;
/// [`image_split_db`] needs the second half, because a partial that is not
/// sounding must weigh nothing in a mean of image positions rather than
/// contribute a ratio of two noise floors.
pub fn partial_balance_db(left: &[f32], right: &[f32], hz: f64, sample_rate: f64) -> (f64, f64) {
    let energy = |signal: &[f32]| -> f64 {
        crate::estimate::brilliance::narrowband_db(signal, hz, sample_rate)
            .iter()
            .map(|&db| 10f64.powf(db / 10.0))
            .sum::<f64>()
    };
    let (l, r) = (energy(left), energy(right));
    if !l.is_finite() || !r.is_finite() || l <= 0.0 || r <= 0.0 {
        return (f64::NAN, 0.0);
    }
    (10.0 * (l / r).log10(), l + r)
}

/// The partials the fundamental's image is held against, inclusive.
///
/// Two to four, and each bound is a measurement rather than a taste. The lower
/// one is `2` because the whole question is *the fundamental against the rest
/// of the note*, and the rest of the note begins at the second partial. The
/// upper one is `4` because by the fifth a melody note's partial is far enough
/// down that a quarter-of-`f0`-wide band around it is reading the note's
/// neighbours as much as the note — the same boundary [`WOBBLE_PARTIALS`]
/// argues for at six over a window that is not a ratio of two channels — and
/// because two to four of the Ode line's pitches span 523 to 1568 Hz, which is
/// **entirely above** the band the defect was in and entirely below where the
/// pair geometry's own comb starts moving things about. Three partials is also
/// the fewest that can carry a weighted mean worth the name.
pub const SPLIT_PARTIALS: (usize, usize) = (2, 4);

/// **How far a note's fundamental sits from its own overtones in the stereo
/// image, in dB** — the column [`NoteTexture::split_db`] carries and the
/// statistic of `DECISIONS.md` 451.
///
/// `image(f) = 10 log10(E_L(f) / E_R(f))` through the same complex heterodyne
/// [`fundamental_balance_db`] reads a fundamental with — the balance column's
/// own machinery, generalised to any partial by [`partial_balance_db`] — and
/// the number is
///
/// ```text
/// split = image(f1) − ( Σ_k w_k · image(f_k) ) / ( Σ_k w_k ),   k in SPLIT_PARTIALS
/// ```
///
/// with `w_k = E_L(f_k) + E_R(f_k)`, the pair energy the reading was taken
/// from. **The weights are what make it a measurement of the note rather than
/// of its noise floor**: a partial that is not sounding contributes a ratio of
/// two floors, which is a number with no information in it and an arbitrarily
/// large magnitude, and weighting by pair energy sends it to nothing. Every
/// frequency comes from the *preset's* own partial table, so the engine and the
/// recording are read at one set of frequencies and a difference between them
/// is never a difference in where they looked — the same rule the whole board
/// obeys.
///
/// **Positive means the fundamental leans left of the note's own overtones.**
/// Zero means the note arrives from one place. It is `NaN` when the fundamental
/// or every one of the overtones is unreadable, which the callers drop rather
/// than score.
///
/// It is deliberately a **difference of two image positions and not an image
/// position**, so that everything common to the two channels — the note's
/// level, the key's own brightness, the whole mono fold-down — cancels out of
/// it, and what is left is only how the pair placed one part of the note
/// against another.
pub fn image_split_db(left: &[f32], right: &[f32], partial_hz: &[f64], sample_rate: f64) -> f64 {
    let Some(&f0) = partial_hz.first() else {
        return f64::NAN;
    };
    let (fundamental, _) = partial_balance_db(left, right, f0, sample_rate);
    if !fundamental.is_finite() {
        return f64::NAN;
    }
    fundamental - overtone_image_db(left, right, partial_hz, sample_rate)
}

/// **Where the note's own overtones sit in the stereo image, in dB** — the
/// column [`NoteTexture::comb_db`] carries and the statistic of
/// `DECISIONS.md` 459.
///
/// ```text
/// comb = ( Σ_k w_k · image(f_k) ) / ( Σ_k w_k ),   k in SPLIT_PARTIALS
/// ```
///
/// with `image` and `w_k` exactly [`image_split_db`]'s: the same complex
/// heterodyne, the same partials, the same pair-energy weights that send a
/// partial which is not sounding — a ratio of two noise floors — to nothing.
/// **It is the term `image_split_db` subtracts**, and that identity is the
/// reason this column exists rather than a convenience of the implementation:
/// `splitting = balance − comb` exactly, so any mechanism that moves a note's
/// fundamental and its own overtones the *same* way cancels out of `splitting`,
/// and `balance` reads one frequency per note and never looks at the overtones
/// at all. The pair **geometry** is precisely such a mechanism — a comb is a
/// function of frequency and of the source's position, and it moves every
/// partial of a key together while moving the next key's somewhere else — which
/// is why it survived a board that scored the difference and one of the two
/// positions.
///
/// Positive is a **left** lean. `NaN` when no overtone of the note is readable,
/// which the callers drop rather than score.
pub fn overtone_image_db(
    left: &[f32],
    right: &[f32],
    partial_hz: &[f64],
    sample_rate: f64,
) -> f64 {
    let (mut weighted, mut weight) = (0.0f64, 0.0f64);
    for k in SPLIT_PARTIALS.0..=SPLIT_PARTIALS.1 {
        let Some(&hz) = partial_hz.get(k - 1) else {
            continue;
        };
        // Above Nyquist there is no partial to read, only the heterodyne's own
        // alias of something else.
        if 2.0 * hz >= sample_rate {
            continue;
        }
        let (image, energy) = partial_balance_db(left, right, hz, sample_rate);
        if !image.is_finite() || !positive(energy) {
            continue;
        }
        weighted += energy * image;
        weight += energy;
    }
    if !positive(weight) {
        return f64::NAN;
    }
    weighted / weight
}

/// **The interchannel time difference at the note's own fundamental, in
/// microseconds** — the column [`NoteTexture::cue_us`] carries and the statistic
/// of `DECISIONS.md` 459. Positive means the **left** channel leads.
///
/// The band is [`partial_balance_db`]'s exactly — the same complex heterodyne, a
/// quarter of `f0` wide, centred on the frequency the preset says this key's
/// first partial has, both channels through one filter — and what is taken from
/// it is the one thing every other reading in this crate throws away: the
/// **phase** of one channel against the other.
///
/// ```text
/// z_L(t), z_R(t)  the two complex envelopes, one point per millisecond
/// C   = Σ_t z_L(t) · conj(z_R(t))         the interchannel cross-spectrum
/// ITD = arg(C) / (2π f0)                  seconds, positive = left leads
/// ```
///
/// Summed over the window before the angle is taken rather than averaged after
/// it, which is what makes it a measurement rather than a mean of angles: the
/// sum weights each instant by how much energy the pair actually had there, so
/// the tail of the window — where a note is inside its own floor and its phase
/// is the floor's — contributes in proportion to nothing.
///
/// **What it can and cannot see.** The reading wraps at half a period,
/// `±1/(2 f0)`, which over this line's pitches is ±1911 µs at C4 and ±1276 at
/// G4 — three times [`HEAD_ITD_US`], so everything a gate on that bound needs to
/// convict is inside the unambiguous range, and a value that has wrapped is a
/// defect several times larger than the one being looked for. The sign
/// convention is chosen so that a source to the left gives a positive
/// [`NoteTexture::balance_db`] *and* a positive `cue_us`: an ear expects the
/// louder side to be the earlier side, and [`METRIC_IS_AGREEMENT`] is the
/// column that asks whether the engine agrees.
///
/// `NaN` when either channel is silent in the band, which the callers drop.
pub fn fundamental_itd_us(left: &[f32], right: &[f32], f0: f64, sample_rate: f64) -> f64 {
    if !positive(f0) || left.is_empty() || right.is_empty() {
        return f64::NAN;
    }
    let l = crate::estimate::brilliance::narrowband_complex(left, f0, sample_rate);
    let r = crate::estimate::brilliance::narrowband_complex(right, f0, sample_rate);
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for (&(lr, li), &(rr, ri)) in l.iter().zip(r.iter()) {
        // z_L * conj(z_R)
        re += lr * rr + li * ri;
        im += li * rr - lr * ri;
    }
    if !re.is_finite() || !im.is_finite() || (re == 0.0 && im == 0.0) {
        return f64::NAN;
    }
    1e6 * im.atan2(re) / (std::f64::consts::TAU * f0)
}

/// Whether a statistic is inside its own bar, with the convention every verdict
/// on this board takes: a bar is a **ceiling**, and a statistic that could not
/// be measured at all (`NaN` — a column the line holds too few scored notes to
/// read) is not a failure, it is an absence.
///
/// Written as a function rather than as `!(value > bar)` at four call sites so
/// that the `NaN` case is stated once, where it can be read, instead of hiding
/// in the direction of a negation.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // the `NaN` branch is the point
fn within(value: f64, bar: f64) -> bool {
    !(value > bar)
}

/// Whether a number is a usable positive quantity: `false` for zero, for a
/// negative and for `NaN`.
fn positive(v: f64) -> bool {
    v > 0.0
}

/// Pearson's `r` between two equal-length series, over the points where both are
/// finite. `NaN` when either side does not vary.
pub fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let pairs: Vec<(f64, f64)> = a
        .iter()
        .zip(b.iter())
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(&x, &y)| (x, y))
        .collect();
    let n = pairs.len() as f64;
    if pairs.len() < 3 {
        return f64::NAN;
    }
    let (mx, my) = (
        pairs.iter().map(|p| p.0).sum::<f64>() / n,
        pairs.iter().map(|p| p.1).sum::<f64>() / n,
    );
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in &pairs {
        let (dx, dy) = (x - mx, y - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if !positive(sxx) || !positive(syy) {
        return f64::NAN;
    }
    sxy / (sxx * syy).sqrt()
}

/// Where the strike actually is, near where the phrase says it is.
///
/// The largest rise in a [`ONSET_BLOCK_MS`] RMS envelope of the signal
/// high-passed at [`ONSET_BAND_HZ`], over [`ONSET_SEARCH_S`] around the grid
/// time this note has on the line. A rise rather than a level, because a melody
/// note is struck **into the tail of the note before it** and any threshold on
/// level would fire on that tail; a piano strike is the one thing in the window
/// that goes up. A *band* rather than the whole signal, because below 2 kHz the
/// thing that goes up the most in a bass note's window is not the hammer, it is
/// the fundamental's own ripple — `DECISIONS.md` 452, and see
/// [`realism::strike_near_banded`] for the arithmetic.
///
/// One primitive, two boards: [`realism::strike_near`] is the same search with
/// the band and the block at their old values, which is what the phrase board's
/// `attack` column of `DECISIONS.md` 338 still runs.
pub fn note_onset<S: Signal + ?Sized>(signal: &S, sample_rate: f64, nominal_s: f64) -> f64 {
    realism::strike_near_banded(
        signal,
        sample_rate,
        nominal_s,
        -ONSET_SEARCH_S.0,
        ONSET_SEARCH_S.1,
        ONSET_BLOCK_MS,
        ONSET_BAND_HZ,
    )
}

/// How much a note's partials move while it sounds, in dB.
///
/// Each present partial's envelope comes out of the same heterodyne
/// `estimate::brilliance` uses, the straight line through it in dB is its own
/// decay, and what is left is the note *moving*. The median over partials,
/// because one partial sitting on a neighbour's sidelobe is not the note.
pub fn wobble(window: &[f32], sample_rate: f64, partial_hz: &[f64], series: &Series) -> f64 {
    let mut residuals: Vec<f64> = Vec::new();
    for (k, _) in series.sounding() {
        if k > WOBBLE_PARTIALS || k > partial_hz.len() {
            continue;
        }
        let env = crate::estimate::brilliance::narrowband_db(window, partial_hz[k - 1], sample_rate);
        if env.len() <= 2 * WOBBLE_TRIM_MS + 40 {
            continue;
        }
        let pts = &env[WOBBLE_TRIM_MS..env.len() - WOBBLE_TRIM_MS];
        residuals.push(line_rms(pts));
    }
    median(&mut residuals)
}

/// RMS of `y` about its own least-squares straight line in index.
fn line_rms(y: &[f64]) -> f64 {
    let n = y.len() as f64;
    let mx = (n - 1.0) / 2.0;
    let my = y.iter().sum::<f64>() / n;
    let (mut num, mut den) = (0.0, 0.0);
    for (i, &v) in y.iter().enumerate() {
        let dx = i as f64 - mx;
        num += dx * (v - my);
        den += dx * dx;
    }
    let slope = if den > 0.0 { num / den } else { 0.0 };
    let sum: f64 = y
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let r = v - (my + slope * (i as f64 - mx));
            r * r
        })
        .sum();
    (sum / n).sqrt()
}

/// The note's 2-6 kHz power as a ratio of its whole power, in dB.
fn hf_share_db(stft: &Stft, window: &[f32], sample_rate: f64) -> f64 {
    let mut power = vec![0.0f64; stft.bins()];
    stft.for_each_frame(window, sample_rate, |_, magnitude| {
        for (s, &m) in power.iter_mut().zip(magnitude.iter()) {
            *s += f64::from(m) * f64::from(m);
        }
    });
    10.0 * (band(&power, sample_rate, HF_BAND) / band(&power, sample_rate, FULL))
        .max(1e-30)
        .log10()
}

// ---------------------------------------------------------------------------
// Per pitch, and the line's own trend
// ---------------------------------------------------------------------------

/// The line's five pitches, each metric taken as the **median** over that
/// pitch's own occurrences.
///
/// Median rather than mean because the notes are played into the tail of the
/// one before them and how much tail there is depends on where in the phrase a
/// note falls; the median over six occurrences is the note, not the phrasing.
pub fn per_key(textures: &[NoteTexture]) -> Vec<(u8, [f64; METRIC_COUNT])> {
    let mut keys: Vec<u8> = textures.iter().map(|t| t.key).collect();
    keys.sort_unstable();
    keys.dedup();
    keys.into_iter()
        .map(|key| {
            let mut out = [0.0; METRIC_COUNT];
            for (m, slot) in out.iter_mut().enumerate() {
                let mut values: Vec<f64> = textures
                    .iter()
                    .filter(|t| t.key == key)
                    .map(|t| t.values()[m])
                    .filter(|v| v.is_finite())
                    .collect();
                *slot = median(&mut values);
            }
            (key, out)
        })
        .collect()
}

/// What one metric says about one note of the line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineNoteScore {
    pub key: u8,
    /// Whether the library has a recording of **this key**. `false` means the
    /// reference note is a neighbour's take resampled: it is still rendered and
    /// still listened to, and it carries no per-note score
    /// (`DECISIONS.md` 328).
    pub recorded: bool,
    /// Whether this note's [`LineNoteScore::error`] is a number this column
    /// scores.
    ///
    /// Normally the same as [`LineNoteScore::recorded`] — item 328. For a
    /// column in [`METRIC_ON_LINE`] it is `true` at every note of the line,
    /// because a transposed take's *image ratio* is the take's own image ratio
    /// exactly and not a resampler's guess at one.
    pub scored: bool,
    /// The engine's value.
    pub engine: f64,
    /// The recordings' value for the same note. Present whether or not the note
    /// is recorded, because it is what a listener hears; scored only when it is.
    pub reference: f64,
    /// The same note out of the recordings' neighbouring velocity layer.
    pub layer: f64,
    /// How far this note stands from the engine line's own register trend. The
    /// engine renders every key from its own tables, so this is a fact at every
    /// note of the line whatever the library recorded.
    pub engine_residual: f64,
    /// The same, on the recordings' line. Kept for the report and no longer
    /// used for anything: on this line it is four clones and one note.
    pub reference_residual: f64,
    /// `engine - reference`, or `NaN` where the reference note is transposed.
    pub error: f64,
}

/// One recorded key of the register, measured the same way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PopulationScore {
    pub key: u8,
    pub engine: f64,
    pub reference: f64,
    /// The same recorded key out of the neighbouring velocity layer: a second
    /// take of the same note by the same piano.
    pub layer: f64,
    /// How far the *recording* stands from the recordings' own register trend
    /// across the recorded keys — the piano's own note-to-note scatter.
    pub reference_residual: f64,
    /// `|reference - layer|`: how far one recorded key moves between two of its
    /// own takes.
    pub take_delta: f64,
    /// `engine - reference` at a key where both words mean the same note.
    pub error: f64,
    /// That error's departure from the register's median error.
    pub seam: f64,
}

/// One metric's picture of the line in one window, and its two verdicts.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub metric: &'static str,
    pub window: Window,
    pub notes: Vec<LineNoteScore>,
    /// The recorded keys of the register, which is where every bar below comes
    /// from.
    pub population: Vec<PopulationScore>,
    // --- gate 1: the listener's own question -----------------------------
    /// The largest [`LineNoteScore::engine_residual`] on the line: how far the
    /// engine's worst note stands from the engine's own trend.
    pub standout: f64,
    pub standout_key: u8,
    /// How far a piano's own notes go, over the **recorded keys of the
    /// register**, at the same order statistic [`Column::standout`] is: the
    /// median of the largest of `n` draws, where `n` is the number of pitches
    /// in the line. This is the honest half of the bar.
    pub population_bar: f64,
    /// The single worst recorded key of the register, for the report. Not the
    /// bar: a maximum over nine keys is systematically larger than a maximum
    /// over the line's five and holding one against the other would be a
    /// comparison of sample sizes.
    pub population_standout: f64,
    pub population_standout_key: u8,
    /// The largest [`PopulationScore::take_delta`]: how far one recorded key
    /// moves between two takes of itself. The floor under everything here, and
    /// the same device `REALISM.md`'s velocity-layer floor is.
    pub take_scatter: f64,
    pub take_scatter_key: u8,
    /// What the bar used to be, kept so the change is visible: the same
    /// statistic on the *line's own* reference notes, four fifths of which are
    /// one of two recordings resampled.
    pub clone_standout: f64,
    pub clone_layer_standout: f64,
    /// What [`Column::standout`] had to come in under.
    pub bar: f64,
    pub pass: bool,
    // --- the balance verdict, for a metric that has one --------------------
    /// Whether this column is gated on [`Column::balance`] — see
    /// [`METRIC_IS_BALANCE`].
    pub gated_on_balance: bool,
    /// Whether this column is gated on [`Column::standout`] — see
    /// [`METRIC_IS_SPREAD`]. Every column carries both numbers; these two flags
    /// say which of them is a verdict and which is printed. `balance` is the
    /// one metric for which both are (`DECISIONS.md` 446).
    pub gated_on_spread: bool,
    /// Whether this column is gated on [`Column::seam`] — see
    /// [`METRIC_IS_SEAM`]. `loudness` is the one metric that is, and it is the
    /// only column of this board whose verdict is not a median or a spread.
    pub gated_on_seam: bool,
    /// The balance half's own verdict, whether or not it is gated.
    pub balance_pass: bool,
    /// The spread half's own verdict, whether or not it is gated.
    pub spread_pass: bool,
    /// The seam half's own verdict, whether or not it is gated.
    pub seam_pass: bool,
    /// What [`Column::seam`] has to come in under: the larger of
    /// [`Column::seam_floor`] and the recorded register's own spread at the
    /// same order statistic, times [`ALLOWANCE`]. See the two-term argument
    /// where it is built.
    pub seam_bar: f64,
    /// The engine's median distance from the piano over the **recorded keys of
    /// the register**, signed. For `strike` that is how much louder or quieter
    /// the engine's mechanism is against its own note than the piano's is
    /// against the same note, at keys where both words mean the same note.
    pub balance: f64,
    /// What it has to come in under: the median distance between **two takes of
    /// one recorded key** — the same key out of the neighbouring velocity layer
    /// — times [`ALLOWANCE`]. The same device `REALISM.md`'s velocity-layer
    /// floor is, as a median rather than a maximum because the statistic it
    /// bounds is one.
    pub balance_bar: f64,
    // --- gate 2: does the engine track the piano, key by key --------------
    /// The largest [`PopulationScore::seam`]: how far the engine's distance
    /// from one recorded key's own recording departs from the register's median
    /// distance. Item 288's S1, measured on material where both sides are the
    /// same note.
    pub seam: f64,
    pub seam_key: u8,
    /// The seam's own noise floor: the same statistic with the neighbouring
    /// velocity layer standing in for the engine. **Reported, not gated** —
    /// item 297's objection is half answered (both sides are now the same note)
    /// and half not: the engine's absolute distance from the piano moves by
    /// several dB across a register for reasons no per-note floor covers, and
    /// on the shipped preset every column's seam is many times this number.
    pub seam_floor: f64,
    /// The one note of the *line* that carries a per-note score, and its error.
    /// `None` when the line holds no recorded key at all.
    pub line_error: Option<(u8, f64)>,
    // --- the line's own shape: slope, swing, bound, agreement --------------
    //
    // `DECISIONS.md` 459. Four more statistics of the same line, computed for
    // every column and gated only where a flag array names one, exactly as the
    // three halves above are. They are here because the three above cannot see
    // a **ramp**: a median cancels it, a residual about the line's own trend
    // subtracts it, and a seam is a per-key departure from a median.
    /// Whether this column is gated on [`Column::slope_error`] — see
    /// [`METRIC_IS_SLOPE`].
    pub gated_on_slope: bool,
    /// Whether this column is gated on [`Column::swing`] — see
    /// [`METRIC_IS_SWING`].
    pub gated_on_swing: bool,
    /// Whether this column is gated on [`Column::bound`] — see
    /// [`METRIC_IS_BOUND`].
    pub gated_on_bound: bool,
    /// Whether this column is gated on [`Column::agreement`] — see
    /// [`METRIC_IS_AGREEMENT`].
    pub gated_on_agreement: bool,
    /// The Theil-Sen slope of the **engine's** line in key, per semitone.
    pub slope: f64,
    /// The same slope on the recordings' line, and on their neighbouring
    /// velocity layer.
    pub reference_slope: f64,
    pub layer_slope: f64,
    /// `|slope − reference_slope|`: how differently the engine's line tilts
    /// across the tune from the way the piano's does.
    pub slope_error: f64,
    /// What that has to come in under: the recording's own slope plus how far
    /// that slope moves between two takes of it, times [`ALLOWANCE`].
    pub slope_bar: f64,
    pub slope_pass: bool,
    /// The engine's largest-minus-smallest over the line's pitches.
    pub swing: f64,
    /// The same on the recordings' line and on their velocity layer.
    pub reference_swing: f64,
    pub layer_swing: f64,
    /// What the engine's swing has to come in under: the recording's own plus
    /// how far it moves between two takes, times [`ALLOWANCE`].
    pub swing_bar: f64,
    pub swing_pass: bool,
    /// The largest `|value|` on the engine's line, and the note it is at.
    pub bound: f64,
    pub bound_key: u8,
    /// The same on the recordings' line.
    pub reference_bound: f64,
    /// What the engine's largest has to come in under: the larger of
    /// [`HEAD_ITD_US`] and the recording's own largest, times [`ALLOWANCE`].
    pub bound_bar: f64,
    pub bound_pass: bool,
    /// `corr(balance, this metric)` over the scored notes of the line, for the
    /// engine, the recordings and the recordings' velocity layer: how well the
    /// two localisation cues agree with each other.
    pub engine_corr: f64,
    pub reference_corr: f64,
    pub layer_corr: f64,
    /// `reference_corr − engine_corr`: how much *less* the engine's two cues
    /// agree than the recording's do. Signed and one-sided — agreeing better
    /// than the recording is not a defect.
    pub agreement: f64,
    /// What that has to come in under: the larger of the take-to-take movement
    /// of the same correlation and its own sampling standard error over as few
    /// points as the line has pitches, times [`ALLOWANCE`]. **Printed, not
    /// asserted, since `DECISIONS.md` 469** — see [`Column::agreement_pass`].
    pub agreement_bar: f64,
    /// Whether the two cues agree at all: `engine_corr > 0`, asserted only when
    /// [`Column::cue_is_readable`]. `DECISIONS.md` 469.
    pub agreement_pass: bool,
    /// The engine's own level cue over the line: the swing of `balance` across
    /// the tune's pitches, in dB. The size of the thing the time cue has to
    /// agree with.
    pub ild_swing: f64,
    /// What that has to clear for the agreement half to be a measurement at
    /// all: how far the recording's own ILD swing moves between two takes,
    /// times [`ALLOWANCE`].
    pub ild_floor: f64,
    /// `ild_swing > ild_floor`: there is a level cue on this line, so a time
    /// cue can disagree with it. False is not a pass — it is "this line has no
    /// level cue", which is what a neutral image *is*, and the verdict then
    /// comes from the bound alone.
    pub cue_is_readable: bool,
    /// The engine's median image against the **recording's**, kept beside
    /// [`Column::balance`] whenever that one has moved to a neutral target
    /// (`METRIC_IS_NEUTRAL`). Equal to it on every other column.
    pub balance_vs_reference: f64,
    /// Whether [`Column::balance`] is the engine's own image against a neutral
    /// target rather than its distance from the recording's.
    pub neutral_target: bool,

    // --- the compass's own tilt: the gradient (`DECISIONS.md` 485) ----------
    /// Whether this column is gated on [`Column::gradient_error`] — see
    /// [`METRIC_IS_GRADIENT`].
    pub gated_on_gradient: bool,
    /// The Theil-Sen slope of the **engine's** value against key over the
    /// **recorded ladder**, dB per semitone. Positive means the treble leans
    /// further left than the bass does.
    pub gradient: f64,
    /// The same slope on the recordings' ladder, and on their neighbouring
    /// velocity layer.
    pub reference_gradient: f64,
    pub layer_gradient: f64,
    /// `|gradient − target|`, the target being zero on a neutral column
    /// (`METRIC_IS_NEUTRAL`) and the recording's own gradient elsewhere.
    pub gradient_error: f64,
    /// What that has to come in under: the recording's own gradient plus how
    /// far it moves between two takes of it, times [`ALLOWANCE`].
    pub gradient_bar: f64,
    pub gradient_pass: bool,
}

impl Column {
    /// The standout as a fraction of the bar. At or under 1 it passes.
    pub fn ratio(&self) -> f64 {
        self.standout / self.bar
    }

    /// How many times its own noise floor the seam is.
    pub fn seam_ratio(&self) -> f64 {
        self.seam / self.seam_floor
    }

    /// The keys of the line whose reference note is a transposition, in the
    /// order the line reads them — what a report marks `transposed — unscored`.
    pub fn transposed_keys(&self) -> Vec<u8> {
        self.notes.iter().filter(|n| !n.recorded).map(|n| n.key).collect()
    }
}

/// Scores the engine's line against the recordings' line and against the same
/// line out of the recordings' neighbouring velocity layer.
///
/// **What is gated** is the listener's own act: they played the melody on the
/// engine and heard one note that did not belong. So the gate is on the engine's
/// line alone — the largest departure of any note from the line's own register
/// trend — and the bar is the same statistic on the recordings, because a real
/// piano's melody is not even either and the question is only whether the
/// engine's line stands out *where the piano's does not*.
///
/// The trend is removed with a **Theil-Sen** line in key, the median of the ten
/// pairwise slopes: a least-squares line through five points partly absorbs the
/// very outlier this is looking for, and C4 — the note the complaint was about —
/// is an endpoint, where least squares absorbs most.
///
/// The bar is the larger of the recordings' own standout and the standout of the
/// **neighbouring velocity layer**, which is two recordings of one piano and
/// therefore the smallest difference this measurement can resolve. The floor is
/// not a formality: four of the line's five pitches are *transpositions* — the
/// library samples every minor third, so D4 and E4 come out of one recording and
/// F4 and G4 out of another — and their scatter against each other is therefore
/// smaller than a real piano's would be.
///
/// **What is reported and not gated** is the seam: `error = engine - reference`
/// per note, and its departure from the line's median error. That is item 288's
/// S1 restricted to the melody, and it answers the other question — whether the
/// engine *tracks* the piano note by note — which no bar measured off this line
/// can set honestly, because the melody contains exactly one key whose texture
/// was ever fitted to a recording.
pub fn compare(
    window: Window,
    line: &Lines,
    population: &Lines,
    recorded: &RecordedKeys,
) -> Vec<Column> {
    METRICS
        .iter()
        .enumerate()
        // A strike has no tail: the balance metric is a property of the note's
        // first 30 ms and is the same number in both windows, so it is scored
        // once and in the window that contains it.
        .filter(|&(m, _)| !(METRIC_IS_BALANCE[m] && window == Window::Tail))
        .map(|(m, &metric)| {
            let residuals = |rows: &[(u8, [f64; METRIC_COUNT])]| -> Vec<f64> {
                let points: Vec<(f64, f64)> =
                    rows.iter().map(|&(k, v)| (f64::from(k), v[m])).collect();
                let (slope, intercept) = theil_sen(&points);
                points
                    .iter()
                    .map(|&(x, y)| y - (intercept + slope * x))
                    .collect()
            };

            // ---- the line: the engine's own evenness, note by note ----------
            let engine_resid = residuals(&line.engine);
            let reference_resid = residuals(&line.reference);
            let layer_resid = residuals(&line.layer);
            let on_line = METRIC_ON_LINE[m];
            let notes: Vec<LineNoteScore> = (0..line.engine.len())
                .map(|i| {
                    let key = line.engine[i].0;
                    let is_recorded = recorded.is_recorded(key);
                    // Item 328 scores only recorded reference notes; a column
                    // in `METRIC_ON_LINE` scores every note of the line,
                    // because resampling carries an image ratio through
                    // unchanged and there is nothing of the resampler in the
                    // number. See that constant.
                    let scored = is_recorded || on_line;
                    LineNoteScore {
                        key,
                        recorded: is_recorded,
                        scored,
                        engine: line.engine[i].1[m],
                        reference: line.reference[i].1[m],
                        layer: line.layer[i].1[m],
                        engine_residual: engine_resid[i],
                        reference_residual: reference_resid[i],
                        error: if scored {
                            line.engine[i].1[m] - line.reference[i].1[m]
                        } else {
                            f64::NAN
                        },
                    }
                })
                .collect();
            let (standout_key, standout) = worst_by(&notes, |n| (n.key, n.engine_residual));
            let line_error = notes
                .iter()
                .filter(|n| n.recorded && n.error.is_finite())
                .map(|n| (n.key, n.error))
                .next();

            // ---- the population: the recorded keys of the register ----------
            let pop_reference_resid = residuals(&population.reference);
            let mut pop_errors: Vec<f64> = Vec::with_capacity(population.engine.len());
            for i in 0..population.engine.len() {
                pop_errors.push(population.engine[i].1[m] - population.reference[i].1[m]);
            }
            let pop_centre = median(&mut pop_errors.clone());
            // The seam's own noise floor, computed like for like: the same
            // statistic with the neighbouring velocity layer standing in for the
            // engine. Two takes of one piano differ from key to key too, and how
            // much they differ is the only honest thing to hold `seam` against —
            // `take_scatter` alone would be the floor of a *difference*, not of
            // a difference's departure from its own centre.
            let take_signed: Vec<f64> = (0..population.reference.len())
                .map(|i| population.reference[i].1[m] - population.layer[i].1[m])
                .collect();
            let take_centre = median(&mut take_signed.clone());
            let seam_floor = take_signed
                .iter()
                .map(|d| (d - take_centre).abs())
                .fold(0.0f64, f64::max);
            let population_rows: Vec<PopulationScore> = (0..population.engine.len())
                .map(|i| PopulationScore {
                    key: population.engine[i].0,
                    engine: population.engine[i].1[m],
                    reference: population.reference[i].1[m],
                    layer: population.layer[i].1[m],
                    reference_residual: pop_reference_resid[i],
                    take_delta: (population.reference[i].1[m] - population.layer[i].1[m]).abs(),
                    error: pop_errors[i],
                    seam: pop_errors[i] - pop_centre,
                })
                .collect();
            let (population_standout_key, population_standout) =
                worst_by(&population_rows, |p| (p.key, p.reference_residual));
            let (take_scatter_key, take_scatter) =
                worst_by(&population_rows, |p| (p.key, p.take_delta));
            let (seam_key, seam) = worst_by(&population_rows, |p| (p.key, p.seam));
            let population_bar = worst_of_n(
                &population_rows
                    .iter()
                    .map(|p| p.reference_residual)
                    .collect::<Vec<f64>>(),
                notes.len(),
            );

            // **The clone floor, and it applies to one column** (`DECISIONS.md`
            // 446). Item 328 refuses `clone_standout` as a bar because for a
            // texture metric the line's four transposed notes are two takes
            // resampled and agree with each other far better than two keys of a
            // piano do — the number is a resampler's. For `balance` that
            // argument does not hold and its opposite is measured: resampling
            // preserves a take's channel ratio exactly, so a transposed note's
            // image *is* the take's image, and on this library the line's own
            // spread is set by the one note that is **not** transposed — C4,
            // whose recording puts its fundamental 16.65 dB into the right
            // capsule against −1.0 at its four neighbours. A bar that made the
            // engine smoother than the recording it is scored against would
            // fail the recording itself, which is what the control
            // `the_recordings_own_line_passes_the_balance_column` asserts. So
            // for a column carrying both verdicts the floor is the larger of
            // the recorded register's own scatter and the reference line's,
            // which can only ever raise it above item 328's bar and never lower
            // it below.
            let clone_standout = biggest(&reference_resid);
            let spread_floor = if METRIC_IS_BALANCE[m] && METRIC_IS_SPREAD[m] {
                clone_standout
            } else {
                0.0
            };
            let bar = population_bar.max(take_scatter).max(spread_floor) * ALLOWANCE;

            // The balance: the engine's median distance from the piano over the
            // recorded keys, against the median distance between two takes of
            // one of them. Both are medians over the same nine keys, so the
            // comparison is like for like.
            //
            // **And for one column the keys are the tune's own**
            // (`METRIC_ON_LINE`, `DECISIONS.md` 451): `splitting` takes all
            // three of these — the errors, the take-to-take floor and the
            // register sigma — over the line's five pitches instead, because
            // the defect it scores is a *band* and the ladder spans three
            // sides of that band's edges while the tune spans one. Every term
            // moves together, so the bar is still measured on exactly the
            // material the verdict is taken on.
            let mut errors: Vec<f64> = if on_line {
                notes.iter().map(|n| n.error).filter(|e| e.is_finite()).collect()
            } else {
                population_rows
                    .iter()
                    .map(|p| p.error)
                    .filter(|e| e.is_finite())
                    .collect()
            };
            let balance_vs_reference = median(&mut errors);
            // **And for three columns the target is a neutral image rather than
            // the recording's own** (`METRIC_IS_NEUTRAL`, `DECISIONS.md` 466):
            // the same median, taken over the engine's own values instead of
            // over its distances from a recording whose image is a microphone
            // stand's. Both are computed and both are printed; which one the
            // gate asserts is what the flag decides.
            // **The median of the |values|, and the absolute is load-bearing.**
            // A signed median asks "does the line lean" and a neutral image is
            // not only unleaning, it is *uncentred nowhere*: on the instrument
            // that ships the five notes of the line split by −7.1, −2.0, −0.4,
            // +22.1 and +17.0 dB, whose signed median is **−0.4** and whose
            // median magnitude is **7.1**. That is `CONTEXT.md`'s own standing
            // rule applied to this re-bar — ask it of the order statistic as
            // well as of the quantity — and it is the difference between a
            // policy that closes a red column and one that loses a defect.
            let mut own: Vec<f64> = if on_line {
                notes
                    .iter()
                    .filter(|n| n.scored)
                    .map(|n| n.engine.abs())
                    .filter(|e| e.is_finite())
                    .collect()
            } else {
                population_rows
                    .iter()
                    .map(|p| p.engine.abs())
                    .filter(|e| e.is_finite())
                    .collect()
            };
            let balance_own = median(&mut own);
            let balance = if METRIC_IS_NEUTRAL[m] {
                balance_own
            } else {
                balance_vs_reference
            };
            let mut takes: Vec<f64> = if on_line {
                notes
                    .iter()
                    .map(|n| (n.reference - n.layer).abs())
                    .filter(|d| d.is_finite())
                    .collect()
            } else {
                population_rows
                    .iter()
                    .map(|p| p.take_delta)
                    .filter(|d| d.is_finite())
                    .collect()
            };
            // **Two terms, and the second one is why this bar is honest for a
            // statistic the recording repeats exactly.** The take-to-take
            // distance is the right floor when it is the limit of the
            // measurement — `strike` reads 1.64 dB between two velocity layers
            // of one key, because how much hammer noise a take has is a
            // property of that take. `channel` does not: the two layers are the
            // *same two microphones on the same key*, so the ratio of what they
            // hear repeats to **0.03 dB**, and a bar of 0.04 dB would be a bar
            // on the recording's dither. What the question can actually be
            // asked to is the second term — how well nine keys pin a median
            // that moves by `sigma` across them — which is
            // `realism::StereoColumn`'s `uncertainty` exactly, and for the same
            // reason (`DECISIONS.md` 348, 394). The larger of the two governs,
            // so nothing about `strike` moves: its register sigma over nine
            // keys is smaller than its 1.64 dB take floor.
            let mut spread: Vec<f64> = if on_line {
                notes
                    .iter()
                    .map(|n| n.reference_residual.abs())
                    .filter(|d| d.is_finite())
                    .collect()
            } else {
                population_rows
                    .iter()
                    .map(|p| p.reference_residual.abs())
                    .filter(|d| d.is_finite())
                    .collect()
            };
            let n = spread.len().max(1) as f64;
            let register_sigma = 1.4826 * median(&mut spread) / n.sqrt();
            let balance_bar = median(&mut takes).max(register_sigma) * ALLOWANCE;
            // A **seam** column is scored on the same material a balance
            // column is — the recorded keys, both sides the same note — and
            // takes its verdict on a different statistic of it: the worst
            // per-key departure from the register's median error rather than
            // that median. See `METRIC_IS_SEAM`. The median is still computed
            // and printed; for `loudness` it is the engine's master gain
            // against the library's mastering and is nobody's error.
            // ---- the line's own shape (`DECISIONS.md` 459) -----------------
            //
            // Four statistics of the same three lines, computed for every
            // column and asserted only where a flag array names one. Each is
            // taken over the notes this column **scores** — for a column in
            // `METRIC_ON_LINE` that is every note of the tune, which is the
            // whole of why these two columns can be read on a melody at all.
            let scored_values = |rows: &[(u8, [f64; METRIC_COUNT])], index: usize| -> Vec<f64> {
                notes
                    .iter()
                    .zip(rows.iter())
                    .filter(|(n, _)| n.scored)
                    .map(|(_, r)| r.1[index])
                    .collect()
            };
            let slope_of = |rows: &[(u8, [f64; METRIC_COUNT])]| -> f64 {
                let points: Vec<(f64, f64)> = notes
                    .iter()
                    .zip(rows.iter())
                    .filter(|(n, _)| n.scored && n.engine.is_finite())
                    .map(|(n, r)| (f64::from(n.key), r.1[m]))
                    .filter(|p| p.1.is_finite())
                    .collect();
                if points.len() < 2 {
                    return f64::NAN;
                }
                theil_sen(&points).0
            };
            let swing_of = |rows: &[(u8, [f64; METRIC_COUNT])]| -> f64 {
                let mut v: Vec<f64> = scored_values(rows, m)
                    .into_iter()
                    .filter(|x| x.is_finite())
                    .collect();
                if v.len() < 2 {
                    return f64::NAN;
                }
                v.sort_by(f64::total_cmp);
                v[v.len() - 1] - v[0]
            };
            let corr_of = |rows: &[(u8, [f64; METRIC_COUNT])]| -> f64 {
                correlation(
                    &scored_values(rows, BALANCE_METRIC),
                    &scored_values(rows, m),
                )
            };
            let (slope, reference_slope, layer_slope) = (
                slope_of(&line.engine),
                slope_of(&line.reference),
                slope_of(&line.layer),
            );
            // **The target is zero where the column is neutral** — a still
            // image does not tilt with pitch — and the recording's own slope
            // everywhere else (`METRIC_IS_NEUTRAL`, `DECISIONS.md` 466).
            let slope_target = if METRIC_IS_NEUTRAL[m] {
                0.0
            } else {
                reference_slope
            };
            let slope_error = (slope - slope_target).abs();
            // The recording's own tilt, plus how far that tilt moves between
            // two takes of it. See `METRIC_IS_SLOPE` for why it is both terms
            // and not either alone. **Unchanged by the re-bar**: the recording's
            // own tilt is how still a real take of this piano is, and a bar of
            // the take floor alone (0.010 dB per semitone) would ask the engine
            // to be flatter than the instrument the target was read off.
            let slope_bar =
                (reference_slope.abs() + (reference_slope - layer_slope).abs()) * ALLOWANCE;
            let slope_pass = within(slope_error, slope_bar);
            let (swing, reference_swing, layer_swing) = (
                swing_of(&line.engine),
                swing_of(&line.reference),
                swing_of(&line.layer),
            );
            let swing_bar =
                (reference_swing + (reference_swing - layer_swing).abs()) * ALLOWANCE;
            let swing_pass = within(swing, swing_bar);
            let (bound_key, bound) = worst_by(&notes, |n| {
                (n.key, if n.scored { n.engine } else { f64::NAN })
            });
            let reference_bound = scored_values(&line.reference, m)
                .into_iter()
                .filter(|v| v.is_finite())
                .fold(0.0f64, |a, v| a.max(v.abs()));
            // **The bound is the head's, per note, and the recording no longer
            // inflates it** (`DECISIONS.md` 469, closing item 460's own carried
            // caveat). It used to be `max(660, the recording's own worst note)
            // × 1.25`, which on this library is **1186 µs** — because the
            // recording's C4 carries −949 of its own, and that note is item
            // 417's capsule-placement asymmetry read in microseconds instead of
            // decibels. Holding the engine to it let a 950 µs error at D4 and
            // E4 pass a gate whose whole content is *no source in a room hands
            // the ears this much*.
            //
            // Two consequences, both deliberate. The bar is
            // [`HEAD_ITD_US`] **exactly**, with no [`ALLOWANCE`] on it: 660 µs
            // is not a measurement of this library and carries no measurement
            // noise to allow for — it is the one number on this board that comes
            // from outside, and a quarter more of it is a quarter more of
            // nothing. And because the bar is now a *constant per note* rather
            // than a statistic of the line, the largest `|value|` over the
            // scored notes **is** the per-note test: every note is inside it iff
            // the worst one is. Everywhere else this half stays what it was —
            // the recording's own worst note, printed and not asserted.
            let bound_bar = if METRIC_IS_BOUND[m] {
                HEAD_ITD_US
            } else {
                reference_bound * ALLOWANCE
            };
            let bound_pass = within(bound, bound_bar);
            let (engine_corr, reference_corr, layer_corr) = (
                corr_of(&line.engine),
                corr_of(&line.reference),
                corr_of(&line.layer),
            );
            let agreement = reference_corr - engine_corr;
            // Two terms, the larger governing, exactly as `balance_bar` has
            // two: how far this correlation moves between two takes of the
            // recording, and how loosely as few points as a tune has pitches
            // pin a correlation at all. Still computed, still printed; under
            // item 469 it is no longer the verdict.
            let scored_notes = notes.iter().filter(|n| n.scored).count().max(2) as f64;
            let corr_sigma = if reference_corr.is_finite() {
                (1.0 - reference_corr * reference_corr) / (scored_notes - 1.0).sqrt()
            } else {
                f64::NAN
            };
            let agreement_bar = (reference_corr - layer_corr)
                .abs()
                .max(corr_sigma)
                * ALLOWANCE;
            // **The verdict is `corr > 0`, and it is conditional on there being
            // a level cue to correlate with at all** (`DECISIONS.md` 469).
            //
            // Under a neutral target the old statistic degenerates, and that is
            // arithmetic rather than a worry: the whole point of a neutral image
            // is that the line's own ILD is *flat*, and the correlation of a
            // flat vector with anything is a correlation of two noise vectors
            // (measured: over five notes inside 0.7 dB of ILD and 173 µs of
            // ITD, `corr` moves ±0.5 between neighbouring geometries, against a
            // bar of 0.193). Scoring "agrees as well as the recording" would
            // then be scoring the engine's rounding, and — worse — it is
            // monotone in the very gradient `comb` is asking to have removed.
            //
            // What survives is the half a listener can actually be handed
            // wrongly: the louder side and the earlier side must not be
            // *opposite* sides. That is `corr(ILD, ITD) > 0`, one-sided, with no
            // bar on how positive. And it is asserted only where the line's own
            // level cue clears the floor of what two takes of the recording
            // resolve — below that there is no level cue, so there is nothing
            // for a time cue to disagree with, and the half is printed rather
            // than gated.
            let swing_at = |rows: &[(u8, [f64; METRIC_COUNT])], index: usize| -> f64 {
                let mut v: Vec<f64> = scored_values(rows, index)
                    .into_iter()
                    .filter(|x| x.is_finite())
                    .collect();
                if v.len() < 2 {
                    return f64::NAN;
                }
                v.sort_by(f64::total_cmp);
                v[v.len() - 1] - v[0]
            };
            let ild_swing = swing_at(&line.engine, BALANCE_METRIC);
            let ild_floor = (swing_at(&line.reference, BALANCE_METRIC)
                - swing_at(&line.layer, BALANCE_METRIC))
            .abs()
                * ALLOWANCE;
            let cue_is_readable = ild_swing.is_finite() && ild_swing > ild_floor;
            let agreement_pass = !cue_is_readable || engine_corr > 0.0;

            let gated_on_seam = METRIC_IS_SEAM[m];
            let gated_on_slope = METRIC_IS_SLOPE[m];
            let gated_on_swing = METRIC_IS_SWING[m];
            let gated_on_bound = METRIC_IS_BOUND[m];
            let gated_on_agreement = METRIC_IS_AGREEMENT[m];
            // The **median is the default verdict** of a comparison with the
            // recording, and a column that names another statistic of that same
            // comparison takes that one instead: `loudness` its seam (item
            // 456), `comb` its slope and its swing and `cue` its bound and its
            // agreement (item 459). Every number is still computed and printed;
            // what a flag decides is which of them the gate asserts.
            let names_another_statistic =
                gated_on_seam || gated_on_slope || gated_on_swing || gated_on_bound
                    || gated_on_agreement || METRIC_IS_GRADIENT[m];
            let gated_on_balance = METRIC_IS_BALANCE[m] && !names_another_statistic;
            let gated_on_spread = METRIC_IS_SPREAD[m];
            let balance_pass = balance.abs() <= balance_bar;
            let spread_pass = standout <= bar;
            // **Two terms, and the second one is why this bar is honest**, for
            // exactly the reason `balance_bar` has two: the take-to-take floor
            // is the right bound only where it is the limit of the
            // measurement, and for a *level* it is not. The library holds one
            // take of each key, so what stands in for a second take here is the
            // neighbouring velocity **layer** — the same recording of the same
            // key struck harder — and its head level tracks its neighbour's to
            // a third of a decibel. That is a bar on the library's dynamic
            // consistency, not on how much a piano's own notes differ from each
            // other, which is the quantity a per-key gain is answerable to. The
            // second term is that quantity, read off the recordings alone: how
            // far a recorded key's own level stands from the recorded
            // register's trend, at the same order statistic the seam is (the
            // median of the largest of as many draws as there are keys in the
            // population). The larger governs.
            let seam_spread = worst_of_n(
                &population_rows
                    .iter()
                    .map(|p| p.reference_residual)
                    .collect::<Vec<f64>>(),
                population_rows.len(),
            );
            let seam_bar = seam_floor.max(seam_spread) * ALLOWANCE;
            let seam_pass = seam <= seam_bar;

            // ---- the compass's own tilt (`DECISIONS.md` 485) ---------------
            //
            // The same Theil-Sen slope `slope_of` takes over the tune, taken
            // over the **recorded ladder** instead, which is the whole
            // difference between a statistic that reads five semitones and one
            // that reads two octaves. It is computed for every column and
            // asserted only where `METRIC_IS_GRADIENT` names one, exactly as
            // the other four line statistics are.
            let ladder_slope_of = |rows: &[(u8, [f64; METRIC_COUNT])]| -> f64 {
                let points: Vec<(f64, f64)> = rows
                    .iter()
                    .map(|&(k, v)| (f64::from(k), v[m]))
                    .filter(|p| p.1.is_finite())
                    .collect();
                if points.len() < 2 {
                    return f64::NAN;
                }
                theil_sen(&points).0
            };
            let (gradient, reference_gradient, layer_gradient) = (
                ladder_slope_of(&population.engine),
                ladder_slope_of(&population.reference),
                ladder_slope_of(&population.layer),
            );
            // Zero on a neutral column — a still image does not walk across the
            // loudspeakers as the pitch rises — and the recording's own tilt
            // everywhere else, which is `slope_target`'s rule verbatim.
            let gradient_target = if METRIC_IS_NEUTRAL[m] {
                0.0
            } else {
                reference_gradient
            };
            let gradient_error = (gradient - gradient_target).abs();
            let gradient_bar = (reference_gradient.abs()
                + (reference_gradient - layer_gradient).abs())
                * ALLOWANCE;
            let gradient_pass = within(gradient_error, gradient_bar);
            let gated_on_gradient = METRIC_IS_GRADIENT[m];

            Column {
                metric,
                window,
                // A column asserts every half it is gated on and prints the
                // other. `balance` is gated on both, which is the whole point
                // of it (`METRIC_IS_SPREAD`).
                pass: (!gated_on_balance || balance_pass)
                    && (!gated_on_spread || spread_pass)
                    && (!gated_on_seam || seam_pass)
                    && (!gated_on_slope || slope_pass)
                    && (!gated_on_swing || swing_pass)
                    && (!gated_on_bound || bound_pass)
                    && (!gated_on_agreement || agreement_pass)
                    && (!gated_on_gradient || gradient_pass),
                notes,
                population: population_rows,
                standout,
                standout_key,
                population_bar,
                population_standout,
                population_standout_key,
                take_scatter,
                take_scatter_key,
                clone_standout,
                clone_layer_standout: biggest(&layer_resid),
                bar,
                gated_on_balance,
                gated_on_spread,
                gated_on_seam,
                balance_pass,
                spread_pass,
                seam_pass,
                seam_bar,
                balance,
                balance_bar,
                seam,
                seam_key,
                seam_floor,
                line_error,
                gated_on_slope,
                gated_on_swing,
                gated_on_bound,
                gated_on_agreement,
                slope,
                reference_slope,
                layer_slope,
                slope_error,
                slope_bar,
                slope_pass,
                swing,
                reference_swing,
                layer_swing,
                swing_bar,
                swing_pass,
                bound,
                bound_key,
                reference_bound,
                bound_bar,
                bound_pass,
                engine_corr,
                reference_corr,
                layer_corr,
                agreement,
                agreement_bar,
                agreement_pass,
                ild_swing,
                ild_floor,
                cue_is_readable,
                balance_vs_reference,
                neutral_target: METRIC_IS_NEUTRAL[m],
                gated_on_gradient,
                gradient,
                reference_gradient,
                layer_gradient,
                gradient_error,
                gradient_bar,
                gradient_pass,
            }
        })
        .collect()
}

/// One metric measured on the same music through three players: the engine, the
/// recordings, and the recordings' neighbouring velocity layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lines {
    pub engine: Vec<(u8, [f64; METRIC_COUNT])>,
    pub reference: Vec<(u8, [f64; METRIC_COUNT])>,
    pub layer: Vec<(u8, [f64; METRIC_COUNT])>,
}

impl Lines {
    pub fn new(
        engine: Vec<(u8, [f64; METRIC_COUNT])>,
        reference: Vec<(u8, [f64; METRIC_COUNT])>,
        layer: Vec<(u8, [f64; METRIC_COUNT])>,
    ) -> Self {
        Lines {
            engine,
            reference,
            layer,
        }
    }
}

/// The largest `|value|` in a set, and the key it belongs to.
fn worst_by<T>(rows: &[T], pick: impl Fn(&T) -> (u8, f64)) -> (u8, f64) {
    rows.iter().fold((0u8, 0.0f64), |best, row| {
        let (key, value) = pick(row);
        let value = value.abs();
        if value.is_finite() && value > best.1 {
            (key, value)
        } else {
            best
        }
    })
}

fn biggest(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0f64, f64::max)
}

/// How large the largest of `n` draws from `values` typically is.
///
/// The gate's own statistic is a **maximum over the line's five pitches**, and
/// the bar it is held against has to be the same order statistic or the
/// comparison is one of sample sizes rather than of instruments: the largest of
/// nine recorded keys is systematically bigger than the largest of five notes,
/// so a bar set on it forgives the engine an amount that grows with how many
/// keys the library happened to sample.
///
/// The matched statistic is the **median of the maximum of `n` draws**, which
/// is the `0.5^(1/n)` quantile of the distribution — 0.871 for five. Read off
/// the sorted magnitudes by linear interpolation, which is the ordinary
/// definition of a sample quantile and needs no distribution assumed.
///
/// Measured on the instrument this gate was widened for, this is what the
/// choice is worth: on the tail `hf` column the maximum over the register is
/// 6.75 dB and the matched quantile is 4.26, and the engine's own worst note
/// stood at 5.43 — so the maximum would have passed the note the listener
/// complained about and the matched statistic failed it. That is the whole
/// argument for taking the trouble, and the fix that followed it
/// (`DECISIONS.md` 335) took the same column to 3.76.
pub fn worst_of_n(values: &[f64], n: usize) -> f64 {
    let mut magnitudes: Vec<f64> = values
        .iter()
        .map(|v| v.abs())
        .filter(|v| v.is_finite())
        .collect();
    if magnitudes.is_empty() {
        return 0.0;
    }
    magnitudes.sort_by(f64::total_cmp);
    if magnitudes.len() == 1 || n == 0 {
        return magnitudes[magnitudes.len() - 1];
    }
    let quantile = 0.5f64.powf(1.0 / n as f64);
    let position = quantile * (magnitudes.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(magnitudes.len() - 1);
    let t = position - lower as f64;
    magnitudes[lower] + t * (magnitudes[upper] - magnitudes[lower])
}

/// A line through `points` resistant to one bad point: the median of every
/// pairwise slope, and the median offset about it.
pub fn theil_sen(points: &[(f64, f64)]) -> (f64, f64) {
    let mut slopes: Vec<f64> = Vec::new();
    for (i, &(x0, y0)) in points.iter().enumerate() {
        for &(x1, y1) in &points[i + 1..] {
            if (x1 - x0).abs() > 1e-9 {
                slopes.push((y1 - y0) / (x1 - x0));
            }
        }
    }
    let slope = median(&mut slopes);
    let slope = if slope.is_finite() { slope } else { 0.0 };
    let mut offsets: Vec<f64> = points.iter().map(|&(x, y)| y - slope * x).collect();
    let intercept = median(&mut offsets);
    (slope, if intercept.is_finite() { intercept } else { 0.0 })
}

/// A printable table of one comparison — the text the gate prints when it fails
/// and the driver prints always.
pub fn report(columns: &[Column]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    // Every column carries both halves and both are printed; which of them is a
    // verdict and which is context is `gated_on_balance` / `gated_on_spread`.
    // Printing only the gated half is what let `DECISIONS.md` 446's defect sit
    // under a green board — the number was never on the page.
    let verdict = |gated: bool, ok: bool| {
        match (gated, ok) {
            (false, _) => "  ....  ",
            (true, true) => "  pass  ",
            (true, false) => "  FAIL  ",
        }
    };
    for c in columns {
        let _ = writeln!(
            out,
            "{:<10} {:<4} {} {:+6.2} bar {:5.2} (two takes {:4.2}, x{:.2}){}\
|  stands out {:5.2} at {:<3} bar {:5.2} (register {:4.2}, worst {:4.2} at {}, take {:4.2} at {}){}\
|  seam {:5.2} at {:<3} floor {:4.2}",
            c.metric,
            c.window.name(),
            // `own` where the target is a neutral image and the number is the
            // engine's own median; `balance` where it is a distance from the
            // recording's. `DECISIONS.md` 466.
            if c.neutral_target { "own    " } else { "balance" },
            c.balance,
            c.balance_bar,
            c.balance_bar / ALLOWANCE,
            ALLOWANCE,
            verdict(c.gated_on_balance, c.balance_pass),
            c.standout,
            note_name(c.standout_key),
            c.bar,
            c.population_bar,
            c.population_standout,
            note_name(c.population_standout_key),
            c.take_scatter,
            note_name(c.take_scatter_key),
            verdict(c.gated_on_spread, c.spread_pass),
            c.seam,
            note_name(c.seam_key),
            c.seam_floor,
        );
        // **The line's own shape**, printed for every column and asserted where
        // a flag names it (`DECISIONS.md` 459). Printed always, for the reason
        // the balance half is: a number that is not on the page is a dimension
        // nobody is scoring.
        let _ = writeln!(
            out,
            "{:<15}   slope {:+7.3}/sm (rec {:+.3}, layer {:+.3}) err {:6.3} bar {:5.3}{}\
|  swing {:7.2} (rec {:5.2}) bar {:6.2}{}\
|  worst {:8.2} at {:<3} bar {:7.2}{}\
|  corr {:+.3} (rec {:+.3}) short by {:+.3} bar {:.3} [ild swing {:5.2} floor {:4.2}]{}",
            "",
            c.slope,
            c.reference_slope,
            c.layer_slope,
            c.slope_error,
            c.slope_bar,
            verdict(c.gated_on_slope, c.slope_pass),
            c.swing,
            c.reference_swing,
            c.swing_bar,
            verdict(c.gated_on_swing, c.swing_pass),
            c.bound,
            note_name(c.bound_key),
            c.bound_bar,
            verdict(c.gated_on_bound, c.bound_pass),
            c.engine_corr,
            c.reference_corr,
            c.agreement,
            c.agreement_bar,
            c.ild_swing,
            c.ild_floor,
            verdict(c.gated_on_agreement && c.cue_is_readable, c.agreement_pass),
        );
        // **The compass's own tilt** (`DECISIONS.md` 485), printed for every
        // column for the same reason and asserted only on `gradient`. It is a
        // slope over the *ladder*, so it is on its own line rather than beside
        // the four that are slopes over the tune.
        let _ = writeln!(
            out,
            "{:<15}   gradient {:+7.3}/sm over the ladder (rec {:+.3}, layer {:+.3}) \
err {:6.3} bar {:5.3}{}",
            "",
            c.gradient,
            c.reference_gradient,
            c.layer_gradient,
            c.gradient_error,
            c.gradient_bar,
            verdict(c.gated_on_gradient, c.gradient_pass),
        );
        let _ = writeln!(
            out,
            "{:<15}   line: key    engine  (resid)  recording  (resid)    layer     error",
            ""
        );
        for n in &c.notes {
            let _ = writeln!(
                out,
                "{:<15}         {:<4} {:7.2}  {:6.2}   {:8.2} {:7.2}  {:7.2}  {}",
                "",
                note_name(n.key),
                n.engine,
                n.engine_residual,
                n.reference,
                n.reference_residual,
                n.layer,
                if n.scored {
                    format!("{:8.2}", n.error)
                } else {
                    "transposed — unscored".to_string()
                },
            );
        }
        let _ = writeln!(
            out,
            "{:<15}   recorded keys: key    engine  recording  (resid)    layer   take   error   seam",
            ""
        );
        for p in &c.population {
            let _ = writeln!(
                out,
                "{:<15}                  {:<4} {:7.2}  {:8.2} {:7.2}  {:7.2} {:6.2} {:7.2} {:6.2}",
                "",
                note_name(p.key),
                p.engine,
                p.reference,
                p.reference_residual,
                p.layer,
                p.take_delta,
                p.error,
                p.seam
            );
        }
    }
    out
}

/// `C4` for 60.
pub use crate::realism::note_name;

/// **The recordings playing one of these lines**, cached to disk and aligned —
/// the one definition of the reference side, shared by the gate
/// (`tuner/tests/melody.rs`), the driver (`piano-tuner melody`) and the fit
/// (`piano-tuner mics`).
///
/// It is a function of the sampler, the library and the phrase, none of which
/// move when the engine does, so the three callers key on the same fingerprint
/// and can never be measuring two different trims of one take. It was three
/// copies of this function until the fit needed a fourth (`DECISIONS.md` 447)
/// — and a fit and a gate reading two different reference renders is the whole
/// failure mode item 416 named.
pub fn reference_line(
    sfz: &std::path::Path,
    data: &std::path::Path,
    phrase: &Phrase,
    name: &str,
    events: &[TimedEvent],
) -> Result<Audio, crate::Error> {
    let mut key = crate::cache::Fingerprint::new();
    key.str("tests/melody/reference")
        .u64(u64::from(crate::sampler::SAMPLER_VERSION))
        .file(sfz)?
        .u64(u64::from(crate::SAMPLE_RATE))
        .str(phrase.name)
        .str(name)
        .f64(phrase.duration_s);
    let path = crate::cache::reference_dir(data)
        .join(format!("melody-{}-{name}-{}.wav", phrase.name, key.hex()));
    let rendered = crate::cache::audio(&path, || {
        let mut sampler = crate::sampler::Sampler::new(sfz)?;
        sampler.render(events, phrase.duration_s)
    })?;
    Ok(align_reference(&rendered, phrase.events[0].time_s))
}

/// A rendered line cut so that its first note starts where the phrase says it
/// does.
///
/// Kept here so the gate and its driver align the reference the same way: the
/// sampler's recordings begin with their own pre-attack silence, and a per-note
/// window that did not remove it would read the note before.
pub fn align_reference(rendered: &Audio, first_onset_s: f64) -> Audio {
    let mono = rendered.fold_down();
    let sr = f64::from(rendered.sample_rate);
    let onset = crate::detect_onset(&mono, sr);
    let shift = onset - first_onset_s;
    let skip = (shift * sr).round().max(0.0) as usize;
    let channels: Vec<Vec<f32>> = rendered
        .channels
        .iter()
        .map(|c| c.iter().skip(skip).copied().collect())
        .collect();
    Audio::new(rendered.sample_rate, channels).unwrap_or_else(|_| rendered.clone())
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_channel_that_is_not_read_makes_the_per_channel_level_unread() {
        let tone: Vec<f32> = (0..4800)
            .map(|i| (std::f64::consts::TAU * 1000.0 * i as f64 / 48000.0).sin() as f32)
            .collect();
        let level = |channels: &[&[f32]]| a_weighted_channels_db(channels, 48000.0, Taper::Onset);
        let both = level(&[&tone, &tone]);
        assert!((both - a_weighted_db(&tone, 48000.0, Taper::Onset)).abs() < 1e-9);
        // a silent second channel halves the energy: 3 dB down, not unread
        let silent = vec![0.0f32; 4800];
        let half = level(&[&tone, &silent]);
        assert!((both - half - 10.0 * 2f64.log10()).abs() < 1e-9);
        // a short or corrupt one is not a level at all
        let short = vec![0.1f32; 32];
        assert!(level(&[&tone, &short]).is_nan());
        let mut corrupt = tone.clone();
        corrupt[100] = f32::NAN;
        assert!(level(&[&tone, &corrupt]).is_nan());
    }

    /// A steady tone reads one level whichever taper reads it and however long
    /// the span is, so the head and the tail columns are on one scale.
    #[test]
    fn a_steady_tones_level_is_its_own_whatever_reads_it() {
        let tone = |seconds: f64| -> Vec<f32> {
            (0..(seconds * 48000.0) as usize)
                .map(|i| 0.1 * (std::f64::consts::TAU * 1000.0 * i as f64 / 48000.0).sin() as f32)
                .collect()
        };
        // Its mean square, 0.1^2 / 2, of which the positive frequencies are half;
        // A-weighting is 0 dB at 1 kHz.
        let want = 10.0 * (0.1f64.powi(2) / 4.0).log10();
        for seconds in [0.05, 0.4, 0.45, 1.5] {
            for taper in [Taper::Onset, Taper::Sustain] {
                let got = a_weighted_db(&tone(seconds), 48000.0, taper);
                assert!((got - want).abs() < 0.05, "{taper:?} over {seconds} s: {got:.2} against {want:.2}");
            }
        }
    }

    /// The melody board's `loudness`: a note whose attack is 12 dB louder reads
    /// louder. Two notes with one sustain, one of them with a 25 ms knock on
    /// the front carrying four times the sustain's energy: 7 dB apart.
    #[test]
    fn the_head_loudness_counts_the_attack() {
        let sr = 48_000.0;
        let note = |knock: f64| -> Audio {
            let x: Vec<f32> = (0..(1.2 * sr) as usize)
                .map(|i| {
                    let t = i as f64 / sr - 0.1;
                    if t < 0.0 {
                        return 0.0;
                    }
                    let a = 0.05 + if t < 0.025 { knock } else { 0.0 };
                    // Above ONSET_BAND_HZ, where the board looks for a strike.
                    (a * (std::f64::consts::TAU * 4000.0 * t).sin()) as f32
                })
                .collect();
            Audio::new(48_000, vec![x.clone(), x]).expect("a stereo note")
        };
        let line = [LineNote { onset_s: 0.1, key: 72, held_s: 1.0 }];
        let read = |knock: f64| {
            measure_line(&note(knock), sr, &line, &|_| vec![4000.0], Window::Head)[0].loudness_db
        };
        let sustain_energy = 0.05f64.powi(2) * 0.40;
        let knock = (4.0 * sustain_energy / 0.025).sqrt() - 0.05;
        let rise = read(knock) - read(0.0);
        assert!((rise - 10.0 * 5f64.log10()).abs() < 0.5, "the attack is worth {rise:+.2} dB");
    }

    #[test]
    fn the_soprano_line_is_the_excerpts_own_melody() {
        let excerpt = realism::excerpt();
        let soprano = soprano();
        // Every note the soprano plays is a note the excerpt plays, at the same
        // instant, at the same velocity.
        let mut excerpt_notes: Vec<(u64, u8, u8)> = excerpt
            .events
            .iter()
            .filter_map(|e| match e.event {
                SamplerEvent::NoteOn { key, vel } => {
                    Some(((e.time_s * 1e6).round() as u64, key, vel))
                }
                _ => None,
            })
            .collect();
        excerpt_notes.sort_unstable();
        for e in &soprano.events {
            if let SamplerEvent::NoteOn { key, vel } = e.event {
                let want = ((e.time_s * 1e6).round() as u64, key, vel);
                assert!(
                    excerpt_notes.contains(&want),
                    "the soprano plays {key} at {:.3} s and the excerpt does not",
                    e.time_s
                );
            }
        }
        assert_eq!(soprano.note_count(), realism::ODE_MELODY.len());
        // And nothing else: no pedal, no harmony.
        assert!(soprano
            .events
            .iter()
            .all(|e| matches!(e.event, SamplerEvent::NoteOn { .. } | SamplerEvent::NoteOff { .. })));
        assert_eq!(line_keys(), vec![60, 62, 64, 65, 67]);
    }

    #[test]
    fn the_two_passing_notes_are_the_only_ones_left_out() {
        let notes = line_notes();
        let short: Vec<u8> = notes
            .iter()
            .filter(|n| !n.measurable())
            .map(|n| n.key)
            .collect();
        assert_eq!(short, vec![62, 60]);
        assert_eq!(notes.iter().filter(|n| n.measurable()).count(), 28);
    }

    /// The library this crate is measured against: one key every minor third.
    fn salamander_keys() -> RecordedKeys {
        RecordedKeys::from_keys(&(21u8..=108).step_by(3).collect::<Vec<u8>>())
    }

    /// The columns gated on evenness, which is every one but `strike`: the
    /// three texture metrics answer "does a note stand out" and the balance
    /// column answers "is the mechanism as loud as the piano's", so a fixture
    /// built to exercise one of them says nothing about the other.
    /// The columns whose verdict is the line's own evenness: not the balances,
    /// and not the one column gated on its seam (`METRIC_IS_SEAM`), which is
    /// scored on the recorded keys like a balance and reads its answer off a
    /// different statistic of them.
    /// The columns with no recording in them at all — `roughness`, `wobble`,
    /// `hf` — which is what every test below is about.
    ///
    /// Written as `!METRIC_IS_BALANCE` rather than as "not gated on a balance
    /// or a seam", which is what it said until item 459: a column that is a
    /// comparison with the recording but takes its verdict on some *other*
    /// statistic of that comparison — `comb`'s slope, `cue`'s agreement — is
    /// still a comparison with the recording, and a synthetic line built to
    /// exercise an evenness verdict says nothing about it.
    fn evenness(columns: Vec<Column>) -> Vec<Column> {
        columns
            .into_iter()
            .filter(|c| {
                METRICS
                    .iter()
                    .position(|m| *m == c.metric)
                    .is_some_and(|i| !METRIC_IS_BALANCE[i])
            })
            .collect()
    }

    /// The column named, whatever the window.
    fn named(columns: &[Column], metric: &str) -> Column {
        columns
            .iter()
            .find(|c| c.metric == metric)
            .expect("a named column")
            .clone()
    }

    /// Five pitches, every metric alike, on a rising register trend of `slope` per
    /// semitone; `bump` is added to the engine's C4 alone.
    fn lines(bump: f64, slope: f64) -> Lines {
        let keys = [60u8, 62, 64, 65, 67];
        let reference: Vec<(u8, [f64; METRIC_COUNT])> = keys
            .iter()
            .map(|&k| (k, [slope * f64::from(k - 60); METRIC_COUNT]))
            .collect();
        // The neighbouring velocity layer: the piano again, on its own line.
        let layer = reference.clone();
        // The engine is the same line 3 dB smoother — a voicing offset — plus a
        // bump on one note.
        let mut engine: Vec<(u8, [f64; METRIC_COUNT])> = reference
            .iter()
            .map(|&(k, v)| (k, v.map(|x| x - 3.0)))
            .collect();
        engine[0].1 = engine[0].1.map(|x| x + bump);
        Lines::new(engine, reference, layer)
    }

    /// The recorded-key population that sets the bars: nine takes on a straight
    /// register trend, the engine parallel to them `offset` dB below, with
    /// `scatter` on one recording and `take` between one key's two takes.
    fn population(slope: f64, offset: f64, scatter: f64, take: f64) -> Lines {
        // Eight keys off the trend by `scatter` and one on it, so that the
        // matched quantile of the magnitudes is `scatter` exactly however the
        // interpolation lands, and the median offset is still zero.
        const PATTERN: [f64; 9] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0];
        let keys: Vec<u8> = (51u8..=75).step_by(3).collect();
        let engine: Vec<(u8, [f64; METRIC_COUNT])> = keys
            .iter()
            .map(|&k| (k, [slope * (f64::from(k) - 60.0) - offset; METRIC_COUNT]))
            .collect();
        let reference: Vec<(u8, [f64; METRIC_COUNT])> = keys
            .iter()
            .zip(PATTERN)
            .map(|(&k, p)| (k, [slope * (f64::from(k) - 60.0) + scatter * p; METRIC_COUNT]))
            .collect();
        let mut layer = reference.clone();
        layer[5].1 = layer[5].1.map(|x| x + take);
        Lines::new(engine, reference, layer)
    }

    #[test]
    fn a_uniform_offset_and_a_register_trend_are_not_a_note_standing_out() {
        let line = lines(0.0, 0.7);
        let pop = population(0.7, 3.0, 0.0, 0.0);
        for c in evenness(compare(Window::Head, &line, &pop, &salamander_keys())) {
            assert!(
                c.standout < 1e-9 && c.seam.abs() < 1e-9,
                "{} reads {:.3} on a line that is 3 dB down and perfectly parallel",
                c.metric,
                c.standout
            );
        }
    }

    #[test]
    fn one_note_off_the_trend_is_the_note_that_is_named() {
        let line = lines(4.0, 0.7);
        // A piano whose own register scatters 1 dB and whose takes agree to
        // 0.5 dB: a 4 dB note on the engine's line does not belong.
        let pop = population(0.7, 3.0, 1.0, 0.5);
        for c in evenness(compare(Window::Head, &line, &pop, &salamander_keys())) {
            assert_eq!(c.standout_key, 60, "{}", c.metric);
            assert!(
                (c.standout - 4.0).abs() < 1e-9,
                "{} {:.3}",
                c.metric,
                c.standout
            );
            assert!(!c.pass, "{} passed a 4 dB bump at a bar of {:.2}", c.metric, c.bar);
        }
    }

    #[test]
    fn the_bar_is_the_recorded_registers_own_scatter_and_never_under_one_keys_two_takes() {
        let line = lines(4.0, 0.0);
        // The register itself has a 5 dB note in it: the engine having a 4 dB
        // one is not news.
        for c in evenness(compare(
            Window::Head,
            &line,
            &population(0.0, 3.0, 5.0, 0.0),
            &salamander_keys(),
        )) {
            assert!(
                (c.population_bar - 5.0).abs() < 1e-6,
                "{} {:.3}",
                c.metric,
                c.population_bar
            );
            assert!(c.pass, "{} failed at a bar of {:.2}", c.metric, c.bar);
        }
        // With an even register, one key's two takes are what is left.
        for c in evenness(compare(
            Window::Head,
            &line,
            &population(0.0, 3.0, 0.0, 6.0),
            &salamander_keys(),
        )) {
            assert!((c.take_scatter - 6.0).abs() < 1e-9, "{} {:.3}", c.metric, c.take_scatter);
            assert!((c.bar - 6.0 * ALLOWANCE).abs() < 1e-9, "{} {:.3}", c.metric, c.bar);
            assert!(c.pass, "{} failed 4 dB against a 6 dB take floor", c.metric);
        }
    }

    #[test]
    fn the_balance_column_is_scored_on_the_recorded_keys_and_not_on_the_line() {
        // The line is 4 dB out at C4 and the register is even, so the evenness
        // gate has something to say and the balance gate has nothing: the
        // engine sits exactly on the recordings at every recorded key.
        // Every recorded key one decibel from its own other take, which is what
        // sets this column's bar; `population`'s own fixture moves one key, and
        // a median over nine reads that as zero.
        let takes = |offset: f64, take: f64| -> Lines {
            let keys: Vec<u8> = (51u8..=75).step_by(3).collect();
            let engine: Vec<(u8, [f64; METRIC_COUNT])> =
                keys.iter().map(|&k| (k, [-offset; METRIC_COUNT])).collect();
            let reference: Vec<(u8, [f64; METRIC_COUNT])> = keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect();
            let layer: Vec<(u8, [f64; METRIC_COUNT])> = keys.iter().map(|&k| (k, [take; METRIC_COUNT])).collect();
            Lines::new(engine, reference, layer)
        };
        let line = lines(4.0, 0.0);
        let pop = takes(0.0, 1.0);
        let strike = compare(Window::Head, &line, &pop, &salamander_keys())
            .into_iter()
            .find(|c| c.metric == "strike")
            .expect("the balance column");
        assert!(strike.gated_on_balance);
        assert!(strike.balance.abs() < 1e-9, "{:.3}", strike.balance);
        assert!((strike.balance_bar - 1.0 * ALLOWANCE).abs() < 1e-9);
        assert!(strike.pass, "an engine on top of the recordings failed");
        // The 4 dB note of the *line* is the evenness number and it is printed
        // rather than gated: the balance column does not fail on it.
        assert!((strike.standout - 4.0).abs() < 1e-9);

        // Now the engine is 3 dB from the piano at every recorded key with the
        // same 1 dB between two takes of one of them. That is the balance, and
        // it fails.
        let off = compare(Window::Head, &line, &takes(3.0, 1.0), &salamander_keys())
            .into_iter()
            .find(|c| c.metric == "strike")
            .expect("the balance column");
        assert!((off.balance + 3.0).abs() < 1e-9, "{:.3}", off.balance);
        assert!(!off.pass, "3 dB from the piano passed a bar of {:.2}", off.balance_bar);
        // And the sign is kept: which way the mechanism is wrong is the whole
        // attribution.
        assert!(off.balance < 0.0);
    }

    /// **A tail carries none of the balance metrics**, and the count is
    /// derived from [`METRIC_IS_BALANCE`] rather than written down, because
    /// the version of this test that wrote `METRICS.len() - 1` went red the
    /// day item 394 added a second balance metric — `channel` — and stayed red
    /// while saying nothing about the rule it was there to pin.
    ///
    /// The rule is the one at [`compare`]'s own filter: a balance metric is
    /// scored against the recording's own value at the same note, and the tail
    /// window is 0.5-2.0 s after a strike, where neither a hammer's burst nor
    /// two capsules' view of one is still the thing being measured.
    #[test]
    fn a_tail_has_no_strike_in_it() {
        let line = lines(0.0, 0.0);
        let pop = population(0.0, 0.0, 0.0, 0.0);
        let head = compare(Window::Head, &line, &pop, &salamander_keys());
        let tail = compare(Window::Tail, &line, &pop, &salamander_keys());
        let balances = METRIC_IS_BALANCE.iter().filter(|&&b| b).count();
        assert!(balances >= 2, "this test stops meaning anything at one");
        assert_eq!(head.len(), METRICS.len());
        assert_eq!(tail.len(), METRICS.len() - balances);
        for (m, &is_balance) in METRIC_IS_BALANCE.iter().enumerate() {
            assert_eq!(
                tail.iter().any(|c| c.metric == METRICS[m]),
                !is_balance,
                "{} is in the tail and should not be, or is not and should be",
                METRICS[m]
            );
        }
    }

    /// **`balance` is the one column that asserts both halves**, and each half
    /// is asserted on material the other cannot see.
    ///
    /// `DECISIONS.md` 446. A uniform lean is invisible to the spread half — it
    /// moves every note of the line by the same amount, and a departure from
    /// the line's own trend is unmoved by a constant. Note-to-note jumps that
    /// cancel are invisible to the balance half — the median over the recorded
    /// keys of `engine − recording` is zero when the engine leans one way at
    /// half of them and the other way at the rest. A column carrying only one
    /// of the two verdicts passes an instrument the other convicts, so this
    /// test builds both instruments and asserts that this column fails on each.
    ///
    /// **Since `DECISIONS.md` 466 the balance half is a median magnitude
    /// against a neutral target, and the second instrument is where that shows:
    /// the jumps still cancel in `Column::balance_vs_reference` — the statistic
    /// item 446 wrote, still computed and still asserted here — and they no
    /// longer cancel in the verdict.** The two halves remain two questions
    /// ("how far from centre is a typical note" against "how far does one note
    /// stand from this line's own trend"); what changed is that the first one
    /// stopped being blind to a sign.
    #[test]
    fn the_balance_column_fails_on_a_uniform_lean_and_on_jumps_that_cancel() {
        let keys: Vec<u8> = (51u8..=75).step_by(3).collect();
        // A piano whose two capsules agree with themselves to 0.2 dB and whose
        // register carries no trend: the honest floor under both halves.
        let rows = |values: &dyn Fn(u8) -> f64| -> Lines {
            let engine: Vec<(u8, [f64; METRIC_COUNT])> =
                keys.iter().map(|&k| (k, [values(k); METRIC_COUNT])).collect();
            let reference: Vec<(u8, [f64; METRIC_COUNT])> = keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect();
            let layer: Vec<(u8, [f64; METRIC_COUNT])> = keys.iter().map(|&k| (k, [0.2; METRIC_COUNT])).collect();
            Lines::new(engine, reference, layer)
        };
        let line_rows = |values: &dyn Fn(u8) -> f64| -> Lines {
            let line_keys = [60u8, 62, 64, 65, 67];
            let engine: Vec<(u8, [f64; METRIC_COUNT])> =
                line_keys.iter().map(|&k| (k, [values(k); METRIC_COUNT])).collect();
            let reference: Vec<(u8, [f64; METRIC_COUNT])> =
                line_keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect();
            Lines::new(engine, reference.clone(), reference)
        };

        // (a) The instrument of the finding: every note of the line leaning
        // +7 dB where the recording leans −1.5, and leaning it *evenly*.
        let uniform = &|_: u8| 7.0;
        let lean = named(
            &compare(
                Window::Head,
                &line_rows(uniform),
                &rows(uniform),
                &salamander_keys(),
            ),
            "balance",
        );
        assert!(lean.gated_on_balance && lean.gated_on_spread);
        assert!((lean.balance - 7.0).abs() < 1e-9, "{:.3}", lean.balance);
        assert!(
            lean.standout.abs() < 1e-9,
            "a uniform lean stands out {:.3}, so the spread half can see it and \
             this test proves nothing",
            lean.standout
        );
        assert!(!lean.balance_pass, "a 7 dB lean passed {:.2}", lean.balance_bar);
        assert!(lean.spread_pass);
        assert!(!lean.pass, "the column passed on the defect it was written for");

        // (b) The other instrument: jumps of ±6 dB that a median reads as zero.
        // +6, −6, 0 repeating over the register: nine keys, three of each, so
        // the median is exactly zero and the note-to-note jumps are 12 dB.
        let jumpy = &|k: u8| [6.0, -6.0, 0.0][(usize::from(k).saturating_sub(51) / 3) % 3];
        let jumps = named(
            &compare(
                Window::Head,
                &line_rows(jumpy),
                &rows(jumpy),
                &salamander_keys(),
            ),
            "balance",
        );
        assert!(
            jumps.balance_vs_reference.abs() < 1e-9,
            "the jumps did not cancel in the median against the recording \
             ({:.3}), so the half item 446 wrote can see them and this test \
             proves nothing",
            jumps.balance_vs_reference
        );
        // **What item 466 changed, in one assertion.** The verdict is now the
        // median *magnitude* of the engine's own image, and ±6 dB of jumps do
        // not cancel in it: 6.00 against a bar the fixture puts at 1.25. The
        // spread half below still convicts them too — the two are not one
        // verdict written twice, they are "how far from centre is a typical
        // note" and "how far does one note stand from this line's own trend" —
        // but the median no longer *passes* an instrument the ear would not.
        assert!(
            (jumps.balance - 6.0).abs() < 1e-9,
            "the jumps cancel in the neutral median too ({:.3})",
            jumps.balance
        );
        assert!(!jumps.balance_pass);
        assert!(jumps.standout > 5.0, "{:.3}", jumps.standout);
        assert!(!jumps.spread_pass, "±6 dB of jumps passed {:.2}", jumps.bar);
        assert!(!jumps.pass);

        // And the control both halves have to agree on: an engine that is the
        // recording passes.
        let same = &|_: u8| 0.0;
        let control = named(
            &compare(
                Window::Head,
                &line_rows(same),
                &rows(same),
                &salamander_keys(),
            ),
            "balance",
        );
        assert!(control.pass, "an engine on top of the recording failed");
    }

    /// The measurement itself: a note panned into one loudspeaker reads the pan,
    /// at the fundamental and not at whatever else is in the window.
    #[test]
    fn the_fundamental_balance_reads_the_pan_at_f0_and_not_the_rest_of_the_note() {
        let sr = 48_000.0;
        let n = (0.37 * sr) as usize;
        let (f0, upper) = (261.6, 2_093.0);
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sr;
            let fundamental = (std::f64::consts::TAU * f0 * t).sin();
            let partial = (std::f64::consts::TAU * upper * t).sin();
            // The fundamental 6 dB into the left; the upper partial 6 dB into
            // the right, and twice as loud, so a broadband reading would call
            // this pair right-leaning.
            left.push((0.5 * fundamental + 2.0 * 0.25 * partial) as f32);
            right.push((0.25 * fundamental + 2.0 * 0.5 * partial) as f32);
        }
        let at_f0 = fundamental_balance_db(&left, &right, f0, sr);
        assert!((at_f0 - 6.02).abs() < 0.2, "{at_f0:.2} dB at the fundamental");
        let at_partial = fundamental_balance_db(&left, &right, upper, sr);
        assert!((at_partial + 6.02).abs() < 0.2, "{at_partial:.2} dB at k8");
        // The same signal in both channels leans nowhere, whatever it is.
        assert!(fundamental_balance_db(&left, &left, f0, sr).abs() < 1e-9);
    }

    /// **The splitting measurement itself** (`DECISIONS.md` 451): a note whose
    /// fundamental is panned one way and whose overtones are panned the other
    /// reads the distance between the two, and a note panned *whole* reads
    /// nothing at all.
    ///
    /// The second half is the one worth having. `balance` and `splitting` are
    /// two different questions about the same pair of channels, and a column
    /// that could not tell a panned note from a split one would be a second
    /// copy of the first question.
    #[test]
    fn the_split_reads_the_fundamental_against_its_own_overtones_and_not_the_pan() {
        let sr = 48_000.0;
        let n = (0.37 * sr) as usize;
        let f0 = 261.6;
        let hz: Vec<f64> = (1..=8).map(|k| f0 * k as f64).collect();
        // `gains` gives each partial's (left, right) amplitude.
        let build = |gains: &dyn Fn(usize) -> (f64, f64)| -> (Vec<f32>, Vec<f32>) {
            let (mut left, mut right) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for i in 0..n {
                let t = i as f64 / sr;
                let (mut l, mut r) = (0.0, 0.0);
                for (k, &f) in hz.iter().enumerate() {
                    let s = (std::f64::consts::TAU * f * t).sin();
                    let (gl, gr) = gains(k + 1);
                    l += gl * s;
                    r += gr * s;
                }
                left.push(l as f32);
                right.push(r as f32);
            }
            (left, right)
        };

        // (a) The defect's own shape: the fundamental 6 dB into the left, every
        // overtone 6 dB into the right. The split is the twelve decibels
        // between them and nothing here is a level.
        let (left, right) = build(&|k| if k == 1 { (0.5, 0.25) } else { (0.125, 0.25) });
        let split = image_split_db(&left, &right, &hz, sr);
        assert!((split - 12.04).abs() < 0.3, "{split:.2} dB across the note");

        // (b) The whole note panned together — which is what `balance` is for.
        // Every partial 6 dB left, so the pan is large and the split is zero.
        let (left, right) = build(&|_| (0.5, 0.25));
        let panned = image_split_db(&left, &right, &hz, sr);
        assert!(
            panned.abs() < 0.3,
            "a note panned whole reads {panned:.2} dB of splitting"
        );
        assert!(
            (fundamental_balance_db(&left, &right, f0, sr) - 6.02).abs() < 0.2,
            "and it has to be a pan, or (b) proves nothing"
        );

        // (c) A pair that is one signal twice is at one place by construction.
        assert!(image_split_db(&left, &left, &hz, sr).abs() < 1e-9);

        // (d) **The weights.** A partial that is not sounding is a ratio of two
        // noise floors — an arbitrary number with nothing in it — and must
        // weigh nothing. Here k3 and k4 are 60 dB down and hard right while k2
        // carries the note: the answer must be k2's, not a third of it.
        let (left, right) = build(&|k| match k {
            1 => (0.5, 0.25),
            2 => (0.125, 0.25),
            3 | 4 => (1e-4, 1e-2),
            _ => (0.0, 0.0),
        });
        let weighted = image_split_db(&left, &right, &hz, sr);
        assert!(
            (weighted - 12.04).abs() < 0.6,
            "{weighted:.2} dB — the silent partials moved the mean"
        );
    }

    /// **The two halves of one reading**: `splitting` is `balance − comb`, on
    /// the same signal, exactly (`DECISIONS.md` 459).
    ///
    /// This is not an implementation detail, it is the reason the column had to
    /// be written: the board scored the *difference* between where a note's
    /// pitch sits and where its colour sits, plus one of the two positions, and
    /// left the other unscored — so a mechanism that moved both together was
    /// invisible to all three columns at once.
    #[test]
    fn the_split_is_the_fundamentals_place_minus_the_overtones_own() {
        let sr = 48_000.0;
        let n = (0.37 * sr) as usize;
        let f0 = 261.6;
        let hz: Vec<f64> = (1..=8).map(|k| f0 * k as f64).collect();
        let (mut left, mut right) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let t = i as f64 / sr;
            let (mut l, mut r) = (0.0, 0.0);
            for (k, &f) in hz.iter().enumerate() {
                let s = (std::f64::consts::TAU * f * t).sin();
                // The fundamental hard left, the overtones drifting right with
                // frequency: a note that is panned *and* combed.
                let (gl, gr) = if k == 0 {
                    (0.6, 0.2)
                } else {
                    (0.3 / (k as f64), 0.1 * k as f64)
                };
                l += gl * s;
                r += gr * s;
            }
            left.push(l as f32);
            right.push(r as f32);
        }
        let balance = fundamental_balance_db(&left, &right, f0, sr);
        let comb = overtone_image_db(&left, &right, &hz, sr);
        let split = image_split_db(&left, &right, &hz, sr);
        assert!(
            (split - (balance - comb)).abs() < 1e-9,
            "splitting {split:.4} is not balance {balance:.4} minus comb {comb:.4}"
        );
        // And the two positions are genuinely different numbers here, or the
        // identity above would be a statement about nothing.
        assert!(
            (balance - comb).abs() > 3.0,
            "the fixture does not separate the pitch's place from the colour's"
        );
    }

    /// **The interchannel time is the delay that was put there**, in the sign
    /// this board reads it in: positive means the left channel leads
    /// (`DECISIONS.md` 459).
    #[test]
    fn the_cue_reads_the_delay_between_the_two_channels_and_its_sign() {
        let sr = 48_000.0;
        let f0 = 261.6;
        let n = (0.37 * sr) as usize;
        let tone = |shift_s: f64| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let t = i as f64 / sr - shift_s;
                    (std::f64::consts::TAU * f0 * t).sin() as f32
                })
                .collect()
        };
        let flat = tone(0.0);
        // (a) The right channel late by 300 µs: the left leads, so the reading
        // is +300.
        let late = tone(300e-6);
        let itd = fundamental_itd_us(&flat, &late, f0, sr);
        assert!((itd - 300.0).abs() < 5.0, "{itd:.1} µs for a 300 µs lead");
        // (b) And the other way round, or the sign is not being read at all.
        let other = fundamental_itd_us(&late, &flat, f0, sr);
        assert!((other + 300.0).abs() < 5.0, "{other:.1} µs for a 300 µs lag");
        // (c) A pan-pot puts one signal in both channels at two levels: no
        // time difference at all, at any pan. This is the control that makes
        // the column a statement about a *spaced* pair.
        let quiet: Vec<f32> = flat.iter().map(|&v| 0.25 * v).collect();
        let panned = fundamental_itd_us(&flat, &quiet, f0, sr);
        assert!(panned.abs() < 1e-6, "a pan-pot reads {panned:.3} µs");
        assert!(
            fundamental_balance_db(&flat, &quiet, f0, sr) > 6.0,
            "and it has to be a pan, or (c) proves nothing"
        );
    }

    /// **A ramp across the tune is exactly what the board's other three
    /// verdicts cannot see** (`DECISIONS.md` 459), and this is the arithmetic
    /// of it rather than an argument about it.
    ///
    /// The engine's line is tilted about the middle of the tune and the
    /// recording's is flat. The median error is **zero** — a centred ramp
    /// cancels in it — the residual about the line's own Theil-Sen trend is
    /// **zero**, because the ramp *is* the trend, and the seam is zero for the
    /// same reason the median is. The slope reads the whole of it.
    #[test]
    fn a_centred_ramp_moves_the_slope_and_leaves_the_median_and_the_residual() {
        let line_keys = [60u8, 62, 64, 65, 67];
        // 2 dB per semitone about the tune's own median pitch.
        let tilt = |k: u8| 2.0 * (f64::from(k) - 64.0);
        let line = Lines::new(
            line_keys.iter().map(|&k| (k, [tilt(k); METRIC_COUNT])).collect(),
            line_keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect(),
            line_keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect(),
        );
        let keys: Vec<u8> = (51u8..=75).step_by(3).collect();
        let pop = Lines::new(
            keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect(),
            keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect(),
            keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect(),
        );
        let columns = compare(Window::Head, &line, &pop, &salamander_keys());
        let comb = named(&columns, "comb");
        assert!(
            comb.balance_vs_reference.abs() < 1e-9,
            "the median error reads {:+.3} on a centred ramp",
            comb.balance_vs_reference
        );
        // **And the median *magnitude* does not cancel it, which is why item
        // 466's neutral columns take one**: the same five notes read 4.00 by
        // magnitude where they read 0.00 signed. It is still not this column's
        // verdict — `comb` takes the slope and the swing — but it is the
        // difference between a target of zero that can be gamed by alternating
        // signs and one that cannot.
        assert!(
            (comb.balance - 4.0).abs() < 1e-9,
            "the median magnitude reads {:+.3} on a ±4 dB centred ramp",
            comb.balance
        );
        assert!(
            comb.standout < 1e-9,
            "the residual about the line's own trend reads {:.3} on a ramp",
            comb.standout
        );
        assert!(
            comb.seam.abs() < 1e-9,
            "the seam reads {:+.3} on a ramp the ladder does not carry",
            comb.seam
        );
        assert!(
            (comb.slope - 2.0).abs() < 1e-9 && (comb.slope_error - 2.0).abs() < 1e-9,
            "the slope reads {:+.3}/semitone where the line tilts by 2.0",
            comb.slope
        );
        assert!(
            (comb.swing - 14.0).abs() < 1e-9,
            "the swing reads {:.3} where the line spans seven semitones at 2 dB each",
            comb.swing
        );
        assert!(!comb.pass, "a 14 dB ramp across the tune passes `comb`");
    }

    /// **`splitting` is scored on the tune's own five pitches, transposed
    /// reference notes included** ([`METRIC_ON_LINE`], `DECISIONS.md` 451), and
    /// every other balance column on this board is not.
    ///
    /// The rule is a policy and policies drift, so it is pinned here rather
    /// than left to the report to reveal: `strike`, `channel` and `balance`
    /// score the one recorded key of the line and take their median over the
    /// recorded ladder; `splitting` scores all five and takes its median over
    /// the line.
    #[test]
    fn only_the_splitting_column_scores_the_lines_transposed_notes() {
        // A line the engine gets wrong by +8 dB at every pitch, over a ladder
        // it gets exactly right. A ladder-scored column reads zero; a
        // line-scored one reads eight.
        let line_keys = [60u8, 62, 64, 65, 67];
        let line = Lines::new(
            line_keys.iter().map(|&k| (k, [8.0; METRIC_COUNT])).collect(),
            line_keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect(),
            line_keys.iter().map(|&k| (k, [0.1; METRIC_COUNT])).collect(),
        );
        let keys: Vec<u8> = (51u8..=75).step_by(3).collect();
        let pop = Lines::new(
            keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect(),
            keys.iter().map(|&k| (k, [0.0; METRIC_COUNT])).collect(),
            keys.iter().map(|&k| (k, [0.1; METRIC_COUNT])).collect(),
        );
        let columns = compare(Window::Head, &line, &pop, &salamander_keys());
        for c in columns.iter().filter(|c| c.gated_on_balance) {
            let on_line = c.metric == "splitting";
            assert_eq!(
                on_line,
                METRIC_ON_LINE[METRICS.iter().position(|&m| m == c.metric).expect("a metric")],
                "{} disagrees with METRIC_ON_LINE",
                c.metric
            );
            if on_line {
                assert!(
                    (c.balance - 8.0).abs() < 1e-9,
                    "{} took its balance off the ladder ({:.3}) and should take it off \
                     the line",
                    c.metric,
                    c.balance
                );
                assert!(
                    c.notes.iter().all(|n| n.scored && n.error.is_finite()),
                    "{} left a transposed note unscored",
                    c.metric
                );
                assert!(c.transposed_keys() == vec![62, 64, 65, 67]);
            } else {
                assert!(
                    c.balance.abs() < 1e-9,
                    "{} took its balance off the line ({:.3}) and should take it off \
                     the ladder",
                    c.metric,
                    c.balance
                );
                assert!(
                    c.notes.iter().filter(|n| n.scored).count() == 1,
                    "{} scores a transposed note",
                    c.metric
                );
            }
        }
    }

    #[test]
    fn the_clone_line_would_have_set_a_bar_the_recorded_register_refuses() {
        // Four of the line's five reference notes are transpositions of two
        // recordings, so the reference line is smooth by construction: its own
        // worst note is 0 dB off its trend. The old bar was that number.
        let line = lines(4.0, 0.7);
        let pop = population(0.7, 3.0, 1.0, 0.5);
        for c in evenness(compare(Window::Head, &line, &pop, &salamander_keys())) {
            assert!(
                c.clone_standout < 1e-9,
                "{} clone line stands out {:.3}",
                c.metric,
                c.clone_standout
            );
            assert!(
                c.bar > 1.0,
                "{} bar {:.3} did not come off the recorded register",
                c.metric,
                c.bar
            );
        }
    }

    #[test]
    fn only_the_lines_recorded_key_carries_a_per_note_error() {
        let line = lines(4.0, 0.7);
        let pop = population(0.7, 3.0, 1.0, 0.5);
        for c in evenness(compare(Window::Head, &line, &pop, &salamander_keys())) {
            assert_eq!(c.transposed_keys(), vec![62, 64, 65, 67], "{}", c.metric);
            let scored: Vec<u8> = c
                .notes
                .iter()
                .filter(|n| n.recorded)
                .map(|n| n.key)
                .collect();
            assert_eq!(scored, vec![60], "{}", c.metric);
            for n in &c.notes {
                assert_eq!(
                    n.error.is_finite(),
                    n.recorded,
                    "{} at {}: error {:?} on a {} note",
                    c.metric,
                    note_name(n.key),
                    n.error,
                    if n.recorded { "recorded" } else { "transposed" }
                );
            }
            assert_eq!(c.line_error.map(|(k, _)| k), Some(60), "{}", c.metric);
        }
    }

    #[test]
    fn the_seam_is_measured_where_both_sides_are_the_same_note() {
        let line = lines(0.0, 0.0);
        let mut pop = population(0.0, 3.0, 0.0, 0.5);
        // One recorded key the engine gets wrong by 4 dB more than the rest.
        pop.engine[3].1 = pop.engine[3].1.map(|x| x + 4.0);
        for c in evenness(compare(Window::Head, &line, &pop, &salamander_keys())) {
            assert_eq!(c.seam_key, 60, "{}", c.metric);
            assert!((c.seam - 4.0).abs() < 1e-9, "{} {:.3}", c.metric, c.seam);
            assert!(
                c.seam > 4.0 * c.seam_floor,
                "{} reads a 4 dB seam as {:.2} against a floor of {:.2}",
                c.metric,
                c.seam,
                c.seam_floor
            );
        }
    }

    #[test]
    fn the_recorded_keys_of_the_melodys_register_are_the_ladders_own() {
        let keys = ladder_keys(&salamander_keys(), &line_keys());
        assert_eq!(keys, vec![51, 54, 57, 60, 63, 66, 69, 72, 75]);
        // At tempo, up and back down: two contexts for every key.
        let fast = ladder(&keys, Window::Head);
        assert_eq!(fast.note_count(), 2 * keys.len() - 1);
        // Slowly, once up: with every note alone there is no context to average.
        let slow = ladder(&keys, Window::Tail);
        assert_eq!(slow.note_count(), keys.len());
        for phrase in [&fast, &slow] {
            assert!(phrase.events.iter().all(|e| matches!(
                e.event,
                SamplerEvent::NoteOn { .. } | SamplerEvent::NoteOff { .. }
            )));
        }
    }

    /// A tail is only a tail when it is the note's own. On the slow line every
    /// note is let go before the next one is struck, so nothing else is
    /// sounding inside [`TAIL_WINDOW_S`] — which is the property the melody's
    /// own tempo cannot have.
    #[test]
    fn no_note_of_the_slow_line_sounds_inside_another_ones_tail() {
        let notes = slow_line_notes();
        assert_eq!(notes.len(), TAIL_PASSES * line_keys().len());
        assert!(notes.iter().all(LineNote::measurable));
        // The pitches, in the order the tune first sounds them.
        assert_eq!(
            notes.iter().take(5).map(|n| n.key).collect::<Vec<u8>>(),
            vec![64, 65, 67, 62, 60]
        );
        for pair in notes.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            assert!(
                a.onset_s + a.held_s <= b.onset_s,
                "{} is still held when {} is struck",
                note_name(a.key),
                note_name(b.key)
            );
            assert!(
                b.onset_s >= a.onset_s + TAIL_WINDOW_S.1,
                "{}'s tail window runs past the next strike",
                note_name(a.key)
            );
        }
        // And the window is entirely inside the held note, so no damper is in it.
        assert!(TAIL_HOLD_S >= TAIL_WINDOW_S.1);
        assert!(slow_line().duration_s >= notes.last().unwrap().onset_s + TAIL_WINDOW_S.1);
        assert!(slow_line().events.iter().all(|e| matches!(
            e.event,
            SamplerEvent::NoteOn { .. } | SamplerEvent::NoteOff { .. }
        )));
    }

    #[test]
    fn the_take_a_transposed_note_is_made_of_is_named() {
        let keys = salamander_keys();
        assert!(keys.is_recorded(60));
        for (key, take) in [(62u8, 63u8), (64, 63), (65, 66), (67, 66)] {
            assert!(!keys.is_recorded(key), "{key}");
            assert_eq!(keys.take_for(key), Some(take), "{key}");
        }
        // And the alternative route, which is what `bench` measures the cost of
        // transposition with.
        assert_eq!(keys.alternate_take(62), Some(60));
        assert_eq!(keys.alternate_take(64), Some(66));
        assert_eq!(keys.alternate_take(60), None);
    }

    #[test]
    fn the_bar_reads_the_order_statistic_the_gate_is_and_not_the_population_maximum() {
        // Nine draws, one of them far out. The maximum is the outlier; the
        // largest of five typically is not.
        let values = [0.0, 0.2, 0.4, 0.4, 0.5, 0.6, 0.7, 1.2, 6.8];
        assert!((worst_of_n(&values, 5) - 1.18).abs() < 0.02, "{}", worst_of_n(&values, 5));
        // Asking for the largest of many draws walks back up towards it.
        assert!(worst_of_n(&values, 100) > 3.0);
        // Signs do not matter, and one sample is its own answer.
        assert_eq!(worst_of_n(&[-3.0], 5), 3.0);
        assert!(worst_of_n(&[], 5).abs() < 1e-12);
    }

    #[test]
    fn theil_sen_ignores_one_bad_point_where_least_squares_does_not() {
        let mut points: Vec<(f64, f64)> =
            (0..7).map(|i| (f64::from(i), 2.0 * f64::from(i))).collect();
        points[2].1 += 50.0;
        let (slope, intercept) = theil_sen(&points);
        assert!((slope - 2.0).abs() < 1e-9, "slope {slope}");
        assert!(intercept.abs() < 1e-9, "intercept {intercept}");
        let n = points.len() as f64;
        let mx = points.iter().map(|p| p.0).sum::<f64>() / n;
        let my = points.iter().map(|p| p.1).sum::<f64>() / n;
        let ls = points.iter().map(|(x, y)| (x - mx) * (y - my)).sum::<f64>()
            / points.iter().map(|(x, _)| (x - mx) * (x - mx)).sum::<f64>();
        assert!((ls - 2.0).abs() > 1.0, "least squares {ls} was not fooled");
    }

    #[test]
    fn wobble_reads_a_modulated_partial_and_not_a_plain_decay() {
        let sr = 48_000.0;
        let n = (0.37 * sr) as usize;
        let hz = 261.6;
        let mut plain = Vec::with_capacity(n);
        let mut beating = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sr;
            let carrier = (std::f64::consts::TAU * hz * t).sin();
            let decay = (-1.5 * t).exp();
            plain.push((carrier * decay) as f32);
            // 6 dB peak-to-peak at 2 Hz on top of the same decay.
            let am = 1.0 + 0.5 * (std::f64::consts::TAU * 2.0 * t).sin();
            beating.push((carrier * decay * am) as f32);
        }
        let hzs = vec![hz];
        let plain_series = Series::measure(&plain, &hzs, sr);
        let beat_series = Series::measure(&beating, &hzs, sr);
        let quiet = wobble(&plain, sr, &hzs, &plain_series);
        let loud = wobble(&beating, sr, &hzs, &beat_series);
        // A plain decay *is* the line, so it reads 0.03 dB; the beating partial
        // reads 1.46. It is not 6 dB, and the reason is the window this gate is
        // allowed: 0.37 s of a 2 Hz beat is three quarters of one cycle, and a
        // straight line through three quarters of a cycle absorbs most of it.
        // That is not a defect of the metric — it is exactly how much of a slow
        // beat a listener gets to hear inside a quarter note.
        assert!(quiet < 0.5, "a plain decay wobbles {quiet:.2} dB");
        assert!(loud > 1.0, "a beating partial wobbles only {loud:.2} dB");
        assert!(loud > 10.0 * quiet, "quiet {quiet:.3}, loud {loud:.3}");
    }

    #[test]
    fn hf_share_hears_a_bright_note_as_brighter() {
        let sr = 48_000.0;
        let n = (0.37 * sr) as usize;
        let stft = Stft::new(StftConfig::new(HF_WINDOW, HF_WINDOW / 4, HF_WINDOW).unwrap()).unwrap();
        let tone = |hz: f64| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let t = i as f64 / sr;
                    (0.3 * (std::f64::consts::TAU * hz * t).sin()) as f32
                })
                .collect()
        };
        let dark = hf_share_db(&stft, &tone(500.0), sr);
        let bright = hf_share_db(&stft, &tone(3_000.0), sr);
        assert!(bright > dark + 20.0, "dark {dark:.1}, bright {bright:.1}");
    }
}
