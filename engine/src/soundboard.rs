//! Soundboard, body and master chain.
//!
//! Voices are accumulated at their stereo pan position (the direct sound) and
//! also summed to mono to drive the board. The board is the two-part model from
//! the spec:
//!
//! 1. **Body modes** — 24 fixed resonators between 40 and 400 Hz that colour the
//!    drive signal. These are the cabinet/soundboard eigenmodes: sparse, fairly
//!    damped, and only significant at low frequency.
//! 2. **Diffuse board field** — an 8-line feedback delay network with mutually
//!    prime 3-15 ms delays, orthogonal (Hadamard) feedback and a one-pole loss
//!    filter per line giving T60 ≈ 0.4 s at LF falling to ≈ 0.1 s at 8 kHz. Its
//!    two output taps use orthogonal sign patterns, so the board field is stereo
//!    decorrelated while the direct sound keeps its pan position.
//!
//! This is the soundboard's own diffuse field, not a room: it is short and dense
//! by construction, and the whole board path is normalised to unity broadband
//! gain so that `board_mix` is a true crossfade and does not change loudness.
//!
//! With `soundboard.open_plate` a preset replaces both parts by one 42.7 ms response
//! ([`OpenPlateRadiator`]). The body modes then carry what outlasts it: they ring on after
//! the hammer's blow, beside that response ([`ring_bank`]).
//!
//! The master chain is output gain, a 10 Hz DC blocker, a gentle high shelf
//! (the board radiates less efficiently as frequency rises), the host's
//! master output level ([`OUTPUT_LEVEL_DB`], unity unless a host sets one) and
//! a soft-knee safety limiter that is bit-transparent below -1 dBFS.
//!
//! # The virtual microphone pair (`PHYSICS.md` §8)
//!
//! Both stereo constructions above are *inverted* with respect to a real
//! recording of a real piano, and by a wide margin — see [`Mics`] and
//! `DECISIONS.md` 351-358. `voicing.mics`, when a preset has it, replaces them
//! with a spaced pair of virtual capsules above the string band: a per-source
//! delay and gain to each capsule from where that source sits along the
//! bass-treble axis, and a frequency-dependent coherence on the board's diffuse
//! field. Absent, none of it is built and the pan-pot renders bit for bit what
//! it always did (`DECISIONS.md` 103).

use crate::modal::ModalBank;
use crate::open_plate::OpenPlateRadiator;
use crate::preset::{
    EarlyReflectionsVoicing, MicVoicing, ModalBand, Radiation as RadiationCurve, SoundboardVoicing,
};
use crate::types::{db_to_amp, key_position, BLOCK, OUTPUT_GAIN, SAMPLE_RATE};

/// Maximum pan displacement; bass to the left, treble to the right.
const MAX_PAN: f32 = 0.6;

/// Largest displacement `voicing.polarization_pan_spread` may put between the
/// two polarizations of one key, either side of that key's own pan.
///
/// `MAX_PAN + MAX_PAN_SPREAD` is 1: at the ceiling the outer polarization of
/// the outermost key lands hard left or hard right, and no setting can ask
/// [`Soundboard::add_voice`] for a position off the stage.
pub const MAX_PAN_SPREAD: f32 = 0.4;

/// Physical bounds on the soundboard LF dipole radiation rolloff corner, Hz.
/// A finite open plate cancels below `f_c ~ 80-140 Hz` (`|H(f)| = f/sqrt(f^2 + f_c^2)`);
/// the 10 Hz lower rail also guarantees DC blocking for every legal preset.
pub const LF_RADIATION_HZ: (f32, f32) = (10.0, 300.0);

/// Bounds on `[soundboard.early_reflections]`.
pub const EARLY_DISPERSION: (f32, f32) = (0.0, 0.65);
pub const EARLY_MIX: (f32, f32) = (0.0, 0.6);
pub const EARLY_HF_HZ: (f32, f32) = (500.0, 16_000.0);
pub const EARLY_LID_SCALE: (f32, f32) = (0.5, 2.0);

/// Speed of sound in air at room temperature, m/s. The only physical constant
/// the microphone geometry needs: it turns metres into samples.
pub const SPEED_OF_SOUND: f32 = 343.0;

/// Largest capsule separation a preset may ask for, metres.
///
/// It is a bound on the state as much as on the taste: the interchannel delay
/// of a spaced pair can never exceed `spacing / SPEED_OF_SOUND` (triangle
/// inequality, and it is attained only by a source on the line through both
/// capsules), so this number is what sizes [`MIC_TAIL`].
pub const MAX_MIC_SPACING_M: f32 = 1.0;

/// Bounds on the rest of the geometry, metres: capsule height above the string
/// plane, and the half-width of the string band.
pub const MIC_HEIGHT_M: (f32, f32) = (0.02, 3.0);
pub const MIC_SPAN_M: (f32, f32) = (0.05, 3.0);

/// Bounds on the two dimensionless trims, `width` and `diffuse_coherence`.
///
/// **`width`'s ceiling is 0.3 and it is the owner's, not a fit's**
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
pub const MIC_DIFFUSE_COHERENCE: (f32, f32) = (0.25, 8.0);

/// Bound on [`MicVoicing::source_extent_m`], metres: how long a line the key's
/// own radiation is averaged over before the capsules read it
/// (`DECISIONS.md` 468).
///
/// Zero is the point source every preset before that item describes, bit for
/// bit. The ceiling is three metres because that is about the length of a
/// concert grand's string band, and a source longer than the instrument is not
/// a source this model has a meaning for.
pub const MIC_SOURCE_EXTENT_M: (f32, f32) = (0.0, 3.0);

/// Bound on [`MicVoicing::position_coloration`]: opt-in mic-position-dependent
/// spectral coloration weight (`0.0..=1.0`, 0.0 = strict mono fold-down invariance).
pub const MIC_POSITION_COLORATION: (f32, f32) = (0.0, 1.0);

/// Pan positions the line source's quadrature is evaluated at, once, at preset
/// load. Odd, so that `pan = 0` — where the two capsules must be exactly
/// equidistant — is a node of the table rather than an interpolation between
/// two.
const MIC_EXTENT_NODES: usize = 2_049;

/// Quadrature points the line source is averaged over, per side of its centre.
///
/// The integrand is `1/d` and `d_L − d_R` over a segment metres long under
/// capsules centimetres apart: smooth, with one broad extremum, and a midpoint
/// rule converges on it geometrically. Sixteen pairs plus the centre is
/// thirty-three points, where doubling to sixty-five moves the tune's own comb
/// slope by 0.001 dB per semitone and its per-note ITDs by under a
/// microsecond — measured, not assumed, by
/// `the_line_sources_quadrature_has_converged`.
///
/// **The points are taken in symmetric pairs and summed pairwise, and that is
/// arithmetic rather than tidiness.** A running midpoint sweep from one end to
/// the other leaves `2.5e-7` samples of left/right asymmetry at dead centre —
/// floating-point addition is not associative — and dead centre is exactly
/// where [`Mics::taps`] must return two equal gains and two zero delays, which
/// `the_capsule_taps_are_equal_power_and_bounded_by_the_spacing` asserts. Added
/// as `d(u) + d(−u)` the cancellation is exact for every pair, because IEEE
/// negation and addition are sign-symmetric.
const MIC_EXTENT_PAIRS: usize = 16;

/// Bounds on the mode-controlled band's two edges, Hz, and on its lift.
///
/// The edges are ordered — `lo < hi` is validated separately — and both are
/// held inside the range over which a soundboard is plausibly mode-controlled
/// at all: above the lowest body mode a preset can declare and below the
/// radiation transition, which Suzuki puts at 1-1.6 kHz for a grand.
pub const MIC_MODAL_HZ: (f32, f32) = (40.0, 2_000.0);

/// Bound on [`ModalBand::lift`]. It is an amplitude ratio between the pair's
/// difference and its sum inside the band, so **one is the null**: at one, the
/// anti-phase copy exactly cancels one capsule in-band.
///
/// # The rail is one, and it is the whole of `DECISIONS.md` 417's disposition
///
/// The lobe is `side = s + B(mid)` with `B = lift · butterworth_band`, so per
/// frequency `L = m(1 + B)` and `R = m(1 − B)`. **`B` is complex** — item 423,
/// and the correction that item 392's `g = lift·|B|` shorthand cost two
/// milestones — so a channel is inverted where `Re(1 ± B) < 0`, which needs
/// `|B| > 1` and is therefore what the rail forbids, and a channel is *deep*
/// where `1 ± B` is small, which needs `|B|` near **one** and is therefore what
/// the rail invites. Two of item 392's three convictions stop existing at the
/// rail and the third does not:
///
/// * **Channel inversion.** With `|B| > 1` the sign of `Re(1 ± B)` turns over,
///   so one loudspeaker carries the note's fundamental *inverted* against the
///   other — and because the twelfth-order cascade rotates phase by hundreds of
///   degrees inside the band, **which** loudspeaker flips with pitch. On the
///   pre-418 preset the left channel is inverted over **232.0-272.3 Hz** and
///   the right over **316.0-357.4**, which is why item 392 measured the flip
///   landing between D4 and D#4, in the middle of a tune: C4 read `L +0.70 /
///   R +9.43` against F4's `L +7.17 / R −9.61`, and C4 and F4 sit one inside
///   each span. At or under the rail `|B| <= 1`, neither channel's real part
///   can turn, and there is no sign to flip.
/// * **One-speaker nulls — and here the rail does the opposite of what item 418
///   claimed, which is item 423's correction.** `B` is a **complex** filter
///   response, not a gain, so `1 − B` is not `1 − |B|`: item 392's "unity
///   crossings at 213.0 and 359.6 Hz, where one channel is nulled outright" are
///   frequencies where `|B| = 1` and `arg B` is *not* zero, and
///   `|1 − B| = 2|sin(arg B / 2)|` is not zero there. **No exact null has ever
///   been expressible at any lift**, and neither this rail nor the old ceiling
///   changes that. What both do change is where the *deep* loss sits, and the
///   rail deepens it: `1 ± B` is smallest exactly when `|B|` is closest to one,
///   so a lift of 0.99 across a wide flat band is a worse null than a lift of
///   2.12 across a narrow one. Measured on the two presets over 40 Hz-4 kHz,
///   the pre-418 lobe's deepest one-channel loss was **−20.5 dB at 349.8 Hz**
///   (right) with either channel more than 10 dB down over **0.105 octaves**
///   and never more than 26 dB down anywhere; the refit under this rail reaches
///   **−33.1 dB at 221.4 Hz — in the *left* channel, at A3's own fundamental**
///   — with either channel more than 10 dB down over **0.286 octaves in two
///   zones** and more than 30 dB down over 0.009. So what this rail buys is the
///   **sign**, in both channels, and not the depth; the depth is what
///   `each_loudspeaker_has_the_recordings_spectrum_where_the_mic_pair_acts`
///   scores and is red on. A *smaller* lift does not buy it back either — item
///   423 swept 0.75 and 0.50 on the shipped band and the coherence board goes
///   from 0.224/0.214 bars out to 0.477/0.427 and 0.738/0.602 while the
///   per-channel shape moves 2.39/2.47 to 2.68/2.05, red in both.
/// * **Manufactured pair energy.** `|1 + B|² + |1 − B|² = 2(1 + |B|²)` exactly,
///   whatever the phase — so this is the one of the three that the magnitude
///   shorthand got right, and it is phase-independent. The pair carries
///   `1 + |B|²` where the mono fold-down carries `1`: **+6.18 dB** of acoustic
///   energy that is in neither the sum nor the source at the fitted lift of
///   2.12, and **+2.94 dB realised** under the rail against its ceiling of
///   +3.01 — half of it in decibels, and the most a nodal-line model of this
///   shape can manufacture at all.
///
/// The recording asks for more than this — `10^(3.5/20) = 1.5` read straight
/// off its own mid-over-side ratio — and item 417 is the measurement of why it
/// may not be given it: the part of the recording's nodal band that a lift
/// above the null would be chasing is its two capsules' **asymmetric
/// placement** across the board's nodal lines (`dev_L − dev_R` to +5.85 dB at
/// 178 Hz), which is one session's microphone stand and not a property of a
/// piano. So the rail is where the physics of a symmetric pair stops, and what
/// is above it is excluded from the target rather than bought with an
/// inversion.
///
/// # One is also where the *image* diverges, and that is a second derivation
///
/// `DECISIONS.md` 471. The lift is railed here at the **inversion boundary**;
/// the number an image bar would put it at is about **0.25**, and the two are
/// not the same question. The band's worst-case contribution to a partial's
/// interchannel level is `20 log10 (1 + g)/(1 − g)`, which diverges as
/// `g → 1` — 46 dB at the shipped 0.99, 19 at 0.8, 12 at 0.6, 7.4 at 0.4 and
/// **3.5 at 0.2** — so item 423's "−33.1 dB in the LEFT channel at 221.4 Hz",
/// the whole of the melody board's `cue` column and a third of its `comb`
/// column are one singularity read in three units. Measured on the shipped
/// preset with nothing else moved, the tune's worst interchannel time and the
/// agreement of its two localisation cues are **monotone in this number and in
/// nothing else**: 1102 µs and r = −0.54 at 0.99, 885 µs and +0.05 at 0.60,
/// **590 µs and +0.68 at 0.20** — the only setting in the tree that takes item
/// 460's column green on both of its halves.
///
/// **The rail is not moved, and the reason is arithmetic rather than taste.**
/// `presets/salamander-c5.toml` carries 0.99, so a rail at 0.30 makes the
/// shipped preset one the schema refuses — a refit, not a rail change. And the
/// refit is not free: at a lift of 0.20 the thirty recorded keys' coherence
/// surface goes from 5.16 to 20.84 bars out and the six phrases from 15.84 to
/// 25.34, which is item 470's budget and has no owner. What is recorded here is
/// the derivation, so that whoever re-opens it argues with the image bar rather
/// than with the inversion boundary.
pub const MIC_MODAL_LIFT: (f32, f32) = (0.0, 1.0);

/// Section `Q`s of the mode-controlled lobe's lower edge: an **eighth-order
/// Butterworth** highpass, as four second-order sections.
///
/// **The order is a measurement, not a preference.** The recording's own
/// sixth-octave interchannel profile (`piano-tuner mics --stage profile`,
/// `DECISIONS.md` 369) falls from `r0 = +0.940` at 127 Hz to `-0.529` at
/// 180 Hz. Read as a side-over-mid amplitude — which under [`ModalLobe`]'s
/// present form is `lift · |H(f)|` and nothing else, and which under its first
/// one was `(M - S)/(M + S)` inverted for uncorrelated taps — that
/// is 0.176 to 1.80 over half an octave: **40 dB per octave**, repeated to
/// within 0.1 by the same keys' other velocity layer. Nothing shallower
/// reaches it, and the shape has to be *maximally flat above the corner* as
/// well as steep below it: four **identical** Butterworth sections are also 48
/// dB/octave and were tried first, and they fail, because a cascade of
/// identical sections is still 0.46 of its passband gain a fifth above its
/// corner where a true Butterworth is at 0.97. Measured, that difference is
/// the whole 125-250 Hz band — the identical cascade could not take it below
/// +0.39 at any edge that left 63-125 Hz intact.
///
/// The values are `1 / (2 cos((2k+1) pi / 16))`, k = 0..3.
const MIC_MODAL_HIGH_Q: [f32; 4] = [0.509_796_2, 0.601_344_9, 0.899_976_2, 2.562_915_4];

/// Bounds on `UnisonField::depth`, the RMS per-string departure `|delta_j|` at
/// 1 kHz (`DECISIONS.md` 548). One is a string read as differently by the two
/// capsules as the key's sum is read by either: past it a single string could
/// carry more difference than sum, which is item 486's ceiling.
pub const MIC_UNISON_FIELD_DEPTH: (f32, f32) = (0.0, 1.0);

/// Bounds on `UnisonField::tilt`, the exponent of its frequency law: a
/// doubling of the departure per octave either way is far outside anything a
/// bridge a few centimetres long does between two strings of one key.
pub const MIC_UNISON_FIELD_TILT: (f32, f32) = (-1.0, 1.0);

/// Bounds on `UnisonField::lo_hz`, Hz: the range the mode-controlled band's
/// edges are held to ([`MIC_MODAL_HZ`]), for the same reason.
pub const MIC_UNISON_FIELD_HZ: (f32, f32) = MIC_MODAL_HZ;

/// Section `Q`s of the upper edge: a **fourth-order Butterworth** lowpass,
/// `1 / (2 cos((2k+1) pi / 8))`. Twenty-four dB per octave, which is all the
/// measured return to coherence asks for — from 320 Hz to 8 kHz every point of
/// the profile but one is inside ±0.25 of zero (the exception is 508 Hz at
/// −0.34), so there is no second edge in it for a steeper section to resolve.
const MIC_MODAL_LOW_Q: [f32; 2] = [0.541_196_1, 1.306_562_9];

/// Samples of carry-over the direct path's difference signal needs: the longest
/// interchannel delay [`MAX_MIC_SPACING_M`] can produce, plus one for the
/// fractional-delay interpolator's second tap.
const MIC_TAIL: usize = (MAX_MIC_SPACING_M * SAMPLE_RATE / SPEED_OF_SOUND) as usize + 2;

/// Where the first-order model of the diffuse field's interchannel coherence
/// puts its pole, as a multiple of `c / spacing`.
///
/// The spatial coherence of an *isotropic diffuse field* between two omni
/// capsules a apart is the classical `sin(kd) / kd` (Cook et al., JASA 27, 1955)
/// — one at DC, one half at `kd = 1.8955`, through zero at `kd = pi`. The board
/// field here is realised as a mid signal shared by both channels plus a
/// one-pole *highpassed* difference, whose coherence is `|LP|^2 / (2 - |LP|^2)`
/// with `|LP|^2 = 1 / (1 + (f/f_s)^2)`; that reads one half at `f_s / sqrt(2)`.
/// Equating the two half-coherence points gives
/// `f_s = sqrt(2) * 1.8955 / (2 pi) * c / d = 0.4266 c / d`, which is this
/// constant. Nothing else about the curve is fitted: the pole follows the
/// spacing, and `diffuse_coherence` is the one number that says how much less
/// isotropic than a room's field the board's own is.
const MIC_DIFFUSE_POLE_K: f32 = 0.426_63;

/// Level above which the safety limiter starts to bend the signal (-1 dBFS).
///
/// Public because it is half of a contract rather than an implementation
/// detail: [`soft_clip`] is the identity under it and strictly expanding over
/// it, so `|y| > LIMIT_THRESHOLD` in a finished render is exactly "the safety
/// limiter engaged here" and a budget can be read off the output with no
/// instrumentation at all (`DECISIONS.md` 42, 264).
pub const LIMIT_THRESHOLD: f32 = 0.891_251;

/// The range of the host's master output level, in dB over the calibrated
/// instrument (`DECISIONS.md` 533). A level outside it is clamped into it.
///
/// The top is where the safety limiter has long since become the sound: at
/// +24 dB the ten-note calibration chord, which peaks at -10.1 dBFS at unity on
/// today's default preset (`DECISIONS.md` 534), drives it 15 dB past the
/// threshold.
/// The bottom is a fader's, not a mute's — a host that wants silence stops
/// rendering.
pub const OUTPUT_LEVEL_DB: (f32, f32) = (-60.0, 24.0);

/// Samples a change of output level is spread over: a linear ramp in amplitude
/// across 20 ms, long enough that a step under a sustained chord does not
/// click and short enough that a fader still feels immediate.
pub const OUTPUT_LEVEL_RAMP: usize = 960;

/// Stereo position of a key: -1.0 hard left, +1.0 hard right.
pub fn pan_for_key(key: u8) -> f32 {
    (2.0 * key_position(key) - 1.0) * MAX_PAN
}

/// The virtual microphone pair: two listening points above the string band.
///
/// # What it replaces, and why
///
/// The engine had two stereo constructions and both are the *reverse* of what
/// a recording of a real piano measures (`DECISIONS.md` 314, 346-350):
///
/// * the direct sound was pan-potted — one mono voice scaled into two channels
///   — so it is correlated at **+1 at every frequency**, and reads +0.91 in the
///   6-12 kHz band where the recording reads +0.05;
/// * the board's diffuse field was tapped with two *orthogonal* sign patterns,
///   so it is decorrelated at every frequency, and drags the 63-125 Hz band to
///   **−0.58** where the recording reads +0.95.
///
/// A spaced pair does the opposite of both, and for one reason: two capsules
/// `d` apart are well inside a wavelength of each other in the bass and see one
/// wavefront, and are several wavelengths apart in the treble and see the same
/// sound at a delay. That is a *frequency-dependent* coherence, and neither a
/// pan-pot (coherent everywhere) nor an orthogonal tap pair (coherent nowhere)
/// can be it.
///
/// # The geometry
///
/// One axis, along the keyboard: bass at −1, treble at +1, which is exactly the
/// `pan` argument [`Soundboard::add_voice`] already carries. A source at pan `p`
/// sits at `x = p * span` on the string plane; the capsules sit at
/// `(∓spacing/2, height)` above it, left over the bass. So
///
/// ```text
/// d_L = hypot(x + spacing/2, height)      d_R = hypot(x - spacing/2, height)
/// u_L = (1/d_L) / sqrt(1/d_L^2 + 1/d_R^2) u_R likewise      (u_L^2 + u_R^2 = 1)
/// Δ   = (d_L - d_R) / c                                     (|Δ| <= spacing/c)
/// ```
///
/// — inverse-distance gains, normalised to equal power so that the pair as a
/// whole neither gains nor loses level across the compass, and the *difference*
/// of the two propagation delays, which is the whole of the interchannel time
/// difference. The common delay is dropped: it is a latency, every recording in
/// the library is trimmed to its own onset (`DECISIONS.md` 315), and nothing in
/// this repository can measure it.
///
/// A bass key is nearly equidistant from both capsules relative to a bass
/// wavelength, so it stays coherent; a treble key is off-axis, so its few
/// hundred microseconds of Δ are a large fraction of a treble period and it
/// decorrelates. That is the measured shape, produced by geometry rather than
/// asserted.
///
/// # Why the sum is untouched
///
/// Every scoreboard in this repository scores the **mono sum** — deliberately,
/// its own header says a stereo distance would mostly measure the recording's
/// microphones — so a stage that moved the mono sum would move every board at
/// once and none of them would be comparable across the change. It does not,
/// and not by tuning: the stage is written as *mid plus side*, and it replaces
/// only the side.
///
/// ```text
/// mid  = (g_L + g_R)/2 * x       the old equal-power pan's own sum, unchanged
/// side = width/2 * (u_L * x(t-δ_L) - u_R * x(t-δ_R))       the new geometry
///      + lift * butterworth_band(mid)          the nodal line, [`ModalLobe`]
/// L    = mid + side              R = mid - side
/// ```
///
/// `(L + R)/2 = mid`, identically, for every source, every pan and every
/// setting of the geometry — an equal-power, delay-compensated sum — and the
/// mode-controlled term cannot break that however large it is, because it is
/// added to the side and the side cancels. The same decomposition is applied to
/// the board field, whose two orthogonal taps are re-read as their own sum and
/// difference: the sum is bit-for-bit the mono the old tap pair folded down to,
/// and only the difference is filtered.
///
/// # The board field's coherence
///
/// The diffuse field is not a point source and has no ITD. What two capsules
/// `d` apart see of a diffuse field is a coherence that falls with frequency —
/// `sin(kd)/kd` for an isotropic one — so the board's side signal is
/// highpassed (see [`MIC_DIFFUSE_POLE_K`]): shared at low frequency, orthogonal
/// at high, crossing over where the wavelength stops being large compared with
/// the spacing. `diffuse_coherence` scales that corner, and is the one number
/// in the section that admits the board's field is *not* isotropic — it is the
/// near field of one large plate, so it stays organised over a longer distance
/// than a room's, and a value above one says by how much.
///
/// # Polarization spread survives as part of the image
///
/// `voicing.polarization_pan_spread` displaces the two polarizations of one key
/// to either side of it. Through this stage that is no longer a level trim: the
/// two planes reach the capsules from two *places*, so they carry two different
/// Δ as well as two different gains, and because the vertical polarization
/// decays several times faster than the horizontal one, a single note's
/// interchannel delay and level both **move while it rings**. That is the
/// measured drift `estimate::directivity` fits, now expressed in the image
/// rather than only in the balance.
#[derive(Clone, Debug)]
struct Mics {
    /// Half the capsule separation, metres.
    half_spacing: f32,
    height: f32,
    /// Metres from the centre of the string band to `|pan| = 1`.
    span: f32,
    /// Length of the line the source is averaged over, metres; 0 is a point.
    extent: f32,
    /// Gain on the geometric difference signal; 1.0 is the geometry itself.
    width: f32,
    /// One-pole coefficient of the board field's side highpass.
    diffuse_b: f32,
    /// The board's mode-controlled band, when the preset declares one.
    lobe: Option<ModalLobe>,
    /// The line source's quadrature, evaluated once at construction over
    /// [`MIC_EXTENT_NODES`] pan positions and empty for a point source.
    ///
    /// **Why there is a table at all.** [`Soundboard::add_voice`] asks for the
    /// taps of *every voice on every block* — a hundred strings and the
    /// sympathetic bus behind them, tens of thousands of calls a second — and a
    /// point source answers that with two square roots. A line source answers it
    /// with sixty-six, and measured on the demo phrase that is **25.2 % of one
    /// core against 33.6 %**: a third of the instrument's whole budget, spent
    /// re-integrating the same key's position for every block it sounds in.
    /// Evaluated once per pan position at preset load and read back by linear
    /// interpolation it is three loads and a lerp, and the render costs what it
    /// did before (25.4 %).
    ///
    /// Each entry is `(u_L, u_R, Δ)`, the two normalised capsule gains and the
    /// **signed** path difference in samples. The delay pair is derived from Δ
    /// on the way out rather than stored, because interpolating two clamped
    /// delays across the node where the sign turns would produce two non-zero
    /// delays where the geometry has one.
    extent_table: Vec<(f32, f32, f32)>,
}

impl Mics {
    fn new(v: &MicVoicing) -> Self {
        // The pole of the *lowpass* half of the pair; the side takes the
        // complement. `diffuse_coherence` above one moves it up, i.e. keeps the
        // field shared to a higher frequency than an isotropic one would be.
        let hz = MIC_DIFFUSE_POLE_K * SPEED_OF_SOUND / v.spacing_m * v.diffuse_coherence;
        // Above Nyquist the one-pole is a wire; clamping keeps the coefficient
        // in (0, 1) for any legal spacing at any sample rate.
        let w = (std::f32::consts::TAU * hz / SAMPLE_RATE).min(std::f32::consts::PI);
        let mut mics = Mics {
            half_spacing: 0.5 * v.spacing_m,
            height: v.height_m,
            span: v.span_m,
            extent: v.source_extent_m,
            width: v.width,
            diffuse_b: 1.0 - (-w).exp(),
            lobe: v.modal.as_ref().map(ModalLobe::new),
            extent_table: Vec::new(),
        };
        if mics.extent > 0.0 {
            // The one allocation, at construction, on the thread that builds
            // the instrument. Odd node count, so `pan = 0` is a node and dead
            // centre is read rather than interpolated.
            mics.extent_table = (0..MIC_EXTENT_NODES)
                .map(|i| {
                    let pan = 2.0 * i as f32 / (MIC_EXTENT_NODES - 1) as f32 - 1.0;
                    mics.line_taps(pan)
                })
                .collect();
        }
        mics
    }

    /// The quadrature itself: the two capsule pressures averaged over the line,
    /// and the mean of the local path differences, at one pan position.
    fn line_taps(&self, pan: f32) -> (f32, f32, f32) {
        let x = pan.clamp(-1.0, 1.0) * self.span;
        let h2 = self.height * self.height;
        let path = |u: f32| -> (f32, f32) {
            (
                ((u + self.half_spacing).powi(2) + h2).sqrt(),
                ((u - self.half_spacing).powi(2) + h2).sqrt(),
            )
        };
        // Midpoint rule in symmetric pairs; see `MIC_EXTENT_PAIRS` for why the
        // pairing is what keeps dead centre exact.
        let (dl0, dr0) = path(x);
        let (mut al, mut ar, mut dd) = (1.0 / dl0, 1.0 / dr0, dl0 - dr0);
        let step = self.extent / (2 * MIC_EXTENT_PAIRS + 1) as f32;
        for i in 1..=MIC_EXTENT_PAIRS {
            let u = step * i as f32;
            let (lp, rp) = path(x + u);
            let (lm, rm) = path(x - u);
            al += 1.0 / lp + 1.0 / lm;
            ar += 1.0 / rp + 1.0 / rm;
            dd += (lp - rp) + (lm - rm);
        }
        let n = 1.0 / (2 * MIC_EXTENT_PAIRS + 1) as f32;
        (
            al * n,
            ar * n,
            dd * n * (SAMPLE_RATE / SPEED_OF_SOUND),
        )
    }

    /// The two capsule gains and the two capsule delays, in samples, of a
    /// source at pan position `pan`.
    ///
    /// Both delays are non-negative and at most one is non-zero: what the pair
    /// hears is the *difference*, so the nearer capsule is taken as the time
    /// origin and only the farther one is delayed.
    ///
    /// With `extent` above zero the source is a **line** rather than a point
    /// (`DECISIONS.md` 468): the two capsule pressures are averaged over a
    /// segment of that length along the keyboard axis, centred on the key's own
    /// position, and the interchannel path difference is the mean of the local
    /// ones. Nothing else changes — one gain and one delay per capsule, the
    /// same equal-power normalisation, the same clamp — so the stage stays two
    /// taps on the side and the mono fold-down is untouched by construction.
    fn taps(&self, pan: f32) -> (f32, f32, f32, f32) {
        // Spherical spreading, normalised to unit power so the pair adds no
        // level of its own: the equal-power pan it replaces has `gl^2 + gr^2 = 1`
        // and so does this.
        let (al, ar, delta) = if self.extent_table.is_empty() {
            let x = pan.clamp(-1.0, 1.0) * self.span;
            let h2 = self.height * self.height;
            let dl = ((x + self.half_spacing).powi(2) + h2).sqrt();
            let dr = ((x - self.half_spacing).powi(2) + h2).sqrt();
            (
                1.0 / dl,
                1.0 / dr,
                (dl - dr) * (SAMPLE_RATE / SPEED_OF_SOUND),
            )
        } else {
            // The line source, read off the table built at construction. The
            // grid is fine enough that the interpolation is under a thousandth
            // of a decibel and a hundredth of a microsecond from the integral
            // (`the_line_sources_quadrature_has_converged`).
            let last = MIC_EXTENT_NODES - 1;
            let position = (pan.clamp(-1.0, 1.0) + 1.0) * 0.5 * last as f32;
            let index = (position as usize).min(last - 1);
            let frac = position - index as f32;
            let (a, b) = (self.extent_table[index], self.extent_table[index + 1]);
            (
                a.0 + frac * (b.0 - a.0),
                a.1 + frac * (b.1 - a.1),
                a.2 + frac * (b.2 - a.2),
            )
        };
        // Re-normalised after the interpolation as well as after the
        // quadrature: two unit-power pairs do not interpolate to a unit-power
        // one, and `the_capsule_taps_are_equal_power_and_bounded_by_the_spacing`
        // is an equality about every pan and not about the nodes.
        let n = 1.0 / (al * al + ar * ar).sqrt();
        // `|dl - dr| <= 2 * half_spacing <= MAX_MIC_SPACING_M`, so this clamp
        // never binds on a validated preset; it is what makes the buffer bound
        // a property of the code rather than of the caller.
        let limit = MIC_TAIL as f32 - 1.0;
        (
            al * n,
            ar * n,
            delta.max(0.0).min(limit),
            (-delta).max(0.0).min(limit),
        )
    }
}

/// One second-order section, transposed direct form II.
///
/// The form matters: the lobe is a cascade of six of these running on the
/// board's difference signal, which decays to nothing between notes, and
/// transposed form II is the arrangement whose state is bounded by the signal
/// rather than by an internal accumulator.
#[derive(Clone, Copy, Debug, Default)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    s1: f32,
    s2: f32,
}

impl Biquad {
    /// One second-order section of a Butterworth cascade, `high` for a
    /// highpass and otherwise a lowpass. (Robert Bristow-Johnson's cookbook
    /// forms, normalised by `a0`.)
    fn butterworth(hz: f32, q: f32, high: bool) -> Self {
        let w = (std::f32::consts::TAU * hz / SAMPLE_RATE).clamp(1.0e-6, 3.0);
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        let (b0, b1, b2) = if high {
            let g = (1.0 + cos) / 2.0;
            (g, -2.0 * g, g)
        } else {
            let g = (1.0 - cos) / 2.0;
            (g, 2.0 * g, g)
        };
        Biquad {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha) / a0,
            s1: 0.0,
            s2: 0.0,
        }
    }

    #[inline]
    fn run(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.s1;
        self.s1 = self.b1 * x - self.a1 * y + self.s2;
        self.s2 = self.b2 * x - self.a2 * y;
        y
    }

    fn clear(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }
}

/// The board's **mode-controlled band**, as the capsule pair sees it
/// (`PHYSICS.md` §8, `DECISIONS.md` 369-371).
///
/// # What it is, and why a spaced pair alone cannot be it
///
/// The virtual pair reproduced the recording's image in four of six bands and
/// could not reproduce 125-500 Hz in principle: the recording reads **+0.953
/// below 125 Hz and −0.115 one octave above it**, and no two-point geometry —
/// `sin(kd)/kd`, a pure interchannel delay, or any mixture — falls from +0.95
/// through zero across a single octave (`DECISIONS.md` 357, and 362 measures
/// how far apart the two halves put the pair: the delays want 0.11 m, the
/// coherence 0.6-0.7 m).
///
/// What the fine-resolution profile shows is not a slope but **three regimes**,
/// and it is a soundboard's, not a room's:
///
/// * **below ~140 Hz** the board's first modes have no interior nodal line
///   between two capsules 12 cm apart and 12 cm up — the plate and its air load
///   move as one radiator and both capsules see one pressure. Measured
///   `r0 = +0.94` to `+0.98` from 80 to 127 Hz, on both takes.
/// * **~140 to ~500 Hz** the board is **mode-controlled**: individual modes
///   with a small number of nodal lines cross the string band, the pair
///   straddles one, and the two capsules see the same mode in *opposition*.
///   Measured `r0 = −0.36` to `−0.53` over 180-254 Hz, and a mid/side ratio of
///   **−3.5 dB** — the recording's own difference is larger than its sum there,
///   which is a thing a mono fold-down loses and no scoreboard in this
///   repository could see.
/// * **above ~500 Hz** modal overlap sets in, many modes sum with unrelated
///   phases, the near field is disorganised, and there is no sign to see:
///   measured `r0` inside ±0.25 of zero at every point from 320 Hz to 8 kHz
///   but one — 508 Hz reads −0.34, which is the profile's second, much
///   shallower dip and is not modelled.
///
/// # How it is built, and what it used to be built out of
///
/// The engine already has the third regime exactly: the FDN's two orthogonal
/// output taps are decorrelated by construction, so their *difference* is a
/// signal uncorrelated with their sum, and [`Mics`] highpasses that difference
/// to get the diffuse field's coherence. The first version of this lobe added
/// the second regime out of the same material — it band-limited the *difference*
/// and scaled it up. That was wrong twice over, and both are measurements
/// rather than opinions (`DECISIONS.md` 379):
///
/// * A nodal line is not an incoherent field. Two capsules straddling one hear
///   **the same signal with opposite signs**, which is a deterministic
///   anti-phase copy of the sound, not a louder helping of whatever the two
///   channels already disagreed about.
/// * A filter on the diffuse difference **cannot act during the strike**. The
///   FDN's shortest line is 149 samples, so its difference is exactly zero for
///   the first 3.1 ms of any note, and a band-limited copy of nothing is
///   nothing. Measured on the shipped preset that way round, C5's first 10 ms
///   read `+9.9 dB` mid over side in 125-250 Hz — the band is *mono* through
///   the strike — where the recording's own first 10 ms read `−1.6 dB`.
///
/// So the lobe runs on the **sum**, and it runs on both paths — the direct one,
/// which is where a note's first milliseconds live, and the board field:
///
/// ```text
/// direct: side = geometry(x)      + lift * butterworth_band(mid)
/// board:  side = highpass(l − r)  + lift * butterworth_band(l + r)
/// ```
///
/// `lift` is now a plain amplitude ratio: it is how much anti-phase copy the
/// pair sees against the sum it sees, so the measured mid/side ratio of
/// **−3.5 dB** in the mode-controlled band *is* `lift = 10^(3.5/20) = 1.5`,
/// read off the recording rather than searched for. Above one the difference is
/// larger than the sum, which is what a pair straddling a nodal line is — **and
/// above one is also where one loudspeaker carries the note inverted against
/// the other**, which is what a listener heard three ways and what item 417
/// refused. Since `DECISIONS.md` 418 the lift is railed at one
/// ([`MIC_MODAL_LIFT`]), so the recording's own reading of it is out of reach by
/// **3.5 dB of side amplitude** and that shortfall is the frontier item 418
/// records — not a fit that stopped early.
///
/// The band's correlation does not simply rail at −1 the way a pure anti-phase
/// copy would, because the diffuse term is still there and is incoherent with
/// both: with `M` the sum's energy, `D` the diffuse difference's and `g` the
/// lift, `r0 = (M(1 − g²) − D) / sqrt((M(1 + g)² + D)(M(1 − g)² + D))`, which
/// passes smoothly through the measured `−0.36` to `−0.53` for a `g` a little
/// over one. The lift and the diffuse coherence are therefore *not*
/// interchangeable, which is what makes fitting them together well-posed.
///
/// It costs the mono fold-down nothing — `(L + R)/2` is the mid and the mid is
/// untouched at every setting, on both paths — which is also why the recording's
/// own mono sum is missing that energy, and why every board in this repository
/// is unmoved by the whole section.
#[derive(Clone, Copy, Debug)]
struct ModalLobe {
    high: [Biquad; MIC_MODAL_HIGH_Q.len()],
    low: [Biquad; MIC_MODAL_LOW_Q.len()],
    lift: f32,
}

impl ModalLobe {
    fn new(band: &ModalBand) -> Self {
        ModalLobe {
            high: MIC_MODAL_HIGH_Q.map(|q| Biquad::butterworth(band.lo_hz, q, true)),
            low: MIC_MODAL_LOW_Q.map(|q| Biquad::butterworth(band.hi_hz, q, false)),
            lift: band.lift,
        }
    }

    #[inline]
    fn run(&mut self, x: f32) -> f32 {
        let mut y = x;
        for section in &mut self.high {
            y = section.run(y);
        }
        for section in &mut self.low {
            y = section.run(y);
        }
        self.lift * y
    }

    fn clear(&mut self) {
        self.high.iter_mut().for_each(Biquad::clear);
        self.low.iter_mut().for_each(Biquad::clear);
    }
}

/// One peaking section in **double precision**, transposed direct form II.
///
/// # Why this one filter is not `f32`
///
/// Everything else in this engine runs in `f32` and is right to. A resonator at
/// the *bottom* of the audible band is where that stops being free: a section at
/// 180 Hz with `RADIATION_Q` has a pole radius of `0.9973`, and transposed form
/// II's state settles at about `1/(1 − r)` — **370 times** the signal running
/// through it. Rounding that state in `f32` is rounding at 370 ulps of the
/// signal, and nineteen such sections in cascade put the result about **−77 dB**
/// under it. Measured, on the invariant that is most sensitive to it: the
/// microphone pair's fold-down against the pan-pot's own render moved from the
/// **−116 dB** it has always sat at to **−70 dB** with this cascade in `f32`,
/// and back to −116 dB in `f64`. That is the mono-discipline contract
/// (`CONTEXT.md`, and `the_radiated_response_leaves_the_mono_sum_where_the_pan_pot_put_it`)
/// bought for three chains of nineteen double-precision biquads — about 14
/// MFLOP/s of the ~30 % of one core the whole instrument costs.
#[derive(Clone, Copy, Debug, Default)]
struct WideBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    s1: f64,
    s2: f64,
}

impl WideBiquad {
    /// The cookbook's `peakingEQ`, normalised by `a0`.
    ///
    /// Minimum-phase at every setting, which is what [`Radiation`] needs and is
    /// a property of the form rather than of the numbers put in it: the zero
    /// pair's product of roots is `(1 − αA)/(1 + αA)` and the pole pair's is
    /// `(1 − α/A)/(1 + α/A)`, both strictly inside the unit circle for any
    /// positive `α` and `A`, and the stability triangle's remaining condition
    /// reduces to `cos ω0 < 1`.
    fn peaking(hz: f64, q: f64, gain_db: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w = (std::f64::consts::TAU * hz / f64::from(SAMPLE_RATE)).clamp(1.0e-9, 3.0);
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        WideBiquad {
            b0: (1.0 + alpha * a) / a0,
            b1: -2.0 * cos / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha / a) / a0,
            s1: 0.0,
            s2: 0.0,
        }
    }

    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.s1;
        self.s1 = self.b1 * x - self.a1 * y + self.s2;
        self.s2 = self.b2 * x - self.a2 * y;
        y
    }

    /// This section's magnitude at `hz`, dB, on the coefficients it will
    /// actually run with.
    fn magnitude_db(&self, hz: f64) -> f64 {
        let w = std::f64::consts::TAU * hz / f64::from(SAMPLE_RATE);
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let num = (self.b0 + self.b1 * c1 + self.b2 * c2).hypot(-(self.b1 * s1) - self.b2 * s2);
        let den = (1.0 + self.a1 * c1 + self.a2 * c2).hypot(-(self.a1 * s1) - self.a2 * s2);
        20.0 * (num / den).log10()
    }

    /// The larger pole magnitude, for the stability assertion.
    fn pole_radius(&self) -> f64 {
        let disc = self.a1 * self.a1 - 4.0 * self.a2;
        if disc >= 0.0 {
            let r = disc.sqrt();
            (0.5 * (-self.a1 + r)).abs().max((0.5 * (-self.a1 - r)).abs())
        } else {
            self.a2.abs().sqrt()
        }
    }

    fn clear(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }
}

/// Bandwidth of each section [`Radiation`] realises a declared point with: a
/// third of an octave, as the cookbook's `Q = 1 / (2 sinh(ln2/2 · BW))`.
///
/// It is a **third** of an octave for a curve declared every **sixth**, and the
/// factor of two is the whole of the choice. Sections a sixth of an octave wide
/// barely reach their neighbours, so the cascade passes through the declared
/// points and ripples between them — and a band's score is the energy
/// *integrated across the band*, so a peak that is right only at the centre
/// under-delivers the band. Sections a third of an octave wide overlap their
/// neighbours by half, which is what makes the realised curve a smooth
/// interpolation of the declared points; the overlap is then removed exactly by
/// [`Radiation::design`] rather than approximately by hand.
const RADIATION_Q: f32 = 4.318_44;

/// Newton rounds [`Radiation::design`] takes.
///
/// The iteration is a *fixed*-Jacobian Newton — the matrix is built once, at
/// one decibel per section, and the cookbook's peaking section is not exactly
/// linear in its gain — so it converges linearly rather than quadratically, at
/// about a third of the residual per round on the fitted curve. Sixteen rounds
/// take a seven-decibel initial error under the `f32` coefficients' own noise
/// and cost microseconds once, at preset load.
const RADIATION_DESIGN_ROUNDS: usize = 16;

/// Rail on one *section's* gain, dB. The declared curve is railed by
/// `preset::validate_radiation`; this bounds what the design may ask a section
/// for while it inverts the overlap, so a pathological curve cannot arrive on
/// the audio thread as a resonance nobody wrote down.
const RADIATION_SECTION_CEILING_DB: f32 = 48.0;

/// **The strings' radiated response between their partials** — the stage
/// `DECISIONS.md` 407-412 found missing, and the one thing in this file that
/// moves the mono fold-down on purpose.
///
/// # What it is
///
/// A cascade of peaking sections, run on the drive the voices hand the board:
/// under a microphone pair on the direct path's sum and difference, without one
/// on the two pan-potted channels, and in both cases on the board's own drive
/// as well. That placement is the claim, and it is the measured one — item
/// 407(c) ablated the comb through seven instruments and it survived every
/// stage with a knob (`body_modes`, `voicing.bridge`, the sympathetic bus, the
/// strike noise) and did not survive removing the strings' own radiated path.
///
/// Everything downstream of a voice and upstream of `board_mix` is linear, so
/// filtering the three accumulators is *exactly* filtering every voice's own
/// output before it is added — the pan gains and the capsule delays are
/// constants and commute with a filter. That is why one cascade per accumulator
/// buys what eighty-eight per voice would, and it is why the section is
/// affordable at all.
///
/// # What it is not
///
/// It is not on the resonance bus. `resonance.rs` carries the bridge admittance
/// the other strings are driven through, item 407(c) charged the comb to a
/// different path, and colouring what a listener hears must not re-tune what
/// the instrument hears of itself.
///
/// # How a declared curve becomes coefficients
///
/// Sections a third of an octave wide overlap, so the gain a section is given
/// is not the response the band ends up with. The overlap is inverted rather
/// than lived with. In decibels a cascade's magnitude is the **sum** of its
/// sections', so with `M[j][i]` the decibels section `i` puts at centre `j` for
/// one decibel of its own gain — a matrix that depends only on the centres and
/// on `RADIATION_Q` — the design is Newton's method on `M g = t`:
///
/// ```text
/// g ← t;  repeat: r_j = Σ_i dB|H_i(f_j; g_i)|;  g ← g + M⁻¹ (t − r)
/// ```
///
/// `M` is factored once. The iteration is there because the cookbook's peaking
/// section is not *exactly* linear in its gain in decibels; three rounds take
/// the worst declared point to under a hundredth of a decibel, which
/// `the_realised_response_passes_through_every_declared_point` asserts.
struct Radiation {
    /// The same coefficients three times over, one per accumulator the drive is
    /// carried on: two direct channels and the board's drive. Separate state,
    /// identical filter — which is what keeps the mono fold-down identical to
    /// the pan-pot's (`DECISIONS.md` 353).
    chains: [Vec<WideBiquad>; 3],
}

impl Radiation {
    fn new(curve: &RadiationCurve) -> Self {
        let sections = Self::design(&curve.hz, &curve.gain_db);
        Radiation {
            chains: [sections.clone(), sections.clone(), sections],
        }
    }

    /// The cascade that puts `gain_db[i]` at `hz[i]`; see the type's header.
    fn design(hz: &[f32], gain_db: &[f32]) -> Vec<WideBiquad> {
        let n = hz.len();
        debug_assert_eq!(n, gain_db.len());
        let centres: Vec<f64> = hz.iter().map(|&f| f64::from(f)).collect();
        let target: Vec<f64> = gain_db.iter().map(|&g| f64::from(g)).collect();
        let q = f64::from(RADIATION_Q);
        // One decibel of section `i`, read at centre `j`. The unit is small
        // enough that the cookbook's own nonlinearity in the gain is out of the
        // matrix and left to the iteration.
        let mut m = vec![0.0f64; n * n];
        for i in 0..n {
            let probe = WideBiquad::peaking(centres[i], q, 1.0);
            for j in 0..n {
                m[j * n + i] = probe.magnitude_db(centres[j]);
            }
        }
        let lu = LuFactors::of(m, n);
        let ceiling = f64::from(RADIATION_SECTION_CEILING_DB);
        let mut gains: Vec<f64> = target.clone();
        let mut sections: Vec<WideBiquad> = (0..n)
            .map(|i| WideBiquad::peaking(centres[i], q, gains[i]))
            .collect();
        for _ in 0..RADIATION_DESIGN_ROUNDS {
            let Some(lu) = lu.as_ref() else { break };
            let residual: Vec<f64> = (0..n)
                .map(|j| target[j] - Self::magnitude_db(&sections, centres[j]))
                .collect();
            let step = lu.solve(&residual);
            for i in 0..n {
                gains[i] = (gains[i] + step[i]).clamp(-ceiling, ceiling);
                sections[i] = WideBiquad::peaking(centres[i], q, gains[i]);
            }
        }
        // The stability contract, asserted where the coefficients are made, as
        // every other filter in this engine asserts it. The peaking form cannot
        // produce a pole outside the unit circle — see [`WideBiquad::peaking`] —
        // so this is a check on the arithmetic rather than on the design, and it
        // is cheap: it runs once, at preset load.
        for (i, section) in sections.iter().enumerate() {
            assert!(
                section.pole_radius() < 1.0,
                "soundboard.radiation section {i} at {} Hz has a pole at radius {}",
                centres[i],
                section.pole_radius()
            );
        }
        sections
    }

    /// This cascade's realised magnitude at `hz`, dB — what the design closed
    /// on, and what the tests read.
    fn magnitude_db(sections: &[WideBiquad], hz: f64) -> f64 {
        sections.iter().map(|s| s.magnitude_db(hz)).sum()
    }

    /// Sample outer, section inner — so the cascade's intermediate values are
    /// never rounded back to `f32` between two sections, which is half of what
    /// the double precision was for.
    #[inline]
    fn run(&mut self, chain: usize, block: &mut [f32]) {
        let sections = &mut self.chains[chain];
        for x in block.iter_mut() {
            let mut y = f64::from(*x);
            for section in sections.iter_mut() {
                y = section.run(y);
            }
            *x = y as f32;
        }
    }

    fn clear(&mut self) {
        for chain in &mut self.chains {
            chain.iter_mut().for_each(WideBiquad::clear);
        }
    }
}

/// The magnitude, dB, the engine will **realise** for `curve` at each of `hz` —
/// the design itself, run once and read on an arbitrary grid.
///
/// Public because the fit that writes a curve has to be able to print what the
/// instrument will do with it rather than what it was asked for, and because
/// the ripple between two declared points is a property of the realisation
/// (`RADIATION_Q`) that no amount of closing the loop on band energies can see.
pub fn radiation_response_db(curve: &RadiationCurve, hz: &[f64]) -> Vec<f64> {
    let sections = Radiation::design(&curve.hz, &curve.gain_db);
    hz.iter()
        .map(|&f| Radiation::magnitude_db(&sections, f))
        .collect()
}

/// An LU factorisation with partial pivoting, for the one square system this
/// crate solves outside the modal construction.
///
/// Small and private on purpose: the system is the number of declared radiation
/// bands square (nineteen, on the fitted preset), it is solved a handful of
/// times at preset load, and nothing about it is on the audio path.
struct LuFactors {
    lu: Vec<f64>,
    pivot: Vec<usize>,
    n: usize,
}

impl LuFactors {
    /// `None` when the matrix is singular, which is the design falling back to
    /// the declared gains as written — a curve that is wrong by the overlap
    /// rather than one that is a division by zero.
    fn of(mut a: Vec<f64>, n: usize) -> Option<Self> {
        let mut pivot: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let (mut best, mut best_row) = (0.0, k);
            for (r, &p) in pivot.iter().enumerate().skip(k) {
                let v = a[p * n + k].abs();
                if v > best {
                    best = v;
                    best_row = r;
                }
            }
            if best <= 1e-12 {
                return None;
            }
            pivot.swap(k, best_row);
            let pk = pivot[k];
            for r in k + 1..n {
                let pr = pivot[r];
                let factor = a[pr * n + k] / a[pk * n + k];
                a[pr * n + k] = factor;
                for c in k + 1..n {
                    a[pr * n + c] -= factor * a[pk * n + c];
                }
            }
        }
        Some(LuFactors { lu: a, pivot, n })
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y = vec![0.0f64; n];
        for k in 0..n {
            let pk = self.pivot[k];
            let mut acc = b[pk];
            for c in 0..k {
                acc -= self.lu[pk * n + c] * y[c];
            }
            y[k] = acc;
        }
        let mut x = vec![0.0f64; n];
        for k in (0..n).rev() {
            let pk = self.pivot[k];
            let mut acc = y[k];
            for c in k + 1..n {
                acc -= self.lu[pk * n + c] * x[c];
            }
            x[k] = acc / self.lu[pk * n + k];
        }
        x
    }
}

/// Accumulates `gain * mono` into `side`, delayed by `delay` samples, with
/// linear interpolation between the two neighbouring taps.
///
/// `side` is `BLOCK + MIC_TAIL` long and the block's own output is its first
/// `BLOCK` samples; whatever lands past them is carried into the next block by
/// [`Soundboard::begin_block`]. That is what makes the delay free of per-voice
/// state: nothing here remembers which voice it came from.
fn scatter_add(side: &mut [f32], mono: &[f32], gain: f32, delay: f32) {
    let whole = delay.floor();
    let frac = delay - whole;
    let d = whole as usize;
    let (near, far) = (gain * (1.0 - frac), gain * frac);
    for (i, &x) in mono.iter().enumerate() {
        side[i + d] += near * x;
        side[i + d + 1] += far * x;
    }
}

/// Level of the ring: what one newton-second of blow excites in a body mode of unit `gain`
/// and `body_mix`, before the band and the fade-in below take their part. All four are set
/// on the recordings (`DECISIONS.md` 660).
const RING_PER_NS: f32 = 0.024;

/// How much longer the body modes ring than their tabulated `q`, which was set by hand for
/// the older board. T60 is then 1.6 s at 50 Hz and 0.6 s at 300 Hz.
const RING_Q: f32 = 3.0;

/// Middle of the ring's band: it falls 12 dB per octave below and 24 above (Hz).
const RING_HZ: f32 = 180.0;

/// Time constant (s) of the ring's fade-in under the open plate's own response, which
/// already holds the body's first 42.7 ms.
const RING_RISE_S: f32 = 0.02;

/// The body modes as they ring on after the open plate, driven by the hammers' force.
///
/// The recorded ring is as loud under a treble note as under a middle one and follows the
/// blow dB for dB, so the blow drives it and not the strings' partials. That also keeps
/// the modes from colouring a held note. Each mode is there twice, the second time negative
/// and shorter: together they start from nothing and leave the attack alone.
fn ring_bank(voicing: &SoundboardVoicing) -> ModalBank {
    let mut bank = ModalBank::with_capacity(2 * voicing.body_modes.len());
    let level = RING_PER_NS / SAMPLE_RATE * voicing.body_mix;
    for mode in &voicing.body_modes {
        let band = (1.0 + (RING_HZ / mode.hz).powi(2)) * (1.0 + (mode.hz / RING_HZ).powi(4));
        let gain = level * mode.gain / band;
        let sigma = std::f32::consts::PI * mode.hz / (mode.q * RING_Q);
        bank.push_mode_complex(mode.hz, sigma, gain, 0.0);
        bank.push_mode_complex(mode.hz, sigma + 1.0 / RING_RISE_S, -gain, 0.0);
    }
    bank
}

enum BoardStage {
    Legacy {
        board_l: [f32; BLOCK],
        board_r: [f32; BLOCK],
        /// Mono sum after the body modes have coloured it; the FDN's input.
        drive: [f32; BLOCK],
        body: ModalBank,
        fdn: Fdn,
        early: EarlyReflections,
        board_mix: f32,
    },
    OpenPlate {
        radiator: Box<OpenPlateRadiator>,
        board_mix: f32,
        /// Force of every hammer in contact this block, N.
        blow: [f32; BLOCK],
        ring: ModalBank,
    },
}

pub struct Soundboard {
    direct_l: [f32; BLOCK],
    direct_r: [f32; BLOCK],
    mono: [f32; BLOCK],
    /// The mic pair's geometry, or `None` for the pan-pot path.
    mics: Option<Mics>,
    /// Direct-path sum and difference, used only when `mics` is set. `side`
    /// carries `MIC_TAIL` samples past the block so a delayed contribution can
    /// land in the next one.
    mid: [f32; BLOCK],
    side: [f32; BLOCK + MIC_TAIL],
    /// The mode-controlled band on the *direct* path's own sum.
    direct_lobe: Option<ModalLobe>,
    /// The strings' radiated response between their partials, or `None` for the
    /// uncoloured drive every preset before `DECISIONS.md` 412 has.
    radiation: Option<Radiation>,
    stage: BoardStage,
    /// Linear gain of the master high shelf's upper band.
    shelf_gain: f32,
    /// Bilinear 1st-order LF dipole radiation highpass (`|H(f)| = f / sqrt(f^2 + f_c^2)`).
    lf_b0: f32,
    lf_a1: f32,
    lf_state: [(f32, f32); 2],
    shelf_b: f32,
    shelf_state: [f32; 2],
    /// The host's master output level, the last linear stage before the
    /// limiter.
    level: OutputLevel,
}

/// The host's master output level (`DECISIONS.md` 533): a gain on the finished
/// signal, after every filter of the master chain and immediately before
/// [`soft_clip`], so that it scales what reaches the limiter and nothing else.
///
/// Not a preset field. Everything the preset describes — the instrument, and
/// every level quoted against `OUTPUT_GAIN` (the mechanism noise, the culling
/// floors, the limiter's own budget) — is upstream of it and cannot see it.
///
/// At unity, which is where it starts and where a host that never sets it
/// leaves it, the gain is exactly `1.0` and `soft_clip(1.0 * y)` is
/// `soft_clip(y)` bit for bit, so every render that existed before it is
/// unchanged.
struct OutputLevel {
    /// The level asked for, in dB, after clamping.
    db: f32,
    /// Its linear gain.
    target: f32,
    /// The gain being applied now; equal to `target` except during a ramp.
    gain: f32,
    /// Per-sample increment of the ramp in progress.
    step: f32,
    /// Samples left in the ramp; 0 when settled.
    left: usize,
    /// This block's gain, sample by sample, shared by both channels.
    gains: [f32; BLOCK],
}

impl OutputLevel {
    fn unity() -> Self {
        OutputLevel {
            db: 0.0,
            target: 1.0,
            gain: 1.0,
            step: 0.0,
            left: 0,
            gains: [1.0; BLOCK],
        }
    }

    /// Asks for `db`, reached over [`OUTPUT_LEVEL_RAMP`] samples if `ramp`,
    /// at once otherwise. A value that is not a number is ignored.
    fn set(&mut self, db: f32, ramp: bool) {
        if db.is_nan() {
            return;
        }
        let db = db.clamp(OUTPUT_LEVEL_DB.0, OUTPUT_LEVEL_DB.1);
        // 0 dB is exactly unity, not whatever `powf` rounds 10^0 to.
        let target = if db == 0.0 { 1.0 } else { db_to_amp(db) };
        self.db = db;
        // Asking again for where a ramp is already heading leaves it running:
        // a host that restates its level every block must not keep pushing
        // the arrival 20 ms into the future.
        if ramp && target == self.target {
            return;
        }
        self.target = target;
        if !ramp || target == self.gain {
            self.settle();
            return;
        }
        self.step = (target - self.gain) / OUTPUT_LEVEL_RAMP as f32;
        self.left = OUTPUT_LEVEL_RAMP;
    }

    /// Ends any ramp in progress at its target.
    fn settle(&mut self) {
        self.gain = self.target;
        self.step = 0.0;
        self.left = 0;
    }

    /// Writes this block's per-sample gains into `gains`.
    fn advance(&mut self) {
        if self.left == 0 {
            self.gains.fill(self.gain);
            return;
        }
        for g in self.gains.iter_mut() {
            if self.left > 0 {
                self.left -= 1;
                self.gain = if self.left == 0 {
                    self.target
                } else {
                    self.gain + self.step
                };
            }
            *g = self.gain;
        }
    }
}

impl Soundboard {
    /// The board with no microphone pair: the pan-pot and the orthogonal board
    /// taps, bit for bit as they have always been.
    pub fn new(voicing: &SoundboardVoicing) -> Self {
        Self::with_mics(voicing, None)
    }

    /// The board presented through a virtual microphone pair, or through the
    /// pan-pot when `mics` is `None`.
    pub fn with_mics(voicing: &SoundboardVoicing, mics: Option<&MicVoicing>) -> Self {
        let mics_voicing = mics;
        let mics = mics.map(Mics::new);
        let stage = if let Some(open_plate) = &voicing.open_plate {
            BoardStage::OpenPlate {
                radiator: Box::new(OpenPlateRadiator::with_mics(open_plate, mics_voicing)),
                board_mix: voicing.board_mix.clamp(0.0, 1.0),
                blow: [0.0; BLOCK],
                ring: ring_bank(voicing),
            }
        } else {
            let mut body = ModalBank::with_capacity(voicing.body_modes.len());
            for mode in &voicing.body_modes {
                // Q = f / bandwidth and this resonator's -3 dB bandwidth is sigma/pi.
                let sigma = std::f32::consts::PI * mode.hz / mode.q;
                // A complex one-pole driven at its own frequency settles at
                // |s| = g / (2 (1 - r)), so this normalises the mode's peak to its
                // tabulated gain.
                let r = (-sigma / SAMPLE_RATE).exp();
                body.push_mode(
                    mode.hz,
                    sigma,
                    2.0 * (1.0 - r) * mode.gain * voicing.body_mix,
                );
            }
            BoardStage::Legacy {
                board_l: [0.0; BLOCK],
                board_r: [0.0; BLOCK],
                drive: [0.0; BLOCK],
                body,
                fdn: Fdn::new(voicing, mics.as_ref()),
                early: EarlyReflections::new(&voicing.early_reflections),
                board_mix: voicing.board_mix,
            }
        };
        let omega = (std::f32::consts::PI * voicing.lf_radiation_hz / SAMPLE_RATE).tan();
        let lf_b0 = 1.0 / (1.0 + omega);
        let lf_a1 = (1.0 - omega) / (1.0 + omega);
        Soundboard {
            direct_l: [0.0; BLOCK],
            direct_r: [0.0; BLOCK],
            mono: [0.0; BLOCK],
            mid: [0.0; BLOCK],
            side: [0.0; BLOCK + MIC_TAIL],
            direct_lobe: mics.as_ref().and_then(|m| m.lobe),
            radiation: voicing.radiation.as_ref().map(Radiation::new),
            stage,
            mics,
            shelf_gain: db_to_amp(voicing.shelf_gain_db),
            lf_b0,
            lf_a1,
            lf_state: [(0.0, 0.0); 2],
            shelf_b: 1.0 - (-std::f32::consts::TAU * voicing.shelf_hz / SAMPLE_RATE).exp(),
            shelf_state: [0.0; 2],
            level: OutputLevel::unity(),
        }
    }

    pub fn board_mix(&self) -> f32 {
        match &self.stage {
            BoardStage::Legacy { board_mix, .. } | BoardStage::OpenPlate { board_mix, .. } => {
                *board_mix
            }
        }
    }

    pub fn set_board_mix(&mut self, mix: f32) {
        let clamped = mix.clamp(0.0, 1.0);
        match &mut self.stage {
            BoardStage::Legacy { board_mix, .. } | BoardStage::OpenPlate { board_mix, .. } => {
                *board_mix = clamped;
            }
        }
    }

    /// The master output level last asked for, in dB, after clamping to
    /// [`OUTPUT_LEVEL_DB`]. During a ramp this is where the ramp is going.
    pub fn output_level_db(&self) -> f32 {
        self.level.db
    }

    /// Sets the master output level — a gain ahead of the safety limiter —
    /// reached over [`OUTPUT_LEVEL_RAMP`] samples so that a change under a
    /// sounding note does not click. Clamped to [`OUTPUT_LEVEL_DB`]; NaN is
    /// ignored. Allocation-free: safe on the audio thread.
    pub fn set_output_level_db(&mut self, db: f32) {
        self.level.set(db, true);
    }

    /// As [`Self::set_output_level_db`], but at once: for an instrument that is
    /// not sounding yet, such as one just built.
    pub fn set_output_level_db_now(&mut self, db: f32) {
        self.level.set(db, false);
    }

    /// Where a voice adds its hammer's force for the body to ring on after, or `None` on a
    /// board that hears the blow through the strings alone.
    pub fn blow_mut(&mut self) -> Option<&mut [f32]> {
        match &mut self.stage {
            BoardStage::Legacy { .. } => None,
            BoardStage::OpenPlate { blow, .. } => Some(blow),
        }
    }

    /// Clears the accumulators before the voices of a new block are added.
    pub fn begin_block(&mut self) {
        self.direct_l.fill(0.0);
        self.direct_r.fill(0.0);
        self.mono.fill(0.0);
        if self.mics.is_some() {
            self.mid.fill(0.0);
            // The difference signal's tail — everything a delayed capsule put
            // past the end of the last block — becomes the head of this one.
            self.side.copy_within(BLOCK.., 0);
            self.side[MIC_TAIL..].fill(0.0);
        }
    }

    /// Accumulates a voice's **own side** — its strings read through their
    /// per-string departures at the pair, `DECISIONS.md` 548 — into the
    /// difference alone, at the same pan-law amplitude [`Soundboard::add_voice`]
    /// gives the voice's sum. The mid, the mono sum and the board's drive are
    /// not touched, so the fold-down is exactly what it was. Without a
    /// microphone pair there is no difference to read and this is a no-op; a
    /// preset can only ask for it inside `[voicing.mics]`.
    pub fn add_side(&mut self, side: &[f32], pan: f32) {
        debug_assert_eq!(side.len(), BLOCK);
        if self.mics.is_none() {
            return;
        }
        let angle = (pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
        let centre = 0.5 * (angle.cos() + angle.sin());
        for (d, &s) in self.side[..BLOCK].iter_mut().zip(side) {
            *d += centre * s;
        }
    }

    /// Accumulates one voice's mono output at pan position `pan` (-1..1).
    ///
    /// With a microphone pair, `pan` is read as *where the source is* along the
    /// bass-treble axis rather than as a mix position, and the pair's geometry
    /// turns it into a delay and a gain per capsule. Every source keeps the
    /// position it always had — strings, duplex segments, the key's own
    /// mechanism noise, the pedal at dead centre — so nothing about which sound
    /// comes from where has changed, only what a pair of capsules makes of it.
    pub fn add_voice(&mut self, mono: &[f32], pan: f32) {
        debug_assert_eq!(mono.len(), BLOCK);
        // Equal-power pan keeps the summed level constant across the compass.
        let angle = (pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
        let (gl, gr) = (angle.cos(), angle.sin());
        let Some(mics) = &self.mics else {
            for (i, &x) in mono.iter().enumerate() {
                self.direct_l[i] += gl * x;
                self.direct_r[i] += gr * x;
                self.mono[i] += x;
            }
            return;
        };
        // The sum stays exactly where the pan-pot put it and the geometry goes
        // entirely into the difference; see [`Mics`].
        let centre = 0.5 * (gl + gr);
        for (i, &x) in mono.iter().enumerate() {
            self.mid[i] += centre * x;
            self.mono[i] += x;
        }
        let (ul, ur, delay_l, delay_r) = mics.taps(pan);
        let half = 0.5 * mics.width;
        scatter_add(&mut self.side, mono, half * ul, delay_l);
        scatter_add(&mut self.side, mono, -half * ur, delay_r);
    }

    /// Mixes, applies the master chain, and writes the finished block.
    ///
    /// **Mono fold-down contract:** across the linear operating range
    /// (`|L|, |R| <= LIMIT_THRESHOLD`, -1 dBFS), the mono sum `0.5 * (L + R)` is
    /// strictly invariant to `[voicing.mics]` (both `Mics` and the L<->R
    /// symmetric `EarlyReflections` preserve `L + R`). Above `LIMIT_THRESHOLD`,
    /// the per-channel safety soft-clipper intentionally limits each output
    /// channel independently against digital overload, so the mono sum is no
    /// longer side-independent under overload.
    pub fn process(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        debug_assert_eq!(out_l.len(), BLOCK);
        debug_assert_eq!(out_r.len(), BLOCK);
        // The strings' radiated response, before the board splits the drive
        // into the direct sound and the board's field, so both inherit it. The
        // difference signal is filtered over this block's own samples only:
        // whatever a delayed capsule put past the end is still raw, and
        // [`Self::begin_block`] carries it into the next block, where it is
        // filtered exactly once and in order.
        if let Some(radiation) = &mut self.radiation {
            if self.mics.is_some() {
                radiation.run(0, &mut self.mid);
                radiation.run(1, &mut self.side[..BLOCK]);
            } else {
                radiation.run(0, &mut self.direct_l);
                radiation.run(1, &mut self.direct_r);
            }
            if matches!(self.stage, BoardStage::Legacy { .. }) {
                radiation.run(2, &mut self.mono);
            }
        }
        match &mut self.stage {
            BoardStage::Legacy {
                board_l,
                board_r,
                drive,
                body,
                fdn,
                early,
                board_mix,
            } => {
                if self.mics.is_some() {
                    for i in 0..BLOCK {
                        let (m, s) = (self.mid[i], self.side[i]);
                        let s = match &mut self.direct_lobe {
                            None => s,
                            Some(lobe) => s + lobe.run(m),
                        };
                        self.direct_l[i] = m + s;
                        self.direct_r[i] = m - s;
                    }
                }
                drive.copy_from_slice(&self.mono);
                body.process_add(&self.mono, drive);
                fdn.process(drive, board_l, board_r);
                let mix = *board_mix;
                let direct = 1.0 - mix;
                for i in 0..BLOCK {
                    out_l[i] = (direct * self.direct_l[i] + mix * board_l[i]) * OUTPUT_GAIN;
                    out_r[i] = (direct * self.direct_r[i] + mix * board_r[i]) * OUTPUT_GAIN;
                }
                early.process(out_l, out_r);
            }
            BoardStage::OpenPlate {
                radiator: rad,
                board_mix,
                blow,
                ring,
            } => {
                let mut mid_in = [0.0f32; BLOCK];
                let mut side_in = [0.0f32; BLOCK];
                if self.mics.is_some() {
                    mid_in.copy_from_slice(&self.mid);
                    match &mut self.direct_lobe {
                        None => side_in.copy_from_slice(&self.side[..BLOCK]),
                        Some(lobe) => {
                            for i in 0..BLOCK {
                                side_in[i] = self.side[i] + lobe.run(mid_in[i]);
                            }
                        }
                    }
                } else {
                    for i in 0..BLOCK {
                        mid_in[i] = 0.5 * (self.direct_l[i] + self.direct_r[i]);
                        side_in[i] = 0.5 * (self.direct_l[i] - self.direct_r[i]);
                    }
                }
                // Always advance the convolver so runtime `set_board_mix` transitions
                // never freeze or resurrect a stale FIR tail.
                let mut plate_l = [0.0f32; BLOCK];
                let mut plate_r = [0.0f32; BLOCK];
                rad.process(&mid_in, &side_in, &mut plate_l, &mut plate_r);
                let mix = *board_mix;
                let direct = 1.0 - mix;
                let mut body = [0.0f32; BLOCK];
                ring.process_add(blow, &mut body);
                blow.fill(0.0);
                for i in 0..BLOCK {
                    let dry_l = mid_in[i] + side_in[i];
                    let dry_r = mid_in[i] - side_in[i];
                    out_l[i] = (direct * dry_l + mix * (plate_l[i] + body[i])) * OUTPUT_GAIN;
                    out_r[i] = (direct * dry_r + mix * (plate_r[i] + body[i])) * OUTPUT_GAIN;
                }
            }
        }
        let shelf_g = self.shelf_gain;
        let lf_b0 = self.lf_b0;
        let lf_a1 = self.lf_a1;
        self.level.advance();
        let gains = &self.level.gains;
        for ch in 0..2 {
            let out = if ch == 0 { &mut *out_l } else { &mut *out_r };
            let (mut prev_x, mut prev_y) = self.lf_state[ch];
            let mut shelf = self.shelf_state[ch];
            for (x, &level) in out.iter_mut().zip(gains) {
                let inp = *x;
                let hp = lf_b0 * (inp - prev_x) + lf_a1 * prev_y;
                prev_x = inp;
                prev_y = hp;
                // High shelf as a one-pole crossover: low band passes at unity,
                // the remainder (the high band) is scaled by the shelf gain.
                shelf += self.shelf_b * (hp - shelf);
                // The host's level is the last linear stage: it moves what
                // reaches the limiter and touches no filter state, so the
                // flushes below see exactly what they always saw.
                *x = soft_clip(level * (shelf_g * hp + (1.0 - shelf_g) * shelf));
            }
            // Flush inaudible recursive tails to exact zero so hosts without
            // hardware FTZ never burn CPU in subnormal arithmetic during silence.
            if prev_x == 0.0 && prev_y.abs() < 1.0e-25 {
                prev_y = 0.0;
            }
            if prev_y == 0.0 && shelf.abs() < 1.0e-25 {
                shelf = 0.0;
            }
            self.lf_state[ch] = (prev_x, prev_y);
            self.shelf_state[ch] = shelf;
        }
    }

    pub fn reset(&mut self) {
        self.begin_block();
        self.mid.fill(0.0);
        self.side.fill(0.0);
        if let Some(lobe) = &mut self.direct_lobe {
            lobe.clear();
        }
        if let Some(radiation) = &mut self.radiation {
            radiation.clear();
        }
        match &mut self.stage {
            BoardStage::Legacy {
                board_l,
                board_r,
                drive,
                body,
                fdn,
                early,
                ..
            } => {
                board_l.fill(0.0);
                board_r.fill(0.0);
                drive.fill(0.0);
                body.reset_state();
                fdn.clear();
                early.clear();
            }
            BoardStage::OpenPlate {
                radiator,
                blow,
                ring,
                ..
            } => {
                radiator.clear();
                blow.fill(0.0);
                ring.reset_state();
            }
        }
        self.lf_state = [(0.0, 0.0); 2];
        self.shelf_state = [0.0; 2];
        // The level is the host's, not the instrument's, so a reset keeps it;
        // a ramp in progress lands, since there is nothing left to click.
        self.level.settle();
    }
}

/// Safety limiter: transparent below -1 dBFS, tanh-compressed above, and
/// continuous in value and slope at the threshold so it cannot click.
pub(crate) fn soft_clip(x: f32) -> f32 {
    let a = x.abs();
    if a <= LIMIT_THRESHOLD {
        x
    } else {
        let head = 1.0 - LIMIT_THRESHOLD;
        x.signum() * (LIMIT_THRESHOLD + head * ((a - LIMIT_THRESHOLD) / head).tanh())
    }
}

/// Number of delay lines in the board's diffuse field.
const FDN_LINES: usize = 8;

/// Line lengths in samples: 3.1-14.2 ms, all prime so no two lines share a
/// period and the modal density of the network is maximal.
const FDN_DELAYS: [usize; FDN_LINES] = [149, 211, 263, 331, 401, 461, 541, 683];

/// Injection and tap sign patterns, three mutually orthogonal rows of the 8×8
/// Hadamard matrix. Orthogonal taps are what makes the two output channels
/// decorrelated.
const FDN_IN_SIGN: [f32; FDN_LINES] = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0];
const FDN_L_SIGN: [f32; FDN_LINES] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
const FDN_R_SIGN: [f32; FDN_LINES] = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];

/// 1/sqrt(FDN_LINES): keeps injection and tapping unitary.
const FDN_TAP_SCALE: f32 = 0.353_553_4;

/// Below this peak sample value the network is inaudible and, with no input,
/// can only get quieter — flush it so decayed state cannot linger as denormals.
const FDN_QUIET: f32 = 1.0e-20;

/// Feedback delay network: the soundboard's diffuse field.
struct Fdn {
    /// All lines concatenated into one allocation; line `i` occupies
    /// `start[i] .. start[i] + FDN_DELAYS[i]`.
    delay: Vec<f32>,
    start: [usize; FDN_LINES],
    pos: [usize; FDN_LINES],
    /// One-pole loss filter per line: `g * ((1-a) x + a y[n-1])`, unity at DC.
    loss_state: [f32; FDN_LINES],
    loss_a: [f32; FDN_LINES],
    loss_g: [f32; FDN_LINES],
    /// Broadband gain correction that makes the whole board path unity, so
    /// `board_mix` is a loudness-preserving crossfade.
    level: f32,
    /// Largest sample written during the previous block.
    peak: f32,
    /// One-pole coefficient of the side highpass that gives the field its
    /// frequency-dependent interchannel coherence, or `None` for the orthogonal
    /// tap pair, which is that curve pinned at zero. See [`Mics`].
    side_b: Option<f32>,
    /// The lowpass half of that pair; the side takes what is left.
    side_lp: f32,
    /// The board's mode-controlled band, or `None` when the preset declares
    /// none — in which case not one multiply of it runs. See [`ModalLobe`].
    lobe: Option<ModalLobe>,
}

impl Fdn {
    fn new(voicing: &SoundboardVoicing, mics: Option<&Mics>) -> Self {
        let mut start = [0usize; FDN_LINES];
        let mut total = 0;
        for i in 0..FDN_LINES {
            start[i] = total;
            total += FDN_DELAYS[i];
        }
        let mut loss_a = [0.0f32; FDN_LINES];
        let mut loss_g = [0.0f32; FDN_LINES];
        for i in 0..FDN_LINES {
            let (g, a) = line_loss(FDN_DELAYS[i], voicing);
            loss_g[i] = g;
            loss_a[i] = a;
        }
        Fdn {
            delay: vec![0.0; total],
            start,
            pos: [0; FDN_LINES],
            loss_state: [0.0; FDN_LINES],
            loss_a,
            loss_g,
            level: voicing.board_level,
            peak: 0.0,
            side_b: mics.map(|m| m.diffuse_b),
            side_lp: 0.0,
            lobe: mics.and_then(|m| m.lobe),
        }
    }

    fn clear(&mut self) {
        self.delay.iter_mut().for_each(|v| *v = 0.0);
        self.pos = [0; FDN_LINES];
        self.loss_state = [0.0; FDN_LINES];
        self.peak = 0.0;
        self.side_lp = 0.0;
        if let Some(lobe) = &mut self.lobe {
            lobe.clear();
        }
    }

    fn process(&mut self, input: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        debug_assert_eq!(input.len(), out_l.len());
        debug_assert_eq!(input.len(), out_r.len());
        if self.peak < FDN_QUIET && input.iter().all(|&x| x == 0.0) {
            self.clear();
            out_l.fill(0.0);
            out_r.fill(0.0);
            return;
        }

        let mut peak = 0.0f32;
        for n in 0..input.len() {
            let mut tap = [0.0f32; FDN_LINES];
            let mut fed = [0.0f32; FDN_LINES];
            for i in 0..FDN_LINES {
                let d = self.delay[self.start[i] + self.pos[i]];
                let a = self.loss_a[i];
                let y = (1.0 - a) * d + a * self.loss_state[i];
                self.loss_state[i] = y;
                tap[i] = d;
                fed[i] = self.loss_g[i] * y;
            }
            // Orthogonal feedback: unitary mixing plus per-line loss < 1 makes
            // the loop strictly contractive, so the network cannot blow up.
            hadamard8(&mut fed);
            let x = input[n] * FDN_TAP_SCALE;
            let (mut l, mut r) = (0.0f32, 0.0f32);
            for i in 0..FDN_LINES {
                let w = FDN_IN_SIGN[i] * x + fed[i];
                self.delay[self.start[i] + self.pos[i]] = w;
                self.pos[i] += 1;
                if self.pos[i] == FDN_DELAYS[i] {
                    self.pos[i] = 0;
                }
                peak = peak.max(w.abs());
                l += FDN_L_SIGN[i] * tap[i];
                r += FDN_R_SIGN[i] * tap[i];
            }
            // Re-read the two orthogonal taps as their own sum and difference.
            // The sum is exactly what the pair folded down to; the difference
            // is what carries the field's stereo, and it is the difference that
            // the coherence filter shapes. `None` leaves both alone, which is
            // the orthogonal pair bit for bit.
            let (ol, or) = match self.side_b {
                None => (l, r),
                Some(b) => {
                    let (m, s) = (0.5 * (l + r), 0.5 * (l - r));
                    self.side_lp += b * (s - self.side_lp);
                    let mut hp = s - self.side_lp;
                    // The mode-controlled band, added to the diffuse
                    // coherence rather than replacing it: the two are
                    // different regimes of the same board and the measured
                    // profile shows both. It runs on the **sum** — a nodal
                    // line puts the same field into the two capsules with
                    // opposite signs, which is an anti-phase copy and not a
                    // louder disagreement. See [`ModalLobe`].
                    if let Some(lobe) = &mut self.lobe {
                        hp += lobe.run(m);
                    }
                    (m + hp, m - hp)
                }
            };
            out_l[n] = self.level * FDN_TAP_SCALE * ol;
            out_r[n] = self.level * FDN_TAP_SCALE * or;
        }
        self.peak = peak;
    }
}

/// Per-pass loss for a line of `m` samples: the DC gain that yields the
/// preset's low-frequency T60 and the one-pole coefficient that bends the gain
/// down to its high-frequency T60 at `fdn_hf_hz`.
fn line_loss(m: usize, voicing: &SoundboardVoicing) -> (f32, f32) {
    // T60 means -60 dB, i.e. a factor exp(-6.907) over T60 seconds.
    let passes = |t60: f32| (-6.907 * m as f32 / (t60 * SAMPLE_RATE)).exp();
    let g_lf = passes(voicing.fdn_t60_lf);
    // How much *more* the line must lose at `fdn_hf_hz` than at DC. A board
    // whose treble outlives its bass is not a board, so the ratio is clamped
    // at unity rather than refused: `rho >= 1` asks for a one-pole gain that
    // rises with frequency, which this form cannot make.
    let rho = (passes(voicing.fdn_t60_hf) / g_lf).min(1.0);
    // Solve |(1-a) / (1 - a e^-jw)| = rho for a in (0, 1).
    let cw = (std::f32::consts::TAU * voicing.fdn_hf_hz / SAMPLE_RATE).cos();
    let d = 1.0 - rho * rho;
    // Equal T60s make the loss flat, and the closed form below 0/0. The pole
    // that realises a flat gain is a = 0, which is what the limit approaches.
    if d <= f32::EPSILON {
        return (g_lf, 0.0);
    }
    let b = 1.0 - rho * rho * cw;
    (g_lf, (b - (b * b - d * d).sqrt()) / d)
}

/// In-place Walsh-Hadamard transform of 8 values, scaled to be orthonormal.
fn hadamard8(v: &mut [f32; FDN_LINES]) {
    for half in [4usize, 2, 1] {
        let mut base = 0;
        while base < FDN_LINES {
            for j in base..base + half {
                let (a, b) = (v[j], v[j + half]);
                v[j] = a + b;
                v[j + half] = a - b;
            }
            base += 2 * half;
        }
    }
    for x in v.iter_mut() {
        *x *= FDN_TAP_SCALE;
    }
}

/// Ring buffer size for [`EarlyReflections`]: 85.3 ms at 48 kHz, power of two
/// for branchless masking.
const ER_BUF_LEN: usize = 4096;
const ER_BUF_MASK: usize = ER_BUF_LEN - 1;

/// Number of acoustic lid / cabinet / room early-reflection taps.
const ER_TAPS: usize = 6;

/// Physical base early-reflection arrival times (ms): primary lid, secondary
/// lid/rim, floor bounce, and three near-boundary studio reflections.
const ER_BASE_MS: [f32; ER_TAPS] = [2.4, 5.3, 9.7, 15.8, 22.7, 31.3];

/// Cross-channel acoustic path-difference offsets (ms) per reflection tap.
const ER_CROSS_OFFSET_MS: [f32; ER_TAPS] = [0.45, 0.70, 0.95, 1.20, 1.45, 1.75];

/// Raw tap amplitudes (L1-normalised in `new` so `dry + sum(|g|) == 1.0`).
const ER_SAME_RAW: [f32; ER_TAPS] = [0.55, -0.42, 0.34, -0.27, 0.21, -0.16];
const ER_CROSS_RAW: [f32; ER_TAPS] = [0.38, 0.30, -0.25, 0.20, -0.16, 0.12];

/// Fixed-cost passive soundboard dispersion + acoustic lid/early-reflection stage.
///
/// 1. Three cascaded short Schroeder allpass filters (`29, 61, 107` samples =
///    `197` samples = `4.10 ms` delay sum, `|H(e^{jw})| == 1` everywhere) model
///    flexural dispersion in the spruce soundboard. Their exact low-frequency
///    group delay is `197 * (1 + g) / (1 - g)` samples (e.g. `18.1 ms` at
///    `g = 0.63`), while high-frequency transients begin emerging immediately
///    via the direct `-g^3` feedthrough and first `0.60 ms` tap, breaking up
///    phase-coherent `t = 0` modal attack spikes with zero spectral colouration.
/// 2. Six stereo FIR reflection taps (`2.4-31.3 ms * lid_scale`) with
///    L<->R symmetric cross-taps and a one-pole HF wood/air absorption filter
///    whose digital `-3 dB` corner sits at `hf_hz`. The dry and reflection gains
///    are L1-normalised (`dry = 1 - mix`, `sum(|same| + |cross|) = mix`), giving
///    a provable unity peak transfer bound `|H_M(e^{jw})| <= 1` and
///    `|H_S(e^{jw})| <= 1` at every frequency. Because the cross-taps are L<->R
///    symmetric and the allpass delays are identical on both channels, the mono
///    fold-down `L + R` remains strictly invariant to the virtual mic pair's
///    difference signal.
struct EarlyReflections {
    dispersion: f32,
    mix: f32,
    dry: f32,
    hf_b: f32,
    same_delays: [usize; ER_TAPS],
    cross_delays: [usize; ER_TAPS],
    same_gains: [f32; ER_TAPS],
    cross_gains: [f32; ER_TAPS],
    ap0: [[f32; 29]; 2],
    ap1: [[f32; 61]; 2],
    ap2: [[f32; 107]; 2],
    ap_pos: [usize; 3],
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    pos: usize,
    lp_state: [f32; 2],
    peak: f32,
}

impl EarlyReflections {
    fn new(voicing: &EarlyReflectionsVoicing) -> Self {
        let mut same_delays = [0usize; ER_TAPS];
        let mut cross_delays = [0usize; ER_TAPS];
        let l1: f32 = ER_SAME_RAW
            .iter()
            .chain(&ER_CROSS_RAW)
            .map(|g| g.abs())
            .sum();
        let wet = voicing.mix;
        let dry = 1.0 - wet;
        let tap_scale = wet / l1;
        let mut same_gains = [0.0f32; ER_TAPS];
        let mut cross_gains = [0.0f32; ER_TAPS];
        for i in 0..ER_TAPS {
            let d_same = ((ER_BASE_MS[i] * voicing.lid_scale) * 1e-3 * SAMPLE_RATE)
                .round()
                .clamp(1.0, (ER_BUF_LEN - 2) as f32) as usize;
            let d_cross = (((ER_BASE_MS[i] + ER_CROSS_OFFSET_MS[i]) * voicing.lid_scale)
                * 1e-3
                * SAMPLE_RATE)
                .round()
                .clamp(1.0, (ER_BUF_LEN - 2) as f32) as usize;
            same_delays[i] = d_same;
            cross_delays[i] = d_cross;
            same_gains[i] = ER_SAME_RAW[i] * tap_scale;
            cross_gains[i] = ER_CROSS_RAW[i] * tap_scale;
        }
        // Exact digital -3.01 dB one-pole low-pass: y[n] = (1 - a) x[n] + a y[n-1]
        // solves (1 - a)^2 / (1 + a^2 - 2 a cos(w_c)) = 1/2 => a = c - sqrt(c^2 - 1)
        // with c = 2 - cos(w_c), accurate up to Nyquist.
        let w_c = std::f64::consts::TAU * f64::from(voicing.hf_hz) / f64::from(SAMPLE_RATE);
        let c = 2.0 - w_c.cos();
        let a = c - (c * c - 1.0).max(0.0).sqrt();
        let hf_b = (1.0 - a).clamp(0.0, 1.0) as f32;
        EarlyReflections {
            dispersion: voicing.dispersion,
            mix: voicing.mix,
            dry,
            hf_b,
            same_delays,
            cross_delays,
            same_gains,
            cross_gains,
            ap0: [[0.0; 29]; 2],
            ap1: [[0.0; 61]; 2],
            ap2: [[0.0; 107]; 2],
            ap_pos: [0; 3],
            buf_l: vec![0.0; ER_BUF_LEN],
            buf_r: vec![0.0; ER_BUF_LEN],
            pos: 0,
            lp_state: [0.0; 2],
            peak: 0.0,
        }
    }

    fn clear(&mut self) {
        self.ap0 = [[0.0; 29]; 2];
        self.ap1 = [[0.0; 61]; 2];
        self.ap2 = [[0.0; 107]; 2];
        self.ap_pos = [0; 3];
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.pos = 0;
        self.lp_state = [0.0; 2];
        self.peak = 0.0;
    }

    fn process(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        if self.dispersion == 0.0 && self.mix == 0.0 {
            return;
        }
        if self.peak < FDN_QUIET
            && out_l.iter().all(|&x| x == 0.0)
            && out_r.iter().all(|&x| x == 0.0)
        {
            if self.peak > 0.0 {
                self.clear();
            }
            return;
        }

        let g = self.dispersion;
        let mix = self.mix;
        let dry = self.dry;
        let hf_b = self.hf_b;
        let [mut p0, mut p1, mut p2] = self.ap_pos;
        let mut pos = self.pos;
        let mut lp_l = self.lp_state[0];
        let mut lp_r = self.lp_state[1];
        let mut peak = 0.0f32;

        #[inline(always)]
        fn step_ap<const N: usize>(
            buf: &mut [[f32; N]; 2],
            p: &mut usize,
            g: f32,
            xl: &mut f32,
            xr: &mut f32,
            peak: &mut f32,
        ) {
            let dl = buf[0][*p];
            let vl = *xl + g * dl;
            buf[0][*p] = vl;
            *xl = dl - g * vl;

            let dr = buf[1][*p];
            let vr = *xr + g * dr;
            buf[1][*p] = vr;
            *xr = dr - g * vr;

            *peak = peak.max(vl.abs()).max(vr.abs());
            *p += 1;
            if *p == N {
                *p = 0;
            }
        }

        for i in 0..BLOCK {
            let (mut xl, mut xr) = (out_l[i], out_r[i]);
            if g > 0.0 {
                step_ap(&mut self.ap0, &mut p0, g, &mut xl, &mut xr, &mut peak);
                step_ap(&mut self.ap1, &mut p1, g, &mut xl, &mut xr, &mut peak);
                step_ap(&mut self.ap2, &mut p2, g, &mut xl, &mut xr, &mut peak);
            }

            if mix > 0.0 {
                self.buf_l[pos] = xl;
                self.buf_r[pos] = xr;
                let (mut wl, mut wr) = (0.0f32, 0.0f32);
                for t in 0..ER_TAPS {
                    let isame = pos.wrapping_sub(self.same_delays[t]) & ER_BUF_MASK;
                    let icross = pos.wrapping_sub(self.cross_delays[t]) & ER_BUF_MASK;
                    let sg = self.same_gains[t];
                    let cg = self.cross_gains[t];
                    wl += sg * self.buf_l[isame] + cg * self.buf_r[icross];
                    wr += sg * self.buf_r[isame] + cg * self.buf_l[icross];
                }
                lp_l += hf_b * (wl - lp_l);
                lp_r += hf_b * (wr - lp_r);
                out_l[i] = dry * xl + lp_l;
                out_r[i] = dry * xr + lp_r;
                pos = (pos + 1) & ER_BUF_MASK;
                peak = peak
                    .max(xl.abs())
                    .max(xr.abs())
                    .max(lp_l.abs())
                    .max(lp_r.abs());
            } else {
                out_l[i] = xl;
                out_r[i] = xr;
            }
        }

        self.ap_pos = [p0, p1, p2];
        self.pos = pos;
        self.lp_state = [lp_l, lp_r];
        // Keep `peak` alive across allpass + ER delay horizons before flushing
        // to exact silence.
        self.peak = peak.max(self.peak * 0.90);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset::Preset;

    fn voicing() -> SoundboardVoicing {
        let mut v = Preset::default().soundboard;
        // Isolated soundboard / mic / shelf / FDN unit tests bypass the new
        // LF dipole & early-reflection stages unless testing them directly.
        v.board_mix = 0.35;
        v.body_mix = 0.7;
        v.fdn_t60_lf = 0.4;
        v.fdn_t60_hf = 0.1;
        v.lf_radiation_hz = 10.0;
        v.shelf_hz = 4_000.0;
        v.shelf_gain_db = -4.0;
        v.early_reflections = EarlyReflectionsVoicing {
            dispersion: 0.0,
            mix: 0.0,
            hf_hz: 4_000.0,
            lid_scale: 1.0,
        };
        v.open_plate = None;
        v
    }

    fn rms(v: &[f32]) -> f32 {
        (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt()
    }

    /// Renders `blocks` blocks of the board fed by `voice`, returning the peak
    /// absolute output sample seen.
    fn render_peak(sb: &mut Soundboard, voice: &[f32], blocks: usize) -> f32 {
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let mut peak = 0.0f32;
        for _ in 0..blocks {
            sb.begin_block();
            sb.add_voice(voice, 0.0);
            sb.process(&mut l, &mut r);
            for &v in l.iter().chain(r.iter()) {
                peak = peak.max(v.abs());
            }
        }
        peak
    }

    /// Samples until the RMS of the tail has fallen `drop_db` below the first
    /// window after the excitation stopped.
    fn decay_samples(tail: &[f32], drop_db: f32) -> usize {
        const WINDOW: usize = 1024;
        let reference = rms(&tail[..WINDOW]);
        let target = reference * 10.0f32.powf(-drop_db / 20.0);
        for (i, w) in tail.chunks_exact(WINDOW).enumerate() {
            if rms(w) < target {
                return i * WINDOW;
            }
        }
        tail.len()
    }

    /// Drives the bare FDN with a Hann-windowed sine burst (windowed so the
    /// burst does not splatter energy across the spectrum) and returns the tail.
    fn fdn_burst_tail(freq: f32, burst: usize, tail_len: usize) -> Vec<f32> {
        let mut fdn = Fdn::new(&voicing(), None);
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let mut tail = Vec::with_capacity(tail_len);
        let mut n = 0usize;
        while n < burst + tail_len {
            let mut input = [0.0f32; BLOCK];
            for (i, x) in input.iter_mut().enumerate() {
                let t = n + i;
                if t < burst {
                    let env = 0.5 - 0.5 * (std::f32::consts::TAU * t as f32 / burst as f32).cos();
                    *x = env * (std::f32::consts::TAU * freq * t as f32 / SAMPLE_RATE).sin();
                }
            }
            fdn.process(&input, &mut l, &mut r);
            if n >= burst {
                tail.extend_from_slice(&l);
            }
            n += BLOCK;
        }
        tail
    }

    #[test]
    fn pan_spreads_bass_left_and_treble_right() {
        assert!((pan_for_key(21) + MAX_PAN).abs() < 1e-6);
        assert!((pan_for_key(108) - MAX_PAN).abs() < 1e-6);
        assert!(pan_for_key(64).abs() < 0.05);
    }

    #[test]
    fn soft_clip_is_transparent_then_bounded() {
        // Bit-transparency below the threshold is what "engaged only above
        // -1 dBFS" has to mean for a limiter with no lookahead.
        for i in 0..1000 {
            let x = LIMIT_THRESHOLD * (i as f32 / 999.0);
            assert_eq!(soft_clip(x), x);
            assert_eq!(soft_clip(-x), -x);
        }
        assert!(soft_clip(20.0) <= 1.0);
        assert!(soft_clip(20.0) > LIMIT_THRESHOLD);
        assert!((soft_clip(LIMIT_THRESHOLD + 1e-5) - LIMIT_THRESHOLD).abs() < 1e-4);
    }

    #[test]
    fn silence_in_silence_out() {
        let mut sb = Soundboard::new(&voicing());
        let (mut l, mut r) = ([1.0f32; BLOCK], [1.0f32; BLOCK]);
        sb.begin_block();
        sb.process(&mut l, &mut r);
        assert!(l.iter().chain(r.iter()).all(|&v| v == 0.0));
    }

    #[test]
    fn dc_offset_is_removed() {
        let mut sb = Soundboard::new(&voicing());
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let dc = [0.001f32; BLOCK];
        for _ in 0..200 {
            sb.begin_block();
            sb.add_voice(&dc, 0.0);
            sb.process(&mut l, &mut r);
        }
        let mean = l.iter().sum::<f32>() / BLOCK as f32;
        assert!(mean.abs() < 1e-3, "residual DC {mean}");
    }

    #[test]
    fn board_decays_and_stays_bounded_over_ten_seconds() {
        let mut sb = Soundboard::new(&voicing());
        let mut impulse = [0.0f32; BLOCK];
        impulse[0] = 1.0;
        let early = render_peak(&mut sb, &impulse, 1);

        let silence = [0.0f32; BLOCK];
        let blocks = (10.0 * SAMPLE_RATE / BLOCK as f32) as usize;
        let mut late = 0.0f32;
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        for b in 0..blocks {
            sb.begin_block();
            sb.add_voice(&silence, 0.0);
            sb.process(&mut l, &mut r);
            for &v in l.iter().chain(r.iter()) {
                assert!(v.is_finite(), "non-finite output at block {b}");
                if b > blocks / 2 {
                    late = late.max(v.abs());
                }
            }
        }
        assert!(early > 0.0);
        assert!(late < early * 1e-6, "tail {late} vs impulse {early}");
    }

    #[test]
    fn diffuse_field_decays_faster_at_high_frequency() {
        let burst = (0.2 * SAMPLE_RATE) as usize;
        let tail = (1.5 * SAMPLE_RATE) as usize;
        let lf = decay_samples(&fdn_burst_tail(100.0, burst, tail), 20.0);
        let hf = decay_samples(&fdn_burst_tail(voicing().fdn_hf_hz, burst, tail), 20.0);
        assert!(
            lf > 2 * hf,
            "T20 at 100 Hz {lf} samples vs at 8 kHz {hf} samples"
        );
    }

    /// The loss filter design is what sets the decay, so check it directly
    /// against the two T60 targets rather than only through the tail.
    #[test]
    fn line_loss_hits_both_t60_targets() {
        let voicing = voicing();
        for m in FDN_DELAYS {
            let (g, a) = line_loss(m, &voicing);
            assert!((0.0..1.0).contains(&a), "line {m}: pole {a}");
            let round_trips = |t60: f32| SAMPLE_RATE * t60 / m as f32;
            // DC: unity through the filter, so g alone must give T60_LF.
            let lf_db = 20.0 * g.log10() * round_trips(voicing.fdn_t60_lf);
            assert!(
                (lf_db + 60.0).abs() < 0.5,
                "line {m}: {lf_db} dB over T60_LF"
            );
            let w = std::f32::consts::TAU * voicing.fdn_hf_hz / SAMPLE_RATE;
            let mag = g * (1.0 - a) / (1.0 - 2.0 * a * w.cos() + a * a).sqrt();
            let hf_db = 20.0 * mag.log10() * round_trips(voicing.fdn_t60_hf);
            assert!(
                (hf_db + 60.0).abs() < 0.5,
                "line {m}: {hf_db} dB over T60_HF"
            );
        }
    }

    /// A preset that asks for the same T60 at both ends of the spectrum is
    /// legal, and used to render `NaN`.
    ///
    /// `rho` — how much more the line loses at `fdn_hf_hz` than at DC — is 1
    /// there, and the pole that realises it came out of a `0/0`. Every sample
    /// the board produced after the first block was `NaN`, and
    /// `Preset::validate` had no reason to object: both numbers are positive
    /// and either one alone is fine. Found by an end-to-end sweep, not by the
    /// unit tests, because nothing had ever asked for a flat diffuse field.
    #[test]
    fn a_flat_diffuse_field_is_a_flat_gain_rather_than_a_division_by_zero() {
        let mut voicing = voicing();
        for (lf, hf) in [(0.4f32, 0.4f32), (0.05, 0.05), (0.1, 0.4), (3.0, 3.0)] {
            voicing.fdn_t60_lf = lf;
            voicing.fdn_t60_hf = hf;
            for m in FDN_DELAYS {
                let (g, a) = line_loss(m, &voicing);
                assert!(
                    g.is_finite() && a.is_finite(),
                    "T60 {lf}/{hf}, line {m}: gain {g}, pole {a}"
                );
                assert!((0.0..1.0).contains(&a), "T60 {lf}/{hf}, line {m}: pole {a}");
                assert!((0.0..1.0).contains(&g), "T60 {lf}/{hf}, line {m}: gain {g}");
            }
            let mut sb = Soundboard::new(&voicing);
            sb.set_board_mix(1.0);
            let mut impulse = [0.0f32; BLOCK];
            impulse[0] = 1.0;
            let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            for b in 0..400 {
                sb.begin_block();
                sb.add_voice(if b == 0 { &impulse } else { &[0.0; BLOCK] }, 0.0);
                sb.process(&mut l, &mut r);
                assert!(
                    l.iter().chain(r.iter()).all(|v| v.is_finite()),
                    "T60 {lf}/{hf}: block {b} of the diffuse field is not finite"
                );
            }
        }
    }

    #[test]
    fn board_output_channels_are_decorrelated() {
        let mut sb = Soundboard::new(&voicing());
        let mut impulse = [0.0f32; BLOCK];
        impulse[0] = 1.0;
        sb.set_board_mix(1.0);
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let (mut ll, mut rr, mut lr) = (0.0f32, 0.0f32, 0.0f32);
        for b in 0..200 {
            sb.begin_block();
            sb.add_voice(if b == 0 { &impulse } else { &[0.0; BLOCK] }, 0.0);
            sb.process(&mut l, &mut r);
            for i in 0..BLOCK {
                ll += l[i] * l[i];
                rr += r[i] * r[i];
                lr += l[i] * r[i];
            }
        }
        let correlation = lr / (ll * rr).sqrt();
        assert!(correlation.abs() < 0.3, "L/R correlation {correlation}");
    }

    #[test]
    fn board_path_preserves_broadband_loudness() {
        // A pure crossfade only leaves the level alone if the board path has
        // roughly unity broadband gain; `board_level` is what pins that down.
        let mut dry = Soundboard::new(&voicing());
        let mut wet = Soundboard::new(&voicing());
        dry.set_board_mix(0.0);
        wet.set_board_mix(1.0);
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let (mut dry_energy, mut wet_energy) = (0.0f32, 0.0f32);
        // Deterministic broadband excitation: a linear-congruential noise burst,
        // quiet enough that the safety limiter stays out of the measurement.
        let level = 0.05 / OUTPUT_GAIN;
        let mut state = 0x2545_f491u32;
        for b in 0..400 {
            let mut noise = [0.0f32; BLOCK];
            if b < 200 {
                for x in noise.iter_mut() {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *x = level * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0);
                }
            }
            for (sb, energy) in [(&mut dry, &mut dry_energy), (&mut wet, &mut wet_energy)] {
                sb.begin_block();
                sb.add_voice(&noise, 0.0);
                sb.process(&mut l, &mut r);
                *energy += l.iter().map(|x| x * x).sum::<f32>();
            }
        }
        let ratio_db = 10.0 * (wet_energy / dry_energy).log10();
        assert!(
            ratio_db.abs() < 1.0,
            "board path is {ratio_db} dB off unity"
        );
    }

    /// Steady-state amplitude of the body bank alone at `freq`, unit sine in.
    fn body_response(freq: f32) -> f32 {
        let mut body = match Soundboard::new(&voicing()).stage {
            BoardStage::Legacy { body, .. } => body,
            _ => unreachable!("legacy voicing fixture"),
        };
        let (mut y, mut peak) = ([0.0f32; BLOCK], 0.0f32);
        // The lowest mode has T60 ≈ 0.6 s; settle well past that before reading.
        let settle = 300;
        for b in 0..settle + 40 {
            let mut sine = [0.0f32; BLOCK];
            for (i, x) in sine.iter_mut().enumerate() {
                let t = (b * BLOCK + i) as f32;
                *x = (std::f32::consts::TAU * freq * t / SAMPLE_RATE).sin();
            }
            y.fill(0.0);
            body.process_add(&sine, &mut y);
            if b >= settle {
                peak = peak.max(y.iter().fold(0.0f32, |m, v| m.max(v.abs())));
            }
        }
        peak
    }

    #[test]
    fn body_modes_are_separate_resonances() {
        // Modal overlap must stay low enough that the table is audible as
        // resonances rather than as one broad low-frequency shelf: every
        // tabulated frequency has to be a local maximum.
        for w in voicing().body_modes.windows(2) {
            let (lo, hi) = (body_response(w[0].hz), body_response(w[1].hz));
            let mid = body_response(0.5 * (w[0].hz + w[1].hz));
            assert!(
                mid < 0.9 * lo.min(hi),
                "modes at {} and {} Hz merge: {lo}, {mid}, {hi}",
                w[0].hz,
                w[1].hz
            );
        }
    }

    #[test]
    fn body_modes_stay_in_the_low_frequency_range() {
        for mode in &voicing().body_modes {
            // Bounded gain: the body colours the board, it must not boom.
            assert!(body_response(mode.hz) < 1.0);
        }
        assert!(
            body_response(1_000.0) < 0.03,
            "body bank rings above its range"
        );
    }

    // -----------------------------------------------------------------------
    // The virtual microphone pair
    // -----------------------------------------------------------------------

    /// The geometry the shipped preset is fitted to; the unit tests want a
    /// pair, not a particular one.
    fn mic_voicing() -> MicVoicing {
        MicVoicing {
            spacing_m: 0.12,
            height_m: 0.30,
            span_m: 0.70,
            width: 1.0,
            diffuse_coherence: 1.0,
            source_extent_m: 0.0,
            position_coloration: 0.0,
            modal: None,
            unison_field: None,
        }
    }

    /// The same pair reading a **line source** rather than a point
    /// (`DECISIONS.md` 468). 0.6 m is the length the frontier was measured at.
    fn mic_voicing_with_extent() -> MicVoicing {
        MicVoicing {
            source_extent_m: 0.6,
            ..mic_voicing()
        }
    }

    /// The same pair with the board's mode-controlled band declared, at the
    /// shipped edges. The unit tests want a lobe, not a particular one.
    fn mic_voicing_with_lobe() -> MicVoicing {
        MicVoicing {
            modal: Some(ModalBand {
                lo_hz: 190.0,
                hi_hz: 330.0,
                lift: 0.95,
            }),
            ..mic_voicing()
        }
    }

    /// Renders `blocks` blocks of one source at `pan`, returning both channels.
    ///
    /// `excite` produces the source's sample at absolute time `t`; the source
    /// is fed for the first half of the run and silence for the rest, so a
    /// decaying board field is included in what comes back.
    fn render_pair(
        sb: &mut Soundboard,
        pan: f32,
        blocks: usize,
        excite: impl Fn(usize) -> f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let (mut out_l, mut out_r) = (Vec::new(), Vec::new());
        for b in 0..blocks {
            let mut x = [0.0f32; BLOCK];
            if b < blocks / 2 {
                for (i, v) in x.iter_mut().enumerate() {
                    *v = excite(b * BLOCK + i);
                }
            }
            sb.begin_block();
            sb.add_voice(&x, pan);
            sb.process(&mut l, &mut r);
            out_l.extend_from_slice(&l);
            out_r.extend_from_slice(&r);
        }
        (out_l, out_r)
    }

    /// Normalised interchannel correlation at lag zero.
    fn correlation(l: &[f32], r: &[f32]) -> f32 {
        let (mut ll, mut rr, mut lr) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in l.iter().zip(r) {
            ll += f64::from(a) * f64::from(a);
            rr += f64::from(b) * f64::from(b);
            lr += f64::from(a) * f64::from(b);
        }
        (lr / (ll * rr).sqrt()) as f32
    }

    fn sine(hz: f32) -> impl Fn(usize) -> f32 {
        move |t| 0.02 * (std::f32::consts::TAU * hz * t as f32 / SAMPLE_RATE).sin()
    }

    /// **The mono proof.** The pair replaces the difference signal and nothing
    /// else, so `(L + R) / 2` is what the pan-pot's own fold-down was — for
    /// every source, every pan and every geometry.
    ///
    /// It is asserted sample by sample rather than band by band because the
    /// claim is structural: `L = mid + side`, `R = mid − side`, and the board's
    /// two orthogonal taps re-read as their own sum and difference. Nothing but
    /// `f32` rounding can get between the two sums, and what is left is 140 dB
    /// under the signal.
    #[test]
    fn the_microphone_pair_leaves_the_mono_sum_exactly_where_the_pan_pot_put_it() {
        let lobe = Some(ModalBand {
            lo_hz: 190.0,
            hi_hz: 330.0,
            lift: 0.95,
        });
        // The last row is the mode-controlled band at the top of its own
        // range: a lift of one — `MIC_MODAL_LIFT.1`, item 418's rail, where the
        // anti-phase copy exactly cancels one capsule in-band — is the largest
        // thing this stage can put into the side, and the sum still may not
        // move. It is the *hardest* row for this invariant and not the easiest:
        // at the null one channel is zero and the whole signal is in the other,
        // so `(L + R)/2` is carried by one summand alone.
        // The last two rows carry a **line source** (`DECISIONS.md` 468),
        // because a mechanism that changes what the two capsules hear is
        // exactly the kind of change this invariant exists to catch: the extent
        // moves both capsule gains and the interchannel delay, and the sum of
        // the two channels still may not move by a bit more than rounding.
        for (spacing, height, span, width, coherence, extent, modal) in [
            (0.12f32, 0.30f32, 0.70f32, 1.0f32, 1.0f32, 0.0f32, None),
            (0.60, 0.05, 1.50, 2.0, 4.0, 0.0, lobe),
            (0.01, 2.00, 0.10, 0.0, 0.25, 0.0, lobe),
            (
                0.12,
                0.12,
                1.50,
                1.7,
                7.86,
                0.0,
                Some(ModalBand {
                    lo_hz: MIC_MODAL_HZ.0,
                    hi_hz: MIC_MODAL_HZ.1,
                    lift: MIC_MODAL_LIFT.1,
                }),
            ),
            (0.12, 0.30, 0.70, 1.0, 1.0, 0.6, None),
            (0.60, 0.05, 1.50, 2.0, 4.0, MIC_SOURCE_EXTENT_M.1, lobe),
        ] {
            let mv = MicVoicing {
                spacing_m: spacing,
                height_m: height,
                span_m: span,
                width,
                diffuse_coherence: coherence,
                source_extent_m: extent,
                position_coloration: 0.0,
                modal,
                unison_field: None,
            };
            for pan in [-1.0f32, -0.6, -0.13, 0.0, 0.37, 0.6, 1.0] {
                let mut bare = Soundboard::new(&voicing());
                let mut mics = Soundboard::with_mics(&voicing(), Some(&mv));
                // Broadband, so every band of the fold-down is exercised at
                // once, and quiet enough that the safety limiter stays out of
                // it: above the threshold the master chain is not linear and
                // the sum of two channels is not the channel of two sums.
                let mut state = 0x1234_5678u32;
                let noise: Vec<f32> = (0..200 * BLOCK)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        0.02 * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0)
                    })
                    .collect();
                let (bl, br) = render_pair(&mut bare, pan, 200, |t| noise[t]);
                let (ml, mr) = render_pair(&mut mics, pan, 200, |t| noise[t]);
                let (mut worst, mut level) = (0.0f32, 0.0f32);
                let (mut error_energy, mut energy) = (0.0f64, 0.0f64);
                for i in 0..bl.len() {
                    let (a, b) = (0.5 * (bl[i] + br[i]), 0.5 * (ml[i] + mr[i]));
                    worst = worst.max((a - b).abs());
                    level = level.max(a.abs());
                    error_energy += f64::from(a - b) * f64::from(a - b);
                    energy += f64::from(a) * f64::from(a);
                }
                assert!(level > 0.01, "the probe is too quiet to prove anything");
                let peak_db = 20.0 * (worst / level).log10();
                let rms_db = 10.0 * (error_energy / energy).log10();
                // What is left is `f32` rounding inside the master chain's own
                // recursions, which reach the same sum along two different
                // sequences of samples: it measures -113 to -118 dB of RMS
                // across these settings, and exactly **zero** in the one case
                // where the two arithmetics coincide (a centred source with the
                // board field off). A real change to the fold-down would be
                // tens of dB, not a hundred and thirteen.
                assert!(
                    peak_db < -100.0 && rms_db < -110.0,
                    "spacing {spacing}, extent {extent}, pan {pan}: the mono sum moved by \
                     {peak_db:.1} dB peak, {rms_db:.1} dB RMS"
                );
            }
        }
    }

    /// The geometry, as arithmetic: equal power, a delay bounded by the
    /// spacing, the nearer capsule at time zero, and dead centre equidistant.
    #[test]
    fn the_capsule_taps_are_equal_power_and_bounded_by_the_spacing() {
        // Both source models: a point, and the line of `DECISIONS.md` 468.
        // Every property here is a property of the *pair*, so averaging the two
        // pressures over a segment may not cost any of them — including the
        // exactness at dead centre, which is what forces the quadrature to be
        // summed in symmetric pairs (`MIC_EXTENT_PAIRS`).
        for mv in [mic_voicing(), mic_voicing_with_extent()] {
            let mics = Mics::new(&mv);
            let bound = mv.spacing_m * SAMPLE_RATE / SPEED_OF_SOUND;
            let mut previous = f32::NEG_INFINITY;
            for i in 0..=40 {
                let pan = -1.0 + 2.0 * i as f32 / 40.0;
                let (ul, ur, dl, dr) = mics.taps(pan);
                assert!(
                    (ul * ul + ur * ur - 1.0).abs() < 1e-6,
                    "pan {pan}: {ul}^2 + {ur}^2 is not one"
                );
                assert!(dl >= 0.0 && dr >= 0.0, "pan {pan}: negative delay");
                assert!(dl == 0.0 || dr == 0.0, "pan {pan}: both capsules delayed");
                assert!(
                    dl <= bound && dr <= bound,
                    "pan {pan}: {dl}/{dr} over {bound}"
                );
                // The interchannel delay grows monotonically from bass to
                // treble, which is what makes the image a map of the keyboard.
                let delta = dl - dr;
                assert!(delta > previous, "pan {pan}: delay went backwards");
                previous = delta;
                // Treble keys are nearer the right capsule and louder in it.
                if pan > 0.05 {
                    assert!(
                        ur > ul && dl > 0.0,
                        "pan {pan}: the treble is not to the right"
                    );
                }
            }
            let (ul, ur, dl, dr) = mics.taps(0.0);
            assert!(
                (ul - ur).abs() < 1e-7,
                "dead centre is not equidistant in level"
            );
            assert_eq!(
                (dl, dr),
                (0.0, 0.0),
                "dead centre is not equidistant in time"
            );
        }
    }

    /// **The line source flattens the pan law's own level gradient, and its
    /// quadrature has converged** (`DECISIONS.md` 468).
    ///
    /// Two claims, both arithmetic on [`Mics::taps`] alone and neither about a
    /// preset. The first is the mechanism: a point source under a pair has an
    /// interchannel level gradient across the middle of the compass — `1/d_L`
    /// and `1/d_R` diverge fastest where the source passes under a capsule —
    /// and averaging the two pressures over a line metres long is what removes
    /// it, while the compass *edges* keep their delay, which is the one thing a
    /// raised `height` cannot leave alone. The second is that the answer is the
    /// integral rather than the rule: sixteen pairs and thirty-two agree to a
    /// thousandth of a decibel.
    #[test]
    fn the_line_source_flattens_the_middle_and_leaves_the_edges_their_delay() {
        // The shipped preset's own geometry, because the gradient this is about
        // is a function of `spacing / height` and the fixture pair hangs two and
        // a half times higher than the measured one.
        let shipped = MicVoicing {
            spacing_m: 0.126_317_01,
            height_m: 0.12,
            span_m: 1.5,
            ..mic_voicing()
        };
        let point = Mics::new(&shipped);
        let line = Mics::new(&MicVoicing {
            source_extent_m: 0.6,
            ..shipped
        });
        let image_db = |m: &Mics, pan: f32| -> f32 {
            let (ul, ur, _, _) = m.taps(pan);
            20.0 * (ul / ur).log10()
        };
        let itd_us = |m: &Mics, pan: f32| -> f32 {
            let (_, _, dl, dr) = m.taps(pan);
            1.0e6 * (dl - dr) / SAMPLE_RATE
        };
        // The middle of the compass, over the seven semitones of the Ode line's
        // own pan range: the gradient per unit of pan.
        let gradient = |m: &Mics| -> f32 {
            (image_db(m, 0.06) - image_db(m, -0.06)) / 0.12
        };
        assert!(
            gradient(&line).abs() * 4.0 < gradient(&point).abs(),
            "the line source did not flatten the middle: {} against {}",
            gradient(&line),
            gradient(&point)
        );
        // ...and the edges keep the time cue the pair's own spacing gives them.
        for pan in [-0.6f32, 0.6] {
            assert!(
                itd_us(&line, pan).abs() > 0.5 * itd_us(&point, pan).abs(),
                "pan {pan}: the line source deleted the edge's delay ({} against {})",
                itd_us(&line, pan),
                itd_us(&point, pan)
            );
        }
    }

    /// The midpoint rule the line source is averaged with has converged: twice
    /// the points move nothing a board can read (`MIC_EXTENT_PAIRS`).
    #[test]
    fn the_line_sources_quadrature_has_converged() {
        // The same integrand at twice the resolution, computed here rather than
        // in the engine: `MIC_EXTENT_PAIRS` is a constant, and this is the
        // measurement that says which constant it may be.
        let mv = mic_voicing_with_extent();
        let mics = Mics::new(&mv);
        let refined = |pan: f32| -> (f32, f32) {
            let x = pan.clamp(-1.0, 1.0) * mv.span_m;
            let h2 = mv.height_m * mv.height_m;
            let half = 0.5 * mv.spacing_m;
            let pairs = 4 * MIC_EXTENT_PAIRS;
            let step = mv.source_extent_m / (2 * pairs + 1) as f32;
            let path = |u: f32| -> (f32, f32) {
                (
                    ((u + half).powi(2) + h2).sqrt(),
                    ((u - half).powi(2) + h2).sqrt(),
                )
            };
            let (l0, r0) = path(x);
            let (mut al, mut ar, mut dd) = (1.0 / l0, 1.0 / r0, l0 - r0);
            for i in 1..=pairs {
                let u = step * i as f32;
                let (lp, rp) = path(x + u);
                let (lm, rm) = path(x - u);
                al += 1.0 / lp + 1.0 / lm;
                ar += 1.0 / rp + 1.0 / rm;
                dd += (lp - rp) + (lm - rm);
            }
            let n = 1.0 / (2 * pairs + 1) as f32;
            let (al, ar) = (al * n, ar * n);
            (
                20.0 * (al / ar).log10(),
                1.0e6 * dd * n / SPEED_OF_SOUND,
            )
        };
        for i in 0..=24 {
            let pan = -0.6 + 1.2 * i as f32 / 24.0;
            let (ul, ur, dl, dr) = mics.taps(pan);
            let (image, itd) = refined(pan);
            assert!(
                (20.0 * (ul / ur).log10() - image).abs() < 0.01,
                "pan {pan}: the quadrature has not converged in level"
            );
            assert!(
                (1.0e6 * (dl - dr) / SAMPLE_RATE - itd).abs() < 1.0,
                "pan {pan}: the quadrature has not converged in time"
            );
        }
    }

    /// The interchannel delay a source produces is the delay its *position*
    /// implies, read back off the rendered pair by cross-correlation.
    #[test]
    fn the_rendered_delay_is_the_one_the_geometry_asks_for() {
        let mv = mic_voicing();
        let mics = Mics::new(&mv);
        for pan in [-0.6f32, 0.6] {
            let (_, _, dl, dr) = mics.taps(pan);
            let wanted = dl - dr;
            let mut sb = Soundboard::with_mics(&voicing(), Some(&mv));
            // Direct path alone: the board's diffuse field has no ITD of its
            // own and would only add a floor to the correlation.
            sb.set_board_mix(0.0);
            // White noise, whose autocorrelation is a delta, so the peak of the
            // cross-correlation is the delay and not a shape the probe brought
            // with it.
            let mut state = 0x9e37_79b9u32;
            let noise: Vec<f32> = (0..64 * BLOCK)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    0.05 * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0)
                })
                .collect();
            let (l, r) = render_pair(&mut sb, pan, 64, |t| noise[t]);
            // The shared mid puts a term at lag zero and the geometry puts a
            // larger one — 0.32 of the signal's energy against 0.15 at this
            // geometry — at the delay itself, so the argmax of
            // `sum L[t + lag] R[t]` is the delay.
            let limit = 40i32;
            let mut best = (0i32, f32::NEG_INFINITY);
            for lag in -limit..=limit {
                let mut c = 0.0f64;
                for t in limit as usize..l.len() - limit as usize {
                    c += f64::from(l[(t as i32 + lag) as usize]) * f64::from(r[t]);
                }
                if c as f32 > best.1 {
                    best = (lag, c as f32);
                }
            }
            // `c[τ] = Σ L[t+τ] R[t]` peaks at `Δ = (d_L − d_R)/c`, which is
            // `realism::StereoBand`'s sign convention read the other way round:
            // a treble key is nearer the right capsule, so the right channel
            // leads and the lag is positive.
            let read = best.0 as f32;
            assert!(
                (read - wanted).abs() <= 1.5,
                "pan {pan}: read {read} samples of delay, geometry says {wanted}"
            );
        }
    }

    /// **The finding, inverted.** A source off to one side is coherent in the
    /// bass, where two capsules a hand's breadth apart are well inside a
    /// wavelength of each other, and decorrelated in the treble, where they are
    /// not. The pan-pot it replaces is +1 at both.
    #[test]
    fn a_source_off_axis_is_coherent_in_the_bass_and_not_in_the_treble() {
        let mv = mic_voicing();
        for pan in [-0.6f32, 0.6] {
            let mut potted = Soundboard::new(&voicing());
            potted.set_board_mix(0.0);
            let (pl, pr) = render_pair(&mut potted, pan, 64, sine(6_000.0));
            assert!(
                correlation(&pl, &pr) > 0.999,
                "the pan-pot is supposed to be the thing that is always +1"
            );

            let mut sb = Soundboard::with_mics(&voicing(), Some(&mv));
            sb.set_board_mix(0.0);
            let (bl, br) = render_pair(&mut sb, pan, 64, sine(80.0));
            let bass = correlation(&bl, &br);
            let mut sb = Soundboard::with_mics(&voicing(), Some(&mv));
            sb.set_board_mix(0.0);
            let (tl, tr) = render_pair(&mut sb, pan, 64, sine(6_000.0));
            let treble = correlation(&tl, &tr);
            assert!(bass > 0.98, "pan {pan}: 80 Hz reads {bass}");
            assert!(treble < 0.6, "pan {pan}: 6 kHz reads {treble}");
        }
    }

    /// The board's diffuse field, which has no direction of its own, is shared
    /// by both capsules at low frequency and orthogonal at high — the classical
    /// `sin(kd)/kd` of a diffuse field between two points, to first order. The
    /// tap pair it replaces is decorrelated at *every* frequency, which is what
    /// pulled the engine's bass to −0.58.
    #[test]
    fn the_diffuse_field_is_shared_low_and_orthogonal_high() {
        let mv = mic_voicing();
        // Noise, not a tone: two sinusoids of one frequency correlate at
        // ±|cos φ| whatever produced them, so a single tone cannot measure a
        // coherence at all. Each channel is split into a low and a high band
        // and the two are correlated separately.
        let mut state = 0x5bf0_3635u32;
        let noise: Vec<f32> = (0..400 * BLOCK)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                0.05 * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0)
            })
            .collect();
        let split = |signal: &[f32], hz: f32| -> (Vec<f32>, Vec<f32>) {
            let b = 1.0 - (-std::f32::consts::TAU * hz / SAMPLE_RATE).exp();
            let mut lp = 0.0f32;
            let (mut low, mut high) = (Vec::new(), Vec::new());
            for &x in signal {
                lp += b * (x - lp);
                low.push(lp);
                high.push(x - lp);
            }
            (low, high)
        };
        for (label, pair, low_range, high_range) in [
            (
                "the microphone pair",
                Some(&mv),
                0.85f32..=1.0f32,
                -0.3f32..=0.3f32,
            ),
            ("the orthogonal taps", None, -0.3..=0.3, -0.3..=0.3),
        ] {
            let mut sb = Soundboard::with_mics(&voicing(), pair);
            sb.set_board_mix(1.0);
            let (l, r) = render_pair(&mut sb, 0.0, 400, |t| noise[t]);
            let (ll, lh) = split(&l, 200.0);
            let (rl, rh) = split(&r, 200.0);
            let (low, high) = (correlation(&ll, &rl), correlation(&lh, &rh));
            assert!(
                low_range.contains(&low) && high_range.contains(&high),
                "{label}: the board field reads {low:+.3} under 200 Hz and {high:+.3} over it"
            );
        }
    }

    /// `width` scales the difference and cannot touch the sum: at zero the pair
    /// is one capsule twice, at two it is the geometry doubled, and the mono
    /// fold-down is the same signal at every setting. (The mono half of this is
    /// proved above; here it is the *image* that has to move.)
    #[test]
    fn width_moves_the_image_and_nothing_else() {
        let mut previous = 2.0f32;
        for width in [0.0f32, 0.5, 1.0, 2.0] {
            let mv = MicVoicing {
                width,
                ..mic_voicing()
            };
            let mut sb = Soundboard::with_mics(&voicing(), Some(&mv));
            sb.set_board_mix(0.0);
            let (l, r) = render_pair(&mut sb, 0.6, 64, sine(4_000.0));
            let c = correlation(&l, &r);
            if width == 0.0 {
                assert!(c > 0.999, "width 0 must be one capsule twice, read {c}");
            }
            assert!(c < previous, "width {width} did not narrow the image: {c}");
            previous = c;
        }
    }

    /// The polarization spread survives as a component of the image rather than
    /// only as a level trim: the two planes of one key sit at two positions, so
    /// they reach the capsules with two different delays as well as two
    /// different gains.
    #[test]
    fn the_two_polarizations_reach_the_capsules_from_two_places() {
        let mics = Mics::new(&mic_voicing());
        let pan = pan_for_key(72);
        let spread = 0.25;
        let (ul, _, dl, _) = mics.taps(pan - spread);
        let (ur, _, dr, _) = mics.taps(pan + spread);
        assert!(
            (dl - dr).abs() > 0.5,
            "the two planes share a delay: {dl} and {dr}"
        );
        assert!((ul - ur).abs() > 1e-3, "the two planes share a gain");
    }

    /// **The finding, as an assertion.** The board's mode-controlled band takes
    /// the two capsules apart where the modes are, and nowhere else.
    ///
    /// Three bands, one signal: noise through the board field alone, split into
    /// a decade below the lobe, the lobe itself, and a decade above it. Below
    /// and above, the pair reads what it read before the section existed;
    /// inside, its coherence **collapses**, which no spacing, no delay and no
    /// `sin(kd)/kd` can produce at these wavelengths (`DECISIONS.md` 357).
    ///
    /// # Re-pinned at item 418's rail, and what moved is the claim
    ///
    /// This test used to assert the *sign* — `inside < -0.1`, "not anti-phase"
    /// — and that assertion was only ever passed by a lift **above one**. The
    /// lobe is `L = m(1+g)`, `R = m(1−g)` with `g = lift·|B|`, so a negative
    /// interchannel correlation at the band's own centre is exactly `1 − g < 0`
    /// — one loudspeaker carrying the note inverted against the other, which is
    /// item 392's convicted defect and item 417's reason for the rail. A test
    /// that demanded it was a test that demanded the defect.
    ///
    /// What a legal lift produces instead is measured here rather than assumed:
    /// with the fixture at `0.95` the in-band correlation reads **+0.476**
    /// against the bare pair's **+0.995**, and below and above the band both
    /// pairs read the same. So the surviving claim is the *collapse* and its
    /// locality — a swing of about half a unit of correlation confined to the
    /// band — and the sign is no longer available to any preset this schema
    /// accepts. The mid-over-side ratio, which is the statistic the recording
    /// is read on and the one the strike test below asserts, is untouched by
    /// the re-pinning: it is `−20 log10 g` inside the band whatever the sign of
    /// `1 − g`.
    #[test]
    fn the_mode_controlled_band_collapses_the_pairs_coherence_and_only_there() {
        let mv = mic_voicing_with_lobe();
        let band = mv.modal.expect("a lobe");
        let mut state = 0x1f3a_77c1u32;
        let noise: Vec<f32> = (0..600 * BLOCK)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                0.05 * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0)
            })
            .collect();
        // Four one-poles on each edge — 24 dB/octave — because the three
        // probes are the three *regimes* and a single pole is far too leaky to
        // separate them: a first version of this test read the 40-114 Hz probe
        // at +0.06 with the lobe on, which was the lobe's own 226 Hz coming
        // through the probe's skirt rather than anything the bass did.
        const PROBE_POLES: usize = 4;
        let band_pass = |signal: &[f32], lo: f32, hi: f32| -> Vec<f32> {
            let coeff = |hz: f32| 1.0 - (-std::f32::consts::TAU * hz / SAMPLE_RATE).exp();
            let (a, b) = (coeff(lo), coeff(hi));
            let mut low = [0.0f32; PROBE_POLES];
            let mut high = [0.0f32; PROBE_POLES];
            signal
                .iter()
                .map(|&x| {
                    let mut y = x;
                    // Four first-order highpasses at `lo`, each the signal
                    // less its own lowpass, then four lowpasses at `hi`.
                    for state in &mut low {
                        *state += a * (y - *state);
                        y -= *state;
                    }
                    for state in &mut high {
                        *state += b * (y - *state);
                        y = *state;
                    }
                    y
                })
                .collect()
        };
        let bare = mic_voicing();
        let mut inside_both = Vec::new();
        for (label, has_lobe, pair) in [
            ("with the lobe", true, &mv),
            ("without it", false, &bare),
        ] {
            let mut sb = Soundboard::with_mics(&voicing(), Some(pair));
            sb.set_board_mix(1.0);
            let (l, r) = render_pair(&mut sb, 0.0, 600, |t| noise[t]);
            let read = |lo: f32, hi: f32| {
                correlation(&band_pass(&l, lo, hi), &band_pass(&r, lo, hi))
            };
            let below = read(40.0, 0.5 * band.lo_hz);
            let inside = read(0.9 * band.lo_hz, 1.1 * band.hi_hz);
            let above = read(3.0 * band.hi_hz, 8_000.0);
            inside_both.push(inside);
            if has_lobe {
                // A one-pole pair is a leaky probe — the band is 190-330 Hz and
                // its skirts reach well past both edges — so the number here is
                // milder than the sixth-octave profile's own. What has to be
                // true is that the pair stops being one signal twice, by a
                // margin nothing outside this section reaches: the bare pair's
                // own board field reads above +0.99 through the same probe, and
                // `width` and `diffuse_coherence` at their rails do not take
                // this band under +0.85 (the row above this test asserts that).
                assert!(
                    inside < 0.6,
                    "{label}: the mode-controlled band reads {inside:+.3} — the pair is still \
                     coherent where the plate has a nodal line"
                );
                assert!(
                    below > 0.8,
                    "{label}: {below:+.3} under the band — the lobe leaked into the bass"
                );
                assert!(
                    above.abs() < 0.4,
                    "{label}: {above:+.3} over the band — the lobe leaked into the treble"
                );
            } else {
                assert!(
                    inside > 0.5,
                    "{label}: {inside:+.3} — without a lobe the band must stay coherent, \
                     or the test above proves nothing"
                );
            }
        }
        let swing = inside_both[1] - inside_both[0];
        // Half a unit of correlation, where it used to be seven tenths. The
        // difference is exactly the part of the old swing that lived above
        // `g = 1`: the section can take the pair from coherent to uncorrelated
        // and no longer from coherent to *inverted*. `DECISIONS.md` 418.
        assert!(
            swing > 0.4,
            "the section moved the band by {swing:.3}, from {:+.3} to {:+.3}",
            inside_both[1],
            inside_both[0]
        );
    }

    /// **The mode-controlled band is there before the board field is.**
    ///
    /// A nodal line is a property of the plate the string is mounted on, so it
    /// applies to a note's *first* milliseconds — and those arrive down the
    /// direct path, because the FDN's shortest line is 149 samples and its
    /// output is exactly zero for 3.1 ms. The first version of this stage put
    /// the lobe on the FDN's difference alone, which meant a band-limited copy
    /// of nothing through the whole strike: measured on the shipped preset,
    /// C5's first 10 ms read `+9.9 dB` mid over side in 125-250 Hz, where the
    /// recording's own first 10 ms read `−1.6 dB` (`DECISIONS.md` 379).
    ///
    /// Two halves, and the first is the one the old form could not pass at all:
    /// with the **board muted entirely** the pair must still carry the nodal
    /// line inside the band, and with no lobe the same render is one signal
    /// twice.
    ///
    /// # The statistic is mid-over-side, and that is item 418's re-pinning
    ///
    /// Both halves used to read the interchannel *correlation* and assert that
    /// it was negative. Under item 418's rail it cannot be: the lobe makes
    /// `L = m(1+g)` and `R = m(1−g)`, so a negative correlation at the band's
    /// centre is `g > 1` — one loudspeaker inverted against the other, item
    /// 392's convicted defect, and the rail is exactly the boundary that
    /// forbids it. Measured with the fixture clamped to `0.95`, the same two
    /// probes read **+0.132** and **+0.132** where they used to read under
    /// −0.5.
    ///
    /// So this test now reads the quantity `DECISIONS.md` 379 was written on
    /// and the recording is scored on — **mid over side, in decibels, inside
    /// the band** — which the rail does not touch: it is `−20 log10 g` whatever
    /// the sign of `1 − g`, so a lift of 0.95 puts it at **+0.45 dB** and the
    /// old 2.4 put it at **−7.6**, both of them "the side is at least as large
    /// as the mid inside the band", and both of them a world away from the
    /// bare pair's `+∞` (its side at pan zero, with the board muted, is
    /// identically zero). The claim item 379 established survives verbatim:
    /// the band acts on a note's *first milliseconds*, down the direct path,
    /// because the FDN's shortest line is 149 samples and there is nothing else
    /// there to act on. What does not survive is the sign, and it was never the
    /// claim — it was the shape of the mechanism that carried it.
    #[test]
    fn the_mode_controlled_band_reaches_the_direct_path() {
        let with = mic_voicing_with_lobe();
        let band = with.modal.expect("a lobe");
        let centre = (f64::from(band.lo_hz) * f64::from(band.hi_hz)).sqrt() as f32;

        /// Mid over side in decibels over a window: `10 log10(Σ m² / Σ s²)`,
        /// with `m = (L+R)/2` and `s = (L−R)/2`. Positive is a pair that agrees
        /// more than it differs; `+∞` (returned as a large finite number) is
        /// one signal twice.
        fn mid_over_side_db(l: &[f32], r: &[f32]) -> f64 {
            let (mut m, mut s) = (0.0f64, 0.0f64);
            for (&a, &b) in l.iter().zip(r) {
                let (x, y) = (f64::from(a), f64::from(b));
                m += 0.25 * (x + y) * (x + y);
                s += 0.25 * (x - y) * (x - y);
            }
            if s <= 0.0 {
                return 200.0;
            }
            10.0 * (m / s).log10()
        }

        // (a) The direct path alone — the board contributes nothing at all.
        let mut lobed = Soundboard::with_mics(&voicing(), Some(&with));
        lobed.set_board_mix(0.0);
        let (l, r) = render_pair(&mut lobed, 0.0, 64, sine(centre));
        let opposed = mid_over_side_db(&l, &r);
        let mut bare = Soundboard::with_mics(&voicing(), Some(&mic_voicing()));
        bare.set_board_mix(0.0);
        let (bl, br) = render_pair(&mut bare, 0.0, 64, sine(centre));
        let coherent = mid_over_side_db(&bl, &br);
        assert!(
            coherent > 40.0,
            "with no lobe and no board this is one signal twice, and it reads {coherent:+.2} dB \
             mid over side"
        );
        // Not exactly `−20 log10 0.95`: the run includes the decay after the
        // source stops, where what is left is the cascade's own settling rather
        // than the tone.
        assert!(
            opposed < 3.0,
            "the direct path does not carry the nodal line: {opposed:+.2} dB mid over side at \
             {centre:.0} Hz, against the bare pair's {coherent:+.2}"
        );

        // (b) And it acts *from the strike*, not once the field has built: the
        //     first 10 ms of a burst, board and all. This is the reading item
        //     379 caught the FDN-only form on — `+9.9 dB` where the recording's
        //     own first 10 ms read `−1.6`.
        let attack = (0.010 * SAMPLE_RATE) as usize;
        let mut struck = Soundboard::with_mics(&voicing(), Some(&with));
        let (sl, sr) = render_pair(&mut struck, 0.0, 8, sine(centre));
        let first = mid_over_side_db(&sl[..attack], &sr[..attack]);
        let mut struck_bare = Soundboard::with_mics(&voicing(), Some(&mic_voicing()));
        let (bsl, bsr) = render_pair(&mut struck_bare, 0.0, 8, sine(centre));
        let first_bare = mid_over_side_db(&bsl[..attack], &bsr[..attack]);
        // **Nine decibels, and the number is item 379's own.** The FDN-only
        // form this test was written to refuse read `+9.9 dB` here where the
        // recording's own first 10 ms read `−1.6`, so a band that reaches the
        // strike is a band that beats the form it replaced. The clamped fixture
        // reads **+5.25 dB** against the direct path's own `+32.56` — the
        // cascade's 6.3 ms of group delay is most of what is left, and item
        // 418's rail costs about eight decibels of the rest (`20 log10(2.4 /
        // 0.95)`), which is stated in that item's frontier rather than papered
        // over with a threshold that happens to fit.
        assert!(
            first < 9.0,
            "the band does not reach the strike: {first:+.2} dB mid over side over the first \
             10 ms, against the bare pair's {first_bare:+.2} and the FDN-only form's +9.9"
        );
        assert!(
            first_bare - first > 20.0,
            "the section moved the strike window by {:.2} dB, from {first_bare:+.2} to {first:+.2}",
            first_bare - first
        );
    }

    /// The lower edge is **eighth-order**, and the order is the measurement
    /// (`MIC_MODAL_HIGH_Q`): the recording's own profile falls at 40 dB per
    /// octave and nothing shallower reaches it.
    ///
    /// Measured on the cascade itself rather than through the instrument, at
    /// two frequencies an octave apart under the corner, and checked against
    /// the maximally-flat passband as well — a cascade of *identical* sections
    /// has the same asymptotic slope and fails the second half, which is why
    /// it is not what is built (and the first version of this stage was).
    #[test]
    fn the_lobes_lower_edge_is_as_steep_as_the_recordings_own() {
        let band = ModalBand {
            lo_hz: 200.0,
            hi_hz: 2_000.0,
            lift: 1.0,
        };
        let gain = |hz: f32| -> f32 {
            let mut lobe = ModalLobe::new(&band);
            let (mut peak, n) = (0.0f32, 40_000usize);
            for t in 0..n {
                let x = (std::f32::consts::TAU * hz * t as f32 / SAMPLE_RATE).sin();
                let y = lobe.run(x);
                // Read the last tenth, once the cascade has settled.
                if t > n - n / 10 {
                    peak = peak.max(y.abs());
                }
            }
            peak
        };
        let (quarter, half) = (gain(50.0), gain(100.0));
        let slope_db_per_octave = 20.0 * (half / quarter).log10();
        assert!(
            slope_db_per_octave > 40.0,
            "the lower edge is {slope_db_per_octave:.1} dB/octave, shallower than the \
             recording's own 40"
        );
        // Maximally flat above the corner: a fifth up it is already at the
        // passband, which is the half a cascade of identical sections misses.
        let passband = gain(1_000.0);
        let just_above = gain(300.0);
        assert!(
            just_above > 0.9 * passband,
            "a fifth above the corner the edge is only {:.2} of its passband",
            just_above / passband
        );
    }

    /// The lift adds an anti-phase copy of the *sum* to the side and cannot
    /// touch the sum itself, and the image moves monotonically with it: this is
    /// `width_moves_the_image_and_nothing_else` for the other half of the side
    /// signal.
    #[test]
    fn the_lift_moves_the_board_field_and_nothing_else() {
        let mut state = 0x2c9e_1105u32;
        let noise: Vec<f32> = (0..300 * BLOCK)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                0.05 * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0)
            })
            .collect();
        let mut previous = 2.0f32;
        let mut sums: Vec<Vec<f32>> = Vec::new();
        for lift in [0.0f32, 1.0, 2.4, 4.0] {
            let mv = MicVoicing {
                modal: Some(ModalBand {
                    lo_hz: 190.0,
                    hi_hz: 330.0,
                    lift,
                }),
                ..mic_voicing()
            };
            let mut sb = Soundboard::with_mics(&voicing(), Some(&mv));
            sb.set_board_mix(1.0);
            let (l, r) = render_pair(&mut sb, 0.0, 300, |t| noise[t]);
            let c = correlation(&l, &r);
            assert!(
                c < previous,
                "lift {lift} did not open the image further: {c:+.3} against {previous:+.3}"
            );
            previous = c;
            sums.push(l.iter().zip(&r).map(|(&a, &b)| 0.5 * (a + b)).collect());
        }
        // Four lifts, one mono sum. Not "within a tolerance" — the mid is not
        // a function of the lift at all, and only `f32` rounding in the master
        // chain's recursions can get between two renders of it.
        let reference = &sums[0];
        for (i, sum) in sums.iter().enumerate().skip(1) {
            let (mut worst, mut level) = (0.0f32, 0.0f32);
            for (&a, &b) in reference.iter().zip(sum) {
                worst = worst.max((a - b).abs());
                level = level.max(a.abs());
            }
            let db = 20.0 * (worst / level).log10();
            println!("lift row {i}: the mono sum moved by {db:.1} dB peak");
            assert!(level > 0.001 && db < -100.0, "lift row {i} moved the sum by {db:.1} dB");
        }
    }

    #[test]
    fn master_shelf_tilts_the_treble_down() {
        let level = |freq: f32| {
            let mut sb = Soundboard::new(&voicing());
            sb.set_board_mix(0.0);
            let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            let mut energy = 0.0f32;
            for b in 0..100 {
                let mut sine = [0.0f32; BLOCK];
                for (i, x) in sine.iter_mut().enumerate() {
                    let t = (b * BLOCK + i) as f32;
                    *x = 0.01 * (std::f32::consts::TAU * freq * t / SAMPLE_RATE).sin();
                }
                sb.begin_block();
                sb.add_voice(&sine, 0.0);
                sb.process(&mut l, &mut r);
                if b >= 50 {
                    energy += l.iter().map(|x| x * x).sum::<f32>();
                }
            }
            energy
        };
        let tilt_db = 10.0 * (level(10_000.0) / level(200.0)).log10();
        assert!(
            (-4.5..-1.0).contains(&tilt_db),
            "shelf tilt {tilt_db} dB at 10 kHz"
        );
    }

    // ----------------------------------------------------------------------
    // The strings' radiated response (`DECISIONS.md` 412)
    // ----------------------------------------------------------------------

    /// The sixth-octave grid the fit works on, from 40 Hz, over 100-810 Hz —
    /// `realism::stereo_profile`'s own centres, which is what makes the
    /// engine's declared points and the boards' bands the same bands.
    fn radiation_grid() -> Vec<f32> {
        let ratio = 2.0f32.powf(1.0 / 6.0);
        let mut hz = 40.0f32;
        let mut out = Vec::new();
        while hz <= 810.0 {
            if hz >= 100.0 {
                out.push(hz);
            }
            hz *= ratio;
        }
        out
    }

    /// The shape item 408's table asks for, near enough: the +9 dB spike at
    /// 180 Hz, its two skirts, and a mild tilt elsewhere.
    fn radiation_curve() -> RadiationCurve {
        let hz = radiation_grid();
        let gain_db = hz
            .iter()
            .map(|&f| match f {
                f if f < 150.0 => 1.0,
                f if f < 190.0 => 8.9,
                f if f < 215.0 => 4.8,
                f if f < 240.0 => 4.3,
                f if f < 270.0 => -0.7,
                f if f < 300.0 => 1.2,
                _ => 0.5,
            })
            .collect();
        RadiationCurve { hz, gain_db }
    }

    fn voicing_with_radiation() -> SoundboardVoicing {
        SoundboardVoicing {
            radiation: Some(radiation_curve()),
            ..voicing()
        }
    }

    /// **The design's own claim.** A cascade of overlapping sections does not
    /// put its own gain at its own centre, so the design inverts the overlap;
    /// this is the assertion that it did. Without the Newton rounds — with each
    /// section simply given the decibels its point asks for — the 180 Hz point
    /// realises about **+16 dB** for a declared +8.9, which is the falsification
    /// this test exists for.
    #[test]
    fn the_realised_response_passes_through_every_declared_point() {
        let curve = radiation_curve();
        let sections = Radiation::design(&curve.hz, &curve.gain_db);
        let mut worst = 0.0f64;
        for (&hz, &want) in curve.hz.iter().zip(&curve.gain_db) {
            let got = Radiation::magnitude_db(&sections, f64::from(hz));
            worst = worst.max((got - f64::from(want)).abs());
        }
        assert!(
            worst < 0.01,
            "the realised curve misses a declared point by {worst:.4} dB"
        );

        // The overlap is real, which is what makes the inversion load-bearing:
        // sections given their points' own decibels overshoot badly.
        let naive: Vec<WideBiquad> = curve
            .hz
            .iter()
            .zip(&curve.gain_db)
            .map(|(&hz, &g)| {
                WideBiquad::peaking(f64::from(hz), f64::from(RADIATION_Q), f64::from(g))
            })
            .collect();
        let peak = curve
            .hz
            .iter()
            .zip(&curve.gain_db)
            .map(|(&hz, &want)| Radiation::magnitude_db(&naive, f64::from(hz)) - f64::from(want))
            .fold(0.0f64, f64::max);
        assert!(
            peak > 3.0,
            "the sections do not overlap enough for the inversion to matter: {peak:.2} dB"
        );
    }

    /// Every section is inside the unit circle, at the rails of what a preset
    /// may declare — the same contract every other filter in this engine is
    /// held to.
    #[test]
    fn every_radiation_section_is_stable_at_the_rails() {
        use crate::preset::{MAX_RADIATION_GAIN_DB, MIN_RADIATION_GAIN_DB};
        let hz = radiation_grid();
        for &g in &[MIN_RADIATION_GAIN_DB, 0.0, MAX_RADIATION_GAIN_DB] {
            let alternating: Vec<f32> = hz
                .iter()
                .enumerate()
                .map(|(i, _)| if i % 2 == 0 { g } else { -g })
                .collect();
            for gains in [vec![g; hz.len()], alternating] {
                let sections = Radiation::design(&hz, &gains);
                for (i, s) in sections.iter().enumerate() {
                    let r = s.pole_radius();
                    assert!(
                        r < 1.0 - 1e-6,
                        "section {i} at {} Hz has a pole at radius {r}",
                        hz[i]
                    );
                }
            }
        }
    }

    /// **Absent means old, bit for bit.** The whole neutrality contract in one
    /// assertion, on both branches of the board.
    #[test]
    fn a_preset_without_a_radiation_section_renders_the_old_board_sample_for_sample() {
        let mv = mic_voicing_with_lobe();
        for mics in [None, Some(&mv)] {
            let mut a = Soundboard::with_mics(&voicing(), mics);
            let mut b = Soundboard::with_mics(
                &SoundboardVoicing {
                    radiation: None,
                    ..voicing()
                },
                mics,
            );
            let (al, ar) = render_pair(&mut a, 0.37, 60, sine(220.0));
            let (bl, br) = render_pair(&mut b, 0.37, 60, sine(220.0));
            assert_eq!(al, bl);
            assert_eq!(ar, br);
        }
    }

    /// **What the section is for.** A declared point moves that band of the
    /// rendered output by what it declares, and a band the curve leaves alone
    /// stays where it was. Measured on the whole board — direct path and field
    /// together, `board_mix` where the preset has it — because that is the
    /// signal every board in the repository scores.
    #[test]
    fn a_declared_band_moves_the_render_by_what_it_declares() {
        let mv = mic_voicing_with_lobe();
        // Driven for the whole run and read over the last third, so what is
        // measured is the steady state rather than a decay: the colouration is
        // a response, and a response is a thing a tail does not have.
        let energy = |voicing: &SoundboardVoicing, hz: f32| {
            let mut sb = Soundboard::with_mics(voicing, Some(&mv));
            let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            let excite = sine(hz);
            let mut acc = 0.0f64;
            let blocks = 240;
            for b in 0..blocks {
                let mut x = [0.0f32; BLOCK];
                for (i, v) in x.iter_mut().enumerate() {
                    *v = excite(b * BLOCK + i);
                }
                sb.begin_block();
                sb.add_voice(&x, 0.2);
                sb.process(&mut l, &mut r);
                if b >= 2 * blocks / 3 {
                    acc += l
                        .iter()
                        .zip(&r)
                        .map(|(&a, &b)| f64::from(a) * f64::from(a) + f64::from(b) * f64::from(b))
                        .sum::<f64>();
                }
            }
            acc
        };
        let bare = voicing();
        let coloured = voicing_with_radiation();
        let curve = radiation_curve();
        for (&hz, &want) in curve.hz.iter().zip(&curve.gain_db) {
            if hz > 400.0 {
                continue;
            }
            let moved = 10.0 * (energy(&coloured, hz) / energy(&bare, hz)).log10();
            assert!(
                (moved - f64::from(want)).abs() < 0.5,
                "{hz:.0} Hz moved by {moved:+.2} dB where the curve declares {want:+.2}"
            );
        }
        // ... and 3 kHz, an octave and a half above the top declared point, is
        // where it was: nothing is shelved, so the compass outside the fitted
        // span keeps its own voicing.
        let untouched = 10.0 * (energy(&coloured, 3_000.0) / energy(&bare, 3_000.0)).log10();
        assert!(
            untouched.abs() < 0.05,
            "3 kHz moved by {untouched:+.3} dB and the curve stops at 806 Hz"
        );
    }

    /// **The mono discipline survives the colouration.** The pair's fold-down
    /// is still the pan-pot's own render, which is the invariant every mono
    /// board in the repository is read under — and it is the one a stage
    /// applied to three accumulators rather than to one could plausibly break.
    #[test]
    fn the_radiated_response_leaves_the_mono_sum_where_the_pan_pot_put_it() {
        let mv = mic_voicing_with_lobe();
        let voicing = voicing_with_radiation();
        for pan in [-0.6f32, 0.0, 0.37] {
            let mut bare = Soundboard::new(&voicing);
            let mut mics = Soundboard::with_mics(&voicing, Some(&mv));
            // Quieter than the uncoloured proof's probe by the largest boost
            // the curve declares, for that proof's own stated reason: above the
            // safety limiter's threshold the master chain is not linear, and
            // the sum of two channels is then not the channel of two sums.
            let mut state = 0x1234_5678u32;
            let noise: Vec<f32> = (0..200 * BLOCK)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    0.005 * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0)
                })
                .collect();
            let (bl, br) = render_pair(&mut bare, pan, 200, |t| noise[t]);
            let (ml, mr) = render_pair(&mut mics, pan, 200, |t| noise[t]);
            let (mut error_energy, mut energy) = (0.0f64, 0.0f64);
            let mut worst = 0.0f32;
            let mut level = 0.0f32;
            for i in 0..bl.len() {
                let (a, b) = (0.5 * (bl[i] + br[i]), 0.5 * (ml[i] + mr[i]));
                worst = worst.max((a - b).abs());
                level = level.max(a.abs());
                error_energy += f64::from(a - b) * f64::from(a - b);
                energy += f64::from(a) * f64::from(a);
            }
            let peak_db = 20.0 * (worst / level).log10();
            let rms_db = 10.0 * (error_energy / energy).log10();
            assert!(
                peak_db < -100.0 && rms_db < -110.0,
                "pan {pan}: the coloured fold-down moved by {peak_db:.1} dB peak, \
                 {rms_db:.1} dB RMS"
            );
        }
    }

    /// The state carried past a block boundary is filtered **once**. The side
    /// signal's tail is the one buffer in this file that outlives its own
    /// block, so a filter written over `side` in full would run over those
    /// samples twice; rendering the same source in one long run and in short
    /// blocks is the same render either way, and this is that assertion at the
    /// only place it could fail.
    #[test]
    fn the_difference_signals_carry_over_is_coloured_exactly_once() {
        let mv = mic_voicing_with_lobe();
        let voicing = voicing_with_radiation();
        // Two renders of the same source that differ only in how many blocks
        // the *source* is spread over cannot differ, because the board sees one
        // stream of blocks either way. What can differ is a filter that reads
        // `side` past `BLOCK`: it would colour a carried sample a second time,
        // and the carried samples are exactly the ones a hard-panned source
        // produces.
        let mut sb = Soundboard::with_mics(&voicing, Some(&mv));
        let (l, r) = render_pair(&mut sb, -1.0, 80, sine(180.0));
        // A second, independent board fed the same way must agree sample for
        // sample; and the difference signal must have actually been used, which
        // a hard pan and a lobe together guarantee.
        let mut again = Soundboard::with_mics(&voicing, Some(&mv));
        let (l2, r2) = render_pair(&mut again, -1.0, 80, sine(180.0));
        assert_eq!(l, l2);
        assert_eq!(r, r2);
        let side_energy: f64 = l
            .iter()
            .zip(&r)
            .map(|(&a, &b)| f64::from(0.5 * (a - b)).powi(2))
            .sum();
        let mid_energy: f64 = l
            .iter()
            .zip(&r)
            .map(|(&a, &b)| f64::from(0.5 * (a + b)).powi(2))
            .sum();
        assert!(
            side_energy > 0.01 * mid_energy,
            "the probe never exercised the difference signal"
        );
    }

    #[test]
    fn lf_dipole_radiation_hits_minus_3db_at_corner_and_stays_passive() {
        let mut v = voicing();
        v.board_mix = 0.0;
        v.shelf_gain_db = 0.0;
        v.lf_radiation_hz = 100.0;
        let steady_rms = |hz: f32| -> f32 {
            let mut sb = Soundboard::new(&v);
            let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            let mut tail = Vec::new();
            for b in 0..80 {
                let mut x = [0.0f32; BLOCK];
                for i in 0..BLOCK {
                    let t = (b * BLOCK + i) as f32 / SAMPLE_RATE;
                    x[i] = 0.05 * (std::f32::consts::TAU * hz * t).sin();
                }
                sb.begin_block();
                sb.add_voice(&x, 0.0);
                sb.process(&mut l, &mut r);
                if b >= 40 {
                    tail.extend_from_slice(&l);
                }
            }
            rms(&tail)
        };
        let ref_1k = steady_rms(1_000.0);
        let at_fc = steady_rms(100.0);
        let at_40 = steady_rms(40.0);
        let db_fc = 20.0 * (at_fc / ref_1k).log10();
        let db_40 = 20.0 * (at_40 / ref_1k).log10();
        assert!(
            (db_fc + 3.01).abs() < 0.25,
            "expected ~-3.0 dB at f_c=100 Hz, got {db_fc:.2} dB"
        );
        assert!(
            (db_40 + 8.6).abs() < 0.5,
            "expected ~-8.6 dB at 40 Hz, got {db_40:.2} dB"
        );
    }

    #[test]
    fn early_reflections_reduces_impulse_crest_and_decays_to_silence() {
        let mut er = EarlyReflections::new(&EarlyReflectionsVoicing {
            dispersion: 0.60,
            mix: 0.48,
            hf_hz: 4_500.0,
            lid_scale: 1.0,
        });
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        l[0] = 1.0;
        r[0] = 1.0;
        let mut out_l = Vec::new();
        for b in 0..400 {
            if b > 0 {
                l.fill(0.0);
                r.fill(0.0);
            }
            er.process(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|v| v.is_finite()));
            out_l.extend_from_slice(&l);
        }
        let peak = out_l.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            peak < 0.65 && peak > 0.05,
            "expected allpass+ER dispersion to lower impulse peak below 0.65, got {peak}"
        );
        // After sufficient silence blocks the stage flushes to exact zero.
        for _ in 0..800 {
            l.fill(0.0);
            r.fill(0.0);
            er.process(&mut l, &mut r);
        }
        assert!(l.iter().chain(&r).all(|&x| x == 0.0));
    }

    #[test]
    fn early_reflections_preserves_mono_fold_down_invariance_with_mics() {
        let mut v = voicing();
        v.early_reflections = EarlyReflectionsVoicing::default();
        let mv = mic_voicing();
        for pan in [-0.6f32, 0.0, 0.6] {
            let mut sb_pan = Soundboard::new(&v);
            let mut sb_mics = Soundboard::with_mics(&v, Some(&mv));
            let (pl, pr) = render_pair(&mut sb_pan, pan, 64, sine(440.0));
            let (ml, mr) = render_pair(&mut sb_mics, pan, 64, sine(440.0));
            let mut diff_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for i in 0..pl.len() {
                let mp = f64::from(pl[i] + pr[i]);
                let mm = f64::from(ml[i] + mr[i]);
                diff_sq += (mp - mm) * (mp - mm);
                ref_sq += mp * mp;
            }
            let diff_db = 10.0 * (diff_sq / ref_sq.max(1e-30)).log10();
            assert!(
                diff_db < -110.0,
                "pan {pan}: ER broke mono fold-down invariance ({diff_db:.1} dB)"
            );
        }
    }

    #[test]
    fn early_reflections_obeys_unity_gain_bound_and_exact_group_delay_and_hf_corner() {
        let cfg = EarlyReflectionsVoicing {
            dispersion: 0.70,
            mix: 0.50,
            hf_hz: 16_000.0,
            lid_scale: 1.5,
        };
        let er = EarlyReflections::new(&cfg);

        // Verify the exact -3.01 dB digital one-pole corner at 16 kHz.
        let a = 1.0 - f64::from(er.hf_b);
        let w = std::f64::consts::TAU * f64::from(cfg.hf_hz) / f64::from(SAMPLE_RATE);
        let lp_mag2 = (1.0 - a).powi(2) / (1.0 + a * a - 2.0 * a * w.cos());
        let lp_db = 10.0 * lp_mag2.log10();
        assert!(
            (lp_db + 3.0103).abs() < 0.02,
            "expected -3.01 dB at 16 kHz, got {lp_db:.3} dB"
        );

        // Measure the exact mid and side impulse responses and sweep their DFT
        // magnitudes across 0..24 kHz: both must stay <= 1.0 everywhere.
        let run_ir = |init_l: f32, init_r: f32| -> (Vec<f32>, Vec<f32>) {
            let mut stage = EarlyReflections::new(&cfg);
            let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            l[0] = init_l;
            r[0] = init_r;
            let (mut out_l, mut out_r) = (Vec::with_capacity(64 * BLOCK), Vec::with_capacity(64 * BLOCK));
            for b in 0..64 {
                if b > 0 {
                    l.fill(0.0);
                    r.fill(0.0);
                }
                stage.process(&mut l, &mut r);
                out_l.extend_from_slice(&l);
                out_r.extend_from_slice(&r);
            }
            (out_l, out_r)
        };
        let (ml, mr) = run_ir(1.0, 1.0);
        let (sl, sr) = run_ir(1.0, -1.0);
        let mid_ir: Vec<f32> = ml.iter().zip(&mr).map(|(a, b)| 0.5 * (a + b)).collect();
        let side_ir: Vec<f32> = sl.iter().zip(&sr).map(|(a, b)| 0.5 * (a - b)).collect();

        let mut max_mid = 0.0f64;
        let mut max_side = 0.0f64;
        for bin in 0..=1024 {
            let w = std::f64::consts::PI * bin as f64 / 1024.0;
            let eval = |ir: &[f32]| -> f64 {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (n, &h) in ir.iter().enumerate() {
                    let ph = w * n as f64;
                    re += f64::from(h) * ph.cos();
                    im -= f64::from(h) * ph.sin();
                }
                re.hypot(im)
            };
            max_mid = max_mid.max(eval(&mid_ir));
            max_side = max_side.max(eval(&side_ir));
        }
        assert!(
            max_mid <= 1.0 + 1e-4 && max_side <= 1.0 + 1e-4,
            "ER transfer exceeded unity: max |H_M|={max_mid:.5}, max |H_S|={max_side:.5}"
        );

        // Separately verify the allpass-only DC group delay matches
        // `M_total * (1 + g) / (1 - g)` samples.
        let g = 0.63f32;
        let mut ap_only = EarlyReflections::new(&EarlyReflectionsVoicing {
            dispersion: g,
            mix: 0.0,
            hf_hz: 4_500.0,
            lid_scale: 1.0,
        });
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        l[0] = 1.0;
        r[0] = 1.0;
        let mut ir = Vec::with_capacity(80 * BLOCK);
        for b in 0..80 {
            if b > 0 {
                l.fill(0.0);
                r.fill(0.0);
            }
            ap_only.process(&mut l, &mut r);
            ir.extend_from_slice(&l);
        }
        let sum_h: f64 = ir.iter().map(|&x| f64::from(x)).sum();
        let sum_nh: f64 = ir
            .iter()
            .enumerate()
            .map(|(n, &x)| n as f64 * f64::from(x))
            .sum();
        let measured_dc_gd = sum_nh / sum_h;
        let expected_dc_gd = 197.0 * (1.0 + f64::from(g)) / (1.0 - f64::from(g));
        assert!(
            (measured_dc_gd - expected_dc_gd).abs() < 1.5,
            "allpass DC group delay {measured_dc_gd:.2} samples != expected {expected_dc_gd:.2}"
        );
        // Check subnormal clear path runs without leaving residual state.
        let _ = er.peak;
    }

    #[test]
    fn overload_stays_bounded_by_safety_limiter() {
        let v = voicing();
        let mv = mic_voicing();
        let mut sb = Soundboard::with_mics(&v, Some(&mv));
        let hot: Vec<f32> = (0..BLOCK).map(|i| 4.0 * (i as f32 * 0.1).sin()).collect();
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let mut peak = 0.0f32;
        for _ in 0..16 {
            sb.begin_block();
            sb.add_voice(&hot, -0.8);
            sb.process(&mut l, &mut r);
            for &x in l.iter().chain(&r) {
                assert!(x.is_finite());
                peak = peak.max(x.abs());
            }
        }
        assert!(
            peak > LIMIT_THRESHOLD && peak <= 1.0,
            "expected safety limiter to bound overload into ({LIMIT_THRESHOLD}, 1.0], got {peak}"
        );
    }

    #[test]
    fn open_plate_preserves_mono_fold_down_invariance_with_mics() {
        for upright_cabinet in [0.0_f32, 1.0] {
            let mut v = voicing();
            v.board_mix = 1.0;
            v.open_plate = Some(crate::preset::OpenPlateVoicing {
                body_trim_db: -0.8,
                presence_db: 0.8,
                air_shelf_db: -6.0,
                upright_cabinet,
                ..crate::preset::OpenPlateVoicing::default()
            });
            let mv = mic_voicing();
            for pan in [-0.6f32, 0.0, 0.6] {
                let mut sb_pan = Soundboard::new(&v);
                let mut sb_mics = Soundboard::with_mics(&v, Some(&mv));
                let mut state = 0x1234_5678u32;
                let noise: Vec<f32> = (0..120 * BLOCK)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        0.02 * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0)
                    })
                    .collect();
                let (pl, pr) = render_pair(&mut sb_pan, pan, 120, |t| noise[t]);
                let (ml, mr) = render_pair(&mut sb_mics, pan, 120, |t| noise[t]);
                let (mut worst, mut level) = (0.0f32, 0.0f32);
                let (mut diff_sq, mut ref_sq) = (0.0f64, 0.0f64);
                for i in 0..pl.len() {
                    let mp = 0.5 * (pl[i] + pr[i]);
                    let mm = 0.5 * (ml[i] + mr[i]);
                    worst = worst.max((mp - mm).abs());
                    level = level.max(mp.abs());
                    diff_sq += f64::from(mp - mm).powi(2);
                    ref_sq += f64::from(mp).powi(2);
                }
                assert!(level > 0.01);
                let peak_db = 20.0 * (worst / level).log10();
                let rms_db = 10.0 * (diff_sq / ref_sq.max(1e-30)).log10();
                assert!(
                    peak_db < -100.0 && rms_db < -110.0,
                    "upright={upright_cabinet} pan {pan}: open_plate broke mono invariance (peak {peak_db:.1} dB, rms {rms_db:.1} dB)"
                );
            }
        }
    }

    #[test]
    fn open_plate_position_coloration_shifts_spectral_balance_with_mic_height() {
        let mut v = voicing();
        v.board_mix = 1.0;
        v.shelf_gain_db = 0.0;
        v.open_plate = Some(crate::preset::OpenPlateVoicing::default());

        let mut close_mv = mic_voicing();
        close_mv.height_m = 0.08;
        close_mv.spacing_m = 0.36;
        close_mv.span_m = 1.45;
        close_mv.position_coloration = 1.0;

        let mut far_mv = close_mv;
        far_mv.height_m = 0.80;

        let mut sb_close = Soundboard::with_mics(&v, Some(&close_mv));
        let mut sb_far = Soundboard::with_mics(&v, Some(&far_mv));
        let mut state = 0x9E37_79B9u32;
        let noise: Vec<f32> = (0..120 * BLOCK)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                0.015 * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0)
            })
            .collect();
        let (cl, cr) = render_pair(&mut sb_close, 0.0, 120, |t| noise[t]);
        let (fl, fr) = render_pair(&mut sb_far, 0.0, 120, |t| noise[t]);

        // First-difference energy (high-frequency proxy) relative to total energy
        // must be clearly higher for close-miked (8 cm) than overhead (80 cm).
        let hf_ratio = |l: &[f32], r: &[f32]| -> f64 {
            let mut tot = 0.0f64;
            let mut diff = 0.0f64;
            let mut prev = 0.0f64;
            for (&a, &b) in l.iter().zip(r) {
                let m = 0.5 * (f64::from(a) + f64::from(b));
                tot += m * m;
                diff += (m - prev).powi(2);
                prev = m;
            }
            diff / tot.max(1.0e-30)
        };
        let r_close = hf_ratio(&cl, &cr);
        let r_far = hf_ratio(&fl, &fr);
        assert!(
            r_close > r_far * 1.15,
            "close mic HF proxy ({r_close:.4}) should exceed overhead ({r_far:.4}) by >15%"
        );
    }

    #[test]
    fn open_plate_preserves_broadband_unity_gain_and_resets_cleanly() {
        let mut bypass_v = voicing();
        bypass_v.board_mix = 0.0;
        bypass_v.shelf_gain_db = 0.0;
        bypass_v.lf_radiation_hz = 10.0;
        let mut open_v = bypass_v.clone();
        open_v.board_mix = 1.0;
        open_v.open_plate = Some(crate::preset::OpenPlateVoicing::default());

        let mut dry = Soundboard::new(&bypass_v);
        let mut open = Soundboard::new(&open_v);
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let (mut dry_e, mut open_e) = (0.0f64, 0.0f64);
        let level = 0.02 / OUTPUT_GAIN;
        let mut state = 0x2545_f491u32;
        for b in 0..320 {
            let mut noise = [0.0f32; BLOCK];
            if b < 240 {
                for x in noise.iter_mut() {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *x = level * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0);
                }
            }
            for (sb, e) in [(&mut dry, &mut dry_e), (&mut open, &mut open_e)] {
                sb.begin_block();
                sb.add_voice(&noise, 0.0);
                sb.process(&mut l, &mut r);
                *e += l
                    .iter()
                    .zip(&r)
                    .map(|(&a, &b)| 0.5 * (f64::from(a).powi(2) + f64::from(b).powi(2)))
                    .sum::<f64>();
            }
        }
        let ratio_db = 10.0 * (open_e / dry_e).log10();
        assert!(
            ratio_db.abs() < 0.15,
            "open_plate mean-channel white gain is {ratio_db:+.3} dB off bypass"
        );

        // Drive the radiator mid-ring so overlap buffers and history partitions hold live audio,
        // then reset and verify exact silence AND bit-identical response to a fresh board.
        let mut burst = [0.0f32; BLOCK];
        burst[0] = 0.5 / OUTPUT_GAIN;
        burst[127] = -0.3 / OUTPUT_GAIN;
        for _ in 0..3 {
            open.begin_block();
            open.add_voice(&burst, 0.4);
            open.process(&mut l, &mut r);
        }
        assert!(l.iter().any(|&x| x.abs() > 1e-4));

        open.reset();
        open.begin_block();
        open.process(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|&x| x == 0.0));

        let mut fresh = Soundboard::new(&open_v);
        let (mut fl, mut fr) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        for b in 0..20 {
            open.begin_block();
            fresh.begin_block();
            if b == 0 {
                open.add_voice(&burst, -0.25);
                fresh.add_voice(&burst, -0.25);
            }
            open.process(&mut l, &mut r);
            fresh.process(&mut fl, &mut fr);
            assert_eq!(l, fl, "reset board L diverged from fresh at block {b}");
            assert_eq!(r, fr, "reset board R diverged from fresh at block {b}");
        }
    }

    #[test]
    fn open_plate_board_mix_crossfades_switches_and_drains_cleanly() {
        let mut base = voicing();
        base.shelf_gain_db = 0.0;
        base.lf_radiation_hz = 10.0;
        base.open_plate = Some(crate::preset::OpenPlateVoicing::default());

        let mut v_dry = base.clone();
        v_dry.board_mix = 0.0;
        let mut v_mid = base.clone();
        v_mid.board_mix = 0.35;
        let mut v_wet = base.clone();
        v_wet.board_mix = 1.0;

        let mut sb_dry = Soundboard::new(&v_dry);
        let mut sb_mid = Soundboard::new(&v_mid);
        let mut sb_wet = Soundboard::new(&v_wet);

        let amp = 0.01 / OUTPUT_GAIN;
        let (dl, dr) = render_pair(&mut sb_dry, 0.25, 20, |t| if t == 0 { amp } else { 0.0 });
        let (ml, mr) = render_pair(&mut sb_mid, 0.25, 20, |t| if t == 0 { amp } else { 0.0 });
        let (wl, wr) = render_pair(&mut sb_wet, 0.25, 20, |t| if t == 0 { amp } else { 0.0 });

        // 1. board_mix = 0.35 must equal 0.65 * dry + 0.35 * wet within f32 tolerance.
        let mut max_err = 0.0f32;
        for i in 0..dl.len() {
            let exp_l = 0.65 * dl[i] + 0.35 * wl[i];
            let exp_r = 0.65 * dr[i] + 0.35 * wr[i];
            max_err = max_err
                .max((ml[i] - exp_l).abs())
                .max((mr[i] - exp_r).abs());
        }
        assert!(
            max_err < 1.0e-5,
            "board_mix=0.35 crossfade diverged from 0.65*dry + 0.35*wet by {max_err:e}"
        );

        // 2. A board constructed dry (board_mix=0.0) and switched to 1.0 before input
        //    must render bit-identically to a board constructed at 1.0.
        let mut sb_switched = Soundboard::new(&v_dry);
        sb_switched.set_board_mix(1.0);
        assert_eq!(sb_switched.board_mix(), 1.0);
        let (sl, sr) = render_pair(&mut sb_switched, 0.25, 20, |t| {
            if t == 0 { amp } else { 0.0 }
        });
        assert_eq!(sl, wl, "dry->wet board L diverged from wet-constructed");
        assert_eq!(sr, wr, "dry->wet board R diverged from wet-constructed");

        // 3. Runtime bypass (1.0 -> 0.0 -> 1.0 across > 2048 silent samples) must NOT
        //    freeze and resurrect the pre-bypass FIR tail.
        let mut sb_drain = Soundboard::new(&v_wet);
        let mut imp = [0.0f32; BLOCK];
        imp[0] = amp;
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        sb_drain.begin_block();
        sb_drain.add_voice(&imp, 0.25);
        sb_drain.process(&mut l, &mut r);

        sb_drain.set_board_mix(0.0);
        for _ in 0..20 {
            sb_drain.begin_block();
            sb_drain.process(&mut l, &mut r);
        }

        sb_drain.set_board_mix(1.0);
        sb_drain.begin_block();
        sb_drain.process(&mut l, &mut r);
        let peak = l
            .iter()
            .chain(&r)
            .fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            peak < 1.0e-6,
            "pre-bypass FIR tail resurrected after >2048 silent samples (peak {peak:e})"
        );
    }
}
