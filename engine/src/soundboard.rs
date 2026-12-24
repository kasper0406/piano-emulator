//! Soundboard, body and master chain.
//!
//! Voices are accumulated at their stereo pan position and played through one 42.7 ms
//! response of the open plate and its lid ([`OpenPlateRadiator`]). What outlasts it are the
//! body modes, 24 resonances between 40 and 400 Hz: they ring on after the hammer's blow,
//! beside that response ([`ring_bank`]). `board_mix` crossfades all of it against the
//! strings alone.
//!
//! The master chain is output gain, a 10 Hz DC blocker, a gentle high shelf
//! (the board radiates less efficiently as frequency rises), the preset's own
//! output gain, the host's master output level ([`OUTPUT_LEVEL_DB`], unity
//! unless a host sets one) and a soft-knee safety limiter that is
//! bit-transparent below -1 dBFS.
//!
//! # The virtual microphone pair (`PHYSICS.md` §8)
//!
//! `voicing.mics`, when a preset has it, replaces the pan-pot with a spaced pair of virtual
//! capsules above the string band: a per-source delay and gain to each capsule from where
//! that source sits along the bass-treble axis. A pan-pot is coherent at every frequency,
//! which a recording of a real piano is not (see [`Mics`] and `DECISIONS.md` 351-358).
//! Absent, none of it is built and the pan-pot renders bit for bit what it always did
//! (`DECISIONS.md` 103).

use crate::modal::ModalBank;
use crate::open_plate::OpenPlateRadiator;
use crate::preset::{
    MicVoicing, ModalBand, Radiation as RadiationCurve, SoundboardVoicing,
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

/// Bounds the tuner has to hold a fitted preset to as well, so they are stated
/// once, in the schema crate.
pub use piano_emulator_schema::{MIC_SOURCE_EXTENT_M, MIC_WIDTH};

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
/// The pan-pot scales one mono voice into two channels, so it is correlated at **+1 at
/// every frequency**, and reads +0.91 in the 6-12 kHz band where a recording of a real
/// piano reads +0.05 (`DECISIONS.md` 314, 346-350).
///
/// Two capsules `d` apart are well inside a wavelength of each other in the bass and see
/// one wavefront, and are several wavelengths apart in the treble and see the same sound
/// at a delay. That is a *frequency-dependent* coherence, which a pan-pot cannot be.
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
/// added to the side and the side cancels.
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
        let mut mics = Mics {
            half_spacing: 0.5 * v.spacing_m,
            height: v.height_m,
            span: v.span_m,
            extent: v.source_extent_m,
            width: v.width,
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
/// # How it is built
///
/// A nodal line is not an incoherent field. Two capsules straddling one hear **the same
/// signal with opposite signs**, which is a deterministic anti-phase copy of the sound, not
/// a louder helping of whatever the two channels already disagreed about (`DECISIONS.md`
/// 379). So the lobe runs on the **sum**:
///
/// ```text
/// side = geometry(x) + lift * butterworth_band(mid)
/// ```
///
/// `lift` is a plain amplitude ratio: how much anti-phase copy the pair sees against the
/// sum it sees, so the measured mid/side ratio of **−3.5 dB** in the mode-controlled band
/// *is* `lift = 10^(3.5/20) = 1.5`, read off the recording rather than searched for. Above
/// one the difference is larger than the sum, which is what a pair straddling a nodal line
/// is — **and above one is also where one loudspeaker carries the note inverted against
/// the other**, which is what a listener heard three ways and what item 417 refused. Since
/// `DECISIONS.md` 418 the lift is railed at one ([`MIC_MODAL_LIFT`]), so the recording's
/// own reading of it is out of reach by **3.5 dB of side amplitude** and that shortfall is
/// the frontier item 418 records — not a fit that stopped early.
///
/// It costs the mono fold-down nothing — `(L + R)/2` is the mid and the mid is
/// untouched at every setting — which is also why the recording's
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
/// bought for two chains of nineteen double-precision biquads — about 9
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
/// on the two pan-potted channels. That placement is the claim, and it is the measured one — item
/// 407(c) ablated the comb through seven instruments and it survived every
/// stage with a knob (`body_modes`, `voicing.bridge`, the sympathetic bus, the
/// strike noise) and did not survive removing the strings' own radiated path.
///
/// Everything downstream of a voice and upstream of `board_mix` is linear, so
/// filtering the two accumulators is *exactly* filtering every voice's own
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
    /// The same coefficients twice over, one per accumulator the drive is
    /// carried on. Separate state, identical filter — which is what keeps the
    /// mono fold-down identical to the pan-pot's (`DECISIONS.md` 353).
    chains: [Vec<WideBiquad>; 2],
}

impl Radiation {
    fn new(curve: &RadiationCurve) -> Self {
        let sections = Self::design(&curve.hz, &curve.gain_db);
        Radiation {
            chains: [sections.clone(), sections],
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
/// an earlier board. T60 is then 1.6 s at 50 Hz and 0.6 s at 300 Hz.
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

pub struct Soundboard {
    direct_l: [f32; BLOCK],
    direct_r: [f32; BLOCK],
    /// The mic pair's geometry, or `None` for the pan-pot path.
    mics: Option<Mics>,
    /// Direct-path sum and difference, used only when `mics` is set. `side`
    /// carries `MIC_TAIL` samples past the block so a delayed contribution can
    /// land in the next one.
    mid: [f32; BLOCK],
    side: [f32; BLOCK + MIC_TAIL],
    /// The mode-controlled band, on the strings' own sum.
    direct_lobe: Option<ModalLobe>,
    /// The strings' radiated response between their partials, or `None` for the
    /// uncoloured drive every preset before `DECISIONS.md` 412 has.
    radiation: Option<Radiation>,
    radiator: Box<OpenPlateRadiator>,
    board_mix: f32,
    /// Force of every hammer in contact this block, N.
    blow: [f32; BLOCK],
    ring: ModalBank,
    /// Linear gain of the master high shelf's upper band.
    shelf_gain: f32,
    /// Bilinear 1st-order LF dipole radiation highpass (`|H(f)| = f / sqrt(f^2 + f_c^2)`).
    lf_b0: f32,
    lf_a1: f32,
    lf_state: [(f32, f32); 2],
    shelf_b: f32,
    shelf_state: [f32; 2],
    /// The preset's own output gain, `output_gain_db`. Constant for the life of
    /// the board, so it needs no ramp.
    output_gain: f32,
    /// The host's master output level, the last linear stage before the
    /// limiter.
    level: OutputLevel,
}

/// The host's master output level (`DECISIONS.md` 533): a gain on the finished
/// signal, after every filter of the master chain and immediately before
/// [`soft_clip`], so that it scales what reaches the limiter and nothing else.
///
/// Not a preset field: the preset has its own gain, `output_gain_db`, which this
/// multiplies and which a host never sees. The instrument, and every level
/// quoted against `OUTPUT_GAIN` (the mechanism noise, the culling floors), is
/// upstream of both.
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

/// [`db_to_amp`], but 0 dB is exactly unity and not whatever `powf` rounds
/// 10^0 to.
fn db_to_gain(db: f32) -> f32 {
    if db == 0.0 {
        1.0
    } else {
        db_to_amp(db)
    }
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
        let target = db_to_gain(db);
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
    /// The board with no microphone pair: the pan-pot.
    pub fn new(voicing: &SoundboardVoicing) -> Self {
        Self::with_mics(voicing, None)
    }

    /// The board presented through a virtual microphone pair, or through the
    /// pan-pot when `mics` is `None`.
    pub fn with_mics(voicing: &SoundboardVoicing, mics: Option<&MicVoicing>) -> Self {
        let radiator = Box::new(OpenPlateRadiator::with_mics(&voicing.open_plate, mics));
        let mics = mics.map(Mics::new);
        let omega = (std::f32::consts::PI * voicing.lf_radiation_hz / SAMPLE_RATE).tan();
        let lf_b0 = 1.0 / (1.0 + omega);
        let lf_a1 = (1.0 - omega) / (1.0 + omega);
        Soundboard {
            direct_l: [0.0; BLOCK],
            direct_r: [0.0; BLOCK],
            mid: [0.0; BLOCK],
            side: [0.0; BLOCK + MIC_TAIL],
            direct_lobe: mics.as_ref().and_then(|m| m.lobe),
            radiation: voicing.radiation.as_ref().map(Radiation::new),
            radiator,
            board_mix: voicing.board_mix.clamp(0.0, 1.0),
            blow: [0.0; BLOCK],
            ring: ring_bank(voicing),
            mics,
            shelf_gain: db_to_amp(voicing.shelf_gain_db),
            lf_b0,
            lf_a1,
            lf_state: [(0.0, 0.0); 2],
            shelf_b: 1.0 - (-std::f32::consts::TAU * voicing.shelf_hz / SAMPLE_RATE).exp(),
            shelf_state: [0.0; 2],
            output_gain: db_to_gain(voicing.output_gain_db),
            level: OutputLevel::unity(),
        }
    }

    pub fn board_mix(&self) -> f32 {
        self.board_mix
    }

    pub fn set_board_mix(&mut self, mix: f32) {
        self.board_mix = mix.clamp(0.0, 1.0);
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

    /// Where a voice adds its hammer's force for the body to ring on after.
    pub fn blow_mut(&mut self) -> &mut [f32] {
        &mut self.blow
    }

    /// Clears the accumulators before the voices of a new block are added.
    pub fn begin_block(&mut self) {
        self.direct_l.fill(0.0);
        self.direct_r.fill(0.0);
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
    /// gives the voice's sum. The mid is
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
            }
            return;
        };
        // The sum stays exactly where the pan-pot put it and the geometry goes
        // entirely into the difference; see [`Mics`].
        let centre = 0.5 * (gl + gr);
        for (i, &x) in mono.iter().enumerate() {
            self.mid[i] += centre * x;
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
    /// strictly invariant to `[voicing.mics]`, except for `position_coloration`,
    /// which asks for the opposite. Above `LIMIT_THRESHOLD`, the
    /// per-channel safety soft-clipper intentionally limits each output
    /// channel independently against digital overload, so the mono sum is no
    /// longer side-independent under overload.
    pub fn process(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        debug_assert_eq!(out_l.len(), BLOCK);
        debug_assert_eq!(out_r.len(), BLOCK);
        // The strings' radiated response, before the plate, so that the strings
        // alone and the board both inherit it. The difference signal is
        // filtered over this block's own samples only:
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
        }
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
        self.radiator.process(&mid_in, &side_in, &mut plate_l, &mut plate_r);
        let mix = self.board_mix;
        let direct = 1.0 - mix;
        let mut body = [0.0f32; BLOCK];
        self.ring.process_add(&self.blow, &mut body);
        self.blow.fill(0.0);
        for i in 0..BLOCK {
            let dry_l = mid_in[i] + side_in[i];
            let dry_r = mid_in[i] - side_in[i];
            out_l[i] = (direct * dry_l + mix * (plate_l[i] + body[i])) * OUTPUT_GAIN;
            out_r[i] = (direct * dry_r + mix * (plate_r[i] + body[i])) * OUTPUT_GAIN;
        }
        let shelf_g = self.shelf_gain;
        let output_gain = self.output_gain;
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
                // The preset's gain and then the host's level are the last
                // linear stages: they move what reaches the limiter and touch
                // no filter state, so the flushes below see exactly what they
                // always saw.
                *x = soft_clip(level * (output_gain * (shelf_g * hp + (1.0 - shelf_g) * shelf)));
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
        self.radiator.clear();
        self.blow.fill(0.0);
        self.ring.reset_state();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset::{OpenPlateVoicing, Preset};

    fn voicing() -> SoundboardVoicing {
        let mut v = Preset::default().soundboard;
        // The tests that want the LF dipole stage ask for it.
        v.board_mix = 0.35;
        v.lf_radiation_hz = 10.0;
        v.shelf_hz = 4_000.0;
        v.shelf_gain_db = -4.0;
        v.open_plate = OpenPlateVoicing::default();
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

    /// Steady-state amplitude of the body bank alone at `freq`, unit sine in.
    fn body_response(freq: f32) -> f32 {
        let mut body = ring_bank(&voicing());
        let (mut y, mut peak) = ([0.0f32; BLOCK], 0.0f32);
        // The lowest mode has T60 ≈ 1.8 s; settle well past that before reading.
        let settle = 900;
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
        let loudest = voicing()
            .body_modes
            .iter()
            .map(|mode| body_response(mode.hz))
            .fold(0.0f32, f32::max);
        let above = body_response(1_000.0);
        assert!(above < 0.03 * loudest, "the body rings above its range: {above} of {loudest}");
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
        for (spacing, height, span, width, extent, modal) in [
            (0.12f32, 0.30f32, 0.70f32, 1.0f32, 0.0f32, None),
            (0.60, 0.05, 1.50, 2.0, 0.0, lobe),
            (0.01, 2.00, 0.10, 0.0, 0.0, lobe),
            (
                0.12,
                0.12,
                1.50,
                1.7,
                0.0,
                Some(ModalBand {
                    lo_hz: MIC_MODAL_HZ.0,
                    hi_hz: MIC_MODAL_HZ.1,
                    lift: MIC_MODAL_LIFT.1,
                }),
            ),
            (0.12, 0.30, 0.70, 1.0, 0.6, None),
            (0.60, 0.05, 1.50, 2.0, MIC_SOURCE_EXTENT_M.1, lobe),
        ] {
            let mv = MicVoicing {
                spacing_m: spacing,
                height_m: height,
                span_m: span,
                width,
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
            // Direct path alone: the plate has its own difference between the
            // channels, which would only add a floor to the correlation.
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
                // `width` at its rail does not take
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
    /// direct path. The first version of this stage put the lobe on the
    /// difference of a delay-network board (since removed) alone, which was
    /// exactly zero for 3.1 ms, so it was a band-limited copy of nothing
    /// through the whole strike: measured on the shipped preset,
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
    /// the band acts on a note's *first milliseconds*, down the direct path.
    /// What does not survive is the sign, and it was never the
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
        //     379 caught the first form on — `+9.9 dB` where the recording's
        //     own first 10 ms read `−1.6`.
        let attack = (0.010 * SAMPLE_RATE) as usize;
        let strike = |pair: &MicVoicing, board_mix: f32| {
            let mut sb = Soundboard::with_mics(&voicing(), Some(pair));
            sb.set_board_mix(board_mix);
            let (l, r) = render_pair(&mut sb, 0.0, 8, sine(centre));
            mid_over_side_db(&l[..attack], &r[..attack])
        };
        let first = strike(&with, voicing().board_mix);
        let first_bare = strike(&mic_voicing(), voicing().board_mix);
        // **Nine decibels, and the number is item 379's own.** The first
        // form this test was written to refuse read `+9.9 dB` here where the
        // recording's own first 10 ms read `−1.6`, so a band that reaches the
        // strike is a band that beats the form it replaced. The clamped fixture
        // reads **+6.37 dB**, and +5.26 without the plate — the
        // cascade's 6.3 ms of group delay is most of what is left, and item
        // 418's rail costs about eight decibels of the rest (`20 log10(2.4 /
        // 0.95)`), which is stated in that item's frontier rather than papered
        // over with a threshold that happens to fit.
        assert!(
            first < 9.0,
            "the band does not reach the strike: {first:+.2} dB mid over side over the first \
             10 ms, against the bare pair's {first_bare:+.2} and the first form's +9.9"
        );
        // Nor is that the plate's own side, which is there from the first sample too.
        let dry = strike(&with, 0.0);
        assert!(dry < 9.0, "the direct path's strike reads {dry:+.2} dB mid over side");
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
            v.open_plate = OpenPlateVoicing {
                body_trim_db: -0.8,
                presence_db: 0.8,
                air_shelf_db: -6.0,
                upright_cabinet,
                ..OpenPlateVoicing::default()
            };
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
        v.open_plate = OpenPlateVoicing::default();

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
        open_v.open_plate = OpenPlateVoicing::default();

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
        base.open_plate = OpenPlateVoicing::default();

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
