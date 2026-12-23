//! One voice per key: the unison string group, its hammer, and the damper
//! lifecycle that ties them to the pedals.
//!
//! A voice is never stolen. Re-striking a ringing key must not reset the modal
//! banks — the new hammer pulse adds into the state that is still there, which
//! is what happens physically and what makes repeated notes under the sustain
//! pedal sound right.

use crate::calibrate::MechanismCalibration;
use crate::duplex::DuplexBank;
use crate::hammer::Hammer;
use crate::longitudinal::LongitudinalBank;
use crate::noise::{self, Burst, EventModel, NoiseShapes};
use crate::pedal::PedalState;
use crate::preset::{Preset, NOMINAL_STRIKE_VELOCITY};
use crate::resonance::ResonanceBus;
use crate::soundboard::{pan_for_key, Soundboard};
use crate::string::PianoString;
use crate::types::{key_index, velocity_from_midi, BLOCK, DEFAULT_RELEASE_VELOCITY, SAMPLE_RATE};

/// Time constant of the damper engage/release ramp at the nominal release
/// velocity. The felt takes a few milliseconds to settle onto the string;
/// stepping the damping would click.
const DAMPER_RAMP_SECONDS: f32 = 0.010;

/// How much slower the damper falls at the slowest release than at the nominal
/// one, and — the same factor the other way — how much faster at the fastest.
///
/// A release is not a switch: how fast the key comes back sets how fast the
/// damper meets the string, which is the difference between a chord that stops
/// and one that is *let* go (`PHYSICS.md` §6). The span is 50 ms at MIDI
/// release velocity 1 down to 2 ms at 127, through the 10 ms the engine used to
/// apply unconditionally.
const DAMPER_RAMP_RANGE: f32 = 5.0;

/// How far into the string's swing the felt reaches when the damper is fully
/// seated, as a fraction of the level the note had when the damper arrived.
///
/// A damper that is touching but not seated is not merely extra `σ`: Lehtonen,
/// Askenfelt & Välimäki measured the acoustic signal and the damper's own
/// acceleration through a part-pedalled note and found three intervals — free
/// vibration, damper-string interaction, free vibration again — where the
/// middle one decays fast *and changes the timbre*, because the felt limits the
/// string's deflection nonlinearly at its position (`PHYSICS.md` §6). A linear
/// damper cannot do that at any `σ`.
///
/// The limit travels geometrically with the damper's position — full swing when
/// the felt is clear of the string, this fraction of it when the damper is
/// down. A damper that stops part-way does not stay at that depth: see
/// [`FELT_REST`].
///
/// The travel is *continuous through both of its ends*, and that is a
/// correctness property rather than a refinement (`DECISIONS.md` 218). The
/// damper's position advances once per block, so a threshold recomputed from it
/// and held for the block is a staircase: at the nominal release the position
/// moves 0.267 per block and the exponent turns that into a 13.3 dB jump in the
/// threshold at each of the ramp's block boundaries, with a fourth and larger
/// one where the old code stopped limiting at a seated damper and the output
/// snapped back from `soft_limit(x, 0.01 · reference)` to `x` between two
/// adjacent samples. [`Voice::felt_ramp`] walks the threshold geometrically
/// *within* the block instead, and it retires the limit over the damper's own
/// ramp once the damper has landed rather than switching it off — the
/// interaction interval ends where Lehtonen's third one begins, and an interval
/// that ends in 12 ms is a sound, where one that ends between two samples is a
/// click.
///
/// This is where the felt *ends up*. How fast it may get there is
/// [`FELT_DEEPEN_S`]; without that rate every ordinary note-off reached the
/// bottom of this constant in 10 ms.
const FELT_CLEARANCE: f32 = 0.01;

/// How long the felt takes to work its way to its full depth into the string.
///
/// [`FELT_CLEARANCE`] is where the felt ends up, not where it is a millisecond
/// after it touches, and the difference between those two readings is the whole
/// of `DECISIONS.md` 263. A damper is not a gate: what it does to a string is
/// take energy out of it, and a contact that has only just closed can only take
/// out what one contact cycle carries. Read as a position alone the threshold
/// dives 40 dB inside the damper's 10 ms arrival while the string — whose
/// damping is the same damper's, applied linearly — has lost two of them, so
/// [`soft_limit`] runs 20 to 41 dB past its own knee on 90 of every 128 samples
/// and stops being a soft limiter at all. Measured on the six benchmark
/// phrases before this rate existed: **745 361 samples clipped, median
/// overdrive 20.2 dB, worst 41.3**, and on the staccato phrase **+19.67 dB** of
/// energy above 10 kHz added at every damped note-off, where the recording of
/// the same phrase *loses* 3.24 dB there.
///
/// Rate-limiting the engagement is what separates the two gestures the felt is
/// for from the one it is not, and it separates them the way `PHYSICS.md` §6
/// does — by how long the damper stays in contact. A half pedal holds the felt
/// against the string indefinitely and still reaches full depth, so the
/// half-pedal colour was unchanged by it (10.4 dB brighter than the same damping
/// applied linearly, against 10.5 before; [`FELT_REST`] is what sets it now); a
/// slow release gets 50 ms of it and keeps its buzz; a nominal release gets 10 ms, which is 5.4 dB of limit and a
/// genuine soft knee; a MIDI-127 release gets 2 ms and barely 1 dB.
///
/// 80 ms is inverted on the recordings and not chosen: it is the fastest the
/// felt may deepen while the staccato phrase's **worst** note-off still puts no
/// more energy above 10 kHz than the Salamander recording of that same phrase
/// does. Read as the level in that band under the phrase's own RMS, so a single
/// note can be held against a single note, the recording gives mean −72.8 dB
/// and worst −56.5; 80 ms gives −79.3 and −56.5, and the sweep either side of
/// it reads 0.4 dB over the recording's worst at 67 ms, 7.1 over at 25 ms and
/// **16.8 over** with no rate at all. `tuner::realism::note_off_hf` is the
/// statistic the gate uses and reads the same fact as a *change* across the
/// note-off, where a damper is obliged to be negative: the recording loses
/// 3.24 dB over these note-offs and this constant loses 4.10, against the
/// **+19.67 dB the engine gained** before it existed.
const FELT_DEEPEN_S: f32 = 0.080;

/// How far into the swing the felt bites a string it rests on without being
/// seated, as engagement per `p (1 - p)` of the damper's position `p`.
///
/// [`FELT_CLEARANCE`] is the depth of an *arriving* damper, against the level
/// the note had when it came. A damper a part-pressed pedal holds still against
/// the string is another case: the interaction interval is over and the string
/// is moving as the felt lets it, so what is left is a shallow fold of the
/// swing it *has*. The fold goes to nothing at both ends of the travel, where
/// there is no felt in contact and where there is no freedom left to limit, so
/// a barely pressed pedal releases like no pedal and a nearly full one holds
/// like a full one. Its depth is bounded by what the linear damping gains with
/// position: deeper, and more pedal would be quieter (`DECISIONS.md` 610).
const FELT_REST: f32 = 0.8;

/// [`FELT_DEEPEN_S`] as engagement per rendered block.
const FELT_DEEPEN_STEP: f32 = BLOCK as f32 / (FELT_DEEPEN_S * SAMPLE_RATE);

/// Time constant of the peak follower that remembers how loud the note was when
/// the damper started to arrive, and how loud it is while the damper rests.
const FELT_FOLLOWER_S: f32 = 0.05;

/// Mixed into the frame before the strike burst's seed is derived.
///
/// [`noise::seed_of`] answers "the event on this key at this frame", and a
/// note-on and a note-off of one key *can* land on the same block — a repeated
/// note under one MIDI file's quantisation does it routinely. Without a salt the
/// two bursts would then run the same noise at two levels and sum as one louder
/// event, which is the same failure the key half of `seed_of` exists to prevent
/// between neighbouring keys.
const STRIKE_SEED_SALT: u64 = 0x9e37_79b9_7f4a_7c15;

/// Highest MIDI key (C3 inclusive) where the opt-in sub-fundamental bridge
/// radiation high-pass filter is strictly bypassed so bass keys (`A0..=C3`)
/// are bit-for-bit untouched even on stretched or varied presets.
pub(crate) const RADIATION_HPF_BYPASS_KEY: u8 = 48;

/// Semitone span above [`RADIATION_HPF_BYPASS_KEY`] over which the filter
/// corner ramps smoothly via cubic Hermite (`3t^2 - 2t^3`) from 0 to full.
const RADIATION_HPF_RAMP_SEMITONES: f64 = 12.0;

/// Fraction of the key's actual fundamental `f0` targeted by the bridge
/// radiation high-pass corner (worst-case steady-state loss at `f0` is
/// `1 / sqrt(1 + 0.45^4)` ≈ `-0.175 dB`).
const RADIATION_HPF_F0_FRACTION: f64 = 0.45;

/// Ceiling (Hz) on the key-dependent bridge radiation high-pass corner.
const RADIATION_HPF_MAX_HZ: f64 = 260.0;

/// Residual state/output floor below which a draining radiation filter flushes
/// to exact zero so idle voices retire cleanly without subnormal drift.
const RADIATION_DRAIN_FLOOR: f64 = 1.0e-10;

/// Key-dependent corner frequency (Hz) for the opt-in sub-fundamental bridge
/// radiation high-pass filter (`0.0` means exact hard bypass).
pub(crate) fn sub_fundamental_hpf_hz(key: u8, f0_hz: f32) -> f64 {
    if key <= RADIATION_HPF_BYPASS_KEY || !f0_hz.is_finite() || f0_hz <= 0.0 {
        return 0.0;
    }
    let t = (f64::from(key - RADIATION_HPF_BYPASS_KEY) / RADIATION_HPF_RAMP_SEMITONES)
        .clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    smooth * (RADIATION_HPF_F0_FRACTION * f64::from(f0_hz)).min(RADIATION_HPF_MAX_HZ)
}

/// Precomputed `f64` coefficients of a causal 2nd-order Butterworth high-pass
/// biquad (`Q = 1 / sqrt(2)`, bilinear-prewarped at `fc_hz`), shared across a
/// voice's active radiated speaking-string streams.
#[derive(Clone, Copy, Debug)]
struct BridgeLfCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BridgeLfCoeffs {
    fn from_key(key: u8, f0_hz: f32) -> Option<Self> {
        let fc = sub_fundamental_hpf_hz(key, f0_hz);
        if fc <= 0.0 {
            return None;
        }
        let k = (std::f64::consts::PI * fc / f64::from(SAMPLE_RATE)).tan();
        let k2 = k * k;
        let sqrt2_k = std::f64::consts::SQRT_2 * k;
        let norm = 1.0 / (1.0 + sqrt2_k + k2);
        Some(Self {
            b0: norm,
            b1: -2.0 * norm,
            b2: norm,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - sqrt2_k + k2) * norm,
        })
    }

    #[inline]
    fn process_block(&self, state: &mut BridgeLfState, input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), out.len());
        let mut s1 = state.s1;
        let mut s2 = state.s2;
        for (&x_f32, y_out) in input.iter().zip(out.iter_mut()) {
            let x = f64::from(x_f32);
            let y = self.b0 * x + s1;
            s1 = self.b1 * x - self.a1 * y + s2;
            s2 = self.b2 * x - self.a2 * y;
            *y_out = y as f32;
        }
        if s1.abs() < 1.0e-25 && s2.abs() < 1.0e-25 {
            s1 = 0.0;
            s2 = 0.0;
        }
        state.s1 = s1;
        state.s2 = s2;
    }

    /// Drains one block of zero-input filter tail into `out`. Returns `true`
    /// if the filter wrote a non-zero block; retires state to exact zero once
    /// both the block peak and state drop under [`RADIATION_DRAIN_FLOOR`].
    #[inline]
    fn drain_block(&self, state: &mut BridgeLfState, out: &mut [f32]) -> bool {
        if !state.is_active() {
            return false;
        }
        let mut s1 = state.s1;
        let mut s2 = state.s2;
        let mut peak = 0.0f64;
        for y_out in out.iter_mut() {
            let y = s1;
            s1 = -self.a1 * y + s2;
            s2 = -self.a2 * y;
            peak = peak.max(y.abs());
            *y_out = y as f32;
        }
        if peak < RADIATION_DRAIN_FLOOR && s1.abs().max(s2.abs()) < RADIATION_DRAIN_FLOOR {
            state.reset();
        } else {
            state.s1 = s1;
            state.s2 = s2;
        }
        peak > 0.0
    }
}

/// Transposed direct-form II state for one radiated speaking-string stream.
#[derive(Clone, Copy, Debug, Default)]
struct BridgeLfState {
    s1: f64,
    s2: f64,
}

impl BridgeLfState {
    #[inline]
    fn is_active(&self) -> bool {
        self.s1 != 0.0 || self.s2 != 0.0
    }

    #[inline]
    fn reset(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }
}

pub struct Voice {
    key: u8,
    index: usize,
    pan: f32,
    /// Where the two polarizations are placed when the preset spreads them.
    /// Both equal `pan` when it does not.
    pan_vertical: f32,
    pan_horizontal: f32,
    /// True when the polarizations are placed apart and have to be rendered
    /// apart. Decided at construction: the audio path only reads it.
    spread: bool,
    string: PianoString,
    /// The key's duplex and aliquot segments. Empty for every key of a preset
    /// that has no `notes.duplex` table, and then never touched.
    duplex: DuplexBank,
    duplex_out: [f32; BLOCK],
    /// The hammer's force pulse, as the segments receive it. Held here rather
    /// than on the stack so that a preset with no segments pays nothing for it:
    /// it is only ever cleared and written on a block where a struck key
    /// actually has segments.
    duplex_burst: [f32; BLOCK],
    /// Passive one-way bass longitudinal modes (`<= A3`, `PHYSICS.md` §1).
    /// Empty above A3 or when `voicing.longitudinal_gain == 0`.
    longitudinal: LongitudinalBank,
    longitudinal_out: [f32; BLOCK],
    hammer: Hammer,
    held: bool,
    /// The two things that hold the damper up, each at its own pace: the key,
    /// and the sustain pedal or the sostenuto rail. The damper rides whichever
    /// is higher, `damper_current` (0 clear of the string, 1 seated on it).
    key_lever: Lever,
    pedal_lever: Lever,
    damper_current: f32,
    /// How fast the key lets its lever down, per block.
    key_step: f32,
    /// How fast whatever let the damper down last did, which is how fast the
    /// felt's limit retires after it.
    felt_step: f32,
    /// The string's own swing by a slow peak follower, held at what it was when
    /// the damper started to arrive for as long as the damper is arriving. The
    /// felt's limiting threshold is a fraction of this, which is what makes the
    /// interaction interval end by itself as the note dies away.
    felt_reference: f32,
    /// Where the felt stood at the *end* of the block this voice rendered last,
    /// as the limiter sees it: 0 clear of the string, 1 seated on it. The
    /// limiter's threshold starts every block from here and walks to where the
    /// damper has moved to, so the waveshaper is continuous across the block
    /// boundary instead of stepping at it.
    felt_engage: f32,
    /// How far the damper's encounter with the string has got. A strike, or the
    /// damper leaving the string again, starts the cycle over.
    felt_phase: FeltPhase,
    /// Latched on a sounding `note_on` and consumed on the next live string
    /// block so the attack block always bypasses stale felt engagement and
    /// refreshes `felt_reference` — even if a shallow damper lift completed in
    /// the same block or a same-block `note_off` immediately re-targeted the
    /// damper downward.
    strike_pending: bool,
    /// This key's *action* noise — the key-off thump and the damper lift. One
    /// burst: the key can only be in one place at a time, and a second event
    /// arriving while the first still rings retriggers it rather than layering.
    noise: Burst,
    noise_out: [f32; BLOCK],
    key_off_noise: EventModel,
    /// What the last blow leaves of the key-off's level ([`noise::key_off_blow`]).
    key_off_blow: f32,
    damper_lift_noise: EventModel,
    /// The hammer's own noise, on its own burst.
    ///
    /// Deliberately not the burst above. The action's events are alternatives —
    /// a key is falling or its damper is lifting, never both — but a strike and
    /// a release are not: a staccato is a note-off 80 ms after a note-on, and
    /// sharing one burst would have the key-off cut the attack noise of the note
    /// it belongs to. They mix rather than replace, at the same pan, into the
    /// same block.
    strike_noise: Burst,
    strike_noise_model: EventModel,
    /// Horizontal polarization's own block, used only while `spread`.
    horizontal_out: [f32; BLOCK],
    /// The strings' own side (`DECISIONS.md` 548), used only while
    /// `string_side`.
    side_out: [f32; BLOCK],
    /// The horizontal plane's side while `spread`: each plane's side is placed
    /// where that plane's sum is, so the two keep their side-to-mid ratio.
    side_h_out: [f32; BLOCK],
    /// The group reads a side of its own: `[voicing.mics.unison_field]` on a key
    /// of two or three strings. False is the voice it always was.
    string_side: bool,
    /// This voice's output during the block the resonance bus was summed from.
    previous_out: [f32; BLOCK],
    previous_silent: bool,
    /// Opt-in key-dependent sub-fundamental bridge-radiation high-pass filter
    /// applied only to the speaking-string copies sent to [`Soundboard`],
    /// keeping mechanical bridge force (felt, longitudinal, duplex, resonance)
    /// untouched. `None` on legacy presets, presets without the flag, and all
    /// bass keys (`A0..=C3`).
    rad_coeffs: Option<BridgeLfCoeffs>,
    rad_vertical: BridgeLfState,
    rad_horizontal: BridgeLfState,
    rad_side_v: BridgeLfState,
    rad_side_h: BridgeLfState,
    rad_buf: [f32; BLOCK],
}

impl Voice {
    /// `calibration` carries what a velocity-90 strike of this key measures at
    /// the output, which is what the `[noise]` levels are quoted against
    /// (`calibrate.rs`). A [`MechanismCalibration::silent`] one builds a voice
    /// whose action makes no sound at all — which is what the calibration's own
    /// scratch voices are.
    pub fn new(
        key: u8,
        preset: &Preset,
        shapes: &NoiseShapes,
        calibration: &MechanismCalibration,
    ) -> Self {
        Self::new_with_rad_hpf(key, preset, shapes, calibration, true)
    }

    /// Internal constructor allowing [`MechanismCalibration`] to measure an
    /// unfiltered boundary anchor without cloning [`Preset`].
    pub(crate) fn new_with_rad_hpf(
        key: u8,
        preset: &Preset,
        shapes: &NoiseShapes,
        calibration: &MechanismCalibration,
        allow_rad_hpf: bool,
    ) -> Self {
        let hammer = Hammer::new(preset.hammer_params(key));
        let pan = pan_for_key(key);
        // The slow horizontal polarization goes to one side of the key's pan
        // position and the fast vertical one to the other, so the note's
        // balance travels from the second towards the first as it decays. Which
        // side is which alternates with the key, or the spread would tilt the
        // whole instrument: every voice would put its aftersound on the same
        // side of itself and the sum of 88 of them is a lateral bias.
        let spread = preset.pan_spread(key) * if key % 2 == 0 { 1.0 } else { -1.0 };
        let rad_hpf = allow_rad_hpf
            && preset
                .soundboard
                .open_plate
                .is_some_and(|op| op.sub_fundamental_hpf);
        let rad_coeffs = if rad_hpf {
            BridgeLfCoeffs::from_key(key, preset.string_params(key).f0)
        } else {
            None
        };
        let mut voice = Voice {
            key,
            index: key_index(key).expect("voice key must be within A0..C8"),
            pan,
            pan_vertical: pan - spread,
            pan_horizontal: pan + spread,
            spread: spread != 0.0,
            string: PianoString::new(
                preset.string_params(key),
                &preset.voicing,
                preset.partial_shaping(key),
            ),
            duplex: DuplexBank::new(
                preset.duplex_modes(key),
                crate::string::bridge_excitation_scale_per_hz(
                    &preset.string_params(key),
                    &preset.voicing,
                ),
            ),
            duplex_out: [0.0; BLOCK],
            duplex_burst: [0.0; BLOCK],
            longitudinal: LongitudinalBank::new(key, preset.voicing.longitudinal_gain),
            longitudinal_out: [0.0; BLOCK],
            hammer,
            held: false,
            key_lever: Lever::at(1.0),
            pedal_lever: Lever::at(1.0),
            damper_current: 1.0,
            key_step: NOMINAL_STEP,
            felt_step: NOMINAL_STEP,
            felt_reference: 0.0,
            felt_engage: 0.0,
            felt_phase: FeltPhase::Resting,
            strike_pending: false,
            noise: Burst::new(),
            noise_out: [0.0; BLOCK],
            key_off_blow: 1.0,
            key_off_noise: EventModel::new(
                &preset.noise.key_off,
                shapes.key_off,
                key,
                noise::NOMINAL_KEY_DRIVE,
                calibration.key_off(key),
            ),
            damper_lift_noise: EventModel::new(
                &preset.noise.damper_lift,
                shapes.damper_lift,
                key,
                noise::NOMINAL_KEY_DRIVE,
                calibration.damper_lift(key),
            ),
            strike_noise: Burst::new(),
            strike_noise_model: EventModel::from_levels(
                &preset.noise.strike.level_db,
                preset.noise.strike.velocity_db,
                shapes.strike,
                key,
                noise::NOMINAL_STRIKE_DRIVE,
                calibration.strike(key),
            ),
            horizontal_out: [0.0; BLOCK],
            side_out: [0.0; BLOCK],
            side_h_out: [0.0; BLOCK],
            string_side: false,
            previous_out: [0.0; BLOCK],
            previous_silent: true,
            rad_coeffs,
            rad_vertical: BridgeLfState::default(),
            rad_horizontal: BridgeLfState::default(),
            rad_side_v: BridgeLfState::default(),
            rad_side_h: BridgeLfState::default(),
            rad_buf: [0.0; BLOCK],
        };
        voice.string_side = voice.string.has_side();
        // Idle keys below G6 rest with their dampers down, already settled.
        voice.snap_dampers(&PedalState::new());
        voice
    }

    pub fn key(&self) -> u8 {
        self.key
    }

    pub fn index(&self) -> usize {
        self.index
    }

    pub fn pan(&self) -> f32 {
        self.pan
    }

    /// Stereo positions of the vertical and horizontal polarizations. Equal to
    /// [`Voice::pan`] unless the preset spreads them.
    pub fn polarization_pans(&self) -> (f32, f32) {
        (self.pan_vertical, self.pan_horizontal)
    }

    pub fn is_held(&self) -> bool {
        self.held
    }

    /// How far the key's damper is off its string: 0 seated, 1 clear of it.
    pub fn damper_lift(&self) -> f32 {
        1.0 - self.damper_current
    }

    /// A voice makes no sound when nothing is ringing, no hammer pulse is in
    /// flight, and its undamped segments have gone quiet too — nor the
    /// strings' own side, which can outlast their sum (`DECISIONS.md` 590),
    /// nor any residual radiation-filter tail.
    pub fn is_idle(&self) -> bool {
        self.strings_idle()
            && self.duplex.is_idle()
            && self.longitudinal.is_idle()
            && !self.side_tail()
            && !self.rad_tail_active()
    }

    /// True if any opt-in bridge-radiation filter stream still holds state to drain.
    fn rad_tail_active(&self) -> bool {
        self.rad_coeffs.is_some()
            && (self.rad_vertical.is_active()
                || self.rad_horizontal.is_active()
                || self.rad_side_v.is_active()
                || self.rad_side_h.is_active())
    }

    /// The strings' own side is still sounding after their sum has gone
    /// under the floor.
    fn side_tail(&self) -> bool {
        self.string_side && self.string.has_side_tail()
    }

    /// The strings' own half of [`Voice::is_idle`].
    ///
    /// Kept apart because the segments are never damped and the strings are:
    /// a duplex bank that is still ringing must not drag the note's eighty
    /// partials through another second of blocks with it.
    fn strings_idle(&self) -> bool {
        !self.hammer.is_active() && self.string.is_idle()
    }

    pub fn string(&self) -> &PianoString {
        &self.string
    }

    /// The key's undamped segments, for tests and reporting.
    pub fn duplex(&self) -> &DuplexBank {
        &self.duplex
    }

    /// A key press hard enough to reach escapement: the damper lifts, the
    /// hammer is thrown, and the hammer's own noise sounds with it.
    ///
    /// No lift noise here, though the damper does lift: the felt leaving the
    /// string under a hammer blow is inaudible — which is why no sample library
    /// records one — and a broadband burst on every note-on that nobody can
    /// hear is something every later measurement of a render would have to fit
    /// around. It is modelled where it is the whole sound: [`Voice::key_down`].
    ///
    /// The **strike** noise is the opposite case: it is inaudible only as a
    /// separate event, because it arrives inside the attack of the note it
    /// belongs to, and that is exactly what the measurements say is missing —
    /// the engine's attacks read +5.2 dB more tonal than the recordings'
    /// (`renders/realism/REALISM.md`) and its 30 ms residual 11–13 dB more
    /// tonal at every key (`renders/timbre-ladder/ANALYSIS.md` §8.3). It is
    /// triggered here, in the same block as the hammer pulse, so that the burst
    /// and the blow start on the same sample.
    ///
    /// There is one hammer, so a note-on that arrives before the string has had
    /// the whole of a blow at least as hard — in the same block, or in the few
    /// milliseconds of contact after it — throws nothing.
    pub fn note_on(&mut self, vel: u16, pedals: &PedalState, frame: u64) {
        self.press(pedals);
        if self.hammer.params().hammer_velocity(vel) <= self.hammer.contact_speed() {
            return;
        }
        self.hammer.set_una_corda(pedals.una_corda());
        // Both halves of the strike vector's direction, in one pass over the
        // key's modes: which strings the hammer reaches, and how hard it is
        // travelling. The second is the only way velocity enters the linear
        // string model at all (`docs/history/FUNDAMENTALS.md` §7.5 step 3), and a preset
        // without a `[voicing.strike_direction]` ignores it.
        self.string.set_strike(pedals.una_corda(), vel);
        self.hammer.strike_midi(vel);
        self.key_off_blow = noise::key_off_blow(vel);
        self.strike_pending = self.hammer.is_active();
        self.longitudinal.notify_strike();
        // A re-strike into a burst that is still ringing keeps its filter state
        // and restarts the envelope — the same "louder continuation" a trill
        // gets from the action's own events, and the reason a repeated note
        // cannot click.
        self.strike_noise.trigger(
            &self.strike_noise_model,
            velocity_from_midi(vel).clamp(1.0, 127.0) / 127.0,
            noise::seed_of(self.key, frame ^ STRIKE_SEED_SALT),
        );
    }

    /// A key press that does not reach escapement, so the damper lifts and
    /// nothing is struck. The damper leaving the string is the only sound, and
    /// the key counts as held — which is what lets sostenuto capture a silently
    /// prepared note, the reason the gesture exists.
    pub fn key_down(&mut self, vel: u16, pedals: &PedalState, frame: u64) {
        // Read before the target moves: the felt only makes a noise if it was
        // on the string to begin with. A key pressed again while it is still
        // held, or pressed with the pedal already down, lifts nothing.
        let lifting = self.damper_target() > 0.0 && crate::pedal::has_damper(self.key);
        self.press(pedals);
        self.key_off_blow = 1.0;
        if lifting {
            self.noise.trigger(
                &self.damper_lift_noise,
                velocity_from_midi(vel) / 127.0,
                noise::seed_of(self.key, frame),
            );
        }
    }

    fn press(&mut self, pedals: &PedalState) {
        self.held = true;
        // The ramp a release velocity set belongs to that release. A key going
        // down takes its damper off the string at the nominal rate: the jack is
        // driving it, not the key's own weight. It takes it from where it is,
        // which with the pedal part-way down is not on the string.
        self.key_step = NOMINAL_STEP;
        self.key_lever.at = self.damper_current;
        self.update_dampers(pedals);
    }

    /// A key release at release velocity `vel`, which sets both how fast the
    /// damper falls and, with the blow before it, how loud the key-off thump is.
    pub fn note_off(&mut self, vel: u16, pedals: &PedalState, frame: u64) {
        self.held = false;
        self.key_step = damper_step(vel);
        self.update_dampers(pedals);
        // On every key, including the ones above the damper break: `rel76` is
        // C7, five semitones past it, and it is one of the loudest of the
        // measured releases. What stops at G6 is the damper, not the key.
        self.noise.trigger(
            &self.key_off_noise.scaled(self.key_off_blow),
            velocity_from_midi(vel) / 127.0,
            noise::seed_of(self.key, frame),
        );
    }

    /// A key release without key-off mechanism noise, respecting active
    /// sustain/sostenuto pedals (used by MIDI CC 123 All Notes Off).
    pub fn release_key(&mut self, pedals: &PedalState) {
        if !self.held {
            return;
        }
        self.held = false;
        self.key_step = NOMINAL_STEP;
        self.update_dampers(pedals);
    }

    /// Sends the two levers where the key and the pedals now hold them. Cheap;
    /// call it on every pedal or key change.
    pub fn update_dampers(&mut self, pedals: &PedalState) {
        self.key_lever.to = if self.held { 0.0 } else { 1.0 };
        self.pedal_lever.to = pedals.damper_amount(self.index, false);
    }

    /// Where the damper comes to rest if nothing else moves.
    fn damper_target(&self) -> f32 {
        self.key_lever.to.min(self.pedal_lever.to)
    }

    /// Moves both levers one block on, and the damper with them.
    fn advance_damper(&mut self) {
        self.key_lever.advance(self.key_step);
        self.pedal_lever.advance(NOMINAL_STEP);
        self.damper_current = self.key_lever.at.min(self.pedal_lever.at);
    }

    /// Snaps the damper immediately to the current pedal state without felt
    /// engagement transient (used when silently restoring held pedals onto a
    /// freshly reset or replaced engine).
    pub fn snap_dampers(&mut self, pedals: &PedalState) {
        self.key_lever = Lever::at(if self.held { 0.0 } else { 1.0 });
        self.pedal_lever = Lever::at(pedals.damper_amount(self.index, false));
        self.damper_current = self.damper_target();
        self.felt_reference = 0.0;
        self.felt_engage = 0.0;
        self.felt_phase = FeltPhase::Resting;
        self.string.snap_damper(self.damper_current);
    }

    /// Renders one block into `out` (overwritten) and accumulates it into
    /// `board` at this voice's stereo position, reading the sympathetic
    /// resonance bus and leaving `out` ready to be fed back into it.
    ///
    /// `out` is the voice's mono sum whether or not the polarizations are
    /// panned apart: the resonance bus is one mono signal and the halo must not
    /// depend on the stereo image. What the spread changes is only how the
    /// voice reaches the board — one `add_voice` at the key's pan, or two, one
    /// per polarization.
    ///
    /// The key's duplex segments join that mono sum, so they reach the board
    /// and the bus with the note; they are rendered whether or not the strings
    /// are, since nothing damps them.
    ///
    /// Returns false when the voice had nothing at all to render, in which case
    /// `out` was not touched — the caller must not feed it to the bus. The
    /// board may still have been added to: a key released long after its note
    /// died makes its mechanism noise from exactly that state, and the noise
    /// never travels through `out`. A voice that is silent still has to run its
    /// strings whenever its dampers are off them and the bus carries something
    /// — that is the whole mechanism of sympathetic resonance, and skipping it
    /// would mean a piano whose undamped strings never answer the ones being
    /// played.
    pub fn process(&mut self, out: &mut [f32], bus: &ResonanceBus, board: &mut Soundboard) -> bool {
        debug_assert_eq!(out.len(), BLOCK);
        // The strings run while they are ringing, while a hammer is in flight,
        // and whenever the bus can reach them.
        let strings_idle = self.strings_idle();
        if strings_idle {
            // The last blow is over in every sense: what the bus wakes these
            // strings with next is not to depend on it.
            self.string.set_strike(false, u16::from(NOMINAL_STRIKE_VELOCITY));
        }
        let strings_live = !strings_idle || (bus.is_active() && self.damper_target() < 1.0);
        let damper = if strings_live {
            Some(self.transition_damper())
        } else {
            self.advance_idle_damper();
            None
        };
        // The segments have no damper at all, so the damper does not appear
        // here: they run while they still hold something, and whenever anything
        // can drive them — this key's own strings, or the bus with another
        // key's note on it. A key with no segments never takes this path at
        // all, which is what keeps a preset without them exactly the instrument
        // it was.
        let duplex_live = !self.duplex.is_empty()
            && (strings_live || bus.is_active() || !self.duplex.is_idle());
        let long_live = !self.longitudinal.is_empty() && !self.longitudinal.is_idle();
        let side_tail_live = !strings_live && self.side_tail();
        if side_tail_live {
            self.render_side_tail(board);
        }
        if !strings_live && self.rad_coeffs.is_some() {
            self.drain_rad_tails(board, !side_tail_live);
        }
        if !strings_live && !duplex_live && !long_live {
            // A key released long after its note died still thumps, and a
            // silently prepared key still lifts its damper audibly. Neither
            // wakes the strings: the noise reaches the board directly, so a
            // voice with nothing but a burst running costs a block of filtering
            // and no resonators. A voice with no burst either does not execute
            // any of this — that is what keeps 88 idle voices bit-exact silent.
            self.add_noise(board);
            if !self.previous_silent {
                self.previous_out.fill(0.0);
                self.previous_silent = true;
            }
            return false;
        }
        out.fill(0.0);

        // Whether the hammer's own force pulse was handed to the segments this
        // block. It is the broadband knock that crosses the bridge and launches
        // them (`DECISIONS.md` 481) — the *same* pulse the strings get, read a
        // second time rather than regenerated, since `Hammer::add_pulse` does
        // not move the cursor for exactly this reason — so what the segments
        // hear is the knock the note was made of, contact taper and all. A key
        // with no segments never fills the buffer, and a preset with no
        // `notes.duplex` table never touches any of this.
        let mut struck = false;

        if strings_live && self.hammer.is_active() {
            if duplex_live {
                self.duplex_burst.fill(0.0);
                self.hammer.add_pulse(&mut self.duplex_burst, 0, 1.0);
                struck = true;
            }
            // One common, unskewed, unit-share pulse. The per-string shares
            // and the small timing skew — the hammer is not perfectly square
            // to the strings — are inside the modes' complex gains, which is
            // the whole point of the eigen construction: `N` input buffers
            // collapse into `2N` complex scalars. Under una corda the hammer
            // misses one string of the group, which is the strike vector's
            // *direction* changing, and `PianoString::set_una_corda` swaps
            // the gain table the note-on selected.
            self.hammer.add_pulse(self.string.excitation_mut(), 0, 1.0);
            // The pulse is one string's share; the body takes the whole blow.
            if let Some(blow) = board.blow_mut() {
                self.hammer.add_pulse(blow, 0, self.hammer.params().strings);
            }
            self.hammer.advance(BLOCK);
        }

        // One drive buffer, read by the strings and by the segments both: there
        // is one bus path through the bridge admittance and this is it. The
        // strings take it scaled by how far their damper is off them; the
        // segments take all of it, always, because nothing dampens them.
        let mut drive = [0.0f32; BLOCK];
        let strings_driven = damper.is_some_and(|d| d.new_pos < 1.0);
        let duplex_driven = duplex_live && bus.is_active();
        if strings_driven || duplex_driven {
            bus.drive(self.index, &self.previous_out, &mut drive);
        }

        if let Some(damper) = damper {
            // Undamped strings pick up the rest of the instrument.
            if strings_driven {
                let gain = 1.0 - damper.new_pos;
                self.string.add_excitation_all(&drive, gain);
            }

            let felt = damper.felt;

            if self.string_side {
                self.side_out.fill(0.0);
            }
            if self.spread {
                self.horizontal_out.fill(0.0);
                if self.string_side {
                    self.side_h_out.fill(0.0);
                    self.string.process_split_side(
                        out,
                        &mut self.horizontal_out,
                        &mut self.side_out,
                        &mut self.side_h_out,
                    );
                } else {
                    self.string.process_split(out, &mut self.horizontal_out);
                }
                // The felt is one piece of cloth on one string: it sees the
                // whole of it, both planes at once, so the limiter is computed
                // from the sum and applied to the two halves as a common gain.
                self.felt_limit_split(out, felt);
                if let Some(coeffs) = self.rad_coeffs {
                    coeffs.process_block(&mut self.rad_vertical, out, &mut self.rad_buf);
                    board.add_voice(&self.rad_buf, self.pan_vertical);
                    coeffs.process_block(
                        &mut self.rad_horizontal,
                        &self.horizontal_out,
                        &mut self.rad_buf,
                    );
                    board.add_voice(&self.rad_buf, self.pan_horizontal);
                    if self.string_side {
                        coeffs.process_block(
                            &mut self.rad_side_v,
                            &self.side_out,
                            &mut self.rad_buf,
                        );
                        board.add_side(&self.rad_buf, self.pan_vertical);
                        coeffs.process_block(
                            &mut self.rad_side_h,
                            &self.side_h_out,
                            &mut self.rad_buf,
                        );
                        board.add_side(&self.rad_buf, self.pan_horizontal);
                    }
                } else {
                    board.add_voice(out, self.pan_vertical);
                    board.add_voice(&self.horizontal_out, self.pan_horizontal);
                    if self.string_side {
                        board.add_side(&self.side_out, self.pan_vertical);
                        board.add_side(&self.side_h_out, self.pan_horizontal);
                    }
                }
                // ... and the mono sum, for the resonance bus and the next
                // block's coupling, is the two of them back together.
                for (o, &h) in out.iter_mut().zip(&self.horizontal_out) {
                    *o += h;
                }
            } else if self.string_side {
                self.string.process_side(out, &mut self.side_out);
                self.felt_limit_side(out, felt);
                if let Some(coeffs) = self.rad_coeffs {
                    coeffs.process_block(&mut self.rad_vertical, out, &mut self.rad_buf);
                    board.add_voice(&self.rad_buf, self.pan);
                    coeffs.process_block(&mut self.rad_side_v, &self.side_out, &mut self.rad_buf);
                    board.add_side(&self.rad_buf, self.pan);
                } else {
                    board.add_voice(out, self.pan);
                    board.add_side(&self.side_out, self.pan);
                }
            } else {
                self.string.process(out);
                self.felt_limit(out, felt);
                if let Some(coeffs) = self.rad_coeffs {
                    coeffs.process_block(&mut self.rad_vertical, out, &mut self.rad_buf);
                    board.add_voice(&self.rad_buf, self.pan);
                } else {
                    board.add_voice(out, self.pan);
                }
            }
        }

        if long_live {
            // One-way transverse->longitudinal coupling (`PHYSICS.md` §1):
            // driven by the transverse bridge force `out` and routed directly
            // to the soundboard (never back into the strings or resonance bus).
            self.longitudinal_out.fill(0.0);
            self.longitudinal.process_add(out, &mut self.longitudinal_out);
            board.add_voice(&self.longitudinal_out, self.pan);
        }

        if duplex_live {
            // Driven by the bridge force the key has just produced — `out`, the
            // whole mono sum, felt limiter and all — and by the bus. The
            // segments are read before they are added, so nothing here is a
            // path from a segment straight back into itself.
            self.duplex_out.fill(0.0);
            self.duplex.add(
                out,
                duplex_driven.then_some(&drive[..]),
                struck.then_some(&self.duplex_burst[..]),
                &mut self.duplex_out,
            );
            // They radiate from the key's own end of the bridge, and they are
            // one signal: the polarization spread is a property of the speaking
            // length's two planes and the segments have no part in it.
            board.add_voice(&self.duplex_out, self.pan);
            for (o, &d) in out.iter_mut().zip(&self.duplex_out) {
                *o += d;
            }
        }

        self.add_noise(board);
        self.previous_out.copy_from_slice(out);
        self.previous_silent = false;
        true
    }

    /// The strings' own side after their sum has gone (`DECISIONS.md` 590).
    ///
    /// A mode can read up to `|h|` times more into the side than into the
    /// sum, so the side can still be over the floor when the sum — which is
    /// what decides whether the strings are live — is under it. Only the
    /// chunks still running for their side move, and only the side reaches
    /// the board; everything else the voice does is what it does for strings
    /// that are not live — no damper step, no felt, no bus, nothing in `out`,
    /// no other state touched — so the voice's own output, and the mono, are
    /// what they are without the field, in this block and every later one.
    fn render_side_tail(&mut self, board: &mut Soundboard) {
        self.side_out.fill(0.0);
        if self.spread {
            self.side_h_out.fill(0.0);
            self.string
                .process_side_tail(&mut self.side_out, Some(&mut self.side_h_out));
            if let Some(coeffs) = self.rad_coeffs {
                coeffs.process_block(&mut self.rad_side_v, &self.side_out, &mut self.rad_buf);
                board.add_side(&self.rad_buf, self.pan_vertical);
                coeffs.process_block(&mut self.rad_side_h, &self.side_h_out, &mut self.rad_buf);
                board.add_side(&self.rad_buf, self.pan_horizontal);
            } else {
                board.add_side(&self.side_out, self.pan_vertical);
                board.add_side(&self.side_h_out, self.pan_horizontal);
            }
        } else {
            self.string.process_side_tail(&mut self.side_out, None);
            if let Some(coeffs) = self.rad_coeffs {
                coeffs.process_block(&mut self.rad_side_v, &self.side_out, &mut self.rad_buf);
                board.add_side(&self.rad_buf, self.pan);
            } else {
                board.add_side(&self.side_out, self.pan);
            }
        }
    }

    /// Drains any remaining state in the opt-in bridge-radiation filters after
    /// the strings go idle so the voice retires smoothly to exact zero.
    fn drain_rad_tails(&mut self, board: &mut Soundboard, drain_side: bool) {
        let Some(coeffs) = self.rad_coeffs else {
            return;
        };
        let pan_v = if self.spread { self.pan_vertical } else { self.pan };
        if coeffs.drain_block(&mut self.rad_vertical, &mut self.rad_buf) {
            board.add_voice(&self.rad_buf, pan_v);
        }
        if self.spread && coeffs.drain_block(&mut self.rad_horizontal, &mut self.rad_buf) {
            board.add_voice(&self.rad_buf, self.pan_horizontal);
        }
        if drain_side && self.string_side {
            if coeffs.drain_block(&mut self.rad_side_v, &mut self.rad_buf) {
                board.add_side(&self.rad_buf, pan_v);
            }
            if self.spread && coeffs.drain_block(&mut self.rad_side_h, &mut self.rad_buf) {
                board.add_side(&self.rad_buf, self.pan_horizontal);
            }
        }
    }

    /// Renders this key's mechanism noise, if any is running, straight onto the
    /// board at the key's own pan.
    ///
    /// Deliberately not into `out`: `out` is what the resonance bus reads, and
    /// a key-off thump is a structure-borne sound that reaches the ear through
    /// the keybed and the board rather than a force that drives the other
    /// strings. Fontana et al. showed listeners can tell *which key* was played
    /// from the mechanical noise alone, which is why it is panned per note
    /// rather than centred (`PHYSICS.md` §5).
    fn add_noise(&mut self, board: &mut Soundboard) {
        if !self.noise.is_active() && !self.strike_noise.is_active() {
            return;
        }
        // One buffer and one `add_voice` for both bursts: they are the same
        // key's mechanism and they radiate from the same place.
        self.noise_out.fill(0.0);
        self.noise.add(&mut self.noise_out);
        self.strike_noise.add(&mut self.noise_out);
        board.add_voice(&self.noise_out, self.pan);
    }

    /// Applies the partly-engaged damper's soft limit to `mono` in place.
    ///
    /// Touches nothing — and costs one block peak — when the damper is fully
    /// off or fully on the string, which is every voice on the instrument
    /// except the handful being half-pedalled or released at that instant.
    ///
    /// The limit is on the string's force on the bridge, which is what the
    /// board radiates *and* what the sympathetic bus carries to the rest of the
    /// instrument, so the felt's correction does reach everything downstream of
    /// the string. It is deliberately not injected back into the string's own
    /// excitation: converting a force at the damper's position into a modal
    /// drive needs the string's admittance rather than a constant, and at the
    /// magnitudes involved — a tenth of a signal that is already deep into a
    /// damped decay — a constant-gain injection is 40 dB below anything
    /// audible. See `DECISIONS.md`.
    fn felt_limit(&mut self, mono: &mut [f32], felt: FeltTravel) {
        let peak = mono.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let Some(felt) = self.felt_ramp(felt, peak) else {
            return;
        };
        let mut threshold = felt.start;
        for x in mono.iter_mut() {
            *x = soft_limit(*x, threshold);
            threshold *= felt.step;
        }
    }

    /// [`Voice::felt_limit`] for a group that reads its own side: the limit is
    /// computed from the mono sum, as always, and the gain it applies to each
    /// sample is applied to the side as well, so the damper moves the note's
    /// level and never its image.
    fn felt_limit_side(&mut self, mono: &mut [f32], felt: FeltTravel) {
        let peak = mono.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let Some(felt) = self.felt_ramp(felt, peak) else {
            return;
        };
        let mut threshold = felt.start;
        for (x, s) in mono.iter_mut().zip(self.side_out.iter_mut()) {
            let y = soft_limit(*x, threshold);
            threshold *= felt.step;
            let scale = if y == *x { 1.0 } else { y / *x };
            *x = y;
            *s *= scale;
        }
    }

    /// The same limit computed from the two polarizations' sum and applied to
    /// both of them, for the voices whose polarizations are panned apart.
    fn felt_limit_split(&mut self, vertical: &mut [f32], felt: FeltTravel) {
        let peak = vertical
            .iter()
            .zip(&self.horizontal_out)
            .fold(0.0f32, |m, (&v, &h)| m.max((v + h).abs()));
        let Some(felt) = self.felt_ramp(felt, peak) else {
            return;
        };
        let mut threshold = felt.start;
        let side = self.string_side;
        for (i, (v, h)) in vertical
            .iter_mut()
            .zip(&mut self.horizontal_out)
            .enumerate()
        {
            let x = *v + *h;
            let y = soft_limit(x, threshold);
            threshold *= felt.step;
            // A common mid-derived gain, so the note's stereo image is not
            // moved by the damper: whenever `|x| <= threshold` (including mid
            // zero crossings where polarizations cancel), `soft_limit` returns
            // `x` unchanged and `scale` is `1.0` without dividing by `x`. The
            // strings' own side, when the group reads one, takes the same gain
            // for the same reason.
            let scale = if y == x { 1.0 } else { y / x };
            *v *= scale;
            *h *= scale;
            if side {
                self.side_out[i] *= scale;
                self.side_h_out[i] *= scale;
            }
        }
    }

    /// Where the felt travels during the block about to be rendered: how deep the
    /// limiter bites at its first sample and at its last. Advances
    /// [`Voice::felt_engage`], so it is called exactly once per rendered block,
    /// after the damper has moved.
    ///
    /// Five properties, each of which is the answer to something measured:
    ///
    /// * **It is a ramp, not a value.** The damper moves once per block and the
    ///   threshold is exponential in its position, so a per-block threshold
    ///   steps by 13.3 dB at every boundary of a nominal release — audible as a
    ///   click at −18 to -23 dB under the phrase's own peak on every note-off
    ///   of every preset, the defect this shape exists to remove. The walk is
    ///   geometric because the position enters through `powf`: one `powf` for
    ///   the ratio, then a multiply per sample.
    /// * **It retires at a seated damper instead of stopping there.** The felt
    ///   is deepest into the string exactly when the damper lands, so switching
    ///   the limiter off at that moment put a single-sample jump from
    ///   `soft_limit(x, 0.01 · reference)` back to `x` — the largest of the four
    ///   steps. Holding it there instead is worse than the click: an absolute
    ///   limit anchored to the pre-release level clamps the whole tail to 2 % of
    ///   it, which measured out as a release that no longer answers the release
    ///   *velocity* at all (−80.8 / −81.0 / −81.6 dB at MIDI 1 / 64 / 127, where
    ///   the acceptance test wants 2 dB between the first two). What ends is the
    ///   *interaction*, and it ends over the damper's own ramp: engagement walks
    ///   back to zero at `felt_step` per block, so the note is free again
    ///   after the damper has been down for as long as it took to land, and
    ///   every sample in between is on a continuous curve. A note that has
    ///   already decayed under the limit leaves it earlier and for free, through
    ///   the peak test in [`Voice::felt_ramp`] — `PHYSICS.md` §6's third interval.
    /// * **It deepens at a rate and not at a position.** The threshold is
    ///   exponential in the engagement and the engagement used to be the
    ///   damper's position outright, so a nominal release drove it through the
    ///   whole 40 dB of [`FELT_CLEARANCE`] in 10 ms and [`soft_limit`] became a
    ///   hard clipper — see [`FELT_DEEPEN_S`] for the measurement and what it
    ///   is inverted on. The engagement now *chases* the damper's position at
    ///   [`FELT_DEEPEN_STEP`] per block, which is the only thing here that
    ///   distinguishes a felt held against a string from a felt that has just
    ///   arrived at one, and it is the distinction `PHYSICS.md` §6 makes.
    /// * **It still tests the damper's direction.** The engine starts the
    ///   damper's lift and the hammer's blow at the same instant, while the
    ///   real action lifts the damper early in the key's travel and has it
    ///   clear before the hammer arrives. Limiting a *leaving* damper spends
    ///   the first ~10 ms of every re-strike — the whole attack transient —
    ///   clamped against a threshold left over from the previous note, which
    ///   measured 27–68 dB of choke on the first two blocks of a fortissimo C4
    ///   re-strike and made the attack depend on how loud the note before it
    ///   was. Lehtonen's measurement is of a damper *arriving*
    ///   (`DECISIONS.md` 116); nothing in it describes one leaving under a
    ///   hammer blow. A gesture that lifts a damper *during its own descent*
    ///   therefore still releases the limit in one step rather than a ramp —
    ///   the one discontinuity left on this path, and the one the alternative
    ///   is worse than (`DECISIONS.md` 218).
    /// * **It lets go of a damper that comes to rest part-way, too.** The seated
    ///   damper's argument holds wherever the damper stops: held at the depth of
    ///   its position, the limit clamped every note released over a pedal that
    ///   was not quite up to one level for as long as the note lasted — 23 dB
    ///   under the same release with no pedal at all. The depth goes to
    ///   [`FELT_REST`]'s instead, at the seated damper's own rate, and the same
    ///   holds for a damper that follows a slowly moving pedal.
    fn advance_felt(
        &mut self,
        old_pos: f32,
        new_pos: f32,
        key_led: bool,
        strike_edge: bool,
    ) -> FeltTravel {
        let target = self.damper_target();
        if strike_edge {
            // Sounding strike fast-clear: the real action lifts the damper
            // before the hammer arrives, so a freshly struck attack block is
            // never limited against a stale pre-strike `felt_reference`. A
            // damper that is on the string all the same arrives after it.
            self.felt_phase = if target > 0.0 {
                FeltPhase::Arriving
            } else {
                FeltPhase::Resting
            };
            self.felt_engage = 0.0;
            return FeltTravel { from: 0.0, to: 0.0, held: false };
        }
        let from = self.felt_engage;
        let retreat = old_pos - new_pos;
        // What the felt keeps of its depth where the damper is now: nothing on
        // the seat, nothing clear of the string.
        let rest = FELT_REST * new_pos * (1.0 - new_pos);
        if retreat > 0.0 {
            self.felt_phase = FeltPhase::Resting;
        } else if new_pos != target || (key_led && retreat < 0.0) {
            // Still falling, or let down by its key; a damper that keeps up with
            // a slow pedal is not arriving anywhere.
            self.felt_phase = FeltPhase::Arriving;
            self.felt_step = if key_led { self.key_step } else { NOMINAL_STEP };
        }
        let held = self.felt_phase != FeltPhase::Resting;
        self.felt_engage = if retreat > 0.0 {
            // Damper retreating (pedal pressing down / lifting dampers, or
            // finishing a post-strike lift): never deepen the felt, and release
            // engagement continuously by the damper's travel rather than
            // snapping straight to zero when the target exceeds one block step.
            from + (rest - from).clamp(-retreat, 0.0)
        } else if self.felt_phase == FeltPhase::Arriving {
            // The felt chases the damper at `FELT_DEEPEN_STEP` per block, up to
            // and including the block it lands in.
            if new_pos == target {
                self.felt_phase = FeltPhase::Settling;
            }
            new_pos.min(from + FELT_DEEPEN_STEP)
        } else {
            // On its target, and the interaction is over: the depth goes to what
            // the felt keeps there, down at the damper's own ramp rate so
            // release velocity controls the tail.
            let left = rest - from;
            if (-self.felt_step..=FELT_DEEPEN_STEP).contains(&left) {
                self.felt_phase = FeltPhase::Resting;
                self.felt_step = NOMINAL_STEP;
                rest
            } else {
                from + left.clamp(-self.felt_step, FELT_DEEPEN_STEP)
            }
        };
        FeltTravel { from, to: self.felt_engage, held }
    }

    /// Advances scalar damper travel while the strings are idle, keeping idle
    /// cost O(1) (no modal pole updates until the strings wake) so a pedal
    /// held down during silence has already lifted the damper before the first
    /// strike or sympathetic excitation arrives.
    fn advance_idle_damper(&mut self) {
        self.advance_damper();
        // Nothing is ringing, so there is nothing to limit nor to remember.
        self.felt_engage = 0.0;
        self.felt_reference = 0.0;
        self.felt_phase = FeltPhase::Resting;
        if self.strike_pending {
            self.strike_pending = false;
        }
    }

    /// Unified per-block damper travel and felt-limiter transition.
    ///
    /// Computes `old_pos`, `new_pos`, `strike_edge`, and `felt` together once
    /// per live string block:
    /// - If the damper travelled while the strings were idle, snaps the silent
    ///   resonators' poles straight to `old_pos` so the wake-up block begins
    ///   at the true physical damper position.
    /// - Steps the two levers and updates string damping when the damper moves.
    /// - Uses `strike_edge` (`strike_pending`) as the explicit fast-clear
    ///   event for a sounding hammer strike, and gives ordinary CC64 retreat
    ///   (`new_pos < old_pos`) a continuous felt release instead of snapping
    ///   `felt_engage` to zero at the one-block-step threshold.
    fn transition_damper(&mut self) -> DamperTransition {
        let old_pos = self.damper_current;
        if self.string.damper() != old_pos {
            self.string.snap_damper(old_pos);
        }
        let key_led = self.key_lever.at < self.pedal_lever.at;
        self.advance_damper();
        let new_pos = self.damper_current;
        if new_pos != old_pos {
            self.string.set_damper(new_pos);
        }
        let strike_edge = std::mem::take(&mut self.strike_pending);
        let felt = self.advance_felt(old_pos, new_pos, key_led, strike_edge);
        DamperTransition {
            old_pos,
            new_pos,
            strike_edge,
            felt,
        }
    }

    /// This block's limiter threshold, given the block's own unlimited `peak` —
    /// or `None` when the felt cannot reach it.
    ///
    /// Also the follower that remembers how loud the string is. It holds from
    /// the moment the felt arrives until its limit has settled, which is what
    /// "the level the note had when the damper arrived" means.
    /// Everywhere else it follows, and it reads the string *before* the limit:
    /// off its own output it would chase the threshold down and squeeze a note
    /// that had fallen clear of the felt. Under a damper at rest it has to
    /// follow — a level remembered from the note-off, or from the first faint
    /// answer of a string another key set ringing, is a ceiling the string then
    /// stands against for as long as the pedal does (`DECISIONS.md` 610).
    fn felt_ramp(&mut self, felt: FeltTravel, peak: f32) -> Option<FeltRamp> {
        const RELEASE: f32 = 1.0 - BLOCK as f32 / (FELT_FOLLOWER_S * SAMPLE_RATE);
        let before = self.felt_reference;
        let clear = (felt.from <= 0.0 && felt.to <= 0.0) || before <= 0.0;
        if clear || !felt.held {
            self.felt_reference = peak.max(before * RELEASE);
        }
        if clear {
            return None;
        }
        let start = before * FELT_CLEARANCE.powf(felt.from);
        let end = self.felt_reference * FELT_CLEARANCE.powf(felt.to);
        if peak <= start.min(end) {
            return None;
        }
        let mut step = FELT_CLEARANCE.powf((felt.to - felt.from) / (BLOCK - 1) as f32);
        if !felt.held {
            step *= (self.felt_reference / before).powf(1.0 / (BLOCK - 1) as f32);
        }
        Some(FeltRamp { start, step })
    }

    /// Immediate silence while preserving the current pedal state's damper
    /// position (used by MIDI CC 120 All Sound Off).
    pub fn silence(&mut self, pedals: &PedalState) {
        self.held = false;
        self.hammer.reset();
        self.string.reset();
        // The one thing that stops a segment. `AllOff` / `AllSoundOff` is a
        // panic button, not a gesture: no key and no pedal reaches this.
        self.duplex.reset();
        self.duplex_out.fill(0.0);
        self.duplex_burst.fill(0.0);
        self.longitudinal.reset();
        self.longitudinal_out.fill(0.0);
        self.noise.reset();
        self.strike_noise.reset();
        self.noise_out.fill(0.0);
        self.horizontal_out.fill(0.0);
        self.previous_out.fill(0.0);
        self.previous_silent = true;
        self.rad_vertical.reset();
        self.rad_horizontal.reset();
        self.rad_side_v.reset();
        self.rad_side_h.reset();
        self.rad_buf.fill(0.0);
        self.strike_pending = false;
        self.key_step = NOMINAL_STEP;
        self.felt_step = NOMINAL_STEP;
        self.snap_dampers(pedals);
    }

    /// Immediate silence with all dampers restored to rest, used by `AllOff`.
    pub fn reset(&mut self) {
        self.silence(&PedalState::new());
    }
}

/// One block's damper travel and felt-limiter transition.
#[derive(Clone, Copy)]
struct DamperTransition {
    #[allow(dead_code)]
    old_pos: f32,
    new_pos: f32,
    #[allow(dead_code)]
    strike_edge: bool,
    felt: FeltTravel,
}

/// How deep the felt bites at the two ends of one block, in the units of
/// [`Voice::felt_engage`].
#[derive(Clone, Copy)]
struct FeltTravel {
    from: f32,
    to: f32,
    /// The limit stands against the level the note had when the damper came,
    /// not against the one it has now.
    held: bool,
}

/// How far a damper's encounter with a string has got.
#[derive(Clone, Copy, PartialEq)]
enum FeltPhase {
    /// Falling onto the string, up to and including the block it lands in.
    Arriving,
    /// Landed: the depth it arrived with goes to what the felt keeps there.
    Settling,
    /// At that depth, following a pedal, or off the string.
    Resting,
}

/// One of the things that hold a damper up: where it holds it, and where it is
/// taking it, on the damper's own scale.
#[derive(Clone, Copy)]
struct Lever {
    at: f32,
    to: f32,
}

impl Lever {
    fn at(position: f32) -> Lever {
        Lever { at: position, to: position }
    }

    fn advance(&mut self, step: f32) {
        self.at += (self.to - self.at).clamp(-step, step);
    }
}

/// The ramp of a nominal release, of a key going down and of the pedal, as a
/// fraction of the whole way per block.
const NOMINAL_STEP: f32 = BLOCK as f32 / (DAMPER_RAMP_SECONDS * SAMPLE_RATE);

/// Damper ramp rate, as a fraction of the way to the target per block, for a
/// release at MIDI velocity `vel`. Geometric around [`DAMPER_RAMP_SECONDS`] at
/// the nominal velocity, so the ramp the engine has always used is exactly what
/// a source with no release velocity still gets.
fn damper_step(vel: u16) -> f32 {
    let exponent = (DEFAULT_RELEASE_VELOCITY as f32 - velocity_from_midi(vel))
        / (127 - DEFAULT_RELEASE_VELOCITY) as f32;
    let seconds = DAMPER_RAMP_SECONDS * DAMPER_RAMP_RANGE.powf(exponent);
    BLOCK as f32 / (seconds * SAMPLE_RATE)
}

/// One block of the felt limiter's threshold: where it starts and the factor
/// that walks it from sample to sample.
#[derive(Clone, Copy)]
struct FeltRamp {
    /// Threshold at the block's first sample.
    start: f32,
    /// Multiplied into the threshold after every sample.
    step: f32,
}

/// Soft limiter: transparent below `threshold`, tanh-compressed above it, and
/// continuous in value and slope where they meet. The compression is what puts
/// harmonics of the string's own partials into the sound — the buzz of a half
/// pedal — rather than merely making it quieter.
fn soft_limit(x: f32, threshold: f32) -> f32 {
    let a = x.abs();
    if a <= threshold {
        x
    } else {
        x.signum() * threshold * (1.0 + ((a - threshold) / threshold).tanh())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset::{DuplexMode, MAX_DUPLEX_GAIN_DB};
    use crate::types::{key_index, NUM_KEYS};

    fn voice(key: u8) -> Voice {
        voice_from(key, &Preset::default())
    }

    fn voice_from(key: u8, preset: &Preset) -> Voice {
        let shapes = NoiseShapes::new(&preset.noise);
        let calibration = MechanismCalibration::new(preset, &shapes);
        Voice::new(key, preset, &shapes, &calibration)
    }

    fn bus() -> ResonanceBus {
        ResonanceBus::new(Preset::default().voicing.resonance_coupling)
    }

    /// A board to render into. The tests below read the voice's own mono block,
    /// not the board, except where they say otherwise.
    fn board() -> Soundboard {
        Soundboard::new(&Preset::default().soundboard)
    }

    fn rms(v: &[f32]) -> f32 {
        (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt()
    }

    /// Renders `blocks` blocks and returns the RMS of the last one.
    fn render(voice: &mut Voice, blocks: usize) -> f32 {
        let bus = bus();
        let mut board = board();
        let mut out = [0.0f32; BLOCK];
        for _ in 0..blocks {
            if !voice.process(&mut out, &bus, &mut board) {
                out.fill(0.0);
            }
        }
        rms(&out)
    }

    #[test]
    fn a_fresh_voice_is_idle_and_silent() {
        let mut v = voice(60);
        assert!(v.is_idle());
        assert_eq!(render(&mut v, 10), 0.0);
    }

    #[test]
    fn note_on_makes_sound_and_note_off_stops_it() {
        let pedals = PedalState::new();
        let mut v = voice(60);
        v.note_on(90, &pedals, 0);
        let struck = render(&mut v, 200);
        assert!(struck > 0.0);
        v.note_off(DEFAULT_RELEASE_VELOCITY, &pedals, 0);
        // 0.5 s of damped decay must lose more than 40 dB.
        let after = render(
            &mut v,
            (0.5 * crate::types::SAMPLE_RATE / BLOCK as f32) as usize,
        );
        assert!(
            after < struck * 0.005,
            "after note-off {after} vs struck {struck}"
        );
    }

    #[test]
    fn harder_strikes_are_louder() {
        let pedals = PedalState::new();
        let mut soft = voice(60);
        let mut hard = voice(60);
        soft.note_on(40, &pedals, 0);
        hard.note_on(110, &pedals, 0);
        assert!(render(&mut hard, 100) > render(&mut soft, 100) * 2.0);
    }

    #[test]
    fn undamped_treble_keeps_ringing_after_release() {
        let pedals = PedalState::new();
        let mut v = voice(96); // C7, above the damper break
        v.note_on(100, &pedals, 0);
        render(&mut v, 50);
        v.note_off(DEFAULT_RELEASE_VELOCITY, &pedals, 0);
        assert!(render(&mut v, 10) > 0.0);
    }

    /// A silent string must still run when its dampers are up and the bus has
    /// something to give it — that is what sympathetic resonance is — and must
    /// be skipped otherwise, which is what keeps the 88 voices affordable.
    #[test]
    fn a_silent_voice_runs_only_when_the_bus_can_reach_it() {
        let mut pedals = PedalState::new();
        let mut v = voice(60);
        let mut board = board();
        let mut out = [0.0f32; BLOCK];

        let mut quiet = bus();
        quiet.begin_block();
        assert!(!quiet.is_active());
        assert!(!v.process(&mut out, &quiet, &mut board));

        let mut loud = bus();
        loud.contribute(&[0.01; BLOCK]);
        loud.begin_block();
        assert!(loud.is_active());
        // Dampers still down: the bus cannot reach the string.
        assert!(!v.process(&mut out, &loud, &mut board));

        pedals.set_sustain(1.0);
        v.update_dampers(&pedals);
        assert!(v.process(&mut out, &loud, &mut board));
        assert!(out.iter().any(|&x| x != 0.0), "no sympathetic response");
    }

    /// Where the two polarizations sit, and that the default puts them in the
    /// same place — which is what keeps the shipped instrument's render the
    /// single-buffer one it has always been.
    #[test]
    fn the_pan_spread_places_the_polarizations_either_side_of_the_key() {
        for key in [21u8, 60, 61, 108] {
            let (v, h) = voice(key).polarization_pans();
            assert_eq!((v, h), (pan_for_key(key), pan_for_key(key)));
        }

        let mut preset = Preset::default();
        preset.voicing.polarization_pan_spread = 0.4;
        assert!(preset.validate().is_ok());
        for key in [21u8, 60, 61, 108] {
            let v = voice_from(key, &preset);
            let (pan_v, pan_h) = v.polarization_pans();
            let sign = if key % 2 == 0 { 1.0 } else { -1.0 };
            assert_eq!(pan_v, v.pan() - 0.4 * sign);
            assert_eq!(pan_h, v.pan() + 0.4 * sign);
            // Nothing lands off the stage: `MAX_PAN + MAX_PAN_SPREAD` is 1.
            assert!(pan_v.abs() <= 1.0 && pan_h.abs() <= 1.0);
        }
        // The spread alternates, so the instrument as a whole is not pulled to
        // one side: neighbouring keys put their aftersound on opposite sides.
        let (a, _) = voice_from(60, &preset).polarization_pans();
        let (b, _) = voice_from(61, &preset).polarization_pans();
        assert!(a < voice_from(60, &preset).pan() && b > voice_from(61, &preset).pan());
    }

    /// A per-key table overrides the global scalar key by key, and a preset
    /// without one is the compass the scalar describes. The measurement behind
    /// it: at the global ceiling the engine's drift is 0.24 dB at A0 and
    /// 8.67 dB at C5 against the recordings' 1.24 and 5.33
    /// (`docs/history/TUNING_REPORT.md` §5), so one number cannot fit both ends.
    #[test]
    fn a_per_key_spread_overrides_the_global_one_key_by_key() {
        let mut preset = Preset::default();
        preset.voicing.polarization_pan_spread = 0.4;
        preset.notes.pan_spread = (0..NUM_KEYS).map(|i| 0.01 * (i % 8) as f32).collect();
        assert!(preset.validate().is_ok());
        for key in [21u8, 60, 61, 108] {
            let v = voice_from(key, &preset);
            let want = preset.notes.pan_spread[usize::from(key - 21)]
                * if key % 2 == 0 { 1.0 } else { -1.0 };
            let (pan_v, pan_h) = v.polarization_pans();
            assert_eq!(pan_v, v.pan() - want);
            assert_eq!(pan_h, v.pan() + want);
        }
        // A key the table gives zero is mono again even though the global
        // scalar is at its ceiling — the table is an override, not an offset.
        let zeroed = voice_from(21, &preset);
        assert_eq!(zeroed.polarization_pans(), (zeroed.pan(), zeroed.pan()));
    }

    /// The spread must not reach the sympathetic bus: the halo is one mono
    /// signal and a note's stereo image cannot be allowed to change what the
    /// rest of the instrument picks up from it.
    #[test]
    fn the_pan_spread_leaves_the_voices_mono_sum_alone() {
        let mut spread = Preset::default();
        spread.voicing.polarization_pan_spread = 0.4;
        let pedals = PedalState::new();
        let bus = bus();
        let mut plain = voice(60);
        let mut split = voice_from(60, &spread);
        plain.note_on(100, &pedals, 0);
        split.note_on(100, &pedals, 0);

        let (mut a, mut b) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let mut peak = 0.0f32;
        let mut worst = 0.0f32;
        for _ in 0..200 {
            assert!(plain.process(&mut a, &bus, &mut board()));
            assert!(split.process(&mut b, &bus, &mut board()));
            for i in 0..BLOCK {
                peak = peak.max(a[i].abs());
                worst = worst.max((a[i] - b[i]).abs());
            }
        }
        assert!(peak > 0.0);
        // The two paths add the same numbers in a different order, so this is a
        // rounding bound and not a bit-exactness one — and it is stated against
        // the note's own peak rather than against a running maximum, because the
        // group's modes cancel into small samples early in the attack.
        assert!(
            worst <= 1e-6 * peak,
            "the spread voice's mono sum differs by {worst:e} on a peak of {peak:e}"
        );
    }

    /// A voice with nothing to render must write nothing at all — the noise
    /// path added a second reason for a voice to be alive, and an idle key
    /// still has to cost exactly zero samples.
    #[test]
    fn an_idle_voice_writes_no_samples_at_all() {
        let mut v = voice(60);
        let mut board = board();
        let mut out = [7.0f32; BLOCK];
        assert!(!v.process(&mut out, &bus(), &mut board));
        assert!(out.iter().all(|&x| x == 7.0), "an idle voice touched its block");
        let (mut l, mut r) = ([1.0f32; BLOCK], [1.0f32; BLOCK]);
        board.begin_block();
        assert!(!v.process(&mut out, &bus(), &mut board));
        board.process(&mut l, &mut r);
        assert!(
            l.iter().chain(r.iter()).all(|&x| x == 0.0),
            "an idle voice put something on the board"
        );
    }

    /// ... and a key released long after its note has died still thumps, which
    /// is the case that forced the noise onto the idle path in the first place.
    #[test]
    fn a_note_off_sounds_even_when_the_string_is_long_since_silent() {
        let pedals = PedalState::new();
        let mut v = voice(60);
        assert!(v.is_idle());
        v.note_off(64, &pedals, 0);
        let mut board = board();
        let mut out = [0.0f32; BLOCK];
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        board.begin_block();
        // Still idle — no string is ringing — but it is not silent.
        assert!(!v.process(&mut out, &bus(), &mut board));
        board.process(&mut l, &mut r);
        assert!(
            l.iter().chain(r.iter()).any(|&x| x != 0.0),
            "the note-off made no sound"
        );
        assert!(
            out.iter().all(|&x| x == 0.0),
            "the thump reached the resonance bus; it must go to the board only"
        );
    }

    /// A press below escapement lifts the damper and strikes nothing. The
    /// damper leaving the string is the whole sound of the gesture.
    #[test]
    fn a_silent_press_lifts_the_damper_without_striking() {
        let pedals = PedalState::new();
        let mut v = voice(60);
        v.key_down(crate::types::ESCAPEMENT_VELOCITY, &pedals, 0);
        assert!(v.is_held());
        assert!(v.is_idle(), "a silent press threw the hammer");
        let mut lifted = board();
        let mut out = [0.0f32; BLOCK];
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        lifted.begin_block();
        v.process(&mut out, &bus(), &mut lifted);
        lifted.process(&mut l, &mut r);
        assert!(
            l.iter().chain(r.iter()).any(|&x| x != 0.0),
            "the damper lifted in silence"
        );
        assert_eq!(v.string().energy(), 0.0, "the string was struck");

        // A key above the damper break has no damper to lift, so it makes no
        // sound at all.
        let mut top = voice(96);
        top.key_down(crate::types::ESCAPEMENT_VELOCITY, &pedals, 0);
        let mut empty = board();
        empty.begin_block();
        top.process(&mut out, &bus(), &mut empty);
        empty.process(&mut l, &mut r);
        assert!(l.iter().chain(r.iter()).all(|&x| x == 0.0));
    }

    /// The damper ramp is the release velocity's, and the nominal velocity
    /// leaves it exactly where it has always been.
    #[test]
    fn release_velocity_sets_how_fast_the_damper_falls() {
        let nominal = damper_step(DEFAULT_RELEASE_VELOCITY);
        assert!(
            (nominal - BLOCK as f32 / (DAMPER_RAMP_SECONDS * SAMPLE_RATE)).abs() < 1e-6,
            "the nominal release moved off the ramp the engine has always used"
        );
        assert!(damper_step(1) < nominal, "a slow release did not slow the damper");
        assert!(damper_step(127) > nominal, "a fast release did not hurry it");
        // The span is the constant, both ways round the nominal.
        assert!((damper_step(127) / nominal - DAMPER_RAMP_RANGE).abs() < 0.05);
        assert!((nominal / damper_step(1) - DAMPER_RAMP_RANGE).abs() < 0.05);
    }

    // ------------------------------------------------- the duplex segments

    /// The key the segment tests use. C6 and not something above the damper
    /// break, because the whole question is what survives a damper landing.
    const DUPLEX_KEY: u8 = 84;

    /// Where this key's segments sit: an aliquot on the third partial, as a
    /// well-scaled rear duplex is, and a second segment a quarter of a semitone
    /// off the fifth, as Öberg & Askenfelt's scatter puts it.
    ///
    /// The placement matters more than it looks. A segment is a resonator with
    /// a bandwidth under two hertz, and the bridge force one string puts out is
    /// a sum of its own partials, so a segment that sits *between* them is
    /// driven only by the attack transient and answers 30–40 dB lower. That is
    /// what an aliquot is *for*, and it is why the two frequencies here are
    /// taken from the note's own series rather than written as round numbers.
    fn duplex_hz() -> [f32; 2] {
        let p = Preset::default().string_params(DUPLEX_KEY);
        [
            p.partial_freq(3),
            p.partial_freq(5) * 2.0f32.powf(25.0 / 1200.0),
        ]
    }

    fn duplex_preset(gain_db: f32) -> Preset {
        let mut preset = Preset::default();
        preset.notes.duplex = vec![Vec::new(); NUM_KEYS];
        preset.notes.duplex[key_index(DUPLEX_KEY).unwrap()] = duplex_hz()
            .iter()
            .map(|&hz| DuplexMode {
                hz,
                gain_db,
                t60_s: 1.5,
            })
            .collect();
        preset
            .validate()
            .expect("a two-segment treble key is a legal preset");
        preset
    }

    /// The Öberg & Askenfelt signature: play a treble key staccato and the
    /// segments go on sounding after the damper has stopped the speaking
    /// length. Nothing damps them, so the note does not end when the key does.
    #[test]
    fn a_struck_treble_keys_duplex_rings_on_after_a_staccato_release() {
        let pedals = PedalState::new();
        // Plays the gesture and returns the note's own peak and what is still
        // sounding half a second after the key came up — by which time this
        // key's damper, whose release T60 is about a tenth of a second, has
        // long since finished with the speaking length.
        let staccato = |preset: &Preset| {
            let mut v = voice_from(DUPLEX_KEY, preset);
            let bus = bus();
            let mut board = board();
            let mut out = [0.0f32; BLOCK];
            v.note_on(110, &pedals, 0);
            let mut struck = 0.0f32;
            for _ in 0..20 {
                // ~50 ms: a staccato.
                if !v.process(&mut out, &bus, &mut board) {
                    out.fill(0.0);
                }
                struck = struck.max(out.iter().fold(0.0f32, |m, &x| m.max(x.abs())));
            }
            v.note_off(100, &pedals, 0);
            for _ in 0..(0.5 * SAMPLE_RATE / BLOCK as f32) as usize {
                if !v.process(&mut out, &bus, &mut board) {
                    out.fill(0.0);
                }
            }
            (struck, rms(&out), v)
        };
        let (_, plain, _) = staccato(&Preset::default());
        let (struck, voiced, v) = staccato(&duplex_preset(MAX_DUPLEX_GAIN_DB));
        assert!(
            voiced > plain * 30.0,
            "after a staccato release the segments left {voiced:e} against the \
             damped string's {plain:e}"
        );
        // ... and it is the segments that are left, not a string the damper
        // failed to stop.
        assert!(v.string.is_idle(), "the damper did not stop the string");
        assert!(!v.duplex.is_idle(), "the segments were damped with the string");
        assert!(!v.is_idle(), "a voice with ringing segments called itself idle");

        // The level, stated rather than merely ordered. `docs/history/TUNING_REPORT.md` §5
        // measures the release resonances at -31 dB (C3) and -39 dB (C5)
        // relative to a strike of the same key, ringing 1-2 s. An aliquot at
        // the top of the schema's range measures -61 dB here, which is an RMS
        // against a peak (about 9 dB of the difference) half a second into the
        // segments' own 1.5 s decay (another 20): a band, not a number, because
        // what this pins is that the model reaches the right neighbourhood from
        // one string's bridge force alone.
        let level = crate::types::amp_to_db(voiced / struck);
        assert!(
            (-70.0..-40.0).contains(&level),
            "the segments are {level:.1} dB under the note that drove them"
        );
    }

    /// Neither of the two pedals that are *not* dampers may touch them: una
    /// corda moves the hammer sideways and sostenuto catches damper levers, and
    /// a duplex segment has no damper lever to catch.
    #[test]
    fn una_corda_and_sostenuto_do_not_damp_the_segments() {
        let preset = duplex_preset(MAX_DUPLEX_GAIN_DB);
        let mut plain = PedalState::new();
        let mut both = PedalState::new();
        both.set_una_corda(true);
        both.set_sostenuto(true, &[false; NUM_KEYS]);

        let ring = |pedals: &PedalState| {
            let mut v = voice_from(DUPLEX_KEY, &preset);
            v.note_on(110, pedals, 0);
            render(&mut v, 20);
            v.note_off(100, pedals, 0);
            render(&mut v, (0.5 * SAMPLE_RATE / BLOCK as f32) as usize);
            v.duplex.is_idle()
        };
        assert!(!ring(&plain), "the segments never rang");
        assert!(!ring(&both), "una corda or sostenuto damped the segments");
        plain.set_sustain(0.0);
    }

    /// ... and `AllOff` does, because it is a panic button and not a gesture.
    #[test]
    fn all_off_stops_the_segments() {
        let pedals = PedalState::new();
        let mut v = voice_from(DUPLEX_KEY, &duplex_preset(MAX_DUPLEX_GAIN_DB));
        v.note_on(110, &pedals, 0);
        render(&mut v, 20);
        assert!(!v.duplex.is_idle());
        v.reset();
        assert!(v.duplex.is_idle(), "AllOff left the segments ringing");
        assert!(v.is_idle());
        assert_eq!(render(&mut v, 4), 0.0);
    }

    /// The cost of never being damped, paid where it belongs. A voice whose
    /// segments are still ringing must not drag the note's eighty partials
    /// through the block with them — and a voice whose segments have gone quiet
    /// must be back to writing no samples at all, which is what keeps 88
    /// undamped banks affordable.
    #[test]
    fn ringing_segments_do_not_keep_the_strings_awake_and_go_quiet_by_themselves() {
        let pedals = PedalState::new();
        let mut v = voice_from(DUPLEX_KEY, &duplex_preset(MAX_DUPLEX_GAIN_DB));
        v.note_on(110, &pedals, 0);
        render(&mut v, 20);
        v.note_off(100, &pedals, 0);
        render(&mut v, (0.5 * SAMPLE_RATE / BLOCK as f32) as usize);
        assert!(!v.is_idle() && v.strings_idle(), "the strings should be asleep");

        // Four T60s of nothing at all: the only thing that can stop a segment
        // is its own decay, and it has to actually get there.
        let quiet = bus();
        let mut board = board();
        let mut out = [0.0f32; BLOCK];
        for _ in 0..(6.0 * SAMPLE_RATE / BLOCK as f32) as usize {
            v.process(&mut out, &quiet, &mut board);
        }
        assert!(v.is_idle(), "the segments never decayed to silence");
        // ... and the voice is back on the branch that touches nothing.
        let mut untouched = [7.0f32; BLOCK];
        assert!(!v.process(&mut untouched, &quiet, &mut board));
        assert!(
            untouched.iter().all(|&x| x == 7.0),
            "an idle voice with silent segments wrote samples"
        );
    }

    /// An instrument that is not being played is silent whether or not its keys
    /// have segments: the same bit-exact silence, from the same branch.
    #[test]
    fn an_idle_voice_with_silent_segments_renders_nothing_at_all() {
        let mut v = voice_from(DUPLEX_KEY, &duplex_preset(MAX_DUPLEX_GAIN_DB));
        assert!(v.is_idle());
        let mut board = board();
        let mut out = [7.0f32; BLOCK];
        assert!(!v.process(&mut out, &bus(), &mut board));
        assert!(out.iter().all(|&x| x == 7.0));
        let (mut l, mut r) = ([1.0f32; BLOCK], [1.0f32; BLOCK]);
        board.begin_block();
        assert!(!v.process(&mut out, &bus(), &mut board));
        board.process(&mut l, &mut r);
        assert!(l.iter().chain(r.iter()).all(|&x| x == 0.0));
    }

    /// The segments answer the *bus* — another key's note — with the key's own
    /// string damped and silent. This is most of what the feature is for, and
    /// it is the path that must not become a second bus: the drive is the one
    /// `ResonanceBus::drive` produces, admittance and all.
    #[test]
    fn a_damped_keys_segments_still_answer_the_bus() {
        let preset = duplex_preset(0.0);
        let mut v = voice_from(DUPLEX_KEY, &preset);
        assert_eq!(v.string.damper(), 1.0, "the key should rest damped");

        // A bus carrying one of the segments' own frequencies and nothing else.
        let mut loud = ResonanceBus::from_preset(&preset);
        let mut board = board();
        let mut out = [0.0f32; BLOCK];
        let mut n = 0usize;
        for _ in 0..40 {
            let mut tone = [0.0f32; BLOCK];
            for x in tone.iter_mut() {
                *x = 0.05 * (std::f32::consts::TAU * duplex_hz()[0] * n as f32 / SAMPLE_RATE).sin();
                n += 1;
            }
            loud.contribute(&tone);
            loud.begin_block();
            assert!(v.process(&mut out, &loud, &mut board), "the voice slept");
        }
        assert!(!v.duplex.is_idle(), "the segments did not answer the bus");
        assert!(v.string.is_idle(), "the damped string answered too");
        assert!(
            out.iter().any(|&x| x != 0.0),
            "the answer never reached the voice's output"
        );
    }

    // ------------------------------------------------- the strike's noise

    /// The same preset with the hammer's noise at `db` relative to a strike.
    /// Everything else — including the burst's colour, so the calibration's own
    /// board measurement is unchanged — is held fixed, which is what lets the
    /// two renders below be subtracted.
    fn strike_noise_preset(db: f32) -> Preset {
        let mut preset = Preset::default();
        preset.noise.strike.centroid_hz = 1_500.0;
        preset.noise.strike.bandwidth_hz = 6_000.0;
        preset.noise.strike.decay_s = 0.06;
        preset.noise.strike.level_db = vec![crate::preset::NoiseAnchor { key: 21, db }];
        preset.validate().expect("a voiced strike is a legal preset");
        preset
    }

    /// Renders `blocks` blocks of one key's note-on through the board, and
    /// returns the stereo pair.
    fn render_note(
        preset: &Preset,
        key: u8,
        vel: u16,
        blocks: usize,
        frame: u64,
    ) -> (Vec<f32>, Vec<f32>) {
        let shapes = NoiseShapes::new(&preset.noise);
        let calibration = MechanismCalibration::new(preset, &shapes);
        let mut voice = Voice::new(key, preset, &shapes, &calibration);
        let mut board = Soundboard::new(&preset.soundboard);
        let bus = ResonanceBus::new(0.0);
        voice.note_on(vel, &PedalState::new(), frame);
        let (mut left, mut right) = (Vec::new(), Vec::new());
        let mut out = [0.0f32; BLOCK];
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        for _ in 0..blocks {
            board.begin_block();
            voice.process(&mut out, &bus, &mut board);
            board.process(&mut l, &mut r);
            left.extend_from_slice(&l);
            right.extend_from_slice(&r);
        }
        (left, right)
    }

    /// The hammer's noise plays at the note-on, in the same block as the blow,
    /// at the level the preset asks for — and a preset that asks for silence
    /// gets silence rather than a very quiet thump.
    ///
    /// Measured by subtraction: the two presets differ in nothing but
    /// `[noise.strike].level_db`, so the strings render bit for bit alike and
    /// the difference between the two outputs *is* the burst. Its peak against
    /// the strike's own peak is the number the file states, which is the same
    /// convention the other four events are quoted in
    /// (`docs/history/TUNING_REPORT.md` §5, `calibrate.rs`).
    #[test]
    fn a_note_on_sounds_the_hammers_noise_at_the_level_the_preset_asks_for() {
        const WANT_DB: f32 = -20.0;
        const KEY: u8 = 60;
        let blocks = (0.3 * SAMPLE_RATE / BLOCK as f32) as usize;
        let (quiet_l, quiet_r) = render_note(&strike_noise_preset(-200.0), KEY, 90, blocks, 0);

        let magnitude_peak = |l: &[f32], r: &[f32]| {
            l.iter()
                .zip(r)
                .fold(0.0f32, |m, (&a, &b)| m.max((a * a + b * b).sqrt()))
        };
        let difference = |a: &[f32], b: &[f32]| -> Vec<f32> {
            a.iter().zip(b).map(|(x, y)| x - y).collect()
        };
        let strike_peak = magnitude_peak(&quiet_l, &quiet_r);
        assert!(strike_peak > 0.0, "the note made no sound");

        // Averaged over sixteen blows, and averaged in *amplitude*, which is
        // the statistic `calibrate.rs` places the level with. The peak of one
        // realization of a filtered noise burst is itself a random number that
        // scatters by 5-7 dB (`DECISIONS.md` 114), so no single event lands on
        // the table and none should: no two blows of a real hammer are
        // identical. What the level fixes is where many of them land.
        let voiced = strike_noise_preset(WANT_DB);
        let mut total = 0.0f32;
        let draws = 16u64;
        let mut loud = (Vec::new(), Vec::new());
        for draw in 0..draws {
            loud = render_note(&voiced, KEY, 90, blocks, draw * 4096);
            total += magnitude_peak(
                &difference(&loud.0, &quiet_l),
                &difference(&loud.1, &quiet_r),
            );
        }
        let measured = crate::types::amp_to_db(total / draws as f32 / strike_peak);
        println!("the hammer's noise renders {measured:.2} dB under the strike");
        assert!(
            (measured - WANT_DB).abs() < 3.0,
            "the hammer's noise rendered {measured:.1} dB under the strike, \
             expected {WANT_DB}"
        );

        // It arrives *with* the blow, not after it: the first block already
        // carries it.
        let first = difference(&loud.0[..BLOCK], &quiet_l[..BLOCK]);
        assert!(
            first.iter().any(|&x| x != 0.0),
            "the strike noise did not start in the hammer's own block"

        );
    }

    /// A −200 dB strike is bit-exact silence, and the burst is never even
    /// started — which is what makes `presets/default.toml` the instrument it
    /// has always been.
    #[test]
    fn a_silent_strike_leaves_the_note_bit_for_bit_what_it_was() {
        let pedals = PedalState::new();
        let mut v = voice(60);
        v.note_on(100, &pedals, 0);
        assert!(
            !v.strike_noise.is_active(),
            "the default preset started a strike burst"
        );
        let blocks = (0.3 * SAMPLE_RATE / BLOCK as f32) as usize;
        let (a_l, a_r) = render_note(&Preset::default(), 60, 90, blocks, 0);
        let (b_l, b_r) = render_note(&strike_noise_preset(-200.0), 60, 90, blocks, 0);
        assert_eq!(a_l, b_l, "a silenced strike changed the left channel");
        assert_eq!(a_r, b_r, "a silenced strike changed the right channel");
    }

    /// A re-strike into a burst that is still ringing retriggers it, and a
    /// key-off in between does not take it away: the two bursts are separate
    /// because a staccato is a release 80 ms into an attack.
    #[test]
    fn a_restrike_retriggers_the_strike_noise_and_a_release_does_not_cut_it() {
        let pedals = PedalState::new();
        let preset = strike_noise_preset(-20.0);
        let mut v = voice_from(60, &preset);
        v.note_on(90, &pedals, 0);
        assert!(v.strike_noise.is_active());
        render(&mut v, 2);

        // A note-off starts the action's own burst and leaves the hammer's
        // alone.
        v.note_off(64, &pedals, 1024);
        assert!(v.noise.is_active(), "the release made no sound");
        assert!(
            v.strike_noise.is_active(),
            "the release cut the attack noise of the note it belongs to"
        );

        // ... and a re-strike restarts the envelope rather than layering a
        // second burst.
        render(&mut v, 40);
        let before = v.strike_noise.is_active();
        v.note_on(110, &pedals, 8192);
        assert!(v.strike_noise.is_active());
        assert!(before || v.strike_noise.is_active());
    }

    #[test]
    fn restrike_does_not_reset_the_ringing_string() {
        let pedals = PedalState::new();
        let mut v = voice(60);
        v.note_on(100, &pedals, 0);
        render(&mut v, 100);
        let before = v.string().energy();
        v.note_on(1, &pedals, 0);
        assert!(v.string().energy() >= before * 0.5);
    }
    /// The strings' own side outlives their sum by up to `|h|` (`DECISIONS.md`
    /// 590), and the voice renders it to the floor: on the shipped preset, a
    /// released note's voice keeps adding its side to the board for blocks
    /// after its strings' sum has gone idle — and through all of it the voice's
    /// own output, which is the mono and the bus, is to the bit the same voice
    /// without the field's.
    #[test]
    fn the_strings_side_is_rendered_to_its_own_floor_and_the_sum_is_untouched() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../presets/salamander-c5.toml");
        let fielded = Preset::load(&path).expect("the shipped preset loads");
        let mut plain = fielded.clone();
        plain.voicing.mics.as_mut().expect("a pair").unison_field = None;
        let pedals = PedalState::new();
        let bus = bus();
        let (mut tail_blocks, mut tail_moved) = (0, 0);
        for key in [48u8, 60, 72] {
            let mut a = voice_from(key, &fielded);
            let mut b = voice_from(key, &plain);
            let board = |p: &Preset| Soundboard::with_mics(&p.soundboard, p.voicing.mics.as_ref());
            let (mut board_a, mut board_b) = (board(&fielded), board(&plain));
            a.note_on(100, &pedals, 0);
            b.note_on(100, &pedals, 0);
            let mut ended = false;
            for block in 0..20_000 {
                if block == 100 {
                    a.note_off(DEFAULT_RELEASE_VELOCITY, &pedals, 0);
                    b.note_off(DEFAULT_RELEASE_VELOCITY, &pedals, 0);
                }
                // A tail block is read on two fresh boards, so that what
                // differs between them is this block's side and no history.
                let tail = a.strings_idle() && a.side_tail();
                let (mut fresh_a, mut fresh_b);
                let (board_a, board_b) = if tail {
                    fresh_a = board(&fielded);
                    fresh_b = board(&plain);
                    (&mut fresh_a, &mut fresh_b)
                } else {
                    (&mut board_a, &mut board_b)
                };
                board_a.begin_block();
                board_b.begin_block();
                // Not zero, so that a voice that writes `out` when it says it
                // is not live is seen to.
                let (mut out_a, mut out_b) = ([0.25f32; BLOCK], [0.25f32; BLOCK]);
                let live_a = a.process(&mut out_a, &bus, board_a);
                let live_b = b.process(&mut out_b, &bus, board_b);
                assert_eq!(live_a, live_b, "key {key} block {block}");
                assert_eq!(
                    out_a, out_b,
                    "key {key} block {block}: the side moved the sum"
                );
                let (mut la, mut ra) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
                let (mut lb, mut rb) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
                board_a.process(&mut la, &mut ra);
                board_b.process(&mut lb, &mut rb);
                if tail {
                    tail_blocks += 1;
                    // ... and while it is a tail, it is on the board — but
                    // for the block in which it is found under the floor.
                    let moved = (0..BLOCK).any(|i| (la[i] - ra[i]) != (lb[i] - rb[i]));
                    tail_moved += usize::from(moved);
                    assert!(
                        moved || !a.side_tail(),
                        "key {key} block {block}: a side tail that never reached the board"
                    );
                }
                if block > 100 && a.is_idle() {
                    assert!(b.is_idle(), "key {key}: the field's voice ended first");
                    ended = true;
                    break;
                }
            }
            assert!(ended, "key {key}: the note never ended");
        }
        assert!(tail_blocks > 0, "no key's side outlived its sum");
        assert!(
            tail_moved > 0,
            "{tail_blocks} tail blocks and none reached the board"
        );
    }

    /// Regression for the continuous-pedal bass-rattle / strike-choke bug:
    /// an undamped bass string (C#1) rings sympathetically under sustain pedal,
    /// then a shallow continuous CC64 dip (`99` or `125`, so `damper_current <=
    /// damper_step`) engages the felt limiter and freezes `felt_reference` at
    /// the tiny sympathetic level (~1e-5). Striking the key on the next block
    /// must bypass the stale felt limiter and refresh `felt_reference` rather
    /// than brick-wall clipping the attack block by ~75 dB and snapping to full
    /// scale at the next block boundary.
    #[test]
    fn a_bass_strike_after_sympathetic_ringing_and_shallow_cc64_dip_is_not_choked() {
        let preset = Preset::default();
        for cc64 in [99u8, 125u8] {
            let mut pedals = PedalState::new();
            pedals.set_sustain(1.0);
            let mut excited_bus = ResonanceBus::from_preset(&preset);
            let mut driver = voice_from(32, &preset); // G#1
            let mut target = voice_from(25, &preset); // C#1 (sympathetic)
            driver.update_dampers(&pedals);
            target.update_dampers(&pedals);
            driver.note_on(96, &pedals, 0);

            let mut board = board();
            let mut drv_out = [0.0f32; BLOCK];
            let mut tgt_out = [0.0f32; BLOCK];
            for _ in 0..80 {
                excited_bus.begin_block();
                if driver.process(&mut drv_out, &excited_bus, &mut board) {
                    excited_bus.contribute(&drv_out);
                }
                if target.process(&mut tgt_out, &excited_bus, &mut board) {
                    excited_bus.contribute(&tgt_out);
                }
            }
            assert!(
                target.felt_reference > 0.0 && target.felt_reference < 1.0e-3,
                "cc64={cc64}: expected small sympathetic felt_reference, got {:e}",
                target.felt_reference
            );

            // Shallow continuous pedal lift engages felt and freezes tiny `felt_reference`.
            pedals.set_sustain(f32::from(cc64) / 127.0);
            target.update_dampers(&pedals);
            excited_bus.begin_block();
            assert!(target.process(&mut tgt_out, &excited_bus, &mut board));
            assert!(
                target.felt_engage > 0.0,
                "cc64={cc64}: shallow pedal dip should engage felt"
            );
            let stale_ref = target.felt_reference;

            // Matched clean control: identical key and pre-strike damper position,
            // without stale felt engagement or frozen sympathetic `felt_reference`.
            let mut control = voice_from(25, &preset);
            let mut ctrl_pedals = PedalState::new();
            ctrl_pedals.set_sustain(f32::from(cc64) / 127.0);
            control.update_dampers(&ctrl_pedals);
            control.key_lever = target.key_lever;
            control.pedal_lever = target.pedal_lever;
            control.damper_current = target.damper_current;
            control.string.snap_damper(control.damper_current);
            let quiet = ResonanceBus::new(0.0);

            // Strike target on the next block.
            target.note_on(95, &pedals, 81 * BLOCK as u64);
            control.note_on(95, &ctrl_pedals, 81 * BLOCK as u64);

            let (mut b0, mut b1) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            let (mut c0, mut c1) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            assert!(target.process(&mut b0, &quiet, &mut board));
            let ref_after_b0 = target.felt_reference;
            assert!(target.process(&mut b1, &quiet, &mut board));
            assert!(control.process(&mut c0, &quiet, &mut board));
            assert!(control.process(&mut c1, &quiet, &mut board));

            let peak = |s: &[f32]| s.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let p_tgt0 = peak(&b0);
            let p_ctrl0 = peak(&c0);
            assert!(
                p_tgt0 > 0.85 * p_ctrl0,
                "cc64={cc64}: attack block choked! target peak={p_tgt0:e} vs control={p_ctrl0:e} (stale_ref={stale_ref:e})"
            );
            assert!(
                ref_after_b0 >= p_tgt0 * 0.99 && ref_after_b0 > stale_ref * 10.0,
                "cc64={cc64}: felt_reference did not refresh on attack block ({ref_after_b0:e} vs peak {p_tgt0:e}, stale {stale_ref:e})"
            );
            assert_eq!(target.felt_engage, 0.0);

            // Verify continuity across the block-0 -> block-1 boundary: no un-clip snap.
            let edge_jump = (b1[0] - b0[BLOCK - 1]).abs();
            let ctrl_jump = (c1[0] - c0[BLOCK - 1]).abs();
            assert!(
                edge_jump <= ctrl_jump.max(1e-4) * 2.5 + 1e-3 * p_ctrl0,
                "cc64={cc64}: boundary discontinuity snap {edge_jump:e} vs control {ctrl_jump:e}"
            );
        }
    }

    /// Same-block `note_on` + `note_off` (quantized ultra-short staccato) after
    /// a shallow pedal dip must still bypass the stale felt on its attack block
    /// so the strike is not choked against a tiny sympathetic `felt_reference`.
    #[test]
    fn a_same_block_note_on_and_note_off_after_shallow_pedal_dip_does_not_choke_attack() {
        let preset = Preset::default();
        let mut pedals = PedalState::new();
        pedals.set_sustain(1.0);
        let mut v = voice_from(25, &preset);
        v.update_dampers(&pedals);

        // Seed tiny sympathetic state and engage felt with a shallow CC64 dip.
        let mut loud = ResonanceBus::from_preset(&preset);
        loud.contribute(&[0.01; BLOCK]);
        loud.begin_block();
        let mut board = board();
        let mut out = [0.0f32; BLOCK];
        for _ in 0..8 {
            assert!(v.process(&mut out, &loud, &mut board));
        }
        pedals.set_sustain(99.0 / 127.0);
        v.update_dampers(&pedals);
        let quiet = ResonanceBus::new(0.0);
        assert!(v.process(&mut out, &quiet, &mut board));
        assert!(v.felt_engage > 0.0);
        let stale_ref = v.felt_reference;

        // Same-block strike + immediate release (damper_target ends at 1.0 - 99/127 > 0).
        v.note_on(95, &pedals, 1024);
        v.note_off(DEFAULT_RELEASE_VELOCITY, &pedals, 1024);
        assert!(v.process(&mut out, &quiet, &mut board));
        let attack_peak = out.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            attack_peak > stale_ref * 10.0 && v.felt_reference >= attack_peak * 0.99,
            "same-block note_on+note_off choked attack: peak={attack_peak:e}, ref={:e}, stale={stale_ref:e}",
            v.felt_reference
        );
        // Bypass must be consumed on the attack block so felt engagement resumes
        // on the very next block while `damper_target > 0`.
        assert!(v.process(&mut out, &quiet, &mut board));
        assert!(
            v.felt_engage > 0.0,
            "felt engagement did not resume after the one-block strike bypass"
        );
    }

    /// Small continuous-pedal jitter on a half-pedalled note (e.g. Disklavier
    /// CC64 69 -> 72, where `damper_current - damper_target <= damper_step`)
    /// must ramp `felt_engage` smoothly to the new damper position instead of
    /// snapping `felt_engage` to 0 and clicking.
    #[test]
    fn small_continuous_pedal_jitter_does_not_snap_felt_engagement_to_zero() {
        let mut pedals = PedalState::new();
        pedals.set_sustain(1.0);
        let mut v = voice(36);
        v.update_dampers(&pedals);
        v.note_on(90, &pedals, 0);
        let quiet = bus();
        let mut board = board();
        let mut out = [0.0f32; BLOCK];
        for _ in 0..20 {
            v.process(&mut out, &quiet, &mut board);
        }
        v.note_off(DEFAULT_RELEASE_VELOCITY, &pedals, 20 * BLOCK as u64);

        // Settle into a half-pedal at CC64 = 69 (damper ≈ 0.457).
        pedals.set_sustain(69.0 / 127.0);
        v.update_dampers(&pedals);
        for _ in 0..20 {
            v.process(&mut out, &quiet, &mut board);
        }
        assert!(v.felt_engage > 0.15, "expected engaged half-pedal felt, got {}", v.felt_engage);

        // Small +3 LSB pedal jitter (CC64 = 69 -> 72): felt_engage must step smoothly
        // to what the felt keeps at the new damper position (~0.433), NOT snap to 0.0.
        pedals.set_sustain(72.0 / 127.0);
        v.update_dampers(&pedals);
        v.process(&mut out, &quiet, &mut board);
        let expected = FELT_REST * (1.0 - 72.0 / 127.0) * (72.0 / 127.0);
        assert!(
            (v.felt_engage - expected).abs() < 1e-4,
            "small pedal jitter snapped felt_engage to {} instead of {expected}",
            v.felt_engage
        );
    }

    /// Moving half-pedal CC64 from 69 to 102 vs 103 crosses the one-block
    /// damper-step boundary (`33/127 ≈ 0.2598` vs `34/127 ≈ 0.2677` against
    /// `0.2667`). Both must release `felt_engage` continuously rather than
    /// snapping 103 straight to zero.
    #[test]
    fn half_pedal_release_is_continuous_across_the_one_block_step_boundary() {
        for (key, settle) in [(28, 16), (30, 20), (36, 20), (60, 16)] {
            assert_one_count_is_no_cliff(key, settle);
        }
    }

    fn assert_one_count_is_no_cliff(key: u8, settle: usize) {
        let setup = || {
            let mut pedals = PedalState::new();
            pedals.set_sustain(1.0);
            let mut v = voice(key);
            v.update_dampers(&pedals);
            v.note_on(100, &pedals, 0);
            let quiet = bus();
            let mut board = board();
            let mut out = [0.0f32; BLOCK];
            for _ in 0..20 {
                v.process(&mut out, &quiet, &mut board);
            }
            v.note_off(DEFAULT_RELEASE_VELOCITY, &pedals, 20 * BLOCK as u64);
            pedals.set_sustain(69.0 / 127.0);
            v.update_dampers(&pedals);
            for _ in 0..settle {
                v.process(&mut out, &quiet, &mut board);
            }
            assert!(v.felt_engage > 0.15);
            (v, pedals, board)
        };

        let quiet = bus();
        let (mut v102, mut p102, mut b102) = setup();
        p102.set_sustain(102.0 / 127.0);
        v102.update_dampers(&p102);
        let mut out102 = [0.0f32; BLOCK];
        v102.process(&mut out102, &quiet, &mut b102);

        let (mut v103, mut p103, mut b103) = setup();
        p103.set_sustain(103.0 / 127.0);
        v103.update_dampers(&p103);
        let mut out103 = [0.0f32; BLOCK];
        v103.process(&mut out103, &quiet, &mut b103);

        // Neither may snap to zero; their post-block engagements must differ
        // only by the small ~0.007 travel difference (~1 LSB of CC64).
        assert!(
            v103.felt_engage > 0.10,
            "CC64 69 -> 103 snapped felt_engage to {}",
            v103.felt_engage
        );
        let engage_diff = (v102.felt_engage - v103.felt_engage).abs();
        assert!(
            engage_diff < 0.02,
            "one-count cliff between CC64 102 ({}) and 103 ({})",
            v102.felt_engage,
            v103.felt_engage
        );
        let peak102 = out102.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let max_sample_diff = out102
            .iter()
            .zip(&out103)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_sample_diff < peak102 * 0.05,
            "key {key}, CC64 69 -> 102 vs 103 waveform cliff: max_diff={max_sample_diff:e} vs peak={peak102:e}"
        );
    }

    #[test]
    fn sub_fundamental_hpf_corner_and_magnitude_match_specification() {
        // Hard bypass through C3 (MIDI 48) inclusive, even with stretched f0.
        for key in 21u8..=48 {
            assert_eq!(sub_fundamental_hpf_hz(key, 500.0), 0.0);
            assert!(BridgeLfCoeffs::from_key(key, 500.0).is_none());
        }
        // C4 (~261.63 Hz) and G4 (~392.0 Hz) sit on the full ramp (`t = 1`).
        let fc_c4 = sub_fundamental_hpf_hz(60, 261.63);
        let fc_g4 = sub_fundamental_hpf_hz(67, 392.0);
        let fc_c6 = sub_fundamental_hpf_hz(84, 1046.5);
        assert!((fc_c4 - 0.45 * f64::from(261.63f32)).abs() < 1e-6);
        assert!((fc_g4 - 0.45 * f64::from(392.0f32)).abs() < 1e-6);
        assert!((fc_c6 - 260.0).abs() < 1e-6);

        // Verify steady-state magnitude via DTFT at DC, 63 Hz, fc, f0, and Nyquist.
        let mag_db = |c: BridgeLfCoeffs, hz: f64| -> f64 {
            let w = std::f64::consts::TAU * hz / f64::from(SAMPLE_RATE);
            let (s1, c1) = (-w).sin_cos();
            let (s2, c2) = (-2.0 * w).sin_cos();
            let nr = c.b0 + c.b1 * c1 + c.b2 * c2;
            let ni = c.b1 * s1 + c.b2 * s2;
            let dr = 1.0 + c.a1 * c1 + c.a2 * c2;
            let di = c.a1 * s1 + c.a2 * s2;
            10.0 * ((nr * nr + ni * ni) / (dr * dr + di * di)).max(1e-30).log10()
        };

        let c_c4 = BridgeLfCoeffs::from_key(60, 261.63).unwrap();
        let c_g4 = BridgeLfCoeffs::from_key(67, 392.0).unwrap();
        assert!(mag_db(c_c4, 0.0) < -120.0, "DC gain must be zero");
        assert!((mag_db(c_c4, fc_c4) - (-3.0103)).abs() < 0.02);
        assert!(mag_db(c_c4, 261.63) > -0.18, "loss at f0 must be <= 0.18 dB");
        assert!(mag_db(c_c4, 63.0) < -10.5, "C4 must cut 63 Hz by >= 10.5 dB");
        assert!(mag_db(c_g4, 63.0) < -17.5, "G4 must cut 63 Hz by >= 17.5 dB");
        assert!(mag_db(c_c4, 23_999.0).abs() < 0.01);
    }

    #[test]
    fn sub_fundamental_hpf_bypasses_bass_and_preserves_mechanical_force() {
        let base = Preset::default();
        let mut hpf_preset = base.clone();
        hpf_preset
            .soundboard
            .open_plate
            .as_mut()
            .unwrap()
            .sub_fundamental_hpf = true;

        // A0..=C3 (keys 21, 36, 48): bit-for-bit identical radiated bass voice
        // output when enabled (checked with `resonance_coupling = 0` so undamped
        // treble sympathetic strings do not add their own filtered contribution).
        for key in [21u8, 36, 48] {
            let mut b0 = base.clone();
            let mut b1 = hpf_preset.clone();
            b0.voicing.resonance_coupling = 0.0;
            b1.voicing.resonance_coupling = 0.0;
            let evs = [crate::render::RenderEvent::new(
                0.0,
                crate::types::Event::NoteOn { key, vel: 90 },
            )];
            let (l0, r0) = crate::render::render_to_buffer(&b0, &evs, 0.15);
            let (l1, r1) = crate::render::render_to_buffer(&b1, &evs, 0.15);
            assert_eq!(l0, l1, "bass key {key} left must be bit-exact");
            assert_eq!(r0, r1, "bass key {key} right must be bit-exact");
        }

        // Mechanical bridge force returned in `Voice::process`'s `out` buffer
        // (for felt reference, longitudinal, duplex, resonance bus) is bit-exact
        // even on mid/treble keys where the radiated path is filtered.
        for spread in [0.0f32, 0.25] {
            let mut p0 = base.clone();
            p0.voicing.polarization_pan_spread = spread;
            let mut p1 = hpf_preset.clone();
            p1.voicing.polarization_pan_spread = spread;
            let mut v0 = voice_from(72, &p0);
            let mut v1 = voice_from(72, &p1);
            let pedals = PedalState::new();
            v0.note_on(100, &pedals, 0);
            v1.note_on(100, &pedals, 0);
            let q = bus();
            let mut b0 = Soundboard::new(&p0.soundboard);
            let mut b1 = Soundboard::new(&p1.soundboard);
            let mut out0 = [0.0f32; BLOCK];
            let mut out1 = [0.0f32; BLOCK];
            let mut l0 = [0.0f32; BLOCK];
            let mut r0 = [0.0f32; BLOCK];
            let mut l1 = [0.0f32; BLOCK];
            let mut r1 = [0.0f32; BLOCK];
            let mut board_diff = 0.0f32;
            for _ in 0..16 {
                b0.begin_block();
                b1.begin_block();
                assert_eq!(v0.process(&mut out0, &q, &mut b0), v1.process(&mut out1, &q, &mut b1));
                assert_eq!(out0, out1, "spread={spread}: mechanical out must stay bit-exact");
                b0.process(&mut l0, &mut r0);
                b1.process(&mut l1, &mut r1);
                for (&a, &b) in l0.iter().zip(&l1) {
                    board_diff = board_diff.max((a - b).abs());
                }
            }
            assert!(
                board_diff > 1e-4,
                "spread={spread}: radiated board signal must actually be filtered"
            );
        }
    }

    #[test]
    fn sub_fundamental_hpf_preserves_onset_side_tail_reset_and_restrike() {
        let mut preset = Preset::default();
        preset.voicing.polarization_pan_spread = 0.25;
        preset.voicing.mics.as_mut().unwrap().unison_field = Some(crate::preset::UnisonField {
            depth: 0.5,
            tilt: -0.2,
            lo_hz: 140.0,
        });
        preset
            .soundboard
            .open_plate
            .as_mut()
            .unwrap()
            .sub_fundamental_hpf = true;

        // 1. Dry and wet onset: first non-zero sample index matches unfiltered.
        for board_mix in [0.0f32, 1.0] {
            let mut p_off = preset.clone();
            p_off.soundboard.board_mix = board_mix;
            p_off.soundboard.open_plate.as_mut().unwrap().sub_fundamental_hpf = false;
            let mut p_on = p_off.clone();
            p_on.soundboard.open_plate.as_mut().unwrap().sub_fundamental_hpf = true;
            let evs = [crate::render::RenderEvent::new(
                0.0,
                crate::types::Event::NoteOn { key: 72, vel: 100 },
            )];
            let (l0, r0) = crate::render::render_to_buffer(&p_off, &evs, 0.01);
            let (l1, r1) = crate::render::render_to_buffer(&p_on, &evs, 0.01);
            let first = |l: &[f32], r: &[f32]| {
                l.iter()
                    .zip(r)
                    .position(|(&a, &b)| a.abs().max(b.abs()) > 0.0)
                    .unwrap()
            };
            assert_eq!(
                first(&l0, &r0),
                first(&l1, &r1),
                "board_mix={board_mix}: HPF must introduce 0-sample onset shift"
            );
        }

        // 2. Side-only tail, drain-to-idle, reset, idle wake-up, and restrike.
        let mut v = voice_from(72, &preset);
        let pedals = PedalState::new();
        let q = bus();
        let mut sb = Soundboard::new(&preset.soundboard);
        let mut out = [0.0f32; BLOCK];
        let mut l = [0.0f32; BLOCK];
        let mut r = [0.0f32; BLOCK];

        v.note_on(100, &pedals, 0);
        for _ in 0..8 {
            sb.begin_block();
            v.process(&mut out, &q, &mut sb);
            sb.process(&mut l, &mut r);
        }
        assert!(v.rad_tail_active());

        // Reset clears all filter state immediately and voice becomes idle + silent.
        v.reset();
        assert!(!v.rad_tail_active());
        assert!(v.is_idle());
        sb.reset();
        sb.begin_block();
        assert!(!v.process(&mut out, &q, &mut sb));
        sb.process(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|&x| x == 0.0));

        // Wake from idle, release, and let drain retire cleanly to idle without NaN.
        v.note_on(90, &pedals, 1000);
        for _ in 0..4 {
            sb.begin_block();
            v.process(&mut out, &q, &mut sb);
            sb.process(&mut l, &mut r);
        }
        // Restrike while active.
        v.note_on(110, &pedals, 2000);
        for _ in 0..4 {
            sb.begin_block();
            v.process(&mut out, &q, &mut sb);
            sb.process(&mut l, &mut r);
        }
        assert!(l.iter().chain(&r).all(|x| x.is_finite()));

        // Damper drop -> eventually both strings and rad filters retire cleanly.
        v.note_off(127, &pedals, 3000);
        for _ in 0..2500 {
            sb.begin_block();
            v.process(&mut out, &q, &mut sb);
            sb.process(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
            if v.is_idle() {
                break;
            }
        }
        assert!(v.is_idle(), "voice and radiation filters must retire cleanly to idle");
        assert!(!v.rad_tail_active());
    }
}
