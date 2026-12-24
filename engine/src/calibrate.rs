//! What a velocity-90 strike measures at the output, so that the mechanism's
//! tabulated levels mean what they say.
//!
//! `docs/history/TUNING_REPORT.md` §5 quotes every mechanism level as a **peak relative to a
//! velocity-90 strike of the same key** — measured, on both sides, at the
//! microphone. The engine's key-off thump reaches the ear the same way the
//! strike does, through the board (`DECISIONS.md` 110), so the ratio the preset
//! asks for is a ratio of two *outputs*; anchoring the burst at the board's
//! *input* instead leaves the board's own response to the two signals in the
//! answer. It is not small, and it is not the same at either end of the
//! compass: against the constant the engine used, the board passes a 190 Hz
//! mechanism burst 1.3 dB more generously than it passes a C4 strike's peak and
//! 3.4 dB more than an A1's, and a preset whose strikes peak lower than the
//! default's — salamander-c5's do, by 1.4 to 1.9 dB — moved every one of its
//! events by that as well.
//!
//! So both halves are measured here, once, when the engine is built:
//!
//! * the **output peak of a velocity-90 strike** at eight keys across the
//!   compass, interpolated between them like every other per-note table;
//! * the **board's peak gain** for each of the five event shapes, as the mean
//!   output peak of eight noise realizations of a burst of that shape — the
//!   statistic a level has to predict, since what a preset asks for is where
//!   many events land rather than where one does.
//!
//! The amplitude a burst is triggered at is then `strike_peak(key) /
//! board_gain(shape)` times the level the preset asks for, and the render lands
//! on the table for any preset rather than for the one the constant was
//! calibrated on. This is `DECISIONS.md` 114's argument — a level that is a
//! peak has to be measured through the chain that produces it rather than
//! derived — carried the one stage further that includes the board.
//!
//! Setup time only, and deterministic: no allocation, no randomness and no
//! measurement of any kind happens after [`MechanismCalibration::new`] returns.

use crate::noise::{Burst, EventModel, EventShape, NoiseShapes};
use crate::pedal::PedalState;
use crate::preset::Preset;
use crate::resonance::ResonanceBus;
use crate::soundboard::{pan_for_key, Soundboard};
use crate::types::{interp_anchors, key_position, BLOCK, SAMPLE_RATE};
use crate::voice::{Voice, RADIATION_HPF_BYPASS_KEY};

/// Keys whose strike is rendered: one per octave from A0 plus the C anchors
/// (`C4`, `C5`, `C7`) where mechanism levels are measured and where soundboard
/// modes and stereo mic delays make octave-only interpolation drift by a few dB.
const ANCHOR_KEYS: [u8; 11] = [21, 33, 45, 57, 60, 69, 72, 81, 93, 96, 105];
/// Index of the first anchor above [`RADIATION_HPF_BYPASS_KEY`] (MIDI 57, A3).
const FIRST_ABOVE_BYPASS_ANCHOR: usize = 3;

/// How long a strike is rendered for its peak. The peak of a velocity-90 strike
/// arrives with the attack: over the whole compass, 40 ms of render is within
/// 0.11 dB of 3 s, and 50 ms is within 0.00.
const STRIKE_WINDOW_S: f32 = 0.08;

/// How long a burst is rendered for the board's gain, and over how many noise
/// realizations. The ratio of the two peaks is what is averaged, so the window
/// only has to be long enough to contain both — a quarter of a second holds the
/// peak of every shape in `docs/history/TUNING_REPORT.md` §5's table.
const BURST_WINDOW_S: f32 = 0.25;
const BURST_DRAWS: u64 = 8;

/// Velocity of the strike every mechanism level is quoted against.
const REFERENCE_VELOCITY: u16 = 90;

/// The key a *pedal* event's level is quoted against. The pedal recordings
/// belong to no key, and the tuner measures them against the sampled key
/// nearest C4 (`estimate::noise`), so the engine reads its own C4.
pub const PEDAL_REFERENCE_KEY: u8 = 60;

/// The two measurements that turn `docs/history/TUNING_REPORT.md` §5's dB into amplitudes.
///
/// Measured on the mic-invariant mono fold-down `0.5 * (L + R)` through
/// `Soundboard::new(&preset.soundboard)` so toggling `[voicing.mics]` never
/// alters mechanism amplitudes or breaks mono fold-down invariance. Each event
/// shape's board gain is measured at both centre (`pan = 0`) and compass edge
/// (`|pan| = 1`) and interpolated to each key's pan so off-centre keys are
/// calibrated at their actual pan position.
#[derive(Clone, Copy, Debug)]
pub struct MechanismCalibration {
    /// Mono fold-down output peak of a velocity-90 strike at each of [`ANCHOR_KEYS`].
    strike_peak: [f32; ANCHOR_KEYS.len()],
    /// Unfiltered mono fold-down output peak at [`ANCHOR_KEYS[FIRST_ABOVE_BYPASS_ANCHOR]`]
    /// (MIDI 57) used when interpolating keys inside the bass bypass range
    /// (`key <= RADIATION_HPF_BYPASS_KEY`) so toggling `sub_fundamental_hpf`
    /// keeps bass mechanism levels bit-for-bit identical through C3.
    bass_boundary_peak: f32,
    /// Board mono peak gain at `pan = 0.0` (centre) for each event shape, in the
    /// order key-off, damper-lift, pedal-down, pedal-up, strike.
    board_gain_center: [f32; 5],
    /// Board mono peak gain at `|pan| = 1.0` (compass edge) for each event shape.
    board_gain_edge: [f32; 5],
}

impl MechanismCalibration {
    /// Measures `preset` through the same voice and board the audio path uses.
    pub fn new(preset: &Preset, shapes: &NoiseShapes) -> MechanismCalibration {
        // Build one board and reset it between probes rather than rebuilding
        // ~89 identical soundboards (which dominates preset-load latency on
        // partitioned-FIR boards).
        //
        // The body's ring after the blow is left out: the action is quoted against the
        // strike, not against how long the case rings.
        // So is the preset's output gain, which is not to reach the mechanism's levels, not even
        // through the limiter.
        let mut voicing = preset.soundboard.clone();
        voicing.body_mix = 0.0;
        voicing.output_gain_db = 0.0;
        let mut board = Soundboard::new(&voicing);
        let mut strike_peak = [0.0f32; ANCHOR_KEYS.len()];
        for (slot, &key) in strike_peak.iter_mut().zip(&ANCHOR_KEYS) {
            *slot = strike_output_peak(preset, shapes, key, &mut board, true);
        }
        let bass_boundary_peak = if preset.soundboard.open_plate.sub_fundamental_hpf {
            strike_output_peak(
                preset,
                shapes,
                ANCHOR_KEYS[FIRST_ABOVE_BYPASS_ANCHOR],
                &mut board,
                false,
            )
        } else {
            strike_peak[FIRST_ABOVE_BYPASS_ANCHOR]
        };
        let shape_list = [
            shapes.key_off,
            shapes.damper_lift,
            shapes.pedal_down,
            shapes.pedal_up,
            shapes.strike,
        ];
        let mut board_gain_center = [1.0f32; 5];
        let mut board_gain_edge = [1.0f32; 5];
        for (i, shape) in shape_list.into_iter().enumerate() {
            board_gain_center[i] = board_peak_gain(shape, 0.0, &mut board);
            board_gain_edge[i] = board_peak_gain(shape, 1.0, &mut board);
        }
        MechanismCalibration {
            strike_peak,
            bass_boundary_peak,
            board_gain_center,
            board_gain_edge,
        }
    }

    /// A calibration that silences the mechanism outright.
    ///
    /// This is what the scratch voices [`MechanismCalibration::new`] strikes are
    /// built with, which is both what the measurement wants — the reference is a
    /// strike, not a strike with its own action underneath it — and what keeps
    /// the construction from needing itself.
    pub fn silent() -> MechanismCalibration {
        MechanismCalibration {
            strike_peak: [0.0; ANCHOR_KEYS.len()],
            bass_boundary_peak: 0.0,
            board_gain_center: [1.0; 5],
            board_gain_edge: [1.0; 5],
        }
    }

    /// Board-input peak amplitude at which an event of `shape_index` at `pan`
    /// renders at the same mono output peak as a velocity-90 strike of `key` —
    /// the amplitude a level of 0 dB in `docs/history/TUNING_REPORT.md` §5's table means.
    fn reference(&self, key: u8, shape_index: usize, pan: f32) -> f32 {
        let mut anchors = [(0.0f32, 0.0f32); ANCHOR_KEYS.len()];
        for (anchor, (&k, &peak)) in anchors
            .iter_mut()
            .zip(ANCHOR_KEYS.iter().zip(&self.strike_peak))
        {
            *anchor = (key_position(k), peak);
        }
        if key <= RADIATION_HPF_BYPASS_KEY {
            anchors[FIRST_ABOVE_BYPASS_ANCHOR].1 = self.bass_boundary_peak;
        }
        // Direct-path mono sum factor `0.5 * (cos(theta) + sin(theta))` moves
        // smoothly from `0.5` at `|pan| = 1` to `FRAC_1_SQRT_2` at `pan = 0`.
        let angle = (pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
        let direct_mono = 0.5 * (angle.cos() + angle.sin());
        let t = ((direct_mono - 0.5) / (std::f32::consts::FRAC_1_SQRT_2 - 0.5)).clamp(0.0, 1.0);
        let gain = self.board_gain_edge[shape_index]
            + t * (self.board_gain_center[shape_index] - self.board_gain_edge[shape_index]);
        interp_anchors(key_position(key), &anchors) / gain
    }

    pub fn key_off(&self, key: u8) -> f32 {
        self.reference(key, 0, pan_for_key(key))
    }

    pub fn damper_lift(&self, key: u8) -> f32 {
        self.reference(key, 1, pan_for_key(key))
    }

    pub fn pedal_down(&self) -> f32 {
        self.reference(PEDAL_REFERENCE_KEY, 2, 0.0)
    }

    pub fn pedal_up(&self) -> f32 {
        self.reference(PEDAL_REFERENCE_KEY, 3, 0.0)
    }

    /// The hammer's own noise, which is quoted against a strike of the same key
    /// exactly as the other four are — the difference being that this one plays
    /// *during* that strike rather than beside it.
    pub fn strike(&self, key: u8) -> f32 {
        self.reference(key, 4, pan_for_key(key))
    }
}

/// Peak of the mic-invariant mono fold-down `|0.5 * (l + r)|` of a velocity-90
/// strike of `key`, rendered through one voice and one board (without virtual
/// mics, whose difference signal cancels identically in `l + r`).
fn strike_output_peak(
    preset: &Preset,
    shapes: &NoiseShapes,
    key: u8,
    board: &mut Soundboard,
    allow_rad_hpf: bool,
) -> f32 {
    let mut voice = Voice::new_with_rad_hpf(
        key,
        preset,
        shapes,
        &MechanismCalibration::silent(),
        allow_rad_hpf,
    );
    board.reset();
    // No sympathetic bus: one voice cannot answer itself (`resonance.rs`
    // subtracts a string's own contribution), so an uncoupled bus renders
    // exactly what the instrument does to a single note.
    let bus = ResonanceBus::new(0.0);
    voice.note_on(REFERENCE_VELOCITY, &PedalState::new(), 0);
    let mut out = [0.0f32; BLOCK];
    let (mut left, mut right) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
    let mut peak = 0.0f32;
    for _ in 0..blocks(STRIKE_WINDOW_S) {
        board.begin_block();
        voice.process(&mut out, &bus, board);
        board.process(&mut left, &mut right);
        peak = peak.max(mono_peak(&left, &right));
    }
    peak
}

/// Mean mono output peak, over [`BURST_DRAWS`] realizations, of a burst of this
/// shape triggered at unit amplitude and placed at `pan`.
fn board_peak_gain(shape: EventShape, pan: f32, board: &mut Soundboard) -> f32 {
    const DRIVE: f32 = 1.0e-4;
    let model = EventModel::unit(shape);
    let mut after_total = 0.0f32;
    for draw in 0..BURST_DRAWS {
        let mut burst = Burst::new();
        burst.trigger(&model, 0.0, crate::noise::seed_of(0, draw));
        board.reset();
        let mut out = [0.0f32; BLOCK];
        let (mut left, mut right) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        let mut after = 0.0f32;
        for _ in 0..blocks(BURST_WINDOW_S) {
            board.begin_block();
            out.fill(0.0);
            burst.add(&mut out);
            for x in out.iter_mut() {
                *x *= DRIVE;
            }
            board.add_voice(&out, pan);
            board.process(&mut left, &mut right);
            after = after.max(mono_peak(&left, &right));
        }
        after_total += after / DRIVE;
    }
    let mean = after_total / BURST_DRAWS as f32;
    if mean > 0.0 {
        mean
    } else {
        1.0
    }
}

fn mono_peak(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .fold(0.0f32, |m, (&l, &r)| m.max((0.5 * (l + r)).abs()))
}

fn blocks(seconds: f32) -> usize {
    (seconds * SAMPLE_RATE / BLOCK as f32).ceil() as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::amp_to_db;

    /// The two halves of the calibration, on the shipped instrument: a
    /// velocity-90 strike peaks around -24 dBFS and the board passes a
    /// mechanism burst at about +16 dB. Windows rather than values — what the
    /// test pins is that the measurement ran and returned something physical,
    /// while `acceptance::a_note_off_thumps_at_the_level_the_recordings_
    /// measured` checks the number that matters on the finished render.
    ///
    /// The strike window moved down by `types::OUTPUT_GAIN`'s recalibration and
    /// by exactly that, 5.19 dB (`DECISIONS.md` 277): -26..-12 dBFS becomes
    /// -31..-17. The board's gain is a ratio and does not move.
    #[test]
    fn the_calibration_measures_a_strike_and_the_board() {
        let preset = Preset::default();
        let shapes = NoiseShapes::new(&preset.noise);
        let calibration = MechanismCalibration::new(&preset, &shapes);
        let mut board = Soundboard::new(&preset.soundboard);
        for &key in &ANCHOR_KEYS {
            let db = amp_to_db(strike_output_peak(&preset, &shapes, key, &mut board, true));
            // Physical LF dipole radiation rolloff (`lf_radiation_hz ~ 82 Hz`)
            // attenuates A0 (27.5 Hz) by ~9 dB relative to midrange strikes.
            assert!(
                (-40.0..-14.0).contains(&db),
                "a velocity-90 strike of key {key} peaks at {db:.1} dBFS"
            );
        }
        for (i, &gain) in calibration
            .board_gain_center
            .iter()
            .chain(&calibration.board_gain_edge)
            .enumerate()
        {
            let db = amp_to_db(gain);
            assert!(
                (-6.0..26.0).contains(&db),
                "the board's gain for shape {i} is {db:.1} dB"
            );
        }
        // The reference is an amplitude in the board's input units, and it is
        // the one a 0 dB entry in the table would ask for.
        let c4 = calibration.key_off(60);
        assert!(c4 > 0.0 && c4 < 1.0, "key-off reference {c4}");
    }

    /// Deterministic: two engines built from one preset must calibrate to the
    /// same bits, or the same performance would not render the same samples.
    #[test]
    fn the_calibration_is_deterministic() {
        let preset = Preset::default();
        let shapes = NoiseShapes::new(&preset.noise);
        let a = MechanismCalibration::new(&preset, &shapes);
        let b = MechanismCalibration::new(&preset, &shapes);
        assert_eq!(a.strike_peak, b.strike_peak);
        assert_eq!(a.board_gain_center, b.board_gain_center);
        assert_eq!(a.board_gain_edge, b.board_gain_edge);
    }

    /// Toggling `[voicing.mics]` must not move any mechanism calibration value,
    /// keeping the rendered mono fold-down strictly mic-invariant for isolated
    /// key-offs, damper lifts, and pedal thumps.
    #[test]
    fn calibration_is_invariant_to_mics_toggle() {
        let with_mics = Preset::default();
        assert!(with_mics.voicing.mics.is_some());
        let mut without_mics = with_mics.clone();
        without_mics.voicing.mics = None;
        let shapes = NoiseShapes::new(&with_mics.noise);
        let a = MechanismCalibration::new(&with_mics, &shapes);
        let b = MechanismCalibration::new(&without_mics, &shapes);
        assert_eq!(a.strike_peak, b.strike_peak);
        assert_eq!(a.board_gain_center, b.board_gain_center);
        assert_eq!(a.board_gain_edge, b.board_gain_edge);
    }

    /// A silenced calibration is silence, not a very quiet thump: it is what
    /// the scratch voices are built with, and their strikes must not carry a
    /// mechanism of their own.
    #[test]
    fn a_silent_calibration_asks_for_no_amplitude_at_all() {
        let silent = MechanismCalibration::silent();
        for key in [21u8, 60, 108] {
            assert_eq!(silent.key_off(key), 0.0);
            assert_eq!(silent.damper_lift(key), 0.0);
        }
        assert_eq!(silent.pedal_down(), 0.0);
        assert_eq!(silent.pedal_up(), 0.0);
        for key in [21u8, 60, 108] {
            assert_eq!(silent.strike(key), 0.0);
        }
    }

    /// A preset that is quieter overall must move its mechanism with it, which
    /// is the whole reason this is measured rather than tabulated: the level in
    /// the file is a *ratio* to a strike, so halving the instrument's output
    /// has to halve the thump.
    #[test]
    fn the_reference_follows_the_presets_own_gain_staging() {
        let preset = Preset::default();
        let shapes = NoiseShapes::new(&preset.noise);
        let loud = MechanismCalibration::new(&preset, &shapes);

        let mut quiet_preset = preset.clone();
        for gain in &mut quiet_preset.notes.bridge_gain {
            *gain *= 0.5;
        }
        let quiet = MechanismCalibration::new(&quiet_preset, &shapes);
        let ratio = quiet.key_off(60) / loud.key_off(60);
        assert!(
            (ratio - 0.5).abs() < 0.05,
            "halving the instrument moved the mechanism by a factor of {ratio:.3}"
        );
    }
}

