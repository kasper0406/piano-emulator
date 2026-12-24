//! The engine: 88 voices, the event queue, and the block loop.
//!
//! `Engine::process` is the single rendering path — the cpal callback and the
//! offline renderer both go through it, which is what makes offline spectral
//! tests say something about what you actually hear.

use crate::calibrate::{MechanismCalibration, PEDAL_REFERENCE_KEY};
use crate::noise::{self, Burst, EventModel, NoiseShapes};
use crate::pedal::{has_damper, PedalState, DAMPERS_RAISED};
use crate::preset::Preset;
use crate::resonance::ResonanceBus;
use crate::soundboard::Soundboard;
use crate::types::{
    index_to_note, key_index, Event, PedalEvent, BLOCK, ESCAPEMENT_VELOCITY, NUM_KEYS,
};
use crate::voice::Voice;

/// Sustain-pedal position below which the damper rail counts as having come
/// back down, once it has been up.
///
/// The pedal is continuous and the dampers follow it continuously, but the
/// *tray* only makes its noise once per gesture: the rumble belongs to the
/// crossing, not to the position. It goes over at [`DAMPERS_RAISED`], and the
/// gap between the two is what keeps a pedal resting there from sounding at
/// every least step of its controller.
const TRAY_RETURN: f32 = 0.4;

/// Events the UI thread may queue ahead of the audio thread. Two blocks of
/// slack at any realistic event rate.
pub const EVENT_QUEUE_CAPACITY: usize = 1024;

/// UI-thread handle for pushing events to a running engine.
pub struct EventSender {
    producer: rtrb::Producer<Event>,
}

impl EventSender {
    /// Returns false if the queue is full; never blocks and never allocates.
    pub fn send(&mut self, event: Event) -> bool {
        self.producer.push(event).is_ok()
    }
}

pub struct Engine {
    voices: Vec<Voice>,
    pedals: PedalState,
    resonance: ResonanceBus,
    soundboard: Soundboard,
    events: rtrb::Consumer<Event>,
    voice_out: [f32; BLOCK],
    held: [bool; NUM_KEYS],
    /// The two pedal-tray events. Two bursts and not one: the pedal-down rumble
    /// runs for nearly six seconds, and a pianist who lifts the pedal inside
    /// that has made two sounds, not replaced one. The rumble is the undamped
    /// strings', though, so it does not outlast the dampers' return.
    pedal_down: (EventModel, Burst),
    pedal_up: (EventModel, Burst),
    /// Which side of its travel the tray last sounded on.
    tray_down: bool,
    pedal_out: [f32; BLOCK],
    /// Frames rendered since the engine was built. Seeds the mechanism noise,
    /// which is why the same event list renders the same samples every time.
    frame: u64,
    /// Frames of the last rendered block that did not fit in the caller's
    /// buffer. The engine's state always advances a whole `BLOCK` at a time, so
    /// a request that is not a multiple of `BLOCK` leaves a remainder that the
    /// next call must emit first — dropping it would both click and slip time.
    spill_l: [f32; BLOCK],
    spill_r: [f32; BLOCK],
    /// Read position in the spill; `BLOCK` means empty.
    spill_pos: usize,
}

impl Engine {
    /// Builds the engine and its event queue from a preset. Everything the
    /// audio thread will ever touch is allocated here; the preset is read only
    /// during construction and is not retained.
    pub fn new(preset: &Preset) -> (Engine, EventSender) {
        let (producer, consumer) = rtrb::RingBuffer::new(EVENT_QUEUE_CAPACITY);
        // Built once and copied into the voices: normalising an event's filter
        // chain and measuring what this preset's strike puts out are the two
        // expensive things in this construction.
        let shapes = NoiseShapes::new(&preset.noise);
        let calibration = MechanismCalibration::new(preset, &shapes);
        let voices = (0..NUM_KEYS)
            .map(|i| Voice::new(index_to_note(i), preset, &shapes, &calibration))
            .collect();
        let engine = Engine {
            voices,
            pedals: PedalState::new(),
            resonance: ResonanceBus::from_preset(preset),
            soundboard: Soundboard::with_mics(&preset.soundboard, preset.voicing.mics.as_ref()),
            events: consumer,
            voice_out: [0.0; BLOCK],
            held: [false; NUM_KEYS],
            // The pedal belongs to no key, so its level is quoted against the
            // strike the tuner quotes it against: C4's (`calibrate.rs`).
            pedal_down: (
                EventModel::new(
                    &preset.noise.pedal_down,
                    shapes.pedal_down,
                    PEDAL_REFERENCE_KEY,
                    noise::NOMINAL_PEDAL_DRIVE,
                    calibration.pedal_down(),
                ),
                Burst::new(),
            ),
            pedal_up: (
                EventModel::new(
                    &preset.noise.pedal_up,
                    shapes.pedal_up,
                    PEDAL_REFERENCE_KEY,
                    noise::NOMINAL_PEDAL_DRIVE,
                    calibration.pedal_up(),
                ),
                Burst::new(),
            ),
            tray_down: false,
            pedal_out: [0.0; BLOCK],
            frame: 0,
            spill_l: [0.0; BLOCK],
            spill_r: [0.0; BLOCK],
            spill_pos: BLOCK,
        };
        (engine, EventSender { producer })
    }

    pub fn pedals(&self) -> &PedalState {
        &self.pedals
    }

    pub fn voice(&self, index: usize) -> &Voice {
        &self.voices[index]
    }

    /// Number of voices currently producing sound.
    pub fn active_voices(&self) -> usize {
        self.voices.iter().filter(|v| !v.is_idle()).count()
    }

    /// The host's master output level, in dB over the calibrated instrument —
    /// what [`Self::set_output_level_db`] last asked for, after clamping.
    pub fn output_level_db(&self) -> f32 {
        self.soundboard.output_level_db()
    }

    /// Sets the master output level: a gain on the finished signal ahead of the
    /// safety limiter (`DECISIONS.md` 533), ramped over 20 ms
    /// ([`crate::soundboard::OUTPUT_LEVEL_RAMP`]) so that it can move under a
    /// sounding chord without a click. Clamped to
    /// [`crate::soundboard::OUTPUT_LEVEL_DB`]; NaN is ignored.
    ///
    /// 0 dB — the default — is exactly the instrument every render before this
    /// control was written. Nothing the preset describes moves with it: the
    /// mechanism noise, the culling floors and the voices are all upstream, so
    /// a level is a level change and nothing else. Allocation-free and
    /// lock-free: an audio-thread call, like [`Self::handle_event`].
    pub fn set_output_level_db(&mut self, db: f32) {
        self.soundboard.set_output_level_db(db);
    }

    /// As [`Self::set_output_level_db`] with no ramp: for an engine that has
    /// not started sounding, such as one just built to replace another.
    pub fn set_output_level_db_now(&mut self, db: f32) {
        self.soundboard.set_output_level_db_now(db);
    }

    /// Applies an event immediately. The audio thread reaches this through the
    /// queue; the offline renderer calls it directly at its scheduled times.
    pub fn handle_event(&mut self, event: Event) {
        match event {
            // Any nonzero velocity throws the hammer: velocity 1 is a real
            // pianissimo note (MAESTRO performances contain them at 1-3), so no
            // sounding velocity is ever reinterpreted as a silent press. The
            // silent press is spelled explicitly — KeyDown, or velocity 0 —
            // and the key still counts as held either way, so it is still what
            // sostenuto captures and still what the pedal state answers about.
            Event::NoteOn { key, vel } if vel > 0 => {
                if let Some(i) = key_index(key) {
                    self.held[i] = true;
                    self.voices[i].note_on(vel, &self.pedals, self.frame);
                }
            }
            Event::NoteOn { key, vel } => self.key_down(key, vel),
            Event::KeyDown { key } => self.key_down(key, ESCAPEMENT_VELOCITY),
            Event::NoteOff { key, vel } => {
                // A key that is not down has nothing to let go of: no thump.
                if let Some(i) = key_index(key).filter(|&i| self.held[i]) {
                    self.held[i] = false;
                    self.voices[i].note_off(vel, &self.pedals, self.frame);
                }
            }
            Event::Pedal(p) => self.handle_pedal(p),
            Event::AllNotesOff => {
                // MIDI CC 123: release every currently held key while leaving
                // sustain, sostenuto, and una corda pedals untouched.
                for (i, held) in self.held.iter_mut().enumerate() {
                    if *held {
                        *held = false;
                        self.voices[i].release_key(&self.pedals);
                    }
                }
            }
            Event::AllSoundOff => {
                // MIDI CC 120: immediately silence all sound while keeping the
                // current pedal state intact.
                self.silence_audio(false);
            }
            Event::AllOff => {
                self.silence_audio(true);
            }
        }
    }

    fn silence_audio(&mut self, reset_pedals: bool) {
        if reset_pedals {
            self.pedals.reset();
            self.tray_down = false;
        }
        self.resonance.reset();
        self.soundboard.reset();
        self.held = [false; NUM_KEYS];
        self.pedal_down.1.reset();
        self.pedal_up.1.reset();
        self.pedal_out.fill(0.0);
        self.spill_l.fill(0.0);
        self.spill_r.fill(0.0);
        self.spill_pos = BLOCK;
        for v in &mut self.voices {
            v.silence(&self.pedals);
        }
    }

    fn key_down(&mut self, key: u8, vel: u16) {
        if let Some(i) = key_index(key) {
            self.held[i] = true;
            self.voices[i].key_down(vel, &self.pedals, self.frame);
        }
    }

    fn handle_pedal(&mut self, pedal: PedalEvent) {
        match pedal {
            PedalEvent::Sustain(value) => {
                self.pedals.set_sustain(value);
                self.tray_noise();
            }
            PedalEvent::Sostenuto(on) => {
                let mut raised = self.held;
                for (r, v) in raised.iter_mut().zip(&self.voices) {
                    *r |= v.damper_lift() >= DAMPERS_RAISED;
                }
                self.pedals.set_sostenuto(on, &raised);
                self.settle_rumble();
            }
            PedalEvent::UnaCorda(on) => self.pedals.set_una_corda(on),
        }
        for v in &mut self.voices {
            v.update_dampers(&self.pedals);
        }
    }

    /// Sets the physical pedal positions directly without triggering pedal-tray
    /// noise and snaps every voice's damper to the restored position.
    ///
    /// Used after [`Engine::reset`] or live preset replacement so a host whose
    /// sustain pedal is already held down does not synthesize a spurious
    /// pedal-down thump or damper-lift delay on the first render.
    pub fn set_pedals_silent(&mut self, sustain: f32, sostenuto: bool, una_corda: bool) {
        self.pedals.set_sustain(sustain);
        // The held keys only: which pedal went down first is not known here, and
        // restoring both must not catch the whole instrument's dampers.
        let held = self.held;
        self.pedals.set_sostenuto(sostenuto, &held);
        self.tray_down = self.pedals.sustain() >= DAMPERS_RAISED;
        self.settle_rumble();
        self.pedals.set_una_corda(una_corda);
        for v in &mut self.voices {
            v.snap_dampers(&self.pedals);
        }
    }

    /// Fires the pedal tray's noise when the sustain pedal takes the damper
    /// rail over or back, scaled by how much of the rail actually moves.
    ///
    /// A pedal pressed under a fully held chord lifts nothing and is nearly
    /// silent; one pressed over an empty keyboard moves all seventy dampers.
    /// That is the same "one shared event scaled by how many dampers actually
    /// moved" `PHYSICS.md` §5 asks for, and it is why a repeated pedal on a
    /// sustained chord does not machine-gun.
    fn tray_noise(&mut self) {
        let edge = if self.tray_down { TRAY_RETURN } else { DAMPERS_RAISED };
        let down = self.pedals.sustain() >= edge;
        if down == self.tray_down {
            return;
        }
        self.tray_down = down;
        let drive = self.moving_dampers();
        let seed = noise::seed_of(0, self.frame);
        if down {
            let (model, burst) = &mut self.pedal_down;
            burst.trigger(model, drive, seed);
        } else {
            let (model, burst) = &mut self.pedal_up;
            burst.trigger(model, drive, seed);
            self.settle_rumble();
        }
    }

    /// The pedal-down rumble is the undamped strings', so it ends when dampers
    /// come back to them: not while sostenuto still holds up all that the
    /// sustain pedal raised.
    fn settle_rumble(&mut self) {
        if !self.tray_down && self.moving_dampers() > 0.0 {
            self.pedal_down.1.damp(&self.pedal_up.0);
        }
    }

    /// Fraction of the instrument's dampers that the sustain pedal can move:
    /// the ones that are neither held down by a key nor caught by sostenuto.
    fn moving_dampers(&self) -> f32 {
        let mut movable = 0usize;
        let mut moving = 0usize;
        for (i, &held) in self.held.iter().enumerate() {
            if !has_damper(index_to_note(i)) {
                continue;
            }
            movable += 1;
            if !held && !self.pedals.is_captured(i) {
                moving += 1;
            }
        }
        moving as f32 / movable.max(1) as f32
    }

    /// Renders `out_l.len()` frames, draining pending events before each block
    /// it renders. Any request length is accepted: the output is the same
    /// sample stream however it is cut up. Allocation-free and lock-free: safe
    /// to call from the audio callback.
    pub fn process(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        debug_assert_eq!(out_l.len(), out_r.len());
        let frames = out_l.len();
        let mut done = self.drain_spill(out_l, out_r);
        while frames - done >= BLOCK {
            self.drain_events();
            let end = done + BLOCK;
            self.process_block(&mut out_l[done..end], &mut out_r[done..end]);
            done = end;
        }
        if done < frames {
            self.drain_events();
            let (mut block_l, mut block_r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            self.process_block(&mut block_l, &mut block_r);
            self.spill_l = block_l;
            self.spill_r = block_r;
            self.spill_pos = 0;
            done += self.drain_spill(&mut out_l[done..], &mut out_r[done..]);
        }
        debug_assert_eq!(done, frames);
    }

    /// Discards any events currently waiting in the SPSC queue without applying
    /// them. Used by a host reset so events posted before the reset cannot fire
    /// when the remainder FIFO is flushed.
    pub fn discard_queued_events(&mut self) {
        while self.events.pop().is_ok() {}
    }

    /// Drains and applies all events currently waiting in the SPSC queue.
    /// Used before synchronous audio-thread panic events (`AllOff`,
    /// `AllSoundOff`, `AllNotesOff`) so an older UI-posted note cannot fire
    /// after the panic has already executed.
    pub fn drain_queued_events(&mut self) {
        self.drain_events();
    }

    fn drain_events(&mut self) {
        while let Ok(event) = self.events.pop() {
            self.handle_event(event);
        }
    }

    /// Copies as much of the pending remainder as fits, returning how many
    /// frames it wrote.
    fn drain_spill(&mut self, out_l: &mut [f32], out_r: &mut [f32]) -> usize {
        let n = (BLOCK - self.spill_pos).min(out_l.len());
        let end = self.spill_pos + n;
        out_l[..n].copy_from_slice(&self.spill_l[self.spill_pos..end]);
        out_r[..n].copy_from_slice(&self.spill_r[self.spill_pos..end]);
        self.spill_pos = end;
        n
    }

    fn process_block(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.resonance.begin_block();
        self.soundboard.begin_block();
        for v in &mut self.voices {
            // The voice decides whether it has anything to render: silent
            // strings still run when their dampers are up and the resonance
            // bus has something for them to pick up. It places itself on the
            // board — a voice whose polarizations are panned apart arrives
            // there as two signals, and only the voice knows where they go —
            // and hands back its mono sum for the bus.
            if v.process(&mut self.voice_out, &self.resonance, &mut self.soundboard) {
                self.resonance.contribute(&self.voice_out);
            }
        }
        // The pedal tray is not a key: its noise arrives at the centre of the
        // instrument and, like the per-key mechanism noise, reaches the board
        // without passing through the sympathetic bus.
        if self.pedal_down.1.is_active() || self.pedal_up.1.is_active() {
            self.pedal_out.fill(0.0);
            self.pedal_down.1.add(&mut self.pedal_out);
            self.pedal_up.1.add(&mut self.pedal_out);
            self.soundboard.add_voice(&self.pedal_out, 0.0);
        }
        self.soundboard.process(out_l, out_r);
        self.frame += BLOCK as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> (Engine, EventSender) {
        Engine::new(&Preset::default())
    }

    #[test]
    fn an_idle_engine_renders_exact_silence() {
        let (mut engine, _tx) = engine();
        let (mut l, mut r) = ([1.0f32; 1000], [1.0f32; 1000]);
        engine.process(&mut l, &mut r);
        assert!(l.iter().chain(r.iter()).all(|&v| v == 0.0));
        assert_eq!(engine.active_voices(), 0);
    }

    #[test]
    fn queued_events_reach_the_voices() {
        let (mut engine, mut tx) = engine();
        assert!(tx.send(Event::NoteOn { key: 60, vel: 90 }));
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        engine.process(&mut l, &mut r);
        assert_eq!(engine.active_voices(), 1);
        assert!(l.iter().any(|v| v.abs() > 0.0));
        assert!(r.iter().any(|v| v.abs() > 0.0));
    }

    /// The stream a caller hears must not depend on how it is cut into calls:
    /// a device that asks for 100 frames at a time has to get exactly what a
    /// device asking for 128 gets, with no dropped samples at the seams.
    #[test]
    fn the_output_does_not_depend_on_the_request_length() {
        let render = |chunk: usize| {
            let (mut engine, _tx) = engine();
            engine.handle_event(Event::NoteOn { key: 60, vel: 90 });
            let frames = 20 * BLOCK;
            let (mut l, mut r) = (vec![0.0f32; frames], vec![0.0f32; frames]);
            let mut start = 0;
            while start < frames {
                let end = (start + chunk).min(frames);
                engine.process(&mut l[start..end], &mut r[start..end]);
                start = end;
            }
            (l, r)
        };
        let (ref_l, ref_r) = render(BLOCK);
        assert!(ref_l.iter().any(|v| v.abs() > 1e-6));
        for chunk in [1, 70, 100, 129, 333] {
            let (l, r) = render(chunk);
            assert_eq!(l, ref_l, "left channel differs at chunk {chunk}");
            assert_eq!(r, ref_r, "right channel differs at chunk {chunk}");
        }
    }

    /// Everything means everything, including the mechanism: a panic in the
    /// middle of a pedal-down rumble has to leave digital silence, not six
    /// seconds of it.
    #[test]
    fn all_off_silences_everything() {
        let (mut engine, _tx) = engine();
        for key in [48u8, 55, 60, 64] {
            engine.handle_event(Event::NoteOn { key, vel: 100 });
        }
        engine.handle_event(Event::Pedal(PedalEvent::Sustain(1.0)));
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        engine.process(&mut l, &mut r);
        for key in [48u8, 55, 60, 64] {
            engine.handle_event(Event::NoteOff { key, vel: 100 });
        }
        engine.process(&mut l, &mut r);
        engine.handle_event(Event::AllOff);
        engine.process(&mut l, &mut r);
        assert_eq!(engine.active_voices(), 0);
        assert!(l.iter().chain(r.iter()).all(|&v| v == 0.0));
    }

    /// The reason the silent press exists: sostenuto's tab rail catches damper
    /// levers that are already raised, and a key held down without striking has
    /// raised one. `pedal.rs` already reads "physically held", so this is a
    /// check that the new event reaches that state rather than a new mechanism.
    #[test]
    fn sostenuto_captures_a_key_that_was_pressed_without_striking() {
        for prepare in [
            Event::KeyDown { key: 48 },
            // ... and the same gesture expressed as a velocity-zero note-on.
            Event::NoteOn { key: 48, vel: 0 },
        ] {
            let (mut engine, _tx) = engine();
            engine.handle_event(prepare);
            engine.handle_event(Event::Pedal(PedalEvent::Sostenuto(true)));
            engine.handle_event(Event::NoteOff { key: 48, vel: 64 });
            assert!(
                engine.pedals().is_captured(key_index(48).unwrap()),
                "{prepare:?} was not captured"
            );
            assert_eq!(engine.active_voices(), 0, "{prepare:?} struck the string");
        }
    }

    /// The tray noise belongs to the crossing, not to the position: a pedal
    /// worked continuously above or below the threshold does not re-fire it,
    /// which is what stops a Disklavier recording's continuous CC 64 from
    /// machine-gunning.
    #[test]
    fn the_pedal_tray_sounds_once_per_crossing() {
        let render = |values: &[f32]| {
            let (mut engine, _tx) = engine();
            let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            let mut energy = 0.0f64;
            for &v in values {
                engine.handle_event(Event::Pedal(PedalEvent::Sustain(v)));
                engine.process(&mut l, &mut r);
                for i in 0..BLOCK {
                    energy += f64::from(l[i]).powi(2) + f64::from(r[i]).powi(2);
                }
            }
            energy
        };
        // Creeping up to the threshold and no further: the dampers move, the
        // tray has not gone over.
        assert_eq!(render(&[0.1, 0.2, 0.3, 0.49]), 0.0);
        assert!(render(&[0.1, 0.2, 0.3, 0.5]) > 0.0);
        // Going over once and then working the pedal above the threshold is
        // one sound: bit for bit the same render as holding it there.
        let once = render(&[1.0, 1.0, 1.0, 1.0, 1.0]);
        let worked = render(&[1.0, 0.9, 1.0, 0.8, 1.0]);
        assert_eq!(
            once, worked,
            "working the pedal above the threshold re-fired the tray"
        );
        // ... and going back under it and over again fires a second event
        // (both distinct from `once` and carrying more energy over a longer window).
        let twice = render(&[1.0, 0.0, 1.0, 1.0, 1.0]);
        assert_ne!(
            twice, once,
            "crossing back under and over the threshold did not re-fire the tray"
        );
        let mut long_once = [1.0f32; 40];
        long_once[0] = 1.0;
        let mut long_twice = [1.0f32; 40];
        long_twice[1] = 0.0;
        assert!(
            render(&long_twice) > render(&long_once),
            "crossing the threshold twice did not add tray energy"
        );
    }

    // -----------------------------------------------------------------------
    // The host's master output level (DECISIONS.md 533)
    // -----------------------------------------------------------------------

    /// Renders `blocks` blocks, calling `at_block(engine, block)` before each.
    fn render_with(
        blocks: usize,
        at_block: impl FnMut(&mut Engine, usize),
    ) -> (Vec<f32>, Vec<f32>) {
        render_preset(&Preset::default(), blocks, at_block)
    }

    fn render_preset(
        preset: &Preset,
        blocks: usize,
        mut at_block: impl FnMut(&mut Engine, usize),
    ) -> (Vec<f32>, Vec<f32>) {
        let (mut engine, _tx) = Engine::new(preset);
        let (mut l, mut r) = (vec![0.0f32; blocks * BLOCK], vec![0.0f32; blocks * BLOCK]);
        for b in 0..blocks {
            at_block(&mut engine, b);
            let span = b * BLOCK..(b + 1) * BLOCK;
            engine.process(&mut l[span.clone()], &mut r[span]);
        }
        (l, r)
    }

    fn mf_chord(engine: &mut Engine, block: usize) {
        if block == 0 {
            engine.handle_event(Event::Pedal(PedalEvent::Sustain(1.0)));
            for key in [48u8, 55, 60, 64] {
                engine.handle_event(Event::NoteOn { key, vel: 80 });
            }
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The default is the instrument as it was: an engine nobody sets a level
    /// on, one set to 0 dB at once, and one ramped to 0 dB in the middle of a
    /// chord all render the same bits.
    #[test]
    fn the_output_level_at_0_db_changes_no_bit() {
        let untouched = render_with(60, mf_chord);
        assert!(untouched.0.iter().any(|&v| v.abs() > 1e-3));
        assert_eq!(engine().0.output_level_db(), 0.0);
        let now = render_with(60, |e, b| {
            if b == 0 {
                e.set_output_level_db_now(0.0);
            }
            mf_chord(e, b);
        });
        let ramped = render_with(60, |e, b| {
            if b == 20 {
                e.set_output_level_db(-0.0);
            }
            mf_chord(e, b);
        });
        for other in [&now, &ramped] {
            assert_eq!(bits(&other.0), bits(&untouched.0));
            assert_eq!(bits(&other.1), bits(&untouched.1));
        }
    }

    /// Below the threshold the level is exactly a gain on what the instrument
    /// would have written: every sample is `g * y`, bit for bit, because the
    /// limiter is the identity there and `g * y` is the one multiplication
    /// the chain added.
    #[test]
    fn a_level_scales_the_signal_into_the_limiter_by_exactly_that_amount() {
        let unity = render_with(60, mf_chord);
        let peak = unity
            .0
            .iter()
            .chain(&unity.1)
            .fold(0.0f32, |m, &v| m.max(v.abs()));
        let headroom_db = crate::types::amp_to_db(crate::soundboard::LIMIT_THRESHOLD / peak);
        assert!(
            headroom_db > 6.5,
            "the fixture is too loud: {headroom_db:.2} dB"
        );
        let g = crate::types::db_to_amp(6.0);
        let raised = render_with(60, |e, b| {
            if b == 0 {
                e.set_output_level_db_now(6.0);
            }
            mf_chord(e, b);
        });
        assert_eq!(engine().0.output_level_db(), 0.0);
        for (y, z) in [(&unity.0, &raised.0), (&unity.1, &raised.1)] {
            let scaled: Vec<f32> = y.iter().map(|&v| g * v).collect();
            assert_eq!(bits(z), bits(&scaled));
        }
    }

    /// ... and above it the limiter still holds: the calibration chord of
    /// `DECISIONS.md` 42 at the top of the range is bounded by full scale, and
    /// every sample is `soft_clip` of what the level asked for — the level moves
    /// what reaches the limiter and the limiter is unchanged.
    #[test]
    fn the_limiter_still_bounds_the_output_at_the_top_of_the_range() {
        let chord = |e: &mut Engine, b: usize| {
            if b == 0 {
                for key in [36u8, 43, 48, 52, 55, 60, 64, 67, 72, 76] {
                    e.handle_event(Event::NoteOn { key, vel: 127 });
                }
            }
        };
        // At -24 dB nothing reaches the threshold, so this is the pre-limiter
        // signal itself, scaled.
        let low = render_with(40, |e, b| {
            if b == 0 {
                e.set_output_level_db_now(-24.0);
            }
            chord(e, b);
        });
        let top = crate::soundboard::OUTPUT_LEVEL_DB.1;
        let loud = render_with(40, |e, b| {
            if b == 0 {
                // Asking for more than the range is asking for the top of it.
                e.set_output_level_db_now(top + 30.0);
            }
            chord(e, b);
        });
        let threshold = crate::soundboard::LIMIT_THRESHOLD;
        let k = f64::from(crate::types::db_to_amp(top)) / f64::from(crate::types::db_to_amp(-24.0));
        let mut over = 0;
        for (x, y) in [(&low.0, &loud.0), (&low.1, &loud.1)] {
            for (&x, &y) in x.iter().zip(y.iter()) {
                assert!(
                    x.abs() <= threshold,
                    "the -24 dB render reached the limiter"
                );
                assert!(y.abs() <= 1.0, "{y} is past full scale");
                let drive = f64::from(x) * k;
                let expected = f64::from(crate::soundboard::soft_clip(drive as f32));
                assert!(
                    (f64::from(y) - expected).abs() < 1.0e-5,
                    "{y} against {expected}"
                );
                if y.abs() > threshold {
                    over += 1;
                }
            }
        }
        assert!(over > 1000, "the limiter engaged on only {over} samples");
    }

    /// A level moved under a sounding chord is a 20 ms ramp, not a step: the
    /// samples before it are untouched, the samples after it are exactly the
    /// new gain, and in between the gain is a straight line, one step per
    /// sample.
    #[test]
    fn a_level_change_while_sounding_is_ramped() {
        let at = 30;
        let unity = render_with(60, mf_chord);
        let g = crate::types::db_to_amp(6.0);
        let moved = render_with(60, |e, b| {
            if b == at {
                e.set_output_level_db(6.0);
            }
            mf_chord(e, b);
        });
        assert_eq!(moved.0.len(), unity.0.len());
        // A host that restates the level every block gets the same ramp, not
        // one that restarts each time and never arrives.
        let restated = render_with(60, |e, b| {
            if b >= at {
                e.set_output_level_db(6.0);
            }
            mf_chord(e, b);
        });
        assert_eq!(bits(&restated.0), bits(&moved.0));
        assert_eq!(bits(&restated.1), bits(&moved.1));
        let start = at * BLOCK;
        let end = start + crate::soundboard::OUTPUT_LEVEL_RAMP;
        for (y, z) in [(&unity.0, &moved.0), (&unity.1, &moved.1)] {
            assert_eq!(
                bits(&z[..start]),
                bits(&y[..start]),
                "the ramp started early"
            );
            let after: Vec<f32> = y[end..].iter().map(|&v| g * v).collect();
            assert_eq!(
                bits(&z[end..]),
                bits(&after),
                "the ramp did not land on the level"
            );
            // A straight line in amplitude from 1 to g, one step per sample.
            let step = (g - 1.0) / crate::soundboard::OUTPUT_LEVEL_RAMP as f32;
            let mut checked = 0;
            for i in start..end {
                if y[i].abs() < 1e-3 {
                    continue;
                }
                let gain = z[i] / y[i];
                let expected = 1.0 + step * (i - start + 1) as f32;
                assert!(
                    (gain - expected).abs() < 1e-3,
                    "gain {gain} at {i}, not {expected}"
                );
                checked += 1;
            }
            assert!(
                checked > 100,
                "only {checked} samples were loud enough to read"
            );
        }
    }

    /// The level is the host's: an `AllOff` keeps it (landing a ramp that was
    /// in flight), NaN is ignored, and the range is enforced.
    #[test]
    fn the_level_survives_all_off_and_refuses_nonsense() {
        let (mut engine, _tx) = engine();
        engine.set_output_level_db(9.0);
        engine.handle_event(Event::AllOff);
        assert_eq!(engine.output_level_db(), 9.0);
        engine.set_output_level_db(f32::NAN);
        assert_eq!(engine.output_level_db(), 9.0);
        engine.set_output_level_db(-1000.0);
        assert_eq!(
            engine.output_level_db(),
            crate::soundboard::OUTPUT_LEVEL_DB.0
        );
        engine.set_output_level_db(f32::INFINITY);
        assert_eq!(
            engine.output_level_db(),
            crate::soundboard::OUTPUT_LEVEL_DB.1
        );

        // After the AllOff the ramp has landed: a note struck straight after is
        // at the new level from its first sample.
        let fresh = |db: f32| {
            let (mut e, _tx) = Engine::new(&Preset::default());
            e.set_output_level_db(db);
            e.handle_event(Event::AllOff);
            e.handle_event(Event::NoteOn { key: 60, vel: 80 });
            let (mut l, mut r) = (vec![0.0f32; 8 * BLOCK], vec![0.0f32; 8 * BLOCK]);
            e.process(&mut l, &mut r);
            l
        };
        let g = crate::types::db_to_amp(6.0);
        let unity = fresh(0.0);
        let scaled: Vec<f32> = unity.iter().map(|&v| g * v).collect();
        assert_eq!(bits(&fresh(6.0)), bits(&scaled));
    }

    /// `soundboard.output_gain_db` is a gain on the finished instrument and
    /// nothing else: below the limiter a preset at -6 dB renders, bit for bit,
    /// the 0 dB render times that gain, with the sympathetic strings, the
    /// mechanism and the release tails in it. The host's level multiplies it
    /// and does not report it.
    #[test]
    fn a_preset_gain_is_the_same_instrument_times_that_gain() {
        let with_gain = |db: f32| {
            let mut p = Preset::default();
            p.soundboard.output_gain_db = db;
            p
        };
        let play = |preset: &Preset, host_db: f32| {
            render_preset(preset, 400, |e, b| {
                match b {
                    0 => e.set_output_level_db_now(host_db),
                    200 => e.handle_event(Event::Pedal(PedalEvent::Sustain(0.0))),
                    250 => {
                        for key in [48u8, 55, 60, 64] {
                            e.handle_event(Event::NoteOff { key, vel: 64 });
                        }
                    }
                    _ => {}
                }
                mf_chord(e, b);
                assert_eq!(e.output_level_db(), host_db);
            })
        };
        let times = |y: &[f32], g: f32| -> Vec<u32> { y.iter().map(|v| (g * v).to_bits()).collect() };
        let zero = play(&with_gain(0.0), 0.0);
        let peak = zero.0.iter().chain(&zero.1).fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak > 1e-3 && peak < crate::soundboard::LIMIT_THRESHOLD);

        let quiet = play(&with_gain(-6.0), 0.0);
        // Hidden from the optimiser, whose own `powf` may round differently.
        let gain = |db: f32| crate::types::db_to_amp(std::hint::black_box(db));
        let g = gain(-6.0);
        assert_eq!(bits(&quiet.0), times(&zero.0, g));
        assert_eq!(bits(&quiet.1), times(&zero.1, g));

        let both = play(&with_gain(-6.0), 3.0);
        let host = gain(3.0);
        assert_eq!(bits(&both.0), times(&quiet.0, host));
        assert_eq!(bits(&both.1), times(&quiet.1, host));
    }

    /// A file from before the field is an instrument at 0 dB, and 0 dB is no
    /// gain at all.
    #[test]
    fn a_preset_without_the_gain_renders_as_it_did() {
        let mut explicit = Preset::default();
        explicit.soundboard.output_gain_db = 0.0;
        let text = explicit.to_toml();
        assert!(!text.contains("output_gain_db"));
        let old = Preset::from_toml(&text).expect("a file without the field loads");
        assert_eq!(old.soundboard.output_gain_db, 0.0);
        explicit.soundboard.output_gain_db = -0.0;
        let (a, b) = (render_preset(&old, 60, mf_chord), render_preset(&explicit, 60, mf_chord));
        assert_eq!(bits(&a.0), bits(&b.0));
        assert_eq!(bits(&a.1), bits(&b.1));
    }

    #[test]
    fn sostenuto_captures_only_keys_held_at_pedal_down() {
        let (mut engine, _tx) = engine();
        engine.handle_event(Event::NoteOn { key: 48, vel: 80 });
        engine.handle_event(Event::Pedal(PedalEvent::Sostenuto(true)));
        engine.handle_event(Event::NoteOn { key: 60, vel: 80 });
        assert!(engine.pedals().is_captured(key_index(48).unwrap()));
        assert!(!engine.pedals().is_captured(key_index(60).unwrap()));
    }
}
