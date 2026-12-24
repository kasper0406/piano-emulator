//! The strings are done by the time the plug-in tells its host they are: `tailTime`, 30 s
//! (`app/Shared/PianoAudioUnit.swift`, `DECISIONS.md` 617). The app's own test asks the
//! audio unit; this asks the engine under it.

use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::{Event, PedalEvent, SAMPLE_RATE};
use piano_emulator::Preset;

const TAIL_S: usize = 30;
/// How far the second around it has to be under the attack, dB.
const DOWN_DB: f32 = 50.0;

/// The app's three fortissimo bass chords, with the pedal held.
pub fn faults(name: &str, preset: &Preset) -> Vec<String> {
    let mut faults = Vec::new();
    for keys in [&[24, 36, 43, 48][..], &[21, 33, 40, 45], &[33, 45]] {
        let mut events = vec![RenderEvent::new(0.0, Event::Pedal(PedalEvent::Sustain(1.0)))];
        events.extend(keys.iter().map(|&key| RenderEvent::new(0.0, Event::NoteOn { key, vel: 127 })));
        let (l, r) = render_to_buffer(preset, &events, TAIL_S as f32 + 0.5);
        let peak = |from: usize, to: usize| {
            l[from..to].iter().chain(&r[from..to]).fold(0.0f32, |most, x| most.max(x.abs()))
        };
        // The second around the end, as the app's test has it.
        let half = SAMPLE_RATE as usize / 2;
        let last = peak((2 * TAIL_S - 1) * half, (2 * TAIL_S + 1) * half);
        let down = 20.0 * (peak(0, half) / last).log10();
        println!("{name:18} pedalled {keys:?}: {down:.1} dB down at {TAIL_S} s");
        if !(down > DOWN_DB) {
            faults.push(format!(
                "{name}: {keys:?} with the pedal is {down:.1} dB down at {TAIL_S} s, bar {DOWN_DB}"
            ));
        }
    }
    faults
}
