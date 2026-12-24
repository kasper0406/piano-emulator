//! The melody board on a preset, as `tuner/tests/melody.rs` gates it: Salamander's
//! recordings against the tune a listener complained of (`DECISIONS.md` 284).

use std::path::Path;

use piano_emulator::preset::Preset;
use piano_emulator::render::{render_to_buffer, RenderEvent};

use crate::audio::Audio;
use crate::cache;
use crate::estimate::melody::{self, Column, LineNote, NoteTexture, Window};
use crate::realism::{Phrase, RecordedKeys, VelocityLayers};
use crate::sampler::{engine_events, Sampler, SAMPLER_VERSION};
use crate::{SampleLibrary, TimedEvent, SAMPLE_RATE};

/// Over its bar since `DECISIONS.md` 487, as its own test is ignored for saying.
const KNOWN_GAP: &str = "channel";
/// The columns that say where a note is, and not what it sounds like.
const PLACE: [&str; 5] = ["balance", "splitting", "comb", "cue", "gradient"];

/// Every column that is over a bar it is gated on.
pub fn faults(name: &str, preset: &Preset, sfz: &Path) -> Vec<String> {
    over(name, preset, sfz, |metric| metric != KNOWN_GAP)
}

/// The same of the columns the plate's width moves.
pub fn place_faults(name: &str, preset: &Preset, sfz: &Path) -> Vec<String> {
    over(name, preset, sfz, |metric| PLACE.contains(&metric))
}

fn over(name: &str, preset: &Preset, sfz: &Path, read: fn(&str) -> bool) -> Vec<String> {
    let (columns, _, _) = score(preset, sfz);
    columns
        .iter()
        .filter(|c| !c.pass && read(c.metric))
        .map(|c| {
            let report = melody::report(std::slice::from_ref(c));
            format!("{name}, melody board, {} ({}):\n{report}", c.metric, c.window.name())
        })
        .collect()
}

fn render_engine(preset: &Preset, phrase: &Phrase) -> Audio {
    let events: Vec<RenderEvent> = engine_events::to_render_events(&phrase.events);
    let (left, right) = render_to_buffer(preset, &events, phrase.duration_s as f32);
    Audio::new(SAMPLE_RATE, vec![left, right]).expect("the engine renders stereo")
}

/// The recordings playing the same line, cached to disk the way every other
/// reference render in this repository is: it is a function of the sampler, the
/// library and the phrase, none of which move when the engine does.
pub fn render_reference(
    sfz: &Path,
    phrase: &Phrase,
    name: &str,
    events: &[TimedEvent],
) -> Audio {
    let mut key = cache::Fingerprint::new();
    key.str("tests/melody/reference")
        .u64(u64::from(SAMPLER_VERSION))
        .file(sfz)
        .expect("the sfz is readable")
        .u64(u64::from(SAMPLE_RATE))
        .str(phrase.name)
        .str(name)
        .f64(phrase.duration_s);
    let dir = cache::reference_dir(&super::repo().join("data/salamander"));
    let path = dir.join(format!("melody-{}-{name}-{}.wav", phrase.name, key.hex()));
    let rendered = cache::audio(&path, || {
        let mut sampler = Sampler::new(sfz)?;
        sampler.render(events, phrase.duration_s)
    })
    .expect("the reference line renders");
    melody::align_reference(&rendered, phrase.events[0].time_s)
}

/// One phrase measured through all three players, in one window.
fn measure_phrase(
    preset: &Preset,
    sfz: &Path,
    layers: &VelocityLayers,
    phrase: &Phrase,
    notes: &[LineNote],
    window: Window,
) -> (melody::Lines, Vec<NoteTexture>, Vec<NoteTexture>) {
    let sr = f64::from(SAMPLE_RATE);
    let partial_hz = |key: u8| -> Vec<f64> {
        let params = preset.string_params(key);
        (1..=crate::series::PARTIALS)
            .map(|k| f64::from(params.partial_freq(k)))
            .collect()
    };
    let engine = render_engine(preset, phrase);
    let reference = render_reference(sfz, phrase, "reference", &phrase.events);
    let alt = render_reference(sfz, phrase, "alt-layer", &layers.shift(&phrase.events));
    let engine_notes = melody::measure_line(&engine, sr, notes, &partial_hz, window);
    let reference_notes = melody::measure_line(&reference, sr, notes, &partial_hz, window);
    let layer_notes = melody::measure_line(&alt, sr, notes, &partial_hz, window);
    (
        melody::Lines::new(
            melody::per_key(&engine_notes),
            melody::per_key(&reference_notes),
            melody::per_key(&layer_notes),
        ),
        engine_notes,
        reference_notes,
    )
}

/// Every column of the gate for one preset: three evenness metrics in two windows,
/// and the two balances — `strike` and `channel` — in the window that contains
/// them.
pub fn score(preset: &Preset, sfz: &Path) -> (Vec<Column>, Vec<NoteTexture>, Vec<NoteTexture>) {
    let library = SampleLibrary::from_sfz(sfz).expect("the library reads");
    let layers = VelocityLayers::from_library(&library).expect("the library has velocity layers");
    let recorded = RecordedKeys::from_library(&library).expect("the library records keys");
    let ladder_keys = melody::ladder_keys(&recorded, &melody::line_keys());

    let mut columns = Vec::new();
    let mut head_engine = Vec::new();
    let mut head_reference = Vec::new();
    for window in [Window::Head, Window::Tail] {
        let line_phrase = melody::line_for(window);
        let line_notes = melody::line_notes_for(window);
        let ladder_phrase = melody::ladder(&ladder_keys, window);
        let ladder_notes = melody::ladder_notes(&ladder_keys, window);
        let (line, engine_notes, reference_notes) = measure_phrase(
            preset,
            sfz,
            &layers,
            &line_phrase,
            &line_notes,
            window,
        );
        let (population, _, _) = measure_phrase(
            preset,
            sfz,
            &layers,
            &ladder_phrase,
            &ladder_notes,
            window,
        );
        columns.extend(melody::compare(window, &line, &population, &recorded));
        if window == Window::Head {
            head_engine = engine_notes;
            head_reference = reference_notes;
        }
    }
    (columns, head_engine, head_reference)
}
