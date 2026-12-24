//! The `piano-tuner` binary's own drivers.
//!
//! Everything here is a **subcommand**: an operational tool that is run again
//! whenever the instrument moves — the preset factory (`fit`, `sympathetic`,
//! `tail`, `noise`, `mics`, alongside `survey`, which is old enough to still live in
//! `main.rs`), the standing boards that write a document into `renders/`
//! (`bench`, `compass`, `melody`, `chain`, `stereo`), and the audits that print
//! (`score`, `brilliance`, `register`, `residuals`) or render (`ab`).
//!
//! They are modules of the **binary** target and not of the library, which is
//! what lets them depend on the engine, on a thread pool and on a PNG encoder
//! while `piano_tuner` the library keeps analysing recordings with none of
//! those on its link line (`Cargo.toml`'s `tools` feature).
//!
//! The one-shot instruments that were run once, printed a table into a
//! `DECISIONS.md` item and are kept as that item's reproducibility record are
//! not here: they are `forensics/`, excluded from the workspace's
//! default-members and built on demand.

use piano_emulator::preset::Preset;
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_tuner::{Audio, SAMPLE_RATE};

pub mod ab;
pub mod adapt;
pub mod bench;
mod board;
pub mod brilliance;
pub mod chain;
pub mod compass;
pub mod fit;
pub mod level;
pub mod listen;
pub mod melody;
pub mod mics;
pub mod noise;
pub mod radiation;
pub mod register;
pub mod residuals;
pub mod retune;
pub mod score;
pub mod stereo;
pub mod sympathetic;
pub mod tail;
pub mod voice;

/// The engine's own take, both channels, for a reader that takes a recording.
fn render(preset: &Preset, events: &[RenderEvent], seconds: f32) -> Audio {
    let (left, right) = render_to_buffer(preset, events, seconds);
    Audio::new(SAMPLE_RATE, vec![left, right]).expect("the engine renders stereo")
}
