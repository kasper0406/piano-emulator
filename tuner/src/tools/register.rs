//! `piano-tuner register`: the register board — level by register across
//! velocities, the strike's share above 4 kHz in its first 50 ms, and the body
//! band under the note at 200-500 ms, engine against the recordings of the
//! preset's **own** library, at soft velocities as well as loud ones.
//!
//! [`piano_tuner::register`] holds the measurement, the floors and the gate and
//! says why each of them is what it is; this prints it. `tuner/tests/register.rs`
//! asserts the same verdicts on `presets/salamander-c5.toml` against
//! `data/salamander` (`DECISIONS.md` 541).
//!
//! ```sh
//! cargo run --release -p piano-tuner -- register
//! cargo run --release -p piano-tuner -- register \
//!     data/bitklavier-piano-bar presets/concert-grand-d.toml
//! cargo run --release -p piano-tuner -- register \
//!     data/vcsl-knight-upright presets/upright-parlour.toml --velocities 32,95
//! ```
//!
//! A two-layer library (the Knight upright) is better read at its two layers'
//! own midpoints, `--velocities 32,95`: at 30/45/60 the reference is one and
//! the same recording three times, and only the engine moves.

use std::path::PathBuf;

use piano_emulator::preset::Preset;
use piano_tuner::register::{measure, VELOCITIES};
use piano_tuner::renders::EngineRenders;

pub fn run(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let mut positional = Vec::new();
    let mut velocities: Vec<u8> = VELOCITIES.to_vec();
    let mut no_cache = false;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--velocities" => {
                let list = it
                    .next()
                    .ok_or("--velocities needs a list, e.g. 30,60,90")?;
                velocities = list
                    .split(',')
                    .map(|v| v.trim().parse::<u8>())
                    .collect::<Result<_, _>>()?;
                if velocities.iter().any(|&v| v == 0 || v > 127) {
                    return Err("velocities are 1..=127".into());
                }
            }
            "--no-cache" => no_cache = true,
            _ => positional.push(a),
        }
    }
    let mut positional = positional.into_iter();
    let data = PathBuf::from(
        positional
            .next()
            .unwrap_or_else(|| "data/salamander".into()),
    );
    let preset_path = PathBuf::from(
        positional
            .next()
            .unwrap_or_else(|| "presets/salamander-c5.toml".into()),
    );
    let sfz = piano_tuner::adapter::instrument_path(&data)?;
    if !sfz.exists() {
        eprintln!("the reference piano is not here: {}", sfz.display());
        std::process::exit(2);
    }
    let preset = Preset::load(&preset_path)?;
    let engine = if no_cache {
        EngineRenders::off()
    } else {
        EngineRenders::at_data_root(&data)
    };
    println!(
        "register board: engine on {}, reference {}\nevery recorded key at velocities {:?}",
        preset_path.display(),
        sfz.display(),
        velocities
    );
    let board = measure(&preset, &sfz, &velocities, &engine)?;
    print!("{}", board.report());
    Ok(())
}
