//! `piano-tuner register`: the register board — level by register across
//! velocities, the strike's share above 4 kHz in its first 50 ms, and the board's
//! band under the note's fundamental at 200-500 ms, engine against the recordings of the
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
//!
//! `--upper` adds the upper-band board (`DECISIONS.md` 545): the shares of
//! 2-4, 4-8 and 8-16 kHz over 0-30, 30-100 and 100-500 ms at **every** key
//! from C3 up, the unsampled ones against the reference player's transposition
//! of their neighbour — the board that would have seen the drawn treble's
//! colour, which no board reading only the recorded keys can.
//!
//! `--presence` adds the presence board (`DECISIONS.md` 564): every recorded
//! key's shares of 1-2, 2-5, 5-8 and 8-16 kHz and its partials 2-4 against
//! its fundamental, over the strike (0-100 ms) and the sustain (200-1000 ms),
//! read **per channel** (each channel's power summed, never the fold-down),
//! per key and velocity against the recording, with bars from the same
//! take-to-take floor.
//!
//! `--no-cache` renders both sides fresh: the reference cache is keyed on the
//! instrument definition's bytes and not on the samples it names, so a library
//! whose recordings changed under the same file names needs it.

use std::path::PathBuf;

use piano_emulator::preset::Preset;
use piano_tuner::register::{
    measure, measure_presence, measure_presence_uncached, measure_uncached, measure_upper,
    measure_upper_uncached, PRESENCE_LOWEST_KEY, UPPER_LOWEST_KEY, VELOCITIES,
};
use piano_tuner::renders::EngineRenders;

pub fn run(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let mut positional = Vec::new();
    let mut velocities: Vec<u8> = VELOCITIES.to_vec();
    let mut no_cache = false;
    let mut upper = false;
    let mut presence = false;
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
                let mut unique = velocities.clone();
                unique.sort_unstable();
                unique.dedup();
                if unique.len() != velocities.len() {
                    return Err("--velocities lists a velocity twice".into());
                }
            }
            "--no-cache" => no_cache = true,
            "--upper" => upper = true,
            "--presence" => presence = true,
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
    if let Some(extra) = positional.next() {
        return Err(format!("unexpected argument {extra:?}: register [data] [preset.toml]").into());
    }
    let sfz = piano_tuner::adapter::instrument_path(&data)?;
    if !sfz.exists() {
        eprintln!("the reference piano is not here: {}", sfz.display());
        std::process::exit(2);
    }
    let preset = Preset::load(&preset_path)?;

    println!(
        "register board: engine on {}, reference {}\nevery recorded key at velocities {:?}",
        preset_path.display(),
        sfz.display(),
        velocities
    );
    let board = if no_cache {
        measure_uncached(&preset, &sfz, &velocities)?
    } else {
        measure(
            &preset,
            &sfz,
            &velocities,
            &EngineRenders::at_data_root(&data),
        )?
    };
    print!("{}", board.report());
    if upper {
        println!("\nupper-band board: every key from {UPPER_LOWEST_KEY} up, recorded or not");
        let board = if no_cache {
            measure_upper_uncached(&preset, &sfz, &velocities)?
        } else {
            measure_upper(
                &preset,
                &sfz,
                &velocities,
                &EngineRenders::at_data_root(&data),
            )?
        };
        print!("{}", board.report());
    }
    if presence {
        println!(
            "\npresence board: every recorded key from {PRESENCE_LOWEST_KEY} up, per channel"
        );
        let board = if no_cache {
            measure_presence_uncached(&preset, &sfz, &velocities)?
        } else {
            measure_presence(
                &preset,
                &sfz,
                &velocities,
                &EngineRenders::at_data_root(&data),
            )?
        };
        print!("{}", board.report());
    }
    Ok(())
}
