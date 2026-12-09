//! Binary entry point.
//!
//! With no subcommand: build the engine, hand it to the audio thread, and run
//! the REPL on this thread. The `render` and `preset` subcommands do their work
//! offline and never open the audio device, which is what makes them usable on
//! a machine with no output — or in a pipeline.

use piano_emulator::audio::AudioOutput;
use piano_emulator::engine::Engine;
use piano_emulator::midi::EventInput;
use piano_emulator::preset::{Preset, Variation};
use piano_emulator::render::render_to_wav_at_level;
use piano_emulator::repl::{self, RenderSource};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage:
  piano-emulator [--preset <file.toml>] [--vary <0..1> --seed <u64>] [--midi-in [name]] [--level <dB>]
      play interactively (audio out + REPL, and a MIDI keyboard if asked for)
  piano-emulator --midi-list
      list the MIDI sources --midi-in can connect to, and exit
  piano-emulator render <out.wav> [demo | halo | <file.mid>] [--preset <file.toml>] [--vary <0..1> --seed <u64>] [--write-preset <out.toml>] [--duration <s>] [--level <dB>]
      render offline: a compass sweep by default, the built-in demo, the
      sympathetic-resonance phrase, or a standard MIDI file
  piano-emulator preset <out.toml> [--preset <file.toml>] [--vary <0..1> --seed <u64>]
      write out a preset — the built-in default unless one is given

  --vary <0..1>           deterministic physical instrument variation strength
                          (default 0; requires --seed whenever > 0)
  --seed <u64>            PRNG seed for --vary (required when --vary > 0)
  --write-preset <file>   (render only) write the exact canonical preset TOML
                          used to render the WAV
  --level <dB>            master output level ahead of the safety limiter, -60..24
                          (default 0: the calibrated instrument; DECISIONS.md 533)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

/// The words that are commands rather than values, so `--midi-in` knows not to
/// swallow one.
const SUBCOMMANDS: [&str; 2] = ["render", "preset"];

fn run(args: &[String]) -> Result<(), String> {
    let mut options = Options::parse(args)?;
    if options.midi_list {
        return list_midi_sources();
    }
    if options.midi_in.is_some() && !options.positional.is_empty() {
        return Err(format!(
            "--midi-in plays live; it does nothing for '{}'\n{USAGE}",
            options.positional[0]
        ));
    }
    let base_preset = match &options.preset {
        Some(path) => Preset::load(path).map_err(|e| format!("{}: {e}", path.display()))?,
        None => Preset::default(),
    };
    let preset = match options.variation()? {
        Some(variation) => base_preset
            .varied(variation)
            .map_err(|e| format!("could not vary preset: {e}"))?,
        None => base_preset,
    };

    let subcommand = options.positional.first().map(String::as_str);
    if options.write_preset.is_some() && subcommand != Some("render") {
        return Err(format!("--write-preset is only supported with 'render'\n{USAGE}"));
    }

    match subcommand {
        Some("render") => {
            let out = options.take_positional(1, "render needs an output .wav path")?;
            let source = match options.positional.get(2).map(String::as_str) {
                None => RenderSource::Default,
                Some(a) if a.eq_ignore_ascii_case("demo") => RenderSource::Demo,
                Some(a) if a.eq_ignore_ascii_case("halo") => RenderSource::Halo,
                Some(a) => RenderSource::Midi(PathBuf::from(a)),
            };
            if options.positional.len() > 3 {
                return Err(USAGE.to_string());
            }
            let (events, duration) = source.resolve()?;
            let duration = options.duration.unwrap_or(duration);
            render_to_wav_at_level(
                &PathBuf::from(&out),
                &preset,
                &events,
                duration,
                options.level,
            )
            .map_err(|e| format!("could not write {out}: {e}"))?;
            if let Some(preset_out) = &options.write_preset {
                preset
                    .save(preset_out)
                    .map_err(|e| format!("could not write {}: {e}", preset_out.display()))?;
                println!("wrote {}", preset_out.display());
            }
            println!("wrote {out} ({duration:.1} s)");
            Ok(())
        }
        Some("preset") => {
            let out = options.take_positional(1, "preset needs an output .toml path")?;
            if options.positional.len() > 2 {
                return Err(USAGE.to_string());
            }
            preset
                .save(&PathBuf::from(&out))
                .map_err(|e| format!("could not write {out}: {e}"))?;
            println!("wrote {out}");
            Ok(())
        }
        Some(other) => Err(format!("unknown command '{other}'\n{USAGE}")),
        None => play(preset, options.midi_in.take(), options.level),
    }
}

fn play(preset: Preset, midi_in: Option<MidiIn>, level_db: f32) -> Result<(), String> {
    let (mut engine, sender) = Engine::new(&preset);
    engine.set_output_level_db_now(level_db);
    let input = EventInput::new(sender);
    let output = AudioOutput::start(engine).map_err(|e| format!("could not start audio: {e}"))?;
    println!(
        "audio: {} — {} Hz, {} channels",
        output.device_name(),
        output.sample_rate() as u32,
        output.channels()
    );
    println!("preset: {}", preset.name);

    // Held for as long as the REPL runs: dropping it disconnects the keyboard
    // and stops the pedal slew's thread.
    let _live = match midi_in {
        Some(wanted) => Some(open_midi_in(&input, wanted.source.as_deref())?),
        None => None,
    };

    repl::run_at_level(&input, &preset, level_db).map_err(|e| format!("input error: {e}"))
}

/// `--midi-in`, on the one platform that has it.
#[derive(Clone, Debug, PartialEq)]
struct MidiIn {
    /// A case-insensitive substring of the source name, or `None` for all of
    /// them.
    source: Option<String>,
}

#[cfg(target_os = "macos")]
fn open_midi_in(
    input: &EventInput,
    wanted: Option<&str>,
) -> Result<piano_emulator::midi::live::LiveInput, String> {
    use piano_emulator::midi::live;
    let live = live::open(input.clone(), wanted, true).map_err(|e| e.to_string())?;
    match live.connected() {
        [] => println!("midi in: no sources connected"),
        names => println!("midi in: {} ({})", names.join(", "), live.protocol()),
    }
    if let Some(name) = live.virtual_destination() {
        println!("midi in: also listening as '{name}'");
    }
    Ok(live)
}

#[cfg(not(target_os = "macos"))]
fn open_midi_in(_input: &EventInput, _wanted: Option<&str>) -> Result<(), String> {
    Err("--midi-in needs Core MIDI, which is macOS only".to_string())
}

#[cfg(target_os = "macos")]
fn list_midi_sources() -> Result<(), String> {
    let sources = piano_emulator::midi::live::sources();
    if sources.is_empty() {
        println!("no MIDI sources");
        return Ok(());
    }
    for source in sources {
        match source.protocol {
            Some(protocol) => println!("  [{}] {} — {protocol}", source.index, source.name),
            None => println!("  [{}] {}", source.index, source.name),
        }
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn list_midi_sources() -> Result<(), String> {
    Err("--midi-list needs Core MIDI, which is macOS only".to_string())
}

/// The command line: flags anywhere, everything else positional.
struct Options {
    positional: Vec<String>,
    preset: Option<PathBuf>,
    vary: Option<f32>,
    seed: Option<u64>,
    write_preset: Option<PathBuf>,
    duration: Option<f32>,
    /// Master output level in dB; 0 is the calibrated instrument.
    level: f32,
    midi_in: Option<MidiIn>,
    midi_list: bool,
}

impl Options {
    fn parse(args: &[String]) -> Result<Options, String> {
        let mut options = Options {
            positional: Vec::new(),
            preset: None,
            vary: None,
            seed: None,
            write_preset: None,
            duration: None,
            level: 0.0,
            midi_in: None,
            midi_list: false,
        };
        let mut rest = args.iter();
        while let Some(arg) = rest.next() {
            match arg.as_str() {
                "--preset" => {
                    let path = rest.next().ok_or("--preset needs a file path")?;
                    options.preset = Some(PathBuf::from(path));
                }
                "--vary" => {
                    let value = rest.next().ok_or("--vary needs a number in 0..=1")?;
                    let amount: f32 = value
                        .parse()
                        .map_err(|_| format!("'{value}' is not a valid --vary amount"))?;
                    if !amount.is_finite() || !(0.0..=1.0).contains(&amount) {
                        return Err("--vary must be a finite number between 0 and 1".to_string());
                    }
                    options.vary = Some(amount);
                }
                "--seed" => {
                    let value = rest.next().ok_or("--seed needs an unsigned 64-bit integer")?;
                    let seed: u64 = value
                        .parse()
                        .map_err(|_| format!("'{value}' is not a valid u64 --seed"))?;
                    options.seed = Some(seed);
                }
                "--write-preset" => {
                    let path = rest.next().ok_or("--write-preset needs a file path")?;
                    options.write_preset = Some(PathBuf::from(path));
                }
                "--duration" => {
                    let value = rest.next().ok_or("--duration needs a number of seconds")?;
                    let seconds: f32 = value
                        .parse()
                        .map_err(|_| format!("'{value}' is not a number of seconds"))?;
                    if !seconds.is_finite() || seconds <= 0.0 {
                        return Err("--duration must be a positive number of seconds".to_string());
                    }
                    options.duration = Some(seconds);
                }
                "--level" => {
                    let value = rest.next().ok_or("--level needs a number of decibels")?;
                    let db: f32 = value
                        .parse()
                        .map_err(|_| format!("'{value}' is not a number of decibels"))?;
                    let (lo, hi) = piano_emulator::soundboard::OUTPUT_LEVEL_DB;
                    if !(lo..=hi).contains(&db) {
                        return Err(format!("--level must be between {lo} and {hi} dB"));
                    }
                    options.level = db;
                }
                "--midi-in" => {
                    // The source name is optional, so it is taken only when the
                    // next argument cannot be anything else: not a flag, and not
                    // a subcommand. `--midi-in` with nothing after it connects
                    // to every source.
                    let source = match rest.clone().next() {
                        Some(next)
                            if !next.starts_with('-') && !SUBCOMMANDS.contains(&next.as_str()) =>
                        {
                            rest.next().cloned()
                        }
                        _ => None,
                    };
                    options.midi_in = Some(MidiIn { source });
                }
                "--midi-list" => options.midi_list = true,
                "-h" | "--help" => return Err(USAGE.to_string()),
                other if other.starts_with('-') => {
                    return Err(format!("unknown option '{other}'\n{USAGE}"))
                }
                other => options.positional.push(other.to_string()),
            }
        }
        Ok(options)
    }

    fn variation(&self) -> Result<Option<Variation>, String> {
        match (self.vary, self.seed) {
            (None, None) => Ok(None),
            (None, Some(_)) => Err("--seed requires --vary <0..1>".to_string()),
            (Some(amount), None) if amount > 0.0 => {
                Err("--vary > 0 requires --seed <u64> for reproducible variation".to_string())
            }
            (Some(0.0), None) => Ok(None),
            (Some(amount), Some(seed)) => Ok(Some(Variation::new(amount, seed))),
            (Some(_), None) => unreachable!("--vary was validated to be in 0..=1"),
        }
    }

    fn take_positional(&mut self, index: usize, missing: &str) -> Result<String, String> {
        self.positional
            .get(index)
            .cloned()
            .ok_or_else(|| format!("{missing}\n{USAGE}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options, String> {
        let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        Options::parse(&owned)
    }

    #[test]
    fn vary_requires_seed_when_positive() {
        let opts = parse(&["preset", "out.toml", "--vary", "0.5"]).unwrap();
        assert!(opts.variation().is_err());

        let opts_zero = parse(&["preset", "out.toml", "--vary", "0"]).unwrap();
        assert_eq!(opts_zero.variation().unwrap(), None);

        let opts_zero_seeded = parse(&["preset", "out.toml", "--vary", "0", "--seed", "7"]).unwrap();
        assert_eq!(
            opts_zero_seeded.variation().unwrap(),
            Some(Variation::new(0.0, 7))
        );

        let opts_seed_only = parse(&["preset", "out.toml", "--seed", "7"]).unwrap();
        assert!(opts_seed_only.variation().is_err());

        assert!(parse(&["preset", "out.toml", "--vary", "1.5"]).is_err());
        assert!(parse(&["preset", "out.toml", "--vary", "-0.1"]).is_err());
        assert!(parse(&["preset", "out.toml", "--vary", "nan"]).is_err());
    }

    #[test]
    fn write_preset_rejected_outside_render() {
        let args: Vec<String> = ["preset", "out.toml", "--write-preset", "other.toml"]
            .into_iter()
            .map(String::from)
            .collect();
        let err = run(&args).unwrap_err();
        assert!(err.contains("--write-preset"), "unexpected error: {err}");
    }
}
