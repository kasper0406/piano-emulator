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
use std::collections::VecDeque;
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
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
    let subcommand = options.positional.first().cloned();

    // Validate flag combinations before any platform-specific dispatch (such as
    // `--midi-list`) so usage errors are never masked by hardware errors.
    let variation = options.variation()?;
    if options.write_preset.is_some() && subcommand.as_deref() != Some("render") {
        return Err(format!("--write-preset is only supported with 'render'\n{USAGE}"));
    }
    if options.midi_list {
        if !options.positional.is_empty()
            || options.preset.is_some()
            || options.vary.is_some()
            || options.seed.is_some()
            || options.duration.is_some()
            || options.level.is_some()
            || options.midi_in.is_some()
        {
            return Err(format!(
                "--midi-list cannot be combined with playback or rendering options\n{USAGE}"
            ));
        }
        return list_midi_sources();
    }
    if options.midi_in.is_some() && !options.positional.is_empty() {
        return Err(format!(
            "--midi-in plays live; it does nothing for '{}'\n{USAGE}",
            options.positional[0]
        ));
    }

    // Validate render output collision before loading presets or opening files.
    if subcommand.as_deref() == Some("render") {
        let out = options.take_positional(1, "render needs an output .wav path")?;
        if let Some(preset_out) = &options.write_preset {
            if paths_collide(Path::new(&out), preset_out) {
                return Err(format!(
                    "--write-preset path '{}' must differ from render output '{out}'",
                    preset_out.display()
                ));
            }
        }
    }

    let base_preset = match &options.preset {
        Some(path) => Preset::load(path).map_err(|e| format!("{}: {e}", path.display()))?,
        None => Preset::default(),
    };
    let preset = match variation {
        Some(variation) => base_preset
            .varied(variation)
            .map_err(|e| format!("could not vary preset: {e}"))?,
        None => base_preset,
    };

    match subcommand.as_deref() {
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
            let level_db = options.level.unwrap_or(0.0);
            render_to_wav_at_level(
                &PathBuf::from(&out),
                &preset,
                &events,
                duration,
                level_db,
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
        None => play(preset, options.midi_in.take(), options.level.unwrap_or(0.0)),
    }
}

/// Resolves a destination path in POSIX filesystem order without creating it:
/// expands symlinks component by component (including symlinked parent
/// directories preceding `..`, e.g. `alias/../take.wav`, and dangling symlinks
/// pointing at not-yet-created output files).
fn resolve_dest_path(path: &Path) -> PathBuf {
    let mut resolved = if path.is_absolute() {
        PathBuf::new()
    } else if let Ok(cwd) = std::env::current_dir() {
        std::fs::canonicalize(&cwd).unwrap_or(cwd)
    } else {
        PathBuf::new()
    };

    let mut queue: VecDeque<OsString> = VecDeque::new();
    push_components_front(&mut queue, path);

    let mut symlink_hops = 0usize;
    while let Some(part) = queue.pop_front() {
        if part == "/" {
            resolved = PathBuf::from("/");
            continue;
        }
        if part == "." || part.is_empty() {
            continue;
        }
        if part == ".." {
            resolved.pop();
            continue;
        }
        resolved.push(&part);
        if symlink_hops < 40 {
            if let Ok(meta) = std::fs::symlink_metadata(&resolved) {
                if meta.file_type().is_symlink() {
                    if let Ok(target) = std::fs::read_link(&resolved) {
                        symlink_hops += 1;
                        resolved.pop();
                        if target.is_absolute() {
                            resolved = PathBuf::from("/");
                        }
                        push_components_front(&mut queue, &target);
                    }
                }
            }
        }
    }
    resolved
}

fn push_components_front(queue: &mut VecDeque<OsString>, path: &Path) {
    let mut items: Vec<OsString> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => items.push(p.as_os_str().to_os_string()),
            Component::RootDir => items.push(OsString::from("/")),
            Component::CurDir => {}
            Component::ParentDir => items.push(OsString::from("..")),
            Component::Normal(s) => items.push(s.to_os_string()),
        }
    }
    for item in items.into_iter().rev() {
        queue.push_front(item);
    }
}

/// Returns true if two output paths refer to the same destination (identical
/// text, equivalent relative/normalized spellings, symlinked aliases, or the
/// same existing filesystem object).
fn paths_collide(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if resolve_dest_path(a) == resolve_dest_path(b) {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
    }
    false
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
    for (name, status) in live.refused() {
        eprintln!("midi in: could not connect to '{name}' (OSStatus {status})");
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
    /// Master output level in dB (`None` uses 0 dB, the calibrated instrument).
    level: Option<f32>,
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
            level: None,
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
                    options.level = Some(db);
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

    #[test]
    fn midi_list_validates_incompatible_options_first() {
        for bad in [
            vec!["--midi-list", "--seed", "42"],
            vec!["--midi-list", "--write-preset", "out.toml"],
            vec!["--midi-list", "--vary", "0.5", "--seed", "1"],
            vec!["--midi-list", "--level", "0"],
        ] {
            let args: Vec<String> = bad.into_iter().map(String::from).collect();
            let err = run(&args).unwrap_err();
            assert!(
                !err.contains("macOS only"),
                "usage error was masked by platform error: {err}"
            );
        }
    }

    #[test]
    fn render_rejects_coincident_wav_and_write_preset_paths() {
        let tmp = std::env::temp_dir().join(format!(
            "piano_emulator_collide_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let wav = tmp.join("take.wav");
        let dot_wav = tmp.join("./take.wav");

        assert!(paths_collide(&wav, &wav));
        assert!(paths_collide(&wav, &dot_wav));

        #[cfg(unix)]
        {
            // Dangling symlink pointing to not-yet-created `take.wav` must collide
            // before either file is opened.
            let dangling = tmp.join("dangling.toml");
            std::os::unix::fs::symlink(&wav, &dangling).unwrap();
            assert!(
                paths_collide(&wav, &dangling),
                "dangling symlink to target wav must collide"
            );
            let dangling_args: Vec<String> = [
                "render",
                wav.to_str().unwrap(),
                "demo",
                "--duration",
                "0.01",
                "--write-preset",
                dangling.to_str().unwrap(),
            ]
            .into_iter()
            .map(String::from)
            .collect();
            let err = run(&dangling_args).unwrap_err();
            assert!(err.contains("must differ"), "unexpected error: {err}");
            assert!(!wav.exists(), "render must not create target on collision");

            // Symlinked directory followed by `..` (`dir_alias/../take.wav` -> `actual/take.wav`)
            // must follow the symlink before folding `..`, matching POSIX kernel resolution.
            let actual_sub = tmp.join("actual/sub");
            std::fs::create_dir_all(&actual_sub).unwrap();
            let dir_alias = tmp.join("dir_alias");
            std::os::unix::fs::symlink(&actual_sub, &dir_alias).unwrap();
            let actual_wav = tmp.join("actual/take.wav");
            let via_parent_wav = dir_alias.join("../take.wav");
            assert!(
                paths_collide(&actual_wav, &via_parent_wav),
                "symlinked dir + '..' must collide with actual/take.wav"
            );
            let parent_args: Vec<String> = [
                "render",
                actual_wav.to_str().unwrap(),
                "demo",
                "--duration",
                "0.01",
                "--write-preset",
                via_parent_wav.to_str().unwrap(),
            ]
            .into_iter()
            .map(String::from)
            .collect();
            let err = run(&parent_args).unwrap_err();
            assert!(err.contains("must differ"), "unexpected error: {err}");
            assert!(
                !actual_wav.exists(),
                "render must not create actual/take.wav on symlink/.. collision"
            );

            std::fs::write(&wav, b"keep").unwrap();
            let link = tmp.join("alias.toml");
            std::os::unix::fs::symlink(&wav, &link).unwrap();
            assert!(paths_collide(&wav, &link));
        }

        let args: Vec<String> = [
            "render",
            wav.to_str().unwrap(),
            "demo",
            "--write-preset",
            dot_wav.to_str().unwrap(),
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let err = run(&args).unwrap_err();
        assert!(err.contains("must differ"), "unexpected error: {err}");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
