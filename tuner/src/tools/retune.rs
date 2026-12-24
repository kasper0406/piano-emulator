//! `piano-tuner retune` — the closing stages of a measured preset, in the one
//! order that is right, and the gates it then has to pass.
//!
//! ```sh
//! piano-tuner retune data/salamander/SalamanderGrandPiano-V3+20200602.sfz \
//!     --preset in.toml --out out.toml
//! ```
//!
//! What a note is made of (`survey`, `fit --stage partials`, `fit`,
//! `sympathetic`, `tail`) is fitted before this and is not run here. This is for
//! after any of that, or after the engine's own sound, has changed.
//!
//! # The order
//!
//! | stage | writes | and reads |
//! |---|---|---|
//! | level | each key's level | the whole note, so whatever changes a note comes before a level run |
//! | presence, where planned | each key's partials | the note at its own level, which it holds: after a level run |
//! | board | the ring's level, then the plate's width | both against the note as presence leaves it, and in turn until the ring stays: each is read with the other in place |
//! | ring | each partial's decay | what is left of a held note after 2 to 8 s, which presence does not read and would undo |
//! | level again | each key's level | the board moves a soft top note by decibels, and a decay changes how much of a note there is |
//! | segments, where there are release recordings | `notes.duplex` | the release recordings, then each segment against its note at its *level* |
//! | level, last | each key's level | with the segments gone a note can have lost 2 dB |
//! | velocity law, where planned | the strike noise's slope | the finished note; it turns about velocity 90, near where the level is read, so it moves no level |
//!
//! Which preset gets which stage is [`PLANS`](piano_tuner::checks::PLANS), not a
//! flag. One run of `level` moves a key by its rail at most and is repeated while
//! a key is on it. `segments` only takes away, and takes a little more off a
//! close pair every time, so it never starts from a capped table: the one that
//! `sympathetic --only duplex` writes is fitted again first.
//!
//! # What is written
//!
//! Nothing, unless every check in [`piano_tuner::checks`] passes: they are the
//! test suite's own. They are not all of the suite, which has boards that take
//! minutes; run it on the preset once it is in `presets/`.

use std::path::{Path, PathBuf};

use piano_emulator::preset::Preset;
use piano_tuner::checks::{plan_for, Plan, PLANS};
use piano_tuner::estimate::presence::LOWEST_CLOSED_KEY;
use piano_tuner::preset::LOWEST_KEY;
use piano_tuner::SampleLibrary;

use super::{board, fit, level, noise, sympathetic};

/// Closures of one `level` run, and how many runs a key on its rail may ask for.
const LEVEL_PASSES: usize = 3;
const LEVEL_RUNS: usize = 4;

const USAGE: &str =
    "usage: retune <library.sfz> --preset <in.toml> --out <out.toml> [--refused <file>]";

pub fn run(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let (mut sfz, mut preset, mut out, mut refused) = (None, None, None, None);
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let slot = match arg.as_str() {
            "--preset" => &mut preset,
            "--out" => &mut out,
            "--refused" => &mut refused,
            flag if flag.starts_with("--") => return Err(format!("{flag}? {USAGE}").into()),
            _ => {
                if sfz.replace(PathBuf::from(arg)).is_some() {
                    return Err(USAGE.into());
                }
                continue;
            }
        };
        *slot = Some(PathBuf::from(args.next().ok_or(USAGE)?));
    }
    let (Some(sfz), Some(preset), Some(out)) = (sfz, preset, out) else {
        return Err(USAGE.into());
    };

    if let Some(taken) = refused.iter().find(|path| path.exists() || same_file(path, &out)) {
        return Err(format!("--refused {}: it wants a file of its own", taken.display()).into());
    }

    let was = Preset::load(&preset)?;
    let Some(plan) = plan_for(&was.name) else {
        let known: Vec<&str> = PLANS.iter().map(|p| p.name).collect();
        return Err(format!("{:?} is not a measured preset: {}", was.name, known.join(", ")).into());
    };
    if sfz.file_name() != plan.sfz().file_name() {
        return Err(format!("{} is fitted on {}", plan.name, plan.sfz().display()).into());
    }
    if plan.is_salamander && !was.soundboard.open_plate.sub_fundamental_hpf {
        return Err(format!(
            "{}: soundboard.open_plate.sub_fundamental_hpf is off, and no stage sets it: its \
             gate would refuse the result",
            plan.name
        )
        .into());
    }
    let data = sfz.parent().ok_or(USAGE)?;
    let library = SampleLibrary::from_sfz(&sfz)?;

    let mut now = levelled(data, &sfz, was.clone())?;
    if plan.presence {
        let mut row = piano_tuner::preset::Preset::from_toml(&now.to_toml())?;
        fit::presence::close_presence(&mut row, &library, &[]);
        now = Preset::from_toml(&row.to_toml())?;
    }
    board::set(&mut now, &library, &sfz, plan)?;
    let mut row = piano_tuner::preset::Preset::from_toml(&now.to_toml())?;
    let ring_keys: Vec<u8> = (LOWEST_CLOSED_KEY..=plan.ring.fitted_to).collect();
    fit::ring::close_ring(&mut row, &library, &ring_keys)?;
    for &(key, partial, scale) in plan.decays {
        let cells = &mut row.notes.partial_sigma_scale[usize::from(key - LOWEST_KEY)];
        cells.resize(cells.len().max(partial), 1.0);
        println!("{key:>5}  p{partial} {:.2} to {scale:.2}, set by hand (checks::PLANS)", cells[partial - 1]);
        cells[partial - 1] = scale;
    }
    now = levelled(data, &sfz, Preset::from_toml(&row.to_toml())?)?;
    if plan.releases {
        let mut row = piano_tuner::preset::Preset::from_toml(&now.to_toml())?;
        row.notes.duplex = sympathetic::fit_duplex(&library, &row)?;
        fit::segments::cap_segments(&mut row, &library, &[])?;
        now = levelled(data, &sfz, Preset::from_toml(&row.to_toml())?)?;
    }
    if plan.law {
        now = noise::fit_velocity_law(data, &sfz, &now)?.ok_or("the velocity law did not fit")?;
    }

    let width = |p: &Preset| p.soundboard.open_plate.stereo_width;
    let segments = |p: &Preset| p.notes.duplex.iter().map(Vec::len).sum::<usize>();
    println!(
        "\n== {}: body_mix {:.2} -> {:.2}, stereo_width {:.2} -> {:.2}, strike velocity_db \
         {:.2} -> {:.2}, segments {} -> {} ==\n",
        plan.name,
        was.soundboard.body_mix,
        now.soundboard.body_mix,
        width(&was),
        width(&now),
        was.noise.strike.velocity_db,
        now.noise.strike.velocity_db,
        segments(&was),
        segments(&now),
    );
    check_and_save(&out, &now, plan, &sfz)
        .map_err(|refusal| kept(refusal.to_string(), &now, refused.as_deref()))?;
    println!("\nevery check passes: wrote {}", out.display());
    Ok(())
}

/// Whether two names, of files that need not be there yet, are one file's. Names
/// that differ in case alone are one on a Mac, and taken for one everywhere.
fn same_file(a: &Path, b: &Path) -> bool {
    let folder = |path: &Path| {
        let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        folder.canonicalize().unwrap_or_else(|_| folder.to_owned())
    };
    let name = |path: &Path| path.file_name().map(|name| name.to_ascii_lowercase());
    name(a) == name(b) && folder(a) == folder(b)
}

/// Writes what was refused where it was asked for, for the stages that may still
/// mend it, and says so after the reason.
fn kept(refusal: String, preset: &Preset, at: Option<&Path>) -> String {
    let Some(at) = at else { return refusal };
    match replace(at, &preset.to_toml()) {
        Ok(()) => format!("{refusal}\nwhat was refused is in {}", at.display()),
        Err(e) => format!("{refusal}\nwhat was refused is lost, {}: {e}", at.display()),
    }
}

/// The one way out of this command.
fn check_and_save(
    out: &Path,
    preset: &Preset,
    plan: &Plan,
    sfz: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    // What is checked is the file, as it will be read back.
    let preset = Preset::from_toml(&preset.to_toml())?;
    Ok(save_if_sound(out, &preset, &plan.faults(&preset, sfz)?)?)
}

fn save_if_sound(out: &Path, preset: &Preset, faults: &[String]) -> Result<(), String> {
    if !faults.is_empty() {
        let (path, n) = (out.display(), faults.len());
        return Err(format!("{path} not written, {n} checks failed:\n  {}", faults.join("\n  ")));
    }
    replace(out, &preset.to_toml()).map_err(|e| format!("{}: {e}", out.display()))
}

fn levelled(
    data: &Path,
    sfz: &Path,
    mut preset: Preset,
) -> Result<Preset, Box<dyn std::error::Error>> {
    for _ in 0..LEVEL_RUNS {
        let (next, capped) = level::level(data, sfz, preset, LEVEL_PASSES)?;
        preset = next;
        if !capped {
            break;
        }
    }
    Ok(preset)
}

/// Writes beside `path` and renames, so that what was there is there until all
/// of what replaces it is.
fn replace(path: &Path, text: &str) -> std::io::Result<()> {
    let mut beside = path.as_os_str().to_owned();
    beside.push(format!(".{}.tmp", std::process::id()));
    let beside = PathBuf::from(beside);
    std::fs::write(&beside, text)
        .and_then(|()| std::fs::rename(&beside, path))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&beside);
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_replaced_whole_or_left_alone() {
        let dir = std::env::temp_dir().join(format!("retune-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let path = dir.join("out.toml");
        std::fs::write(&path, "old").expect("writes");
        let read = || std::fs::read_to_string(&path).expect("reads");
        let preset = Preset::default();
        let said = save_if_sound(&path, &preset, &["ring -37.9 dB, bar -36".into()]);
        assert!(said.is_err_and(|said| said.contains("ring -37.9 dB, bar -36")));
        assert_eq!(read(), "old");
        save_if_sound(&path, &preset, &[]).expect("saves");
        assert_eq!(read(), preset.to_toml());
        // What is refused goes where it was asked for, and the reason comes first.
        let aside = dir.join("refused.toml");
        assert_eq!(kept("why".into(), &preset, None), "why");
        assert!(kept("why".into(), &preset, Some(&aside)).starts_with("why\n"));
        assert_eq!(std::fs::read_to_string(&aside).expect("reads"), preset.to_toml());
        assert!(kept("why".into(), &preset, Some(&dir)).starts_with("why\n"));
        std::fs::remove_file(&aside).expect("removes");
        // A directory in the way: the rename fails and nothing is left behind.
        assert!(replace(&dir, "new").is_err());
        assert_eq!(std::fs::read_dir(&dir).expect("lists").count(), 1);
        std::fs::remove_dir_all(&dir).expect("removes the scratch directory");
    }

    /// The real checks between a finished preset and its file. The stages before
    /// them take most of an hour and are not run here.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "the checks are only meaningful in --release")]
    #[cfg_attr(all(not(vcsl), not(debug_assertions)), ignore = "needs data/vcsl-knight-upright")]
    fn a_preset_that_fails_a_check_leaves_the_file_that_was_there() {
        let plan = plan_for("upright-parlour").expect("a measured preset");
        let path = std::env::temp_dir().join(format!("checked-{}.toml", std::process::id()));
        std::fs::write(&path, "old").expect("writes");
        let read = || std::fs::read_to_string(&path).expect("reads");
        let shipped = piano_tuner::checks::shipped(plan.name);
        let mut faint = shipped.clone();
        faint.soundboard.body_mix = 0.1;
        let said = check_and_save(&path, &faint, plan, &plan.sfz()).expect_err("refused");
        assert!(said.to_string().contains("not written"), "{said}");
        assert_eq!(read(), "old");
        check_and_save(&path, &shipped, plan, &plan.sfz()).expect("saves");
        assert_eq!(read(), shipped.to_toml());
        std::fs::remove_file(&path).expect("removes");
    }

    #[test]
    fn one_file_by_two_names_is_one_file() {
        let dir = std::env::temp_dir().join(format!("same-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).expect("a scratch directory");
        let out = dir.join("out.toml");
        for other in ["sub/../out.toml", "./out.toml", "Out.toml"] {
            assert!(same_file(&out, &dir.join(other)), "{other}");
        }
        for other in ["sub/out.toml", "other.toml"] {
            assert!(!same_file(&out, &dir.join(other)), "{other}");
        }
        assert!(same_file(Path::new("x.toml"), Path::new("./x.toml")));
        assert!(!same_file(Path::new("/nowhere/x.toml"), Path::new("x.toml")));
        std::fs::remove_dir_all(&dir).expect("removes the scratch directory");
    }

    /// Refused before anything is rendered, with the file that is there untouched.
    #[test]
    fn a_preset_nobody_measured_or_the_wrong_library_is_refused() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let retune = |sfz: &str, preset: &str| {
            let preset = repo.join(preset).display().to_string();
            let args = [sfz, "--preset", &preset, "--out", "/nonexistent/out.toml"];
            run(args.map(String::from).to_vec()).expect_err("refused").to_string()
        };
        // Nor is a file that is there given to `--refused`: it may be the input.
        let taken = repo.join("presets/default.toml").display().to_string();
        let args = ["any.sfz", "--preset", &taken, "--out", "/nonexistent/out.toml", "--refused", &taken];
        let said = run(args.map(String::from).to_vec()).expect_err("refused").to_string();
        assert!(said.contains("a file of its own"), "{said}");
        let said = retune("any.sfz", "presets/default.toml");
        assert!(said.contains("not a measured preset"), "{said}");
        let said = retune("any.sfz", "presets/upright-parlour.toml");
        assert!(said.contains("vcsl-knight-upright.sfz"), "{said}");
        let mut unfiltered = Preset::load(&repo.join("presets/salamander-c5.toml")).expect("loads");
        unfiltered.soundboard.open_plate.sub_fundamental_hpf = false;
        let path = std::env::temp_dir().join(format!("unfiltered-{}.toml", std::process::id()));
        unfiltered.save(&path).expect("saves");
        let said = retune("SalamanderGrandPiano-V3+20200602.sfz", &path.display().to_string());
        std::fs::remove_file(&path).expect("removes");
        assert!(said.contains("sub_fundamental_hpf is off"), "{said}");
    }
}
