//! What a preset has to pass before it is shipped: each measurement and its bar,
//! once. `piano-tuner retune` runs them on what it is about to write, and the
//! gates of the same names in `tuner/tests/` on what is in `presets/`.
//!
//! A check returns what is wrong, by how much and against which bar; nothing
//! wrong is an empty list. The bars are the owner's (`DECISIONS.md`).

use std::path::{Path, PathBuf};

use piano_emulator::preset::Preset;

use crate::error::Result;
use crate::register::{presence_column_name, PresenceBoard, PresenceVerdict, Register};
use crate::SampleLibrary;

pub mod body;
pub mod image;
pub mod level;
pub mod melody;
pub mod modes;
pub mod pitch;
pub mod ring;
pub mod segments;
pub mod tail;

/// Every preset in `presets/`.
pub const SHIPPED: [&str; 11] = [
    "bright-stage",
    "concert-grand-d",
    "default",
    "felt-intimate",
    "felt-upright",
    "fortepiano",
    "salamander-c5",
    "small-grand",
    "upright-parlour",
    "vintage-honkytonk",
    "warm-grand",
];

fn repo() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
}

/// A preset as it ships.
pub fn shipped(name: &str) -> Preset {
    Preset::load(&repo().join(format!("presets/{name}.toml"))).expect("a shipped preset loads")
}

/// A preset fitted on recordings that are to be had, and how it is retuned.
pub struct Plan {
    pub name: &'static str,
    /// Its library, under `data/`.
    library: &'static str,
    /// The piano whose evenness it is held to.
    pub piano: &'static level::Piano,
    /// Whether `fit --stage presence` closes it again. It continues its own
    /// closure, and on `salamander-c5` a second run puts C4 over a melody bar.
    pub presence: bool,
    /// Whether the library has the release recordings `notes.duplex` is read off.
    /// Without them there are no segments, and the stage is not run.
    pub releases: bool,
    /// Whether the strike's velocity law is fitted on this library: its strike
    /// column reads the piano's room or editing on the other two
    /// (`DECISIONS.md` 528, 674).
    pub law: bool,
    /// How far up its held notes are closed on the recordings and read.
    pub ring: ring::Ring,
    /// Cells of `notes.partial_sigma_scale` set by hand over what the ring stage
    /// asks: key, partial, value.
    pub decays: &'static [(u8, usize, f32)],
    /// Whether it is Salamander: the presence and melody boards' bars are that
    /// library's layer-to-layer scatter, and the late ring's its own readings.
    pub is_salamander: bool,
}

pub const PLANS: [Plan; 4] = [
    Plan {
        name: "salamander-c5",
        library: "salamander/SalamanderGrandPiano-V3+20200602.sfz",
        piano: &level::SALAMANDER,
        presence: false,
        releases: true,
        law: true,
        // Above A4 few of its recordings outlast the window, and those from C6 up
        // end before the stage can read them (`DECISIONS.md` 683).
        ring: ring::Ring {
            fitted_to: 69,
            recorded_to: 75,
            fewest: 15,
            even_to: 80,
            under_db: 8.0,
        },
        // The stage asks for about 0.89. Above 0.75 a pedal 1e-6 off its stop moves
        // the released note by more than the 0.10 dB that `engine/tests/dampers.rs`
        // allows (`DECISIONS.md` 683).
        decays: &[(48, 2, 0.70)],
        is_salamander: true,
    },
    Plan {
        name: "upright-parlour",
        library: "vcsl-knight-upright/vcsl-knight-upright.sfz",
        piano: &level::KNIGHT,
        presence: true,
        releases: true,
        law: false,
        ring: ring::Ring {
            fitted_to: 95,
            recorded_to: 93,
            fewest: 30,
            even_to: 95,
            under_db: 9.0,
        },
        decays: &[],
        is_salamander: false,
    },
    Plan {
        name: "concert-grand-d",
        library: "bitklavier-piano-bar/bitklavier-piano-bar.sfz",
        piano: &level::SALAMANDER,
        presence: true,
        releases: true,
        law: false,
        ring: ring::Ring {
            fitted_to: 95,
            recorded_to: 93,
            fewest: 20,
            even_to: 95,
            under_db: 8.0,
        },
        decays: &[],
        is_salamander: false,
    },
    Plan {
        name: "small-grand",
        library: "headroom-piano/headroom-piano.sfz",
        piano: &level::SALAMANDER,
        presence: true,
        releases: false,
        law: false,
        ring: ring::Ring {
            fitted_to: 95,
            recorded_to: 93,
            fewest: 20,
            even_to: 95,
            under_db: 8.0,
        },
        decays: &[],
        is_salamander: false,
    },
];

pub fn plan_for(name: &str) -> Option<&'static Plan> {
    PLANS.iter().find(|plan| plan.name == name)
}

impl Plan {
    /// The library where this repository keeps it.
    pub fn sfz(&self) -> PathBuf {
        repo().join("data").join(self.library)
    }

    /// Everything wrong with `preset`, the other presets being as shipped.
    pub fn faults(&self, preset: &Preset, sfz: &Path) -> Result<Vec<String>> {
        let library = SampleLibrary::from_sfz(sfz)?;
        let name = self.name;
        let levels = level::engine_levels(preset);
        let mut faults: Vec<String> = level::complaints(&levels, self.piano, &[])
            .into_iter()
            .map(|line| format!("{name}: {line}"))
            .collect();
        if self.releases {
            faults.extend(segments::faults(name, preset, &library));
        } else if preset.notes.duplex.iter().any(|row| !row.is_empty()) {
            faults.push(format!("{name}: segments, and no release recording to read them off"));
        }
        faults.extend(image::faults(name, preset));
        faults.extend(among_the_others(name, preset));
        faults.extend(body::ring_faults(name, preset));
        faults.extend(body::spill_faults(name, preset));
        faults.extend(ring::faults(name, preset, &library, &self.ring)?);
        faults.extend(ring::step_faults(name, preset, &self.ring));
        faults.extend(tail::faults(name, preset));
        faults.extend(modes::cells_over_the_bar(name, preset));
        faults.extend(pitch::faults(name, preset, &library));
        let board = crate::register::measure_presence_uncached(
            preset,
            sfz,
            &crate::register::VELOCITIES,
        )?;
        faults.extend(fundamentals_faults(name, &board));
        if self.is_salamander {
            faults.extend(body::salamanders_ring_faults(name, preset));
            faults.extend(body::thump_faults(name, preset));
            faults.extend(melody::faults(name, preset, sfz));
            faults.extend(salamanders_presence_faults(&board));
        }
        Ok(faults)
    }
}

/// The image's two bars on several presets together, with `preset` in the place
/// of the one it would replace and the rest as shipped: it is what the gates in
/// `tuner/tests/stereo_image.rs` will read once it is saved.
pub fn among_the_others(name: &str, preset: &Preset) -> Vec<String> {
    let of = |other: &str| if other == name { preset.clone() } else { shipped(other) };
    let mut faults = Vec::new();
    if image::TUNE_TRIO.contains(&name) {
        let steps: Vec<f64> =
            image::TUNE_TRIO.iter().flat_map(|other| image::tune_steps_db(&of(other))).collect();
        faults.extend(image::tune_faults(&steps));
    }
    faults.extend(image::order_faults(|other| image::chord(&of(other))));
    faults
}

/// A preset's second partial stands where its recordings have it against the
/// fundamental, over the strike, within 4 dB on average in each register. Fitted
/// on the mono sum of a spaced pair these were up to 16 dB off (`DECISIONS.md`
/// 671, 674).
pub fn fundamentals_faults(name: &str, board: &PresenceBoard) -> Vec<String> {
    let mut read = 0;
    let mut faults = Vec::new();
    for v in board.all() {
        if presence_column_name(v.column) != "p2 re p1 0-100 ms"
            || !matches!(v.register, Register::Bass | Register::Tenor | Register::Treble)
        {
            continue;
        }
        read += 1;
        let line = format!(
            "{name}, {}: second partial {:.2} dB off (limit 4), read in {} of {} cells",
            v.register.name(),
            v.value,
            v.read,
            v.cells
        );
        println!("{line}");
        if !(v.read > 0 && v.read == v.cells && v.value < 4.0) {
            faults.push(line);
        }
    }
    if read != 3 {
        faults.push(format!("{name}: the second partial was read in {read} registers of 3"));
    }
    faults
}

/// Every recorded key of Salamander from A1 up at every velocity is read, and
/// every gated column is inside its bar. That library has every third key, 26
/// of them from A1.
pub fn salamanders_presence_faults(board: &PresenceBoard) -> Vec<String> {
    let verdicts = board.verdicts();
    let (cells, wanted) = (board.cells.len(), 26 * crate::register::VELOCITIES.len());
    let mut faults = Vec::new();
    if cells != wanted || verdicts.len() != 2 {
        faults.push(format!(
            "the presence board has {cells} cells of {wanted} and {} verdicts of 2",
            verdicts.len()
        ));
    }
    for v in &verdicts {
        let cells = board.cells.iter().filter(|c| Register::of(c.key) == v.register).count();
        if v.read != cells || !v.pass {
            faults.push(format!("{}, {cells} cells there", presence_line(v)));
        }
    }
    faults
}

pub fn presence_line(v: &PresenceVerdict) -> String {
    format!(
        "{} {}: mean |engine - recording| {:.2} dB (signed {:+.2}) over {} cells against a bar of {:.2}",
        v.register.name(),
        presence_column_name(v.column),
        v.value,
        v.signed,
        v.read,
        v.bar
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_in_the_directory_is_checked() {
        let dir = std::fs::read_dir(repo().join("presets")).expect("presets/");
        let mut names: Vec<String> = dir
            .filter_map(|entry| entry.expect("an entry").file_name().into_string().ok())
            .filter_map(|file| Some(file.strip_suffix(".toml")?.to_owned()))
            .collect();
        names.sort();
        assert_eq!(names, SHIPPED);
        assert!(PLANS.iter().all(|plan| SHIPPED.contains(&plan.name)));
    }

    /// The engine renders nothing on one key of the tenor: what is left is on its
    /// recording, and that is not enough.
    #[test]
    fn a_key_whose_second_partial_was_not_read_is_a_fault() {
        use crate::register::{PresenceCell, PresenceReading, PRESENCE_COLUMNS};
        let reading = |v: f64| PresenceReading {
            value_db: [v; PRESENCE_COLUMNS],
            level_db: [-10.0; PRESENCE_COLUMNS],
        };
        let faults = |tenor: f64| {
            let cell = |key, engine| PresenceCell {
                key,
                velocity: 80,
                engine: reading(engine),
                recording: reading(-20.0),
                take: reading(-21.0),
            };
            let cells = [(40, -20.0), (60, -20.0), (62, tenor), (78, -20.0)];
            let cells = cells.map(|(key, engine)| cell(key, engine)).to_vec();
            fundamentals_faults("x", &PresenceBoard { cells })
        };
        assert_eq!(faults(-20.0), [""; 0]);
        let said = faults(f64::NAN);
        assert!(said.len() == 1 && said[0].contains("1 of 2 cells"), "{said:?}");
    }

    /// The next `retune` sets the cells that ship.
    #[test]
    fn a_shipped_preset_has_its_plans_own_cells() {
        for plan in &PLANS {
            let rows = shipped(plan.name).notes.partial_sigma_scale;
            for &(key, partial, scale) in plan.decays {
                let row = &rows[usize::from(key - crate::preset::LOWEST_KEY)];
                assert_eq!(row.get(partial - 1), Some(&scale), "{} key {key}", plan.name);
            }
        }
    }
}
