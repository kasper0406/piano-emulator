//! A partial's late pitch, and its beat, against the pianos' own recordings
//! (`piano_tuner::checks::pitch`, `DECISIONS.md` 625). The data-free half is
//! `partial_modes.rs`.
//!
//! Skips without the library it reads, like every other test here that needs
//! one, and is release-only like `tuner/tests/calibration.rs`'s gates.

use piano_tuner::checks::{pitch, plan_for, shipped};
use piano_tuner::SampleLibrary;

/// On the instrument each measured preset was fitted from.
#[test]
#[cfg_attr(debug_assertions, ignore = "a release-mode measurement")]
fn a_measured_presets_partials_hold_their_pitch_as_its_recordings_do() {
    for name in ["salamander-c5", "upright-parlour", "small-grand"] {
        let sfz = plan_for(name).expect("a measured preset").sfz();
        if !sfz.exists() {
            eprintln!("no {} in this tree; skipping {name}", sfz.display());
            continue;
        }
        let library = SampleLibrary::from_sfz(&sfz).expect("the library loads");
        let faults = pitch::faults(name, &shipped(name), &library);
        assert!(faults.is_empty(), "{}", faults.join("\n"));
    }
}
