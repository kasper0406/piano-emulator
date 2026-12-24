//! **A held note rings on neither longer than the piano's nor much shorter**
//! (`DECISIONS.md` 683). The measurement and its bars are
//! `piano_tuner::checks::ring`'s; each piano's own are in `checks::PLANS`.

use piano_tuner::checks::{plan_for, ring, shipped, PLANS};
use piano_tuner::SampleLibrary;

fn a_held_note_is_as_its_recording(name: &str) {
    let plan = plan_for(name).expect("a measured preset");
    let library = SampleLibrary::from_sfz(plan.sfz()).expect("the library loads");
    let faults = ring::faults(name, &shipped(name), &library, &plan.ring).expect("the recordings load");
    assert!(faults.is_empty(), "{faults:#?}");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(all(not(bitklavier), not(debug_assertions)), ignore = "needs data/bitklavier-piano-bar")]
fn what_is_left_of_a_held_note_on_the_grand_is_what_its_recording_has() {
    a_held_note_is_as_its_recording("concert-grand-d");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(all(not(vcsl), not(debug_assertions)), ignore = "needs data/vcsl-knight-upright")]
fn what_is_left_of_a_held_note_on_the_upright_is_what_its_recording_has() {
    a_held_note_is_as_its_recording("upright-parlour");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
#[cfg_attr(all(not(salamander), not(debug_assertions)), ignore = "needs data/salamander")]
fn what_is_left_of_a_held_note_on_salamander_is_what_its_recording_has() {
    a_held_note_is_as_its_recording("salamander-c5");
}

/// Needs no library.
#[test]
#[cfg_attr(debug_assertions, ignore = "the gate is only meaningful in --release")]
fn neighbouring_keys_hold_alike() {
    let faults: Vec<String> = PLANS
        .iter()
        .flat_map(|plan| ring::step_faults(plan.name, &shipped(plan.name), &plan.ring))
        .collect();
    assert!(faults.is_empty(), "{faults:#?}");
}
