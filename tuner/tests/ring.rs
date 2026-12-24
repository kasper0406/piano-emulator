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
#[cfg_attr(all(not(headroom), not(debug_assertions)), ignore = "needs data/headroom-piano")]
fn what_is_left_of_a_held_note_on_the_small_grand_is_what_its_recording_has() {
    a_held_note_is_as_its_recording("small-grand");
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

/// The stage on three recorded keys: 60 lasts in its hardest layer only, 63 has no
/// layer for the hardest, 66 has everything. 63 is fitted by what it has, and 61,
/// which has no key read below it at the softer ones, by 60 and 66 at the hardest.
#[test]
#[cfg(feature = "tools")] // the command is there
fn a_layer_that_is_missing_costs_neither_its_key_nor_the_neighbours() {
    use piano_emulator::preset::Preset;
    use piano_emulator::render::{render_to_buffer, RenderEvent};
    use piano_emulator::types::Event;
    use piano_tuner::{Audio, SAMPLE_RATE};
    use std::process::Command;

    let mut preset = shipped("default");
    let dir = std::env::temp_dir().join(format!("ring-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = |name: &str| dir.join(name).display().to_string();
    let mut sfz = String::new();
    for (key, lo, hi, seconds) in
        [(60, 1, 126, 2.0), (60, 127, 127, 9.0), (63, 1, 126, 9.0), (66, 1, 127, 9.0)]
    {
        let on = RenderEvent::new(0.05, Event::NoteOn { key, vel: hi });
        let (l, r) = render_to_buffer(&preset, &[on], seconds);
        let name = format!("{key}-{lo}.wav");
        let note = Audio::new(SAMPLE_RATE, vec![l, r]).expect("two channels");
        note.write_wav(path(&name)).expect("writes");
        sfz += &format!(
            "<region> sample={name} lokey={key} hikey={key} pitch_keycenter={key} \
             lovel={lo} hivel={hi}\n"
        );
    }
    std::fs::write(path("three.sfz"), sfz).expect("writes");
    let rows = &mut preset.notes.partial_sigma_scale;
    rows.resize(88, Vec::new());
    for key in [61, 63] {
        rows[key - 21] = vec![0.45];
    }
    preset.save(path("in.toml").as_ref()).expect("saves");
    let ran = Command::new(env!("CARGO_BIN_EXE_piano-tuner"))
        .args(["fit", &path("three.sfz"), "--stage", "ring"])
        .args(["--preset", &path("in.toml"), "--out", &path("out.toml")])
        .output()
        .expect("runs");
    assert!(ran.status.success(), "{}", String::from_utf8_lossy(&ran.stderr));
    let fitted = Preset::load(path("out.toml").as_ref()).expect("loads").notes.partial_sigma_scale;
    for key in [61, 63] {
        let scale = fitted[key - 21].first().copied().unwrap_or(1.0);
        assert!(scale >= 0.6, "key {key} was left at {scale}");
    }
    std::fs::remove_dir_all(&dir).expect("removes the scratch directory");
}
