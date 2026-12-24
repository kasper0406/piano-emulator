//! **No ringing segment louder than the piano has it**, on every measured preset
//! (`piano_tuner::checks::segments`, `DECISIONS.md` 672).

use piano_tuner::checks::{plan_for, segments, shipped};
use piano_tuner::SampleLibrary;

fn no_segment_is_over(name: &str) {
    let library = SampleLibrary::from_sfz(plan_for(name).expect("a measured preset").sfz())
        .expect("the library loads");
    let faults = segments::faults(name, &shipped(name), &library);
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
#[cfg_attr(not(salamander), ignore = "needs data/salamander")]
fn no_segment_of_salamander_is_louder_than_its_recording_has_it() {
    no_segment_is_over("salamander-c5");
}

#[test]
#[cfg_attr(not(vcsl), ignore = "needs data/vcsl-knight-upright")]
fn no_segment_of_the_upright_is_louder_than_its_recording_has_it() {
    no_segment_is_over("upright-parlour");
}

#[test]
#[cfg_attr(not(bitklavier), ignore = "needs data/bitklavier-piano-bar")]
fn no_segment_of_the_grand_is_louder_than_its_recording_has_it() {
    no_segment_is_over("concert-grand-d");
}

/// The stage itself, on a library of one key in two layers whose harder one has the
/// segment 10 dB quieter: that is what it comes down by. A layer that is silent, short or
/// not there is an error that says which, and nothing is written.
#[test]
#[cfg(feature = "tools")] // the command is there
fn the_stage_caps_at_the_harder_layer_and_needs_every_layer() {
    use piano_emulator::preset::{DuplexMode, Preset};
    use piano_emulator::render::{render_to_buffer, RenderEvent};
    use piano_emulator::types::Event;
    use piano_tuner::{Audio, SAMPLE_RATE};
    use std::process::Command;

    const KEY: u8 = 79;
    let with = |gain_db: f32| {
        let mut preset = shipped("default");
        preset.notes.duplex = vec![Vec::new(); 88];
        preset.notes.duplex[usize::from(KEY - 21)] =
            vec![DuplexMode { hz: 2_730.0, gain_db, t60_s: 2.0 }];
        preset
    };
    let dir = std::env::temp_dir().join(format!("segments-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = |name: &str| dir.join(name).display().to_string();
    for (name, gain_db, vel) in [("soft.wav", -20.0, 60), ("hard.wav", -30.0, 127)] {
        let on = RenderEvent::new(0.05, Event::NoteOn { key: KEY, vel });
        let (l, r) = render_to_buffer(&with(gain_db), &[on], 1.5);
        let note = Audio::new(SAMPLE_RATE, vec![l, r]).expect("two channels");
        note.write_wav(path(name)).expect("writes");
    }
    std::fs::write(
        path("two.sfz"),
        "<region> sample=soft.wav lokey=79 hikey=79 pitch_keycenter=79 lovel=1 hivel=60\n\
         <region> sample=hard.wav lokey=79 hikey=79 pitch_keycenter=79 lovel=61 hivel=127\n",
    )
    .expect("writes");
    with(-20.0).save(path("in.toml").as_ref()).expect("saves");
    let stage = |out: &str| {
        Command::new(env!("CARGO_BIN_EXE_piano-tuner"))
            .args(["fit", &path("two.sfz"), "--stage", "segments"])
            .args(["--preset", &path("in.toml"), "--out", &path(out)])
            .output()
            .expect("runs")
    };

    assert!(stage("capped.toml").status.success());
    let capped = Preset::load(path("capped.toml").as_ref()).expect("loads");
    let gain_db = capped.notes.duplex[usize::from(KEY - 21)][0].gain_db;
    assert!((gain_db + 30.0).abs() < 1.0, "{gain_db} dB for -30");

    let on = RenderEvent::new(0.05, Event::NoteOn { key: KEY, vel: 127 });
    let (l, r) = render_to_buffer(&with(-30.0), &[on], 0.7);
    for (channels, why) in [(vec![vec![0.0; 96_000]], "is silent"), (vec![l, r], "is too short")] {
        let layer = Audio::new(SAMPLE_RATE, channels).expect("a recording");
        layer.write_wav(path("hard.wav")).expect("writes");
        let refused = stage("none.toml");
        assert!(!refused.status.success());
        let said = String::from_utf8_lossy(&refused.stderr);
        assert!(said.contains(why), "{said}");
    }
    std::fs::remove_file(path("hard.wav")).expect("removes");
    assert!(!stage("none.toml").status.success());
    assert!(!dir.join("none.toml").exists());
    std::fs::remove_dir_all(&dir).expect("removes the scratch directory");
}
