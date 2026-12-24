//! Where each note sits between the ears, over the compass of every shipped preset, and how
//! the presets stand to each other: `piano_tuner::checks::image`.

use piano_tuner::checks::{image, shipped, SHIPPED};

#[test]
fn neither_ear_leads_over_the_compass_on_any_shipped_preset() {
    let faults: Vec<String> = std::thread::scope(|scope| {
        let jobs = SHIPPED.map(|name| scope.spawn(move || image::faults(name, &shipped(name))));
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// The three presets it was agreed on are read together; each one's own figure is printed.
#[test]
fn a_tune_does_not_move_between_the_ears() {
    let mut steps = Vec::new();
    for name in image::TUNE_TRIO {
        let own = image::tune_steps_db(&shipped(name));
        println!("{name:18} {:.2} dB rms", image::rms(&own));
        steps.extend(own);
    }
    println!("together           {:.2} dB rms", image::rms(&steps));
    let faults = image::tune_faults(&steps);
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
fn all_builtin_presets_have_coherent_bass_and_distinct_stereo_profiles() {
    let faults = image::order_faults(|name| image::chord(&shipped(name)));
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}
