//! What the body does after the blow, on every shipped preset
//! (`piano_tuner::checks::body`, `DECISIONS.md` 660).

use piano_tuner::checks::body::{
    low_db, ring_faults, salamanders_ring_faults, spill_faults, strike, thump_faults,
};
use piano_tuner::checks::{shipped, SHIPPED};

#[test]
fn the_body_rings_on_after_the_blow_on_every_shipped_preset() {
    let faults: Vec<String> =
        SHIPPED.iter().flat_map(|name| ring_faults(name, &shipped(name))).collect();
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
fn the_grands_ring_is_within_4_db_of_its_recording() {
    let faults = salamanders_ring_faults("salamander-c5", &shipped("salamander-c5"));
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
fn the_ring_leaves_the_attack_the_treble_and_the_action_alone() {
    let faults: Vec<String> =
        SHIPPED.iter().flat_map(|name| spill_faults(name, &shipped(name))).collect();
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
fn salamander_sub_fundamental_hpf_cuts_mid_melody_63hz_thump() {
    let faults = thump_faults("salamander-c5", &shipped("salamander-c5"));
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// It is the blow the body answers, not the note: the same in both ears, about as loud under
/// a treble key as under a middle one, and gone from a note that is still held.
#[test]
fn the_ring_follows_the_blow_and_not_the_note() {
    let preset = shipped("default");
    let mut still = preset.clone();
    still.soundboard.body_mix = 0.0;
    let ring = |key: u8, vel: u16| -> [Vec<f32>; 2] {
        let (with, without) = (strike(&preset, key, vel), strike(&still, key, vel));
        [0, 1].map(|c| {
            with[c]
                .iter()
                .zip(&without[c])
                .map(|(a, b)| a - b)
                .collect()
        })
    };
    let level = |key, vel| low_db(&ring(key, vel), 0.1, 0.2);

    let middle = ring(60, 80);
    let apart = middle[0].iter().zip(&middle[1]);
    let apart = apart.fold(0.0f32, |m, (l, r)| m.max((l - r).abs()));
    let loud = middle[0].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(loud > 1.0e-4 && apart < loud * 1.0e-3, "{apart} of {loud}");
    assert!(low_db(&middle, 0.1, 0.2) - low_db(&middle, 2.0, 2.5) > 60.0);

    let keys = level(60, 80) - level(96, 80);
    assert!((0.0..6.0).contains(&keys), "C4 over C7: {keys:.1} dB");
    let blow = level(84, 115) - level(84, 40);
    let struck =
        low_db(&strike(&still, 84, 115), 0.0, 0.05) - low_db(&strike(&still, 84, 40), 0.0, 0.05);
    assert!((blow - struck).abs() < 1.5, "{blow:.1} dB for {struck:.1}");
}
