//! No shipped preset rings on past what the plug-in tells its host
//! (`piano_tuner::checks::tail`, `DECISIONS.md` 617).

use piano_tuner::checks::{shipped, tail, SHIPPED};

#[test]
fn every_shipped_preset_is_quiet_when_the_plug_in_says_so() {
    let faults: Vec<String> = std::thread::scope(|scope| {
        let jobs = SHIPPED.map(|name| scope.spawn(move || tail::faults(name, &shipped(name))));
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}
