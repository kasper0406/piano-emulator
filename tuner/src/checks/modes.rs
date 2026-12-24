//! A partial keeps its pitch while it is audible (`DECISIONS.md` 625).
//!
//! `notes.false_beat` splits one string's horizontal plane off the partial it
//! names. That plane decays slower, so the companion ends up carrying the
//! partial, and a 3 Hz split of a bass fundamental then ended it up to 162 cents
//! sharp: B2 of `upright-parlour` by 41 from 1 s on.

use piano_emulator::preset::Preset;
use piano_emulator::string::{PianoString, StringMode};
use piano_emulator::types::{HIGHEST_KEY, LOWEST_KEY};

/// How far the mode that carries a partial may sit from the partial's own
/// frequency. The Knight's recorded partials stay within 11 cents of where they
/// start in 95 % of cells, the Yamaha's within 4.
const BAR_CENTS: f32 = 15.0;
/// How far under the strike a partial still counts as audible.
const FLOOR_DB: f32 = -45.0;

/// Level of one mode `t` seconds after the strike.
fn level(m: &StringMode, t: f32) -> f32 {
    m.gain() * (-m.sigma * t).exp()
}

/// The furthest, in cents, that the loudest mode of partial `k` gets from the
/// partial's own frequency while it is above [`FLOOR_DB`], and when.
fn worst_pitch(string: &PianoString, k: usize) -> (f32, f32) {
    let modes = string.partial_modes(k);
    let nominal = string.params().partial_freq(k);
    let strike = modes.iter().fold(0.0f32, |x, m| x.max(m.gain()));
    let mut worst = (0.0f32, 0.0f32);
    for step in 0..=240 {
        let t = 0.05 * step as f32;
        let top = modes
            .iter()
            .max_by(|a, b| level(a, t).total_cmp(&level(b, t)))
            .expect("a partial has modes");
        if level(top, t) < strike * 10f32.powf(FLOOR_DB / 20.0) {
            break;
        }
        let cents = 1200.0 * (top.hz / nominal).log2();
        if cents.abs() > worst.0.abs() {
            worst = (cents, t);
        }
    }
    worst
}

/// Every cell of a preset over the bar, over the velocity range and both
/// hammers, for the first eight partials and any higher one a row names.
pub fn cells_over_the_bar(name: &str, preset: &Preset) -> Vec<String> {
    let mut over = Vec::new();
    for key in LOWEST_KEY..=HIGHEST_KEY {
        let shaping = preset.partial_shaping(key);
        let mut string = PianoString::new(preset.string_params(key), &preset.voicing, shaping);
        for (una_corda, vel) in [(false, 1), (false, 90), (false, 127), (true, 90)] {
            string.set_strike(una_corda, vel);
            for k in (1..=string.partial_count())
                .filter(|&k| k <= 8 || shaping.false_beat_at(k).is_some())
            {
                let (cents, t) = worst_pitch(&string, k);
                if cents.abs() > BAR_CENTS {
                    over.push(format!(
                        "{name} key {key} partial {k} velocity {vel}: {cents:+.1} cents at {t:.1} s, \
                         over {BAR_CENTS:.0}"
                    ));
                }
            }
        }
    }
    over
}
