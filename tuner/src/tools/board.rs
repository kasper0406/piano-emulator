//! The board's two values, measured: `soundboard.body_mix` on the recordings,
//! `soundboard.open_plate.stereo_width` on the bars its image is held to
//! (`DECISIONS.md` 679, 680). A stage of `piano-tuner retune`.

use std::path::Path;

use rayon::prelude::*;

use piano_emulator::preset::Preset;
use piano_tuner::audio::Signal;
use piano_tuner::checks::{body, image, melody, shipped, Plan};
use piano_tuner::{audio, detect_onset, Audio, SampleLibrary, SAMPLE_RATE};

/// The velocity the ring and the width are read at, their gates' own.
const VELOCITY: u8 = 80;
/// The lowest key the ring is read on: under it the note's own partials are in
/// the band.
const LOWEST_RING_KEY: u8 = 72;
/// What of a recording's ring is its room, dB (`DECISIONS.md` 660).
const ROOM_DB: f64 = 2.0;
/// How far the ring has to stand over what is left of the band when it is gone,
/// dB, for its level to be the ring's.
const OVER_FLOOR_DB: f64 = 6.0;
/// The most ring a preset gets: the level `DECISIONS.md` 660 set on the recordings,
/// for all of them. What a recording has over that is its hall's as likely as the
/// piano's, and nothing here can tell them apart (679).
const FULL: f64 = 1.0;
/// One step of the width's search, which is also the margin it leaves.
const WIDTH_STEP: f64 = 0.95;
const NARROWEST: f64 = 0.05;
/// How often the width is searched before the ring has to have settled.
const ROUNDS: usize = 3;

/// Every key's recording at [`VELOCITY`], from its strike.
fn recordings(library: &SampleLibrary) -> Result<Vec<(u8, Audio)>, piano_tuner::Error> {
    let keys: Vec<u8> = library.keys().filter(|k| image::SIDE_KEYS.contains(k)).collect();
    keys.par_iter()
        .filter_map(|&key| {
            let mut layers = library.layers(key).iter();
            let sample = layers.find(|s| (s.lovel..=s.hivel).contains(&VELOCITY))?;
            Some(audio::load_at(&sample.path, SAMPLE_RATE).and_then(|note| {
                let rate = f64::from(SAMPLE_RATE);
                let strike = (detect_onset(&note, rate) * rate).round() as usize;
                let cut = note.span(strike, note.frames());
                Ok((key, Audio::new(SAMPLE_RATE, cut.into_iter().map(<[f32]>::to_vec).collect())?))
            }))
        })
        .collect()
}

pub fn set(
    preset: &mut Preset,
    library: &SampleLibrary,
    sfz: &Path,
    plan: &Plan,
) -> Result<(), Box<dyn std::error::Error>> {
    let recorded = recordings(library)?;
    let melody = plan.is_salamander.then_some(sfz);
    let mix = |preset: &Preset| {
        let measured = body_mix(preset, &recorded)?;
        if !plan.is_salamander {
            return Ok(measured);
        }
        let mut preset = preset.clone();
        preset.soundboard.body_mix = measured;
        under_the_thump(&preset)
    };
    settle(preset, mix, |preset| stereo_width(preset, &recorded, melody))?;
    preset.validate()?;
    Ok(())
}

/// Each of the two is read with the other in place, the ring a little and the
/// width a lot, so they are set in turn until the ring stays where it is. A pair
/// that never does is named, and left to the gates.
fn settle(
    preset: &mut Preset,
    mix: impl Fn(&Preset) -> Result<f32, String>,
    width: impl Fn(&Preset) -> Result<f32, String>,
) -> Result<(), String> {
    preset.soundboard.body_mix = mix(preset)?;
    for _ in 0..ROUNDS {
        preset.soundboard.open_plate.stereo_width = width(preset)?;
        let again = mix(preset)?;
        if again == preset.soundboard.body_mix {
            return Ok(());
        }
        preset.soundboard.body_mix = again;
    }
    println!("the ring and the width have not settled after {ROUNDS} rounds: the last pair is kept");
    Ok(())
}

/// The mix at which the ring under the median treble key is the recording's.
/// The ring is linear in it, and the plate alone leaves the band 40 dB emptier,
/// so one render at full mix answers.
fn body_mix(preset: &Preset, recorded: &[(u8, Audio)]) -> Result<f32, String> {
    let mut full = preset.clone();
    full.soundboard.body_mix = FULL as f32;
    println!("\n== soundboard.body_mix ==\n key  recording     engine at {FULL}   dB re the note");
    let mut off: Vec<f64> = Vec::new();
    for (key, note) in recorded.iter().filter(|(key, _)| *key >= LOWEST_RING_KEY) {
        if note.duration_s() < 2.5 {
            println!("{key:>4}  too short for its floor to be read");
            continue;
        }
        let ears = &note.channels;
        let (ring, floor) = (body::low_db(ears, 0.1, 0.2), body::low_db(ears, 2.0, 2.5));
        if ring - floor < OVER_FLOOR_DB {
            println!("{key:>4}  {:.1} dB over the recording's floor: not read", ring - floor);
            continue;
        }
        let net = 10.0 * (1.0 - 10f64.powf((floor - ring) / 10.0)).log10() - ROOM_DB;
        let piano = body::held_db(ears) + net;
        let engine = body::held_db(&body::strike(&full, *key, u16::from(VELOCITY)));
        println!("{key:>4}  {piano:>9.1}  {engine:>9.1}");
        off.push(piano - engine);
    }
    if off.is_empty() {
        return Err("no recording's ring could be read".into());
    }
    let off = median(off);
    let asked = FULL * 10f64.powf(off / 20.0);
    let mix = (asked.min(FULL) * 100.0).round() / 100.0;
    println!("the median asks for {off:+.1} dB, body_mix {asked:.2}; set to {mix:.2}");
    Ok(mix as f32)
}

/// `body_mix` as measured, or less: the ring is the one thing under C4 that
/// `sub_fundamental_hpf` does not take out, and 5 % more of it still has to pass.
fn under_the_thump(preset: &Preset) -> Result<f32, String> {
    let mut louder = preset.clone();
    let mut mix = preset.soundboard.body_mix;
    while mix > 0.0 {
        louder.soundboard.body_mix = (1.05 * mix).min(FULL as f32);
        if body::thump_faults(&preset.name, &louder).is_empty() {
            println!("body_mix {mix:.2} under the 63 Hz bar");
            return Ok(mix);
        }
        mix = ((mix - 0.01) * 100.0).round() / 100.0;
    }
    Err("no body_mix leaves the 63 Hz cut its bar".into())
}

/// The widest `stereo_width`, less one step, at which the notes stand still: side over mid
/// steps from key to key as the recordings' does, no key lags by more than a head is wide, a tune does not move between
/// the ears, no preset that is to be wider is narrower, and the median key is no
/// wider than the recordings'. The first two are the preset's own; the next two are
/// read with the other presets as shipped. With `melody`, Salamander's
/// recordings, the melody board's columns of place hold too.
fn stereo_width(
    preset: &Preset,
    recorded: &[(u8, Audio)],
    melody: Option<&Path>,
) -> Result<f32, String> {
    let name = preset.name.as_str();
    // The keys recorded in stereo, and what they have there.
    let (keys, sides): (Vec<usize>, Vec<f64>) = recorded
        .iter()
        .filter(|(_, note)| note.channel_count() == 2 && note.frames() >= image::READ)
        .map(|(key, note)| {
            let [l, r] = [0, 1].map(|c| &note.channels[c][..image::READ]);
            (usize::from(key - image::SIDE_KEYS.start()), image::side_db(l, r))
        })
        .unzip();
    if keys.is_empty() {
        return Err("no stereo recording to hold the width against".into());
    }
    let piano = median(sides);
    let partners: Vec<f64> = image::TUNE_TRIO
        .iter()
        .filter(|other| image::TUNE_TRIO.contains(&name) && **other != name)
        .flat_map(|other| image::tune_steps_db(&shipped(other)))
        .collect();
    let widest_chord = image::WIDER
        .iter()
        .filter(|(_, narrow)| *narrow == name)
        .map(|(wide, _)| image::chord(&shipped(wide)).side_db)
        .fold(f64::INFINITY, f64::min);

    let widths = widths();
    println!("\n== soundboard.open_plate.stereo_width ==\nthe recordings' median side over mid: {piano:+.1} dB");
    // Every width at once: a row for the log, and whether the notes stand still at it.
    let rows: Vec<(String, bool)> = widths
        .par_iter()
        .map(|&width| {
            let mut so_wide = preset.clone();
            so_wide.soundboard.open_plate.stereo_width = width as f32;
            let sides = image::sides_db(&so_wide);
            let own = median(keys.iter().map(|&i| sides[i]).collect());
            let mut steps = partners.clone();
            if !partners.is_empty() {
                steps.extend(image::tune_steps_db(&so_wide));
            }
            let chord = image::chord(&so_wide).side_db;
            let mut faults = image::side_step_faults(&sides);
            faults.extend(image::lag_faults(&so_wide));
            if !partners.is_empty() {
                faults.extend(image::tune_faults(&steps));
            }
            if !(own <= piano) {
                faults.push(format!("the median side is over the recordings' {piano:+.1} dB"));
            }
            if !(chord < widest_chord) {
                faults.push(format!("the chord is not under {widest_chord:+.1} dB"));
            }
            if let Some(sfz) = melody {
                // The column's name and its amounts; the note table under them stays out.
                faults.extend(melody::place_faults(name, &so_wide, sfz).iter().map(|fault| {
                    let head: Vec<&str> = fault.lines().take(2).flat_map(str::split_whitespace).collect();
                    head.join(" ")
                }));
            }
            let what = if faults.is_empty() { "holds".into() } else { faults.join("; ") };
            (
                format!("  {width:.2}: median {own:+.1} dB, chord {chord:+.1} dB: {what}"),
                faults.is_empty(),
            )
        })
        .collect();
    let widest = first_with_margin(&rows.iter().map(|row| row.1).collect::<Vec<_>>());
    for (row, _) in &rows[..widest.map_or(rows.len(), |i| i + 2)] {
        println!("{row}");
    }
    let widest = widest.ok_or_else(|| format!("no width over {NARROWEST} stands still"))?;
    println!("stereo_width {:.2}, a step inside {:.2}", widths[widest + 1], widths[widest]);
    Ok(widths[widest + 1] as f32)
}

/// The widths tried, widest first, each as it can be written.
fn widths() -> Vec<f64> {
    let mut widths: Vec<f64> = std::iter::successors(Some(1.0), |w| Some(w * WIDTH_STEP))
        .map(|w: f64| (w * 100.0).round() / 100.0)
        .take_while(|&w| w > NARROWEST)
        .collect();
    // Under 0.2 two steps round to one width, which would be its own margin.
    widths.dedup();
    widths
}

/// The first that holds with the step inside it, which has to hold too: the
/// readings are not smooth in the width.
fn first_with_margin(holds: &[bool]) -> Option<usize> {
    holds.windows(2).position(|pair| pair[0] && pair[1])
}

/// Of at least one value.
fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    match x.len() {
        n if n % 2 == 1 => x[n / 2],
        n => 0.5 * (x[n / 2 - 1] + x[n / 2]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wherever the width starts, the pair is one that holds together.
    #[test]
    fn the_ring_and_the_width_settle_from_any_start() {
        let mix = |p: &Preset| Ok((60.0 - 15.0 * p.soundboard.open_plate.stereo_width).round() / 100.0);
        let width = |p: &Preset| Ok(if p.soundboard.body_mix > 0.55 { 0.6 } else { 0.63 });
        for start in [0.2, 0.33, 0.64, 1.0] {
            let mut preset = shipped("default");
            preset.soundboard.open_plate.stereo_width = start;
            settle(&mut preset, mix, width).expect("reads");
            assert_eq!(preset.soundboard.body_mix, mix(&preset).unwrap(), "from {start}");
            assert_eq!(preset.soundboard.open_plate.stereo_width, width(&preset).unwrap());
        }
    }

    #[test]
    fn a_width_is_taken_with_a_narrower_one_that_holds() {
        let widths = widths();
        assert!(widths.windows(2).all(|pair| pair[0] > pair[1]), "{widths:?}");
        assert_eq!(first_with_margin(&[false, true, false, true, true, true]), Some(3));
        assert_eq!(first_with_margin(&[true, false, true]), None);
    }

    /// Recordings made by the engine itself, with a steady floor under them: the ring
    /// comes back as it was, less what a recording's room is allowed, and no more than all
    /// of it is given.
    #[test]
    fn the_ring_is_set_where_the_recordings_have_it() {
        let mut preset = shipped("default");
        // The floors below are amplitudes, given for the instrument's own level.
        preset.soundboard.output_gain_db = 0.0;
        let asked = |mix: f32, floor: f32| {
            let mut piano = preset.clone();
            piano.soundboard.body_mix = mix;
            let notes: Vec<(u8, Audio)> = [72, 84, 96]
                .map(|key| {
                    let mut ears = body::strike(&piano, key, u16::from(VELOCITY));
                    for (i, x) in ears.iter_mut().flat_map(|ear| ear.iter_mut().enumerate()) {
                        *x += floor * (std::f32::consts::TAU * 100.0 * i as f32 / 48_000.0).sin();
                    }
                    (key, Audio::new(SAMPLE_RATE, ears.into()).expect("two channels"))
                })
                .into();
            body_mix(&preset, &notes)
        };
        let room = 10f32.powf(-ROOM_DB as f32 / 20.0);
        for floor in [0.0, 1.0e-4] {
            let mix = asked(0.4, floor).expect("reads");
            assert!((mix - 0.4 * room).abs() < 0.04, "{mix} of {}", 0.4 * room);
        }
        assert_eq!(asked(3.0, 0.0), Ok(1.0));
        assert!(asked(0.4, 1.0).is_err(), "nothing stands over that floor");
    }
}
