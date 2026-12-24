//! `piano-tuner voice` — the presets that are voiced and not measured, each
//! written by its recipe here, and one loudness for all of them.
//!
//! ```text
//! piano-tuner voice <name>...|all [--dir presets] [--out presets]
//! piano-tuner voice --loudness [--dir presets] [--out presets]
//! ```
//!
//! A recipe takes a base preset and changes it, one line a parameter, with the
//! physical reason beside it. `[S]` is a sourced number, `[C]` a computed one,
//! and everything else is judgement: no recording says so, least of all about
//! felt (`DECISIONS.md` 641). To change a voicing, change its line and run this
//! again; run it again too when a base preset is refitted. A recipe whose base
//! is its own file only sets absolute values, so that it can.
//!
//! After the recipe, the compass is evened by `notes.bridge_gain`. `--loudness`
//! then brings every preset in the directory to one level by
//! `soundboard.output_gain_db`, which is a gain on the finished sound and
//! changes nothing in the instrument.

use std::path::{Path, PathBuf};

use rayon::prelude::*;

use piano_emulator::preset::{EventNoise, NoiseAnchor, Preset, StrikeNoise};
use piano_emulator::render::{render_to_buffer, RenderEvent};
use piano_emulator::types::{note_to_freq, Event, HIGHEST_KEY, LOWEST_KEY};
use piano_tuner::estimate::level::{EVENNESS_VELOCITIES, NEIGHBOUR_REACH};
use piano_tuner::estimate::melody::{a_weighted_channels_db, theil_sen, Taper};
use piano_tuner::realism::phrase_set;
use piano_tuner::renders::engine_level_db;
use piano_tuner::sampler::engine_events::to_render_events;
use piano_tuner::SAMPLE_RATE;

type Exit = std::result::Result<(), Box<dyn std::error::Error>>;

struct Recipe {
    name: &'static str,
    /// The preset it starts from.
    base: &'static str,
    voice: fn(&mut Preset),
    /// Whether the slow curve of level against key is the default's rather
    /// than its own.
    default_compass: bool,
}

const RECIPES: [Recipe; 5] = [
    Recipe { name: "warm-grand", base: "salamander-c5", voice: warm_grand, default_compass: false },
    Recipe { name: "felt-upright", base: "upright-parlour", voice: felt_upright, default_compass: false },
    Recipe { name: "fortepiano", base: "default", voice: fortepiano, default_compass: true },
    Recipe { name: "bright-stage", base: "bright-stage", voice: bright_stage, default_compass: false },
    Recipe { name: "vintage-honkytonk", base: "vintage-honkytonk", voice: vintage_honkytonk, default_compass: false },
];

pub fn run(args: Vec<String>) -> Exit {
    let (mut dir, mut out) = (PathBuf::from("presets"), None);
    let (mut names, mut loudness) = (Vec::new(), false);
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dir" => dir = args.next().ok_or("--dir needs a directory")?.into(),
            "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a directory")?)),
            "--loudness" => loudness = true,
            _ => names.push(arg),
        }
    }
    let out = out.unwrap_or_else(|| dir.clone());
    std::fs::create_dir_all(&out)?;
    if names.iter().any(|n| n == "all") {
        names = RECIPES.iter().map(|r| r.name.into()).collect();
    }
    if names.is_empty() && !loudness {
        return Err("voice needs a preset's name, `all`, or --loudness".into());
    }
    for name in &names {
        let recipe = RECIPES.iter().find(|r| r.name == name).ok_or_else(|| {
            let known: Vec<&str> = RECIPES.iter().map(|r| r.name).collect();
            format!("no recipe for {name:?}; there is one for {}", known.join(", "))
        })?;
        let mut preset = Preset::load(&dir.join(format!("{}.toml", recipe.base)))?;
        (recipe.voice)(&mut preset);
        preset.name = recipe.name.into();
        let default = Preset::load(&dir.join("default.toml"))?;
        even(&mut preset, recipe.default_compass.then_some(&default))?;
        println!("{}", level(&mut preset));
        save(&preset, &out.join(format!("{name}.toml")))?;
    }
    if loudness {
        level_all(&dir, &out, &names)?;
    }
    Ok(())
}

fn save(preset: &Preset, path: &Path) -> Exit {
    // Through the text, which is what validates it.
    let text = preset.to_toml();
    let checked = Preset::from_toml(&text)?;
    Ok(std::fs::write(path, checked.to_toml())?)
}

// ------------------------------------------------------------------- recipes

/// A medium grand with needled hammers, its lid on the half stick.
fn warm_grand(p: &mut Preset) {
    p.description = "Hand-voiced warm grand, derived by `piano-tuner voice` from the salamander-c5 measurements \
        and not a measurement of any instrument itself: needled hammers, the lid on the half stick, more of the \
        board and less of the strike, as from further away. Its strings, tuning, decay and texture are salamander-c5's, estimated from the \
        Salamander Grand Piano V3 (Yamaha C5) by Alexander Holm, CC BY 3.0, and changed here."
        .into();
    // Needling the crown makes the felt four times softer at mezzo-forte, and
    // less in the top octaves, as a technician would. The core stays hard, so
    // the exponent rises and a fortissimo still opens.
    felt(p, &[(21, 0.25), (72, 0.25), (108, 0.7)], 0.20);
    p.hammer.felt_hysteresis = 0.22; // opened felt loses more a blow than pressed felt (0.15)
    p.notes.contact_width = vec![0.012; 88]; // and flattens over more string: 8 mm of C4's 0.65 m
    p.hammer.una_corda_stiffness = 0.6;
    let plate = &mut p.soundboard.open_plate;
    plate.lid_mix = 0.15; // half the lid: less of its first reflection (0.35)
    // As if the microphones were over the bridges and not over the strike line:
    // more board, less strike. The pair itself stays where it was.
    plate.body_trim_db = 0.4;
    plate.presence_db = -1.5;
    // Behind a half stick, further off, there is less of the treble that beams
    // out under an open lid.
    p.soundboard.shelf_hz = 2500.0;
    p.soundboard.shelf_gain_db = -3.5;
    // A softer crown knocks lower and less.
    p.noise.strike.centroid_hz = 1800.0;
    p.noise.strike.bandwidth_hz = 4000.0;
    lift(&mut p.noise.strike.level_db, -4.0);
}

/// An upright with its practice (celeste) rail down: a strip of felt between
/// the hammers and the strings, and microphones inside the case.
fn felt_upright(p: &mut Preset) {
    p.description = "Hand-voiced felt upright, derived by `piano-tuner voice` from the upright-parlour measurements \
        and not a measurement of any instrument itself: the practice rail's strip of felt between hammers and strings, \
        close microphones. Its strings, tuning and decay are upright-parlour's, estimated from VCSL's \"Upright Piano, \
        Knight\" by Versilian Studios LLC, sampled by Simon Dalzell, CC0 1.0, and changed here."
        .into();
    // Outliers of the base's own fit, read off their neighbours.
    interpolate(&mut p.notes.inharmonicity_b, &[51, 53, 99, 101, 107]);
    // 2-3 mm of unpressed felt in series with the hammer's takes nearly all the
    // compression, and loose felt hardens less under a blow.
    felt(p, &[(21, 0.18), (72, 0.18), (108, 0.30)], -0.15);
    p.hammer.felt_hysteresis = 0.38; // the lossiest layer in the instrument
    // The strip spreads the blow over about 15 mm of string whatever its length.
    p.notes.contact_width = line(&[(21, 0.012), (60, 0.024), (108, 0.040)]);
    for m in &mut p.notes.hammer_mass {
        *m += 3e-4; // the piece of strip that is carried along
    }
    // The strip takes up part of the hammer's travel and costs a hard blow most
    // (base 0.2 to 6 m/s).
    for register in &mut p.hammer.velocity_curve.registers {
        register.speeds = vec![0.21, 3.6];
    }
    p.hammer.una_corda_stiffness = 0.85; // the half blow adds little to the strip
    louder(p, 1.6); // microphones inside the case, where they stand at half the distance
    p.voicing.longitudinal_gain = 0.0; // needs a hard blow
    // A dull thump and no click.
    p.noise.strike = StrikeNoise {
        centroid_hz: 480.0,
        decay_s: 0.07,
        bandwidth_hz: 1100.0,
        velocity_db: 30.0,
        level_db: anchors(&[(21, -40.0), (60, -37.0), (96, -34.0)]),
    };
    p.voicing.mics.as_mut().expect("the base has a pair").height_m = 0.12;
    let plate = &mut p.soundboard.open_plate;
    plate.air_shelf_db = -4.0;
    plate.presence_db = 0.0;
    // A board does not radiate the soft push below a treble note's first
    // partial, and a soft blow is mostly push. For the same reason the small
    // board, open at the back, short-circuits below about 80 Hz.
    plate.sub_fundamental_hpf = true;
    p.soundboard.lf_radiation_hz = 80.0;
}

/// A Viennese fortepiano of about 1795, computed from its construction. The
/// real compass is F1 to F6; the keys outside it are extrapolated.
///
/// Strings: a Walter grand of 1796 (M. Latcham, thesis, Edinburgh 1998, tables
/// 8 and 32, <https://era.ed.ac.uk/items/cb79d241-3e72-4e5e-961f-44576d9bfe55>).
/// Hammers: B. Bokiau, thesis, Louvain 2016, tables 7.1-7.2 and figure 5.10.
fn fortepiano(p: &mut Preset) {
    p.description = "Hand-voiced fortepiano, a Viennese grand of about 1795 computed by `piano-tuner voice` from its \
        published string lengths, wire gauges and leather hammers, and not a measurement of any instrument. The real \
        compass is F1 to F6; the keys outside it are extrapolated so that any part plays. Equal temperament at 440 Hz."
        .into();
    let n = &mut p.notes;
    let keys: Vec<f64> = (LOWEST_KEY..=HIGHEST_KEY).map(f64::from).collect();
    let f0: Vec<f64> = (LOWEST_KEY..=HIGHEST_KEY).map(|k| f64::from(note_to_freq(k))).collect();
    // Speaking length, m: c'' 275 mm and FF 1769 mm [S], between them
    // interpolated; above c'' halving with the octave and a semitone longer by
    // f''' [S].
    let below = curve(&[(21, 1.95), (29, 1.769), (36, 1.50), (48, 1.00), (60, 0.536), (72, 0.275)]);
    let stretch = line(&[(72, 0.0), (89, 1.0)]);
    let length: Vec<f64> = (0..88)
        .map(|i| match keys[i] {
            k if k > 72.0 => 0.275 * 523.25 / f0[i] * 2f64.powf(f64::from(stretch[i]) / 12.0),
            _ => f64::from(below[i]),
        })
        .collect();
    // Wire diameter, mm, from the gauge marks on the wrest plank [S], each step
    // blurred over seven keys. Brass below about E, iron above.
    const GAUGES: [(f64, f64); 11] = [
        (21.0, 0.97), (29.0, 0.87), (32.0, 0.83), (36.0, 0.76), (38.0, 0.66), (41.0, 0.60),
        (53.0, 0.56), (62.0, 0.51), (70.0, 0.46), (76.0, 0.41), (86.0, 0.37),
    ];
    let gauge: Vec<f64> = keys
        .iter()
        .map(|&k| GAUGES.iter().rev().find(|g| g.0 <= k).expect("from A0").1 * 1e-3)
        .collect();
    let diameter: Vec<f64> = (0..88usize)
        .map(|i| {
            let near = &gauge[i.saturating_sub(3)..(i + 4).min(88)];
            near.iter().sum::<f64>() / near.len() as f64
        })
        .collect();
    for i in 0..88 {
        let (density, young) = if keys[i] < 40.0 { (8500.0, 100e9) } else { (7700.0, 200e9) };
        let speed = 2.0 * length[i] * f0[i];
        let line_density = density * std::f64::consts::FRAC_PI_4 * diameter[i].powi(2);
        n.f0_hz[i] = f0[i] as f32;
        n.impedance[i] = (line_density * speed) as f32; // [C] a third to a fifth of a modern string's
        n.inharmonicity_b[i] = (std::f64::consts::PI.powi(3) * young * diameter[i].powi(4)
            / (64.0 * line_density * speed.powi(2) * length[i].powi(2))) as f32; // [C]
        n.unison[i] = if keys[i] < 70.0 { 2 } else { 3 }; // double strings, triple from a sharp' up [S]
        n.contact_width[i] = (3e-3 / length[i]).min(0.03) as f32; // a 3 mm leather nose
    }
    n.detune_cents = line(&[(21, 1.6), (60, 1.8), (108, 2.0)]); // plain wire, tuned as well as the others
    // Whole hammers weigh 3.34 g in the bass and 2.40 in the treble [S]; about a
    // third of that is shank.
    n.hammer_mass = line(&[(21, 2.8e-3), (29, 2.7e-3), (89, 1.5e-3), (108, 1.2e-3)]);
    // Leather on wood: 10 N at 0.41 mm and 50 N at 0.75 mm [S], thinner and
    // harder upward.
    n.hammer_exponent = vec![2.66; 88];
    n.hammer_stiffness = curve(&[(21, 0.9e10), (36, 1.0e10), (89, 4.0e10), (108, 6.0e10)]);
    p.hammer.felt_hysteresis = 0.25; // the loop encloses about a third of the work [S, by eye]
    // It has no una corda. The soft pedal stands for the moderator, cloth
    // between the hammers and the strings.
    p.hammer.una_corda_stiffness = 0.08;
    n.strike_position = line(&[(21, 0.10), (60, 0.10), (89, 0.08), (108, 0.07)]);
    n.comb_floor = vec![0.05; 88];
    // Thin strings lose more to the air and a thin unbraced board takes the
    // rest, so every tone is shorter; by how much is judgement.
    let faster = line(&[(21, 2.4), (60, 1.9), (108, 1.4)]);
    n.sigma0.iter_mut().zip(&faster).for_each(|(s, f)| *s *= f);
    n.sigma1 = vec![0.8; 88];
    n.damper_sigma.iter_mut().for_each(|s| *s *= 1.6); // small dampers on strings a quarter of the weight
    p.voicing.longitudinal_gain = 0.0; // no hard-struck wound strings
    p.voicing.resonance_coupling = 0.015;
    louder(p, 2.5); // a light string moves a 3 mm board further, for its force, than a modern one a 9 mm board
    p.voicing.mics.as_mut().expect("the base has a pair").span_m = 1.0; // the width of the case [S]
    // A small light case, a board about 3 mm thick, a closed bottom.
    p.soundboard.lf_radiation_hz = 105.0;
    p.soundboard.body_mix = 0.7; // the blow moves that board further too (0.5)
    let plate = &mut p.soundboard.open_plate;
    plate.plate_mix = 1.0;
    plate.t60_lf_s = 0.075;
    plate.t60_mid_s = 0.055;
    plate.t60_hf_s = 0.032;
    plate.lid_mix = 0.30;
    plate.body_trim_db = 1.0;
    plate.presence_hz = 1100.0;
    plate.presence_db = 1.0;
    plate.air_shelf_db = -1.0;
    plate.sub_fundamental_hpf = true;
    // A light wooden action, and a knee lever with no trapwork. The key coming
    // up is where the other presets have it (`DECISIONS.md` 670).
    let event = |centroid_hz, decay_s, velocity_db, level: &[(u8, f32)]| EventNoise {
        centroid_hz,
        decay_s,
        velocity_db,
        level_db: anchors(level),
    };
    p.noise.key_off = event(240.0, 0.2, 12.0, &[(21, -47.8), (60, -45.9), (96, -44.0)]);
    p.noise.damper_lift = event(280.0, 0.085, 12.0, &[(21, -53.8), (60, -51.9), (96, -50.0)]);
    p.noise.pedal_down = event(77.0, 5.76, 6.0, &[(21, -43.0)]);
    p.noise.pedal_up = event(187.0, 0.32, 6.0, &[(21, -49.6)]);
    p.noise.strike = StrikeNoise {
        centroid_hz: 1200.0,
        decay_s: 0.04,
        bandwidth_hz: 2400.0,
        velocity_db: 36.0,
        level_db: anchors(&[(21, -44.5), (60, -41.0), (96, -37.5)]),
    };
}

/// A stage grand with hard, lacquered hammers, the lid up.
fn bright_stage(p: &mut Preset) {
    p.description = "Hand-voiced bright stage grand, written by `piano-tuner voice`: hard lacquered hammers that \
        still open with the blow, a high lid, a presence and treble lift, a wide image, and an open-plate spruce board."
        .into();
    // The speeds of the default's keyboard, a little faster in the middle:
    // brightness is the felt's business and not a compressed key's.
    speeds(p, [[0.14, 0.62, 1.75, 3.9, 7.3], [0.14, 0.66, 1.8, 3.9, 6.8], [0.17, 0.72, 1.8, 3.6, 5.9]]);
    // Lacquer stiffens the deep felt and hardly the crown: at mezzo-forte three
    // times the default's force at C4 and more above, on a steeper law, so that
    // brightness comes with the blow and is not there at pianissimo already.
    felt_force(p, &[(21, 3.6), (60, 26.0), (84, 160.0), (108, 1100.0)], &[(21, 2.75), (108, 3.2)]);
}

/// A worn bar upright with a tack in every hammer.
fn vintage_honkytonk(p: &mut Preset) {
    p.description = "Hand-voiced tack piano, written by `piano-tuner voice`: an old bar upright, its unisons 8 to 10 \
        cents apart and its tuning drifted by up to 10, with a tack in the crown of every hammer, short stiff strings \
        and an upright cabinet."
        .into();
    // A tack's head is brass, 8 mm across but domed: it meets the string along
    // about 2 mm of it, and barely gives. What gives is the felt behind it,
    // which is loaded over the whole head and so starts stiff and hardens less.
    p.notes.contact_width = vec![0.002; 88];
    felt_force(p, &[(21, 24.0), (60, 160.0), (84, 800.0), (108, 4000.0)], &[(21, 2.1), (108, 2.6)]);
    p.hammer.felt_hysteresis = 0.10;
    // One small board, heard from the room: narrower than a grand, and the tacks
    // put more into the bands where the plate is wide.
    p.soundboard.open_plate.stereo_width = 0.27;
    // The old voicing hid the top behind a dull cabinet; a tack piano is
    // recorded with the lid and the front open.
    p.soundboard.shelf_gain_db = 2.0;
    p.soundboard.open_plate.air_shelf_db = 0.0;
    let radiation = p.soundboard.radiation.as_mut().expect("the base has a radiation curve");
    for (hz, db) in radiation.hz.iter().zip(&mut radiation.gain_db) {
        if *hz >= 2500.0 {
            *db = 0.0;
        }
    }
    for anchor in &mut p.voicing.bridge.as_mut().expect("the base has a bridge curve").backbone {
        anchor.gain_db = match anchor.hz as u32 {
            4500 => 5.0,
            9000 => 2.0,
            16000 => -4.0,
            _ => continue,
        };
    }
    // Metal on wire clicks: higher, wider and shorter than felt's knock.
    p.noise.strike = StrikeNoise {
        centroid_hz: 3500.0,
        decay_s: 0.02,
        bandwidth_hz: 8000.0,
        velocity_db: 30.0,
        level_db: anchors(&[(21, -32.5), (60, -29.0), (96, -25.5)]),
    };
}

// ------------------------------------------------------------- recipe helpers

/// One value a key, straight between `anchors` and flat beyond them.
fn line(anchors: &[(u8, f32)]) -> Vec<f32> {
    (LOWEST_KEY..=HIGHEST_KEY)
        .map(|key| {
            let above = anchors.iter().position(|a| a.0 >= key).unwrap_or(anchors.len());
            if above == 0 || above == anchors.len() {
                return anchors[above.min(anchors.len() - 1)].1;
            }
            let ((k0, v0), (k1, v1)) = (anchors[above - 1], anchors[above]);
            v0 + (v1 - v0) * f32::from(key - k0) / f32::from(k1 - k0)
        })
        .collect()
}

/// [`line`] in the logarithm.
fn curve(anchors: &[(u8, f32)]) -> Vec<f32> {
    let logs: Vec<(u8, f32)> = anchors.iter().map(|&(k, v)| (k, v.ln())).collect();
    line(&logs).iter().map(|v| v.exp()).collect()
}

/// The compression, m, at which [`felt`] scales the force: about mezzo-forte.
const MEZZO_FORTE_M: f32 = 3e-4;

/// Scales the force of the felt at [`MEZZO_FORTE_M`], key by key, and raises
/// its exponent.
fn felt(p: &mut Preset, force: &[(u8, f32)], exponent: f32) {
    let notes = &mut p.notes;
    for (i, force) in line(force).into_iter().enumerate() {
        notes.hammer_exponent[i] += exponent;
        notes.hammer_stiffness[i] *= force * MEZZO_FORTE_M.powf(-exponent);
    }
}

/// The felt outright: its force, N, at [`MEZZO_FORTE_M`] and its exponent.
fn felt_force(p: &mut Preset, force: &[(u8, f32)], exponent: &[(u8, f32)]) {
    let notes = &mut p.notes;
    notes.hammer_exponent = line(exponent);
    let force = curve(force);
    notes.hammer_stiffness =
        force.iter().zip(&notes.hammer_exponent).map(|(f, p)| f * MEZZO_FORTE_M.powf(-p)).collect();
}

/// The hammer speeds, m/s, of each of the velocity curve's registers.
fn speeds(p: &mut Preset, speeds: [[f32; 5]; 3]) {
    let registers = &mut p.hammer.velocity_curve.registers;
    assert_eq!(registers.len(), speeds.len());
    for (register, speeds) in registers.iter_mut().zip(speeds) {
        register.speeds = speeds.to_vec();
    }
}

/// Raises what the strings give the bridge by `gain`. The strings then hear no
/// more of each other than before: their coupling comes down by as much. Force
/// and felt are ahead of it and the action is quoted against the strike, so all
/// else is as it was.
fn louder(p: &mut Preset, gain: f32) {
    p.voicing.excitation_scale *= gain;
    p.voicing.resonance_coupling /= gain;
}

fn anchors(level: &[(u8, f32)]) -> Vec<NoiseAnchor> {
    level.iter().map(|&(key, db)| NoiseAnchor { key, db }).collect()
}

fn lift(level: &mut [NoiseAnchor], db: f32) {
    level.iter_mut().for_each(|a| a.db += db);
}

/// Replaces the values at `keys` by their neighbours', in the logarithm.
fn interpolate(table: &mut [f32], keys: &[u8]) {
    let kept: Vec<(u8, f32)> = (LOWEST_KEY..=HIGHEST_KEY)
        .zip(table.iter().copied())
        .filter(|(k, _)| !keys.contains(k))
        .collect();
    let whole = curve(&kept);
    for key in keys {
        let i = usize::from(key - LOWEST_KEY);
        table[i] = whole[i];
    }
}

// ---------------------------------------------------------------------- level

/// The level of every shipped preset, dB(A): the mean energy of the benchmark
/// phrases, both channels, as [`a_weighted_channels_db`] counts it, which is
/// 3 dB under the RMS of a meter. The highest, to the half decibel, at which ten notes
/// at velocity 127 stay under the limiter in every one of them; `concert-grand-d`
/// sets it.
const LOUDNESS_DB: f64 = -45.5;

fn loudness_db(preset: &Preset) -> f64 {
    let (energy, samples) = phrase_set()
        .par_iter()
        .map(|phrase| {
            let events = to_render_events(&phrase.events);
            let (l, r) = render_to_buffer(preset, &events, phrase.duration_s as f32);
            // Hann windows a quarter apart, which count every moment alike.
            const WINDOW: usize = 1 << 15;
            let silence = vec![0.0f32; WINDOW];
            let pad = |x: &[f32]| [&silence, x, &silence].concat();
            let (l, r) = (pad(&l), pad(&r));
            let energy: f64 = (0..l.len() - WINDOW)
                .step_by(WINDOW / 4)
                .map(|i| {
                    let window = [&l[i..i + WINDOW], &r[i..i + WINDOW]];
                    10f64.powf(a_weighted_channels_db(&window, f64::from(SAMPLE_RATE), Taper::Sustain) / 10.0)
                })
                .sum();
            (energy * (WINDOW as f64 / 4.0), phrase.duration_s * f64::from(SAMPLE_RATE))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    10.0 * (energy / samples).log10()
}

/// Brings a preset to [`LOUDNESS_DB`], to the hundredth of a decibel, and says
/// what that did.
fn level(preset: &mut Preset) -> String {
    // Read where nothing reaches the limiter.
    const QUIET_DB: f32 = -20.0;
    let was = preset.soundboard.output_gain_db;
    preset.soundboard.output_gain_db = QUIET_DB;
    let loud = loudness_db(preset) - f64::from(QUIET_DB);
    preset.soundboard.output_gain_db = (((LOUDNESS_DB - loud) * 100.0).round() / 100.0) as f32;
    format!(
        "{:18} output_gain_db {was} -> {}: {:.2} dB(A), {}",
        preset.name,
        preset.soundboard.output_gain_db,
        loudness_db(preset),
        limiter(preset)
    )
}

/// The peak of the reference chord, for [`level`]'s report.
fn limiter(preset: &Preset) -> String {
    let chord: Vec<RenderEvent> = [36u8, 43, 48, 52, 55, 60, 64, 67, 72, 76]
        .into_iter()
        .map(|key| RenderEvent::new(0.0, Event::NoteOn { key, vel: 127 }))
        .collect();
    let (l, r) = render_to_buffer(preset, &chord, 0.6);
    let peak = l.iter().chain(&r).fold(0.0f32, |m, x| m.max(x.abs()));
    format!("ten notes at 127 peak at {peak:.3}")
}

/// Levels every preset in `dir` but the `written`, which a recipe has just
/// levelled in `out`. A file keeps its own name: a variation carries its base's
/// inside.
fn level_all(dir: &Path, out: &Path, written: &[String]) -> Exit {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .collect();
    files.sort();
    for file in files {
        if written.iter().any(|name| file.file_stem().is_some_and(|stem| stem == name.as_str())) {
            continue;
        }
        let mut preset = Preset::load(&file)?;
        println!("{}", level(&mut preset));
        save(&preset, &out.join(file.file_name().expect("a file of the directory")))?;
    }
    Ok(())
}

/// How far a key may stand from its neighbours, dB, before [`even`] moves it:
/// the unevenness of a well-regulated piano is left in.
const EVEN_DB: f64 = 0.5;
/// And how far the furthest may be left, dB: a pass moves what its neighbours hear.
const EVEN_ENOUGH_DB: f64 = 0.8;

/// Each key's level as the level stage reads it, dB(A), the mean of three
/// velocities.
fn key_levels(preset: &Preset) -> Vec<f64> {
    (LOWEST_KEY..=HIGHEST_KEY)
        .into_par_iter()
        .map(|key| {
            let levels = EVENNESS_VELOCITIES.map(|v| engine_level_db(preset, key, v));
            levels.iter().sum::<f64>() / levels.len() as f64
        })
        .collect()
}

/// The slow curve of level against key: at each key the line through its
/// neighbours up to [`NEIGHBOUR_REACH`] away, and those lines blended.
fn slow_curve(levels: &[f64]) -> Vec<f64> {
    let keys = 0..levels.len();
    let reach = usize::from(NEIGHBOUR_REACH);
    let lines: Vec<(f64, f64)> = keys
        .clone()
        .map(|i| {
            let near = i.saturating_sub(reach)..(i + reach + 1).min(levels.len());
            let points: Vec<(f64, f64)> =
                near.filter(|&j| j != i).map(|j| (j as f64 - i as f64, levels[j])).collect();
            theil_sen(&points)
        })
        .collect();
    keys.map(|i| {
        let (mut sum, mut weights) = (0.0, 0.0);
        for (j, (slope, at)) in lines.iter().enumerate() {
            let away = i as f64 - j as f64;
            let weight = (reach as f64 + 1.0 - away.abs()).max(0.0);
            sum += weight * (at + slope * away);
            weights += weight;
        }
        sum / weights
    })
    .collect()
}

/// Closes each key on the slow curve of `compass`'s levels, or of its own,
/// through `notes.bridge_gain`: a key further off than [`EVEN_ENOUGH_DB`] sends all
/// that are over [`EVEN_DB`] back to that.
fn even(preset: &mut Preset, compass: Option<&Preset>) -> Exit {
    let slow = slow_curve(&key_levels(compass.unwrap_or(preset)));
    for pass in 0..6 {
        let levels = key_levels(preset);
        let mut error: Vec<f64> = levels.iter().zip(&slow).map(|(l, s)| l - s).collect();
        let mut sorted = error.clone();
        sorted.sort_by(f64::total_cmp);
        let common = sorted[sorted.len() / 2];
        error.iter_mut().for_each(|e| *e -= common);
        let worst = error.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        println!("{}: pass {pass}, worst key {worst:.2} dB from the compass", preset.name);
        if worst <= EVEN_ENOUGH_DB {
            return Ok(());
        }
        for (gain, e) in preset.notes.bridge_gain.iter_mut().zip(&error) {
            *gain *= 10f64.powf(-e.signum() * (e.abs() - EVEN_DB).max(0.0) / 20.0) as f32;
        }
        Preset::from_toml(&preset.to_toml())?;
    }
    Err(format!("{}: a key is still over {EVEN_ENOUGH_DB} dB from the compass", preset.name).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn presets() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../presets")
    }

    /// Equal to one part in 100 000: the recipes go through `powf` and `exp`,
    /// whose last digit is the platform's.
    fn same(a: &toml::Value, b: &toml::Value, at: &str) {
        use toml::Value::{Array, Float, Table};
        match (a, b) {
            (Table(a), Table(b)) => {
                assert!(a.keys().eq(b.keys()), "{at} has other fields");
                a.iter().for_each(|(key, value)| same(value, &b[key], &format!("{at}.{key}")));
            }
            (Array(a), Array(b)) => {
                assert_eq!(a.len(), b.len(), "{at}");
                a.iter().zip(b).enumerate().for_each(|(i, (a, b))| same(a, b, &format!("{at}[{i}]")));
            }
            (Float(a), Float(b)) => {
                assert!((a - b).abs() <= 1e-5 * a.abs().max(b.abs()), "{at}: {a} and {b}");
            }
            _ => assert_eq!(a, b, "{at}"),
        }
    }

    /// Fails when a recipe or its base has changed and the preset has not been
    /// written again. The evening and the level are fitted after the recipe and
    /// left out.
    #[test]
    fn every_voiced_preset_is_what_its_recipe_writes() {
        for recipe in &RECIPES {
            let shipped = Preset::load(&presets().join(format!("{}.toml", recipe.name))).unwrap();
            let mut made = Preset::load(&presets().join(format!("{}.toml", recipe.base))).unwrap();
            (recipe.voice)(&mut made);
            made.name = recipe.name.into();
            made.notes.bridge_gain = shipped.notes.bridge_gain.clone();
            made.soundboard.output_gain_db = shipped.soundboard.output_gain_db;
            let value = |p: &Preset| p.to_toml().parse::<toml::Value>().unwrap();
            same(&value(&made), &value(&shipped), recipe.name);
        }
    }

    /// Two files may carry one name inside, and a recipe written in the same run
    /// is not written over by the levelling of its base.
    #[test]
    fn levelling_a_directory_writes_each_file_back_to_itself() {
        let root = std::env::temp_dir().join(format!("piano-voice-{}", std::process::id()));
        let (dir, out) = (root.join("in"), root.join("out"));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |file: &str, from: &str, change: fn(&mut Preset)| {
            let mut preset = Preset::load(&presets().join(from)).unwrap();
            change(&mut preset);
            std::fs::write(dir.join(file), preset.to_toml()).unwrap();
        };
        put("default.toml", "default.toml", |_| ());
        // Far into the limiter, which the level is to be read without.
        put("a-variation.toml", "default.toml", |p| {
            p.soundboard.shelf_hz = 3000.0;
            p.soundboard.output_gain_db = 24.0;
        });
        put("vintage-honkytonk.toml", "vintage-honkytonk.toml", |p| p.soundboard.shelf_gain_db = -5.0);
        let args = ["vintage-honkytonk", "--loudness", "--dir", dir.to_str().unwrap(), "--out", out.to_str().unwrap()];
        run(args.map(String::from).to_vec()).unwrap();

        let read = |file: &str| Preset::load(&out.join(file)).unwrap();
        let default = Preset::load(&presets().join("default.toml")).unwrap();
        assert_eq!(read("default.toml").soundboard.shelf_hz, default.soundboard.shelf_hz);
        assert_eq!(read("a-variation.toml").soundboard.shelf_hz, 3000.0);
        assert_eq!(read("vintage-honkytonk.toml").soundboard.shelf_gain_db, 2.0);
        for file in ["default.toml", "a-variation.toml", "vintage-honkytonk.toml"] {
            let over = loudness_db(&read(file)) - LOUDNESS_DB;
            assert!(over.abs() <= 0.1, "{file} is {over:+.2} dB off");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Heard one after the other, no preset is louder than the next. A tenth of
    /// a decibel is for the platform's arithmetic.
    #[test]
    fn every_preset_plays_at_one_loudness() {
        for name in piano_tuner::checks::SHIPPED {
            let preset = piano_tuner::checks::shipped(name);
            let over = loudness_db(&preset) - LOUDNESS_DB;
            println!("{:18} {over:+.2} dB", preset.name);
            assert!(over.abs() <= 0.1, "{} is {over:+.2} dB off", preset.name);
        }
    }
}
