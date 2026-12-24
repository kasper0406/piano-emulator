//! **A key's own loudness against the recording of the same key** — the
//! quantity `DECISIONS.md` 272 measured, named and decided not to write
//! anywhere, and item 457 re-opened.
//!
//! [`piano_tuner::estimate::level`] holds the estimator and the argument for its
//! shape; this is the driver. It renders every key of the compass and, at the
//! thirty the library recorded, the recording of the same key and the same key
//! out of the neighbouring velocity layer; measures the A-weighted energy of the
//! note's head **per channel** (the mean of the two channels' energies, never
//! the fold-down, which cancels a spaced pair's partials: `DECISIONS.md` 571);
//! and writes the shrunk, smoothed, capped per-key level into
//! `notes.partial_gains`, as one gain on the key's whole row ([`Levelled`]).
//!
//! # Why `notes.partial_gains` and not a table of its own
//!
//! Item 272 tried `notes.bridge_gain` and measured it worse: a per-key level is
//! exactly what that table is, but it is also what `DECISIONS.md` 44 calibrated
//! the engine's flattened compass on and what item 282's decomposition is
//! about, and hiding a library's gain inside a physical table is how a
//! measurement becomes a lie. `notes.partial_gains` is where a key's *radiated*
//! level already lives: `estimate::shaping::energy_offset` takes the scalar out
//! of the row on purpose, `flatten_row` puts one back into it, and
//! `fit::motion`'s `LEVEL_BAND_DB` already licenses a fitted row to carry two
//! sigmas of it as a side effect. What this stage changes is that the level is
//! now written **on purpose, against the recording, and smoothed across the
//! compass** instead of being whatever the row's shape happened to drag with it.
//!
//! # The loop
//!
//! Closed on the render, like every other stage here (items 137, 199, 211, 264,
//! 273, 300): pass one measures each key's deficit and fits the curve, and each
//! pass after it measures what is **left** of the target and corrects the row
//! by it, damped. The target is fitted once and never re-fitted, which is the
//! whole of the difference between this and the per-key free gain item 272
//! refused — a target that were re-fitted every pass would converge on each
//! key's own measurement however much of it is the library's take-to-take gain.
//!
//! ```sh
//! cargo run --release -p piano-tuner -- level \
//!     data/salamander presets/salamander-c5.toml
//! cargo run --release -p piano-tuner -- level \
//!     data/salamander presets/salamander-c5.toml --passes 3 --out /tmp/levelled.toml
//! # a preset whose library is not here, evened against its own neighbours:
//! cargo run --release -p piano-tuner -- level \
//!     --neighbours presets/concert-grand-d.toml --out /tmp/evened.toml
//! ```

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use piano_emulator::preset::Preset;
use piano_tuner::cache;
use piano_tuner::checks::PLANS;
use piano_tuner::estimate::level::{
    departures_db, evenness_corrections_db, head_level_db, steps_db, take_distances_db,
    unsampled_level_correction_db, worst_departure_db, LevelCurve, LevelPoint,
    EVENNESS_VELOCITIES, HEAD_S, MAX_LEVEL_DB, UNSAMPLED_DEADBAND_MAX_DB,
};
use piano_tuner::estimate::shaping::MAX_ROW_CELLS;
use piano_tuner::preset::{MAX_PARTIAL_GAIN, MIN_PARTIAL_GAIN};
use piano_tuner::realism::VelocityLayers;
use piano_tuner::renders::engine_level_db;
use piano_tuner::sampler::SAMPLER_VERSION;
use piano_tuner::{Audio, SampleLibrary, Sampler, SamplerEvent, TimedEvent, SAMPLE_RATE};

/// The velocity every render here is taken at.
///
/// The melody's own, because the percept this stage exists for is a melody:
/// `DECISIONS.md` 453's ladder, the `c4_ledger` instrument and the melody
/// board's `loudness` column are all at this velocity, so the number this stage
/// closes is the number they read.
const VELOCITY: u8 = piano_tuner::realism::ODE_MELODY_VEL;
/// Seconds of each recording kept.
const RENDER_S: f64 = 2.6;
const FIRST_KEY: u8 = 21;
const LAST_KEY: u8 = 108;
const KEYS: usize = (LAST_KEY - FIRST_KEY) as usize + 1;
const SR: f64 = SAMPLE_RATE as f64;
const MAX_CACHED_BUFFERS: usize = 8;

/// Share of one pass's remaining error applied. The row's cells multiply
/// amplitudes and the note's rendered level also contains its mechanism noise,
/// its halo and the partials the row does not cover, so the response to a lift
/// is near one and not one; damping turns that into convergence.
const DAMPING: f64 = 0.8;

/// Closures [`even_out`] makes at most, and how far inside its limit
/// it aims after a refit, dB, so that what a closure leaves is inside.
const EVEN_PASSES: usize = 6;
const EVEN_MARGIN_DB: f64 = 0.25;

thread_local! {
    static SAMPLER: RefCell<Option<Sampler>> = const { RefCell::new(None) };
}

fn with_sampler<T>(
    sfz: &Path,
    body: impl FnOnce(&mut Sampler) -> Result<T, piano_tuner::Error>,
) -> Result<T, piano_tuner::Error> {
    SAMPLER.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(Sampler::new(sfz)?);
        }
        let sampler = slot.as_mut().expect("a player was just built");
        let out = body(sampler);
        if sampler.cached_buffers() > MAX_CACHED_BUFFERS {
            sampler.clear_cache();
        }
        out
    })
}

/// Secondary calibration velocity for unsampled-key smoothness closure.
const HIGH_VELOCITY: u8 = 92;

fn render_reference(sampler: &mut Sampler, key: u8, vel: u8) -> Result<Audio, piano_tuner::Error> {
    let events = [TimedEvent::new(0.0, SamplerEvent::NoteOn { key, vel })];
    let rendered = sampler.render(&events, RENDER_S + 0.2)?;
    // The onset on the channels' RMS, as every per-channel reader finds it.
    let frames = rendered.channels.iter().map(Vec::len).min().unwrap_or(0);
    let rms: Vec<f32> = (0..frames)
        .map(|i| {
            let e: f32 = rendered.channels.iter().map(|c| c[i] * c[i]).sum();
            (e / rendered.channels.len() as f32).sqrt()
        })
        .collect();
    let onset = piano_tuner::detect_onset(&rms, SR);
    let skip = (onset * SR).round() as usize;
    let frames = (RENDER_S * SR) as usize;
    let cut = |c: &Vec<f32>| -> Vec<f32> {
        (0..frames)
            .map(|n| c.get(skip + n).copied().unwrap_or(0.0))
            .collect()
    };
    Audio::new(SAMPLE_RATE, rendered.channels.iter().map(cut).collect())
}

/// A note's level ([`head_level_db`]).
fn head_db(audio: &Audio) -> f64 {
    let channels: Vec<&[f32]> = audio.channels.iter().map(Vec::as_slice).collect();
    head_level_db(&channels, SR)
}

/// A preset being levelled, with what each key has been moved by since.
///
/// Every row is written from the one the preset came with and the key's whole
/// lift, never from the row the last correction left: a cell that a cut drives
/// into [`MIN_PARTIAL_GAIN`] would otherwise stay up there when a later
/// correction takes some of the cut back, and the row come out with a step in
/// it. A cell the lift itself puts past a bound does sit at the bound.
#[derive(Clone)]
struct Levelled {
    preset: Preset,
    rows: Vec<Vec<f32>>,
    lift_db: Vec<f64>,
}

impl Levelled {
    fn new(preset: Preset) -> Levelled {
        let mut rows = preset.notes.partial_gains.clone();
        rows.resize(KEYS, Vec::new());
        Levelled {
            preset,
            rows,
            lift_db: vec![0.0; KEYS],
        }
    }

    /// Adds `db` to `key` through its `notes.partial_gains` row.
    ///
    /// A key with **no** row plays the engine's own excitation and is given a
    /// flat one, [`MAX_ROW_CELLS`] long, to carry a level. It is then named in
    /// `notes.synthesized_texture`: its level may be measured, its shape is not,
    /// and the texture stage must not read it as a recorded key's. Unless it has
    /// a split of its own in `notes.false_beat`: that list speaks for both
    /// tables, and the texture stage clears what it names. (That stage then
    /// counts the flat row as a measured one.)
    ///
    /// A row that is there keeps its length, which the texture and brilliance
    /// stages read as how far up the key was fitted. The partials past it are not
    /// levelled.
    fn lift(&mut self, key: u8, db: f64) {
        let index = usize::from(key - FIRST_KEY);
        self.lift_db[index] += db;
        let gain = 10f64.powf(self.lift_db[index] / 20.0);
        let cells = self.preset.string_params(key).partial_count().min(MAX_ROW_CELLS);
        let notes = &mut self.preset.notes;
        let mut row = self.rows[index].clone();
        let has_split = notes.false_beat.get(index).is_some_and(|splits| !splits.is_empty());
        let named = &mut notes.synthesized_texture;
        if row.is_empty() && !has_split && !named.contains(&key) {
            named.push(key);
            named.sort_unstable();
        }
        if row.is_empty() {
            row.resize(cells, 1.0);
        }
        for cell in &mut row {
            *cell = ((f64::from(*cell) * gain) as f32).clamp(MIN_PARTIAL_GAIN, MAX_PARTIAL_GAIN);
        }
        let table = &mut self.preset.notes.partial_gains;
        table.resize(KEYS, Vec::new());
        table[index] = row;
    }
}

/// The engine's level at every one of `keys`, `(key, dB)`.
fn levels_at(preset: &Preset, keys: &[u8], velocity: u8) -> Vec<(u8, f64)> {
    keys.par_iter()
        .map(|&key| (key, engine_level_db(preset, key, velocity)))
        .collect()
}

/// Moves each key of `before` by `target(key)` dB, closed on the render: every
/// pass corrects the row by what is left of the target, damped. Returns the
/// levels the last pass left; `report` is shown every pass's.
fn close_on_target(
    levelled: &mut Levelled,
    before: &[(u8, f64)],
    passes: usize,
    target: impl Fn(u8) -> f64,
    mut report: impl FnMut(usize, &[(u8, f64)]),
) -> Result<Vec<(u8, f64)>, Box<dyn std::error::Error>> {
    let keys: Vec<u8> = before.iter().map(|&(key, _)| key).collect();
    let mut current = before.to_vec();
    for pass in 1..=passes {
        for (&(key, was), &(_, now)) in before.iter().zip(&current) {
            let step = DAMPING * (target(key) - (now - was));
            if step.is_finite() && step.abs() >= 0.01 {
                levelled.lift(key, step);
            }
        }
        levelled.preset.validate()?;
        current = levels_at(&levelled.preset, &keys, VELOCITY);
        report(pass, &current);
    }
    Ok(current)
}

/// The levels the evenness of a compass is read from, one list per velocity.
fn evenness_levels(preset: &Preset, keys: &[u8]) -> Vec<Vec<(u8, f64)>> {
    EVENNESS_VELOCITIES
        .iter()
        .map(|&v| levels_at(preset, keys, v))
        .collect()
}

/// Brings every key, recorded or not, to within `limit_db` of its neighbours
/// ([`evenness_corrections_db`]), closed on the render. It does not act on the
/// step between two keys. What it leaves is printed, and is the evenness gate's
/// to judge.
fn even_out(
    levelled: &mut Levelled,
    keys: &[u8],
    limit_db: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("evenness, to within {limit_db:.2} dB of the neighbours:");
    let before = levelled.lift_db.clone();
    for pass in 0..=EVEN_PASSES {
        let levels = evenness_levels(&levelled.preset, keys);
        for (v, at) in EVENNESS_VELOCITIES.iter().zip(&levels) {
            let (key, d) = worst(&departures_db(at));
            let (from, step) = worst(&steps_db(at));
            println!(
                "  pass {pass}, v{v}: worst departure {d:+.2} dB at key {key}, worst step \
                 {step:+.2} from key {from}"
            );
        }
        let mut corrections = evenness_corrections_db(&levels, limit_db);
        corrections.retain(|(_, db)| db.abs() >= 0.02);
        if pass == EVEN_PASSES || corrections.is_empty() {
            break;
        }
        for (key, db) in corrections {
            levelled.lift(key, DAMPING * db);
        }
        levelled.preset.validate()?;
    }
    for (key, (now, was)) in (FIRST_KEY..).zip(levelled.lift_db.iter().zip(&before)) {
        if now != was {
            println!("  key {key} {:>4} moved {:+.2} dB", note_name(key), now - was);
        }
    }
    Ok(())
}

fn worst(rows: &[(u8, f64)]) -> (u8, f64) {
    rows.iter()
        .copied()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap_or((0, f64::NAN))
}

fn note_name(key: u8) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    format!("{}{}", NAMES[usize::from(key) % 12], i32::from(key) / 12 - 1)
}

/// `--neighbours <preset> --out <file>`: evens a preset whose library is not
/// here against itself.
fn neighbours(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [preset, flag, out] = args else {
        return Err("usage: level --neighbours <preset> --out <file>".into());
    };
    if flag != "--out" {
        return Err(format!("level --neighbours: {flag} is not --out").into());
    }
    let mut levelled = Levelled::new(Preset::load(Path::new(preset))?);
    let keys: Vec<u8> = (FIRST_KEY..=LAST_KEY).collect();
    even_out(&mut levelled, &keys, UNSAMPLED_DEADBAND_MAX_DB)?;
    levelled.preset.save(Path::new(out))?;
    println!("wrote {out}");
    Ok(())
}

pub fn run(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    if args.first().is_some_and(|a| a == "--neighbours") {
        return neighbours(&args[1..]);
    }
    let mut args = args.into_iter();
    let data = PathBuf::from(args.next().unwrap_or_else(|| "data/salamander".into()));
    let preset_path = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "presets/salamander-c5.toml".into()),
    );
    let rest: Vec<String> = args.collect();
    let flag = |name: &str| -> Option<&String> {
        rest.iter()
            .position(|a| a == name)
            .and_then(|i| rest.get(i + 1))
    };
    let out: Option<PathBuf> = flag("--out").map(PathBuf::from);
    let passes: usize = flag("--passes").and_then(|v| v.parse().ok()).unwrap_or(0);
    // Whichever library this tree is, rather than Salamander's own filename:
    // `adapter::instrument_path` resolves a described library through its
    // LibrarySpec and an undescribed one by its single map (DECISIONS.md 521).
    let sfz = piano_tuner::adapter::instrument_path(&data)?;
    if !sfz.exists() {
        eprintln!("the reference piano is not here: {}", sfz.display());
        std::process::exit(2);
    }
    let (preset, _) = level(&data, &sfz, Preset::load(&preset_path)?, passes)?;
    if let Some(path) = &out {
        preset.save(path)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

/// One run: `preset` levelled on the library at `sfz`, and whether a recorded
/// key wanted more than one run may write ([`MAX_LEVEL_DB`]), which the next
/// run then gives it.
pub fn level(
    data: &Path,
    sfz: &Path,
    preset: Preset,
    passes: usize,
) -> Result<(Preset, bool), Box<dyn std::error::Error>> {
    let mut levelled = Levelled::new(preset);
    let library = SampleLibrary::from_sfz(sfz)?;
    let mut sampled: Vec<u8> = library.samples().map(|s| s.key).collect();
    sampled.sort_unstable();
    sampled.dedup();
    let keys: Vec<u8> = (FIRST_KEY..=LAST_KEY).collect();

    let reference_cache = cache::reference_dir(data);
    let layers = VelocityLayers::from_library(&library)?;
    let alt_velocity = layers.alternate(VELOCITY);
    let fingerprint = |what: &str, vel: u8| -> Result<cache::Fingerprint, piano_tuner::Error> {
        let mut k = cache::Fingerprint::new();
        // The cut is made at an onset found on the channels' RMS (it was the
        // fold-down's before `DECISIONS.md` 571), so the key says so.
        k.str(what)
            .str("rms-onset")
            .u64(u64::from(SAMPLER_VERSION))
            .file(sfz)?
            .u64(u64::from(SAMPLE_RATE))
            .u64(u64::from(vel))
            .f64(RENDER_S);
        Ok(k)
    };
    let own_key = fingerprint("level/reference", VELOCITY)?;
    let alt_key = fingerprint("level/alt-layer", alt_velocity)?;

    println!(
        "per-key level: engine on {}, reference {}\n\
         {} keys at velocity {VELOCITY}, A-weighted over the first {HEAD_S} s, per channel",
        levelled.preset.name,
        sfz.display(),
        keys.len(),
    );

    let read_reference = |what: &str, mut k: cache::Fingerprint, key: u8, vel: u8| {
        k.u64(u64::from(key));
        let path = reference_cache.join(format!("{what}-key{key:03}-{}.wav", k.hex()));
        cache::audio(&path, || with_sampler(sfz, |s| render_reference(s, key, vel)))
            .map(|a| head_db(&a))
    };

    // The reference side never moves, so it is measured once.
    let reference: Vec<(u8, Option<(f64, f64)>)> = keys
        .par_iter()
        .map(|&key| -> Result<(u8, Option<(f64, f64)>), piano_tuner::Error> {
            if !sampled.contains(&key) {
                return Ok((key, None));
            }
            let own = read_reference("level", own_key, key, VELOCITY)?;
            let alt = read_reference("level-alt", alt_key, key, alt_velocity)?;
            Ok((key, Some((own, alt))))
        })
        .collect::<Result<Vec<_>, _>>()?;

    // How far each recorded key's two takes are apart, dB.
    let takes: Vec<(u8, f64)> = {
        let read: Vec<(u8, (f64, f64))> =
            reference.iter().filter_map(|&(key, r)| Some((key, r?))).collect();
        let levels: Vec<(f64, f64)> = read.iter().map(|&(_, r)| r).collect();
        read.iter().map(|&(key, _)| key).zip(take_distances_db(&levels)).collect()
    };
    let take_of = |key: u8| -> f64 {
        takes.iter().find(|&&(k, _)| k == key).map_or(f64::NAN, |&(_, d)| d)
    };

    let before = levels_at(&levelled.preset, &keys, VELOCITY);
    let points: Vec<LevelPoint> = reference
        .iter()
        .filter_map(|&(key, r)| {
            let (own, _) = r?;
            let engine = before.iter().find(|&&(k, _)| k == key)?.1;
            Some(LevelPoint {
                key,
                error_db: engine - own,
                take_db: take_of(key),
            })
        })
        .collect();
    let curve = LevelCurve::fit(&points);
    println!(
        "\nthe curve: common offset {:+.2} dB (the engine's gain against the library's, \
         nobody's error)\n  \
         line exp({:+.4}{:+.5}·key) (r {:+.3}, n {}), take-to-take sigma {:.2} dB, \
         residual sigma {:.2} dB, median belief {:.2}\n  \
         written: {:+.2} at A0, {:+.2} at D#3, {:+.2} at C4, {:+.2} at A4, {:+.2} at C5, \
         {:+.2} at C8 — capped at ±{MAX_LEVEL_DB:.2}",
        curve.offset_db,
        curve.line.intercept,
        curve.line.slope,
        curve.line.correlation,
        curve.line.points,
        curve.take_sigma_db,
        curve.residual_sigma_db,
        curve.shrink,
        curve.at(21),
        curve.at(51),
        curve.at(60),
        curve.at(69),
        curve.at(72),
        curve.at(108),
    );

    // ---- the loop ----------------------------------------------------------
    //
    // Each pass measures what is left of the target on the render and corrects
    // the row by it. The target itself is the curve above and is never
    // re-fitted: see the module header.
    let mut current = close_on_target(&mut levelled, &before, passes, |key| curve.at(key), |pass, now| {
        let worst = now
            .iter()
            .zip(&before)
            .filter(|((key, _), _)| sampled.contains(key))
            .map(|(&(key, now), &(_, was))| (now - was - curve.at(key)).abs())
            .fold(0.0f64, f64::max);
        println!("  pass {pass}: worst recorded key still {worst:.2} dB from its target");
    })?;

    // ---- unsampled-key smoothness closure ----------------------------------
    // Recorded keys are frozen above. Every unsampled key is closed against the
    // linear interpolation of its bracketing recorded keys' FINAL rendered
    // A-weighted levels across the two velocities, with a deadband derived
    // from neighboring take-to-take variability.
    if passes > 0 {
        let engine_levels_vel = |preset: &Preset, vel: u8| -> Vec<f64> {
            levels_at(preset, &keys, vel).into_iter().map(|(_, db)| db).collect()
        };
        let mut lv76 = current.iter().map(|&(_, d)| d).collect::<Vec<f64>>();
        let mut lv92 = engine_levels_vel(&levelled.preset, HIGH_VELOCITY);
        for upass in 1..=3 {
            let mut moved_keys = 0usize;
            let mut worst_dev = 0.0f64;
            for (i, &key) in keys.iter().enumerate() {
                if sampled.contains(&key) {
                    continue;
                }
                let lo = sampled.iter().copied().filter(|&s| s < key).max();
                let hi = sampled.iter().copied().filter(|&s| s > key).min();
                let (Some(lo), Some(hi)) = (lo, hi) else {
                    continue;
                };
                let t = f64::from(key - lo) / f64::from(hi - lo);
                let ilo = usize::from(lo - FIRST_KEY);
                let ihi = usize::from(hi - FIRST_KEY);
                let tgt76 = lv76[ilo] * (1.0 - t) + lv76[ihi] * t;
                let tgt92 = lv92[ilo] * (1.0 - t) + lv92[ihi] * t;
                let dev = 0.5 * ((lv76[i] - tgt76) + (lv92[i] - tgt92));
                worst_dev = worst_dev.max(dev.abs());
                let deadband = 0.5 * (take_of(lo) + take_of(hi));
                let corr = unsampled_level_correction_db(lv76[i], lv92[i], tgt76, tgt92, deadband);
                let step = DAMPING * corr;
                if !step.is_finite() || step.abs() < 0.02 {
                    continue;
                }
                levelled.lift(key, step);
                moved_keys += 1;
            }
            levelled.preset.validate()?;
            lv76 = engine_levels_vel(&levelled.preset, VELOCITY);
            lv92 = engine_levels_vel(&levelled.preset, HIGH_VELOCITY);
            println!(
                "  unsampled pass {upass}: moved {moved_keys} keys (pre-step worst |dev| {worst_dev:.2} dB)"
            );
        }

        // ---- the last rail ---------------------------------------------------
        let recorded: Vec<Vec<(u8, f64)>> = EVENNESS_VELOCITIES
            .iter()
            .map(|&vel| -> Result<Vec<(u8, f64)>, piano_tuner::Error> {
                let key_of_take = fingerprint("level/reference", vel)?;
                sampled
                    .par_iter()
                    .map(|&key| Ok((key, read_reference("level", key_of_take, key, vel)?)))
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        // The piano's own worst key, or the preset's bar where that is stricter: one
        // key 9 dB out would let every other be as far out as that.
        let bar = PLANS.iter().find(|plan| plan.name == levelled.preset.name);
        let limit = bar.map_or(f64::INFINITY, |plan| plan.piano.departure_db);
        even_out(&mut levelled, &keys, worst_departure_db(&recorded).min(limit) - EVEN_MARGIN_DB)?;
        current = levels_at(&levelled.preset, &keys, VELOCITY);
    }

    // ---- the table ---------------------------------------------------------
    println!(
        "\n{:>4} {:>5} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8}",
        "key", "note", "engine", "recording", "take", "err", "seam", "target", "moved"
    );
    for (i, &key) in keys.iter().enumerate() {
        let Some((own, _)) = reference[i].1 else {
            continue;
        };
        let err = before[i].1 - own;
        println!(
            "{:>4} {:>5} {:>9.2} {:>9.2} {:>9.2} {:>8.2} {:>+8.2} {:>+8.2} {:>+8.2}",
            key,
            note_name(key),
            before[i].1,
            own,
            take_of(key),
            err,
            err - curve.offset_db,
            curve.at(key),
            current[i].1 - before[i].1,
        );
    }
    let seams: Vec<f64> = points
        .iter()
        .map(|p| (p.error_db - curve.offset_db).abs())
        .collect();
    let worst_before = seams.iter().copied().fold(0.0f64, f64::max);
    let after: Vec<f64> = keys
        .iter()
        .enumerate()
        .filter(|(_, k)| sampled.contains(k))
        .filter_map(|(i, _)| {
            let (own, _) = reference[i].1?;
            Some(current[i].1 - own)
        })
        .collect();
    let centre = {
        let mut v = after.clone();
        v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    let worst_after = after
        .iter()
        .map(|e| (e - centre).abs())
        .fold(0.0f64, f64::max);
    println!(
        "\nworst recorded key's departure from the register's median level: \
         {worst_before:.2} dB before, {worst_after:.2} dB after"
    );
    let capped = sampled.iter().any(|&key| curve.at(key).abs() > MAX_LEVEL_DB - 0.01);
    Ok((levelled.preset, capped))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key the fit left without a gain row plays the engine's own excitation
    /// and must be levelled like any other: empty rows between levelled ones are
    /// how two presets came to step 8-12 dB from one key to the next.
    #[test]
    fn a_key_without_a_row_reaches_its_target() {
        let mut preset = Preset::default();
        assert!(preset.notes.partial_gains.iter().all(Vec::is_empty));
        // Two rows of 30 of the key's 80 or so partials, one of them drawn, and
        // none at C8, whose bank is two partials long.
        let fitted: Vec<f32> = (0..30).map(|k| if k % 2 == 0 { 1.2 } else { 0.8 }).collect();
        preset.notes.partial_gains = vec![Vec::new(); KEYS];
        preset.notes.partial_gains[usize::from(48 - FIRST_KEY)] = fitted.clone();
        preset.notes.partial_gains[usize::from(50 - FIRST_KEY)] = fitted.clone();
        preset.notes.synthesized_texture = vec![50];
        let wants = [(48u8, -4.0), (50, -4.0), (60, 5.0), (108, 6.0)];
        let keys = wants.map(|(key, _)| key);
        let target = |key: u8| wants.iter().find(|w| w.0 == key).expect("one of them").1;
        let mut levelled = Levelled::new(preset);
        let before = levels_at(&levelled.preset, &keys, VELOCITY);
        let after = close_on_target(&mut levelled, &before, 3, target, |_, _| ()).expect("closes");
        for ((key, was), (_, now)) in before.iter().zip(&after) {
            let missed = now - was - target(*key);
            assert!(missed.abs() < 0.3, "key {key} stops {missed:+.2} dB from its target");
        }
        let preset = &levelled.preset;
        // A row that was there is what it was times one gain, and no longer:
        // its length is how far the key was fitted.
        for key in [48, 50] {
            let row = &preset.notes.partial_gains[usize::from(key - FIRST_KEY)];
            assert_eq!(row.len(), fitted.len());
            for (cell, was) in row.iter().zip(&fitted) {
                assert!((cell / row[0] - was / fitted[0]).abs() < 1e-4, "{cell} from {was}");
            }
        }
        // A level is not a fitted shape: the two that had no row say so.
        assert_eq!(preset.notes.synthesized_texture, [50, 60, 108]);
    }

    /// A cut that drives a weak partial into the gain floor and is then taken
    /// back leaves the row it started from.
    #[test]
    fn a_correction_taken_back_leaves_no_step_in_the_row() {
        let mut preset = Preset::default();
        let row = vec![1.0, 0.06, 0.5];
        preset.notes.partial_gains = vec![Vec::new(); KEYS];
        preset.notes.partial_gains[usize::from(60 - FIRST_KEY)] = row.clone();
        let mut levelled = Levelled::new(preset);
        let now = |l: &Levelled| l.preset.notes.partial_gains[usize::from(60 - FIRST_KEY)].clone();
        levelled.lift(60, -6.0);
        assert_eq!(now(&levelled)[1], MIN_PARTIAL_GAIN);
        levelled.lift(60, 8.0);
        for (cell, was) in now(&levelled).iter().zip(&row) {
            assert!((cell / was - 10f32.powf(2.0 / 20.0)).abs() < 1e-5, "{cell} from {was}");
        }
    }

    /// A key with no gain row but a split of its own keeps the split: naming it
    /// as synthesized would have the next texture run clear both.
    #[test]
    fn a_split_the_key_already_had_is_not_called_drawn() {
        let mut preset = Preset::default();
        preset.notes.false_beat = vec![Vec::new(); KEYS];
        preset.notes.false_beat[usize::from(60 - FIRST_KEY)] =
            vec![piano_emulator::preset::FalseBeat { k: 4, hz: 1.96, db: -10.87 }];
        let mut levelled = Levelled::new(preset);
        levelled.lift(60, 2.0);
        levelled.lift(62, 2.0);
        assert_eq!(levelled.preset.notes.synthesized_texture, [62]);
    }

    /// A key left 9 dB under its neighbours comes back to the limit, and the
    /// keys that were inside it stay where they were.
    #[test]
    fn a_compass_is_left_no_less_even_than_its_limit() {
        let mut levelled = Levelled::new(Preset::default());
        let keys: Vec<u8> = (48..=72).collect();
        levelled.lift(60, -9.0);
        let before = evenness_levels(&levelled.preset, &keys);
        assert!(worst_departure_db(&before) > 7.0);
        even_out(&mut levelled, &keys, 4.75).expect("evens");
        let after = evenness_levels(&levelled.preset, &keys);
        assert!(worst_departure_db(&after) <= 5.0, "{:.2}", worst_departure_db(&after));
        for (was, now) in before.iter().flatten().zip(after.iter().flatten()) {
            assert!(was.0 == 60 || was.1 == now.1, "key {} moved", was.0);
        }
    }
}
