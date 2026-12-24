<p align="center">
  <img src="assets/logo.png" alt="piano emulator" width="640">
</p>

# piano-emulator

A physically modeled (simulated) grand piano — no samples. Every note is synthesized in real time from a model of the instrument: stiff strings, felt hammers, dampers, pedals, and a soundboard. The design goal is sound quality first, with all model parameters exposed so they can later be fitted automatically to recordings of real pianos (see `TUNING.md`).

## What is modeled

- **Strings** — modal synthesis with stiffness inharmonicity (`f_k = k·f0·√(1+Bk²)`) and frequency-dependent decay. A key's 1–3 strings and their two polarizations are not independent oscillators: they terminate on one bridge point, so each partial is a `2N × 2N` coupled system, solved at preset load into `2N` eigenmodes whose frequencies the bridge pulls together and whose decay rates it pushes apart. The mode that radiates most dies first, which is the fast-attack / slow-aftersound double decay — arriving out of one coupling constant rather than out of a hand-set balance.
- **Unison groups** — 1–3 strings per key, unevenly detuned and unevenly struck, coupled through the bridge: real beating and uneven decay rather than envelope tricks.
- **Hammer** — nonlinear felt (Hunt–Crossley hysteresis) integrated against an explicit agraffe reflection; contact time and brightness vary with key and velocity the way measured grands do.
- **Pedals** — sustain as *continuous* damper lift (half-pedaling works), sostenuto with correct capture semantics, and una corda (softer felt, one string of the group unstruck). Keys from G6 up have no dampers, as on a real grand. A damper that is touching but not seated limits the string nonlinearly, so a half-pedal buzzes rather than merely decaying faster.
- **The action** — the piano's own noises, at the levels they were measured at on a real instrument: the key-off thump on every release (scaled by how fast the key is let go), the damper lifting under a silently pressed key, and the pedal tray going down and coming up, scaled by how many dampers actually move. Panned per key, band-limited like the structure-borne path it travels, and deterministic — the same performance renders the same samples. The levels are ratios to a strike of the same key as a microphone hears it, so the strike they are quoted against is measured through the finished chain when the instrument is built: a preset that voices the piano more quietly takes its action down with it.
- **Touch** — a key pressed too gently to reach escapement lifts its damper and strikes nothing, which is how a pianist prepares sympathetic resonance without the pedal; release velocity sets how fast the damper falls.
- **Sympathetic resonance** — undamped strings pick up energy from everything else that rings; strike-and-release with the pedal down leaves the halo behind. A preset can give the bridge its measured admittance — a mean mobility curve with the board's discrete modes on it — and the halo is then coloured by the board the strings actually share instead of being spectrally flat, while a partial that sits on one of those modes loses energy into the board faster than the smooth fitted decay law says (`radiated_share`: T60 11.3 s against 14.6 s with a flat bridge). `render out.wav halo` is a phrase written to show it. Measured honestly the treble aftersound is still 21 dB short of the instrument it was fitted to — and that gap is on the board's late field rather than on this coupling, which has 0.1 dB of authority over it even at the largest value the stability contract will certify (`DECISIONS.md` 182–184).
- **Duplex and aliquot segments** — the lengths of string beyond the bridge and the agraffe, which have no dampers at all. A preset can give a key up to six of them, at measured frequencies rather than harmonic ratios; they are driven by that key's own bridge force and by the rest of the instrument through the bridge, and neither the key, nor the sustain pedal, nor sostenuto, nor una corda can stop them. Play a treble note staccato and the shimmer stays behind — at the top of the schema's range. The hammer's own knock across the bridge sets them ringing (`DECISIONS.md` 481), and in the measured presets each is no louder in a held note than the recording of that key has it (672).
- **Soundboard** — the impulse response of a ribbed spruce plate, computed from the preset's `[soundboard.open_plate]` and convolved with every note, with the lowest body resonances ringing on beside it; per-key stereo placement, and a master chain with a safety limiter. The two polarizations of a key can be panned apart, so a note's stereo image *moves* as the fast plane dies; a preset may set that spread per key, because one number for the whole compass overshoots the treble by three decibels and undershoots the bass by five. A preset may also state `[voicing.mics]`, a pair of virtual capsules over the string band (`PHYSICS.md` §8): each source reaches each capsule with its own delay and gain from where it sits along the bass-treble axis, so the two channels agree at low frequency and drift apart at high, which is what a spaced pair does and what a pan-pot cannot; the plate then adds a difference of its own above `stereo_corner_hz`. Under it, `[voicing.mics.modal]` is the band over which the board is **mode-controlled** — where the plate's own modes put a nodal line between two capsules 12 cm apart, so that both hear the same field with opposite signs and the pair sees more *difference* than sum. It is built as an anti-phase copy of the pair's own sum, on the direct path as well as the board's, so it is there from a note's first sample (`DECISIONS.md` 379), and its `lift` is that difference-over-sum amplitude read straight off the recording. It is the one part of the image a spaced pair cannot produce at any spacing, it is what takes the recording's 125-500 Hz from +0.95 to negative across a single octave, and it is measured off the recording's own sixth-octave interchannel curve rather than asserted. Under it too, `[voicing.mics.unison_field]` is how differently the two capsules hear the **strings of one unison** (`DECISIONS.md` 547-549): each string of a two- or three-string key reaches the pair through its own small departure from the unison's common transfer, so the side of a partial is the strings' *disagreement* and moves as they beat against each other — which is what the recording's per-partial side does and what one transfer per key cannot, however it is set. It is read off the part of the recording's side that drifts over the note, it adds nothing to the mono sum below the master limiter (each coupled mode of the unison carries its own side weight, read from the same state the sum is), single-strung keys carry none, and a bass edge keeps it small below about 140 Hz, where the recording's side does not drift. The whole section is written as mid plus side and replaces only the side, so the mono fold-down is unchanged to `f32` rounding and every mono board stays comparable (except where `position_coloration` asks for a colour of its own); absent, the pan-pot renders bit for bit what it always did. `renders/stereo/STEREO.md` is the A/B: the same two pieces of music through the pan-pot, the pair, the shipped preset and the recording, the three engine takes sharing one gain because they share a mono sum.

Full 88-key polyphony with the sustain pedal down runs at roughly a third of one performance core on an M4 Pro (41.6 % on the measured preset, whose duplex segments are never damped). The engine's offline renderer and the live audio path are the same code, so everything measurable in a rendered WAV is what you hear live.

## System requirements

- **macOS on Apple Silicon** (M-series) is the supported target; developed and tuned on an M4 Pro. The audio thread uses aarch64-specific code (FPCR flush-to-zero) and the modal loops are laid out for NEON; other platforms are untested.
- An output device that can run at **48 kHz** for the command-line player, which
  refuses to resample. The plugin and the app take any rate the host offers:
  `ffi/`'s boundary resampler bridges it, and is bypassed bit-exactly at 48 kHz.
- **Rust 1.82** (`rust-toolchain.toml` pins it and `rustup` installs it on first use).
- For `app/` only — the AUv3 and the standalone app — **Xcode** (26.2 here),
  **macOS 14+**, and **XcodeGen** (`brew install xcodegen`).

## Build & run

```sh
cargo run -p piano-emulator
```

The repository is a cargo workspace: `engine/` is the instrument, `tuner/` is
the offline analysis and parameter-estimation crate `TUNING.md` describes,
`ffi/` is the C ABI a host plugs into, `presets/` holds the instrument's
parameters as data, and `docs/history/` holds the investigation records the
numbered decisions were made from. `app/` is not Rust at all: it is the Swift
AUv3 and the standalone macOS app, built by `./app/build.sh` (see *The plugin
and the app*). `cargo test --release` at
the root runs both crates, including the self-calibration gate, which puts the
tuner's whole estimation pipeline over notes the engine rendered from a known
preset and checks that the parameters come back.

A fourth directory, `forensics/`, is a workspace member but **not** a default
one, so nothing at the root ever builds it: it holds the one-shot instruments
that were each built to settle one question, run, and quoted into a numbered
`DECISIONS.md` item. They are the reproducibility record behind those items and
are built on demand with `cargo build -p forensics`; `forensics/README.md` is
their index. Everything that gets run *again* when the instrument moves — the
preset factory and the standing boards — is a subcommand of the `piano-tuner`
binary instead:

```sh
cargo run -p piano-tuner -- --help
```

```
track / estimate           one recording: trajectories, or the whole analysis
survey                     stage 1, over a whole sample library
fit --stage <name>         stage 2, the per-note fits (see below)
sympathetic                stage 2: duplex, halo coupling, stereo spread
tail                       stage 2: the upper partials' decay
noise                      stage 2: the mechanism's balance against the tone
mics                       stage 2: the microphone pair, [voicing.mics]
bench / compass / melody / chain
                           the standing boards, each writing its own document
                           into renders/
score / brilliance / register / residuals / ab
                           the audits: print, print, print, print, render
```

**One of those gates is red, on purpose and by name** — and the other one, the
stereo image, is green in `DECISIONS.md` 378-379 after being written red on
purpose three milestones earlier.

`the_engines_stereo_image_is_the_recordings_in_every_band` is the story of
writing the measurement down first. The chain experiment measured the
recording's two channels against the engine's and found the largest single
difference in it sitting where no column of any board could see it — every
metric on every board is a mono sum. The recording is **+0.95 correlated below
125 Hz** and near zero above, which is a spaced pair of microphones; the engine
was **−0.58 in the bass and +0.91 at 6-12 kHz**, which is anti-phase taps on
the soundboard of the time (removed since, `DECISIONS.md` 675) under a pan-pot. All six bands failed. Then `PHYSICS.md` §8 —
`[voicing.mics]`, two virtual capsules over the string band with a per-source
delay and gain and a frequency-dependent coherence on the board's diffuse field
(`DECISIONS.md` 351-358), with its five numbers **fitted off the recording**
rather than swept (359-367): the spacing inverted out of the interchannel delays
the recording carries, the height held at the 12 cm the library's readme states.
That inverted the inversion and left **two of six** bands red, both between 125
and 500 Hz, where item 357 argued no two-point geometry could ever follow the
recording's fall from +0.95 to −0.12 across a single octave — and it was right.
What closed them was measuring the recording at a resolution that shows a shape
rather than six numbers: its **sixth-octave** interchannel correlation is +0.94
at 127 Hz, +0.07 at 160 and **−0.53 at 180**, negative through 254, and inside
±0.25 of zero at every point from 320 Hz to 8 kHz but one, with its other
velocity layer repeating the whole curve to within 0.1. That is a **plate**, in three regimes — one radiator
below its first modes, mode-controlled and *anti-phase across the capsules*
where a nodal line falls between them, and disorganised above modal overlap —
and `[voicing.mics.modal]` is those three regimes, two edge frequencies and a
lift, fitted on the same two surfaces (`DECISIONS.md` 368-377).

That milestone was then found to have been **read through the wrong window**
(`DECISIONS.md` 378): the gate asked for 0.05 s of preroll, which is 2400
samples against a 128-sample block, so every note began 96 samples before the
window it was measured in — two milliseconds outside, and a window that opens in
the middle of a signal opens with a step. Struck at the head of a block the same
instrument was **three of six red**, not none. The window is now
`realism::STEREO_PREROLL_SAMPLES`, a whole number of blocks, asserted at compile
time everywhere this material is rendered, with the recording's own image shown
to be unmoved by the three placements the gate has been read at — which is what
licenses reading the recording from an onset *detector* while the engine is read
from the strike itself. What the honest window then showed (`DECISIONS.md` 379)
is that the mode-controlled band was built out of the wrong signal: it
band-limited the *difference* of the board's two decorrelated taps, and a
difference is neither a nodal line — two capsules straddling one hear the same
field with opposite signs — nor able to act during the strike, since the
soundboard FDN's shortest delay line is 149 samples and its difference is
exactly zero for the first 3.1 ms of every note. Measured in 10 ms frames, C5's
first frame read **+9.9 dB mid over side** in 125-250 Hz where the recording's
reads −1.6 dB. The lobe now adds an anti-phase copy of the **sum**, on the
direct path as well as the board's, which makes `lift` a plain side-over-mid
amplitude — the recording's measured −3.5 dB mid/side ratio *is* a lift of 1.5 —
and `[voicing.mics]` was refitted at the aligned window by `piano-tuner mics
--stage band`, a stage that moves the band and the two trims together because
since the change they build one side signal and are no longer separable.

**All six bands passed** at that point, at a window that opens where the note
does — the engine read +0.945 / −0.057 / −0.196 / −0.032 / +0.023 / +0.068
against the recording's +0.953 / −0.115 / −0.226 / −0.002 / −0.012 / +0.027, a
summed |err| of 0.203 against the 4.967 the gate was written at. **Four of six
pass today**, and the two that do not are the price of `DECISIONS.md` 418's
rail: a lift of 1.5 is what the recording's −3.5 dB mid/side ratio asks for and
a lift above **one** is one loudspeaker inverted against the other, so the
nodal bands now read +0.109 and −0.012 where the recording reads −0.115 and
−0.226. Those two greens had been bought with the artifact a listener heard,
and 418-422 is the arithmetic that says a bar may not move to get them back.
What is *not* closed is
stated in items 377 and 379: on a single melody line the engine's sixth-octave
dip still sits about half an octave above the recording's, and the engine's own
image still moves when the window does (0.38 and 0.34 in the two mid bands)
where the recording's moves by 0.003 — which is a soundboard decay rather than
an image, because in 125-500 Hz a treble key's engine energy is a click where
the recording's is a field. It is deliberately **not** a room, whose absence
`DECISIONS.md` 315 measures rather than assumes. Writing the gate before the mechanism is the order `DECISIONS.md`
317 (a) asks for: a stage built to fix something nothing scores is a stage
nobody can regress (`DECISIONS.md` 346-350).

`a_known_duplex_comes_back_from_the_engines_own_render_of_it` **passes**, and it
is worth knowing what it took, because it failed from the day the unison became
a coupled eigenproblem until `DECISIONS.md` 481: a duplex segment is
deliberately tuned tens of cents off the speaking length's partials, and the
only drive it was ever given was that speaking length's settled bridge force,
which has energy nowhere else. It is launched by the hammer's own broadband
knock across the bridge now — the same wire, continuous over it — and `gain_db`
is normalised to that knock. The injected segment comes back at **+0.00 cents**
having rung **1.40 s of the 1.4 s** it was given.
`the_round_trip_reader_finds_nothing_when_the_duplex_is_silenced` is the
falsification beside it: the same reader on the same render with the segments
taken out has to find nothing.

`the_hammer_is_no_louder_against_the_note_than_the_pianos_is` is the newest
column of that gate and it is **green** after being written red. A listener
found the engine's hammer noise dominant where the piano's is barely audible;
measured as attack tonality — the arithmetic over the geometric mean of the
first 30 ms of a note, which is a noise-to-tone ratio — the engine came back
**7.1 dB noisier than the recordings** over 150 recorded-key × velocity notes,
while the same engine with `[noise.strike]` silenced came back 7.3 dB *more*
tonal: the event was not filling a 7 dB gap, it was overshooting one by 14.4.
`piano-tuner noise` inverts that exactly — two renders per note, one with the
event silenced, so their difference **is** the burst through the whole chain and
every other level of it is arithmetic — and the answer is a velocity law as much
as a level: 17 dB too loud at pianissimo and 3 dB too loud at fortissimo. Level
−7.29 dB and `velocity_db` 24.4 → 43.9 takes the balance to −0.77 dB, and the
melody column from **−3.90 against a bar of 2.05** to **−1.60**
(`DECISIONS.md` 338-342). One thing found on the way is worth its own line:
`REALISM.md`'s `attack` column detects its onsets on the *reference*, and a
sampler plays each recording from the file's own start, so the engine was being
read a median of **19 ms** past its own attack — every attack number written
before item 338 is quoted through that window and is not comparable with one
written after it.

`no_note_of_the_lines_tail_is_brighter_than_the_rest`, red since it was written,
is **green**. `tuner/tests/melody.rs` renders the Ode to Joy melody line solo
through the engine and through the recordings of the same piano and asks whether
any note stands further off the line's own register trend than the recorded keys
of that register stand off theirs. In the **late** window, 0.5-2.0 s of each
note, C4 stood **5.43 dB off in 2-6 kHz share against a bar of 5.32** — the one
pitch of the line whose `partial_sigma_scale` row was fitted, against four
neighbours whose rows were drawn. The seam turned out to be the band **under
2 kHz**, which `TailCorrection::at` holds at exactly one: `estimate::shaping`
writes it at the 30 recorded keys and nothing ever wrote it at the other 58, so
C4's own cells held its fundamental 4.2 dB higher at 0.5 s than the law alone
would and a *share* metric read that as darkness. `tail::LowDecay` makes that
band a compass quantity like the two above it and the column reads **3.76**,
with C4's own departure at **1.88** (`DECISIONS.md` 334-337).

The default (dev) profile is built with `opt-level = 3` — the DSP is unusable unoptimized — so plain `cargo run`/`cargo test` are real-time capable while keeping fast incremental builds. `--release` additionally enables thin LTO and disables debug assertions; it is the profile performance is measured on, and the performance acceptance test only runs there. The binary opens the default output device and drops you into a REPL:

```
n C4 90            strike C4 at velocity 90 (names like F#3, Bb2; A4 = 440 Hz)
hold C4            press the key silently: the damper lifts, nothing sounds
off C4 [rel]       release the key, optionally at a release velocity
chord C3 E3 G3 95  strike together
ped sus 0.5        sustain pedal (0..1, continuous) — also: sos 0|1, uc 0|1
demo               ~15 s musical demo
render out.wav     render offline to WAV — add `demo`, `halo` (the
                   sympathetic-resonance phrase), or a `.mid` file to replay
panic              everything off
quit
```

The same work can be done without an audio device at all:

```sh
cargo run -p piano-emulator -- render out.wav song.mid --preset presets/default.toml
cargo run -p piano-emulator -- preset my-piano.toml   # write out a preset to edit
```

Tests run with plain `cargo test`; add `--release` to include the performance-budget test:

```sh
cargo test --release
```

A test that cannot run is listed as `ignored` with its reason, and counted in
the summary, never passed: `needs data/...` (a sample library that is not
fetched; `PIANO_REQUIRE_DATA=1` makes a missing one a failure instead),
`wall clock` (listed that way under `RUSTFLAGS="--cfg skip_perf_gates"`, which is
how CI runs), `slow` (`cargo test --release -- --ignored slow_`), and the known
gaps. A change that is meant to move the sound regenerates the render reference
in `engine/tests/render_reference.rs`, whose header has the command.

**Iteration convention:** iterate with plain `cargo test` (the dev profile is
already `opt-level = 3`, and the release-only perf/calibration gates skip
themselves) and run `cargo test --release --workspace` once before calling work
done — the dev cycle is several times faster because release carries thin LTO
and a single codegen unit for honest perf numbers.

**The measurement tools are parallel and cache what is not under test.** The
batch drivers render tens of independent notes per run — each render builds its
own engine and shares nothing — so they run across the cores, and every parallel
loop collects into an ordered container: `COMPASS.md`, `REALISM.md` and every
rendered file are the same bytes at any thread count. On top of that, the
*reference* side of a comparison is cached to disk under `data/cache/`, keyed by
content, because it does not move when the engine does:

| cache | holds | keyed on |
|---|---|---|
| `data/cache/reference/` | the Salamander recordings played by `piano_tuner::sampler`, as f32 WAV | `sampler::SAMPLER_VERSION`, the SFZ file's bytes, and the phrase (or key and velocity), duration and sample rate asked for |
| `data/cache/calibration/` | the self-calibration gate's tracked notes | a fingerprint of the engine's own audio and the tracker's own output on a probe note, plus the preset TOML, the note and the tracker settings |

Nothing is invalidated by a timestamp or a `--refresh` flag: a changed input
simply hashes to a different name and misses, so an entry is either the answer
to exactly this question or it is not read at all. The one thing hashing cannot
see is a change to the sampler's own code, which is what `SAMPLER_VERSION` is
for — **bump it in the same commit as any change that moves a rendered sample**;
its doc comment says exactly which changes those are. A cache hit is
bit-identical to a fresh render, not merely close, and
`tuner/tests/reference_cache.rs` is the test that says so. The caches are pure
speed: deleting `data/cache/` changes no number anywhere, and `data/` is
gitignored, so a fresh checkout simply starts cold.

Measured on an M4 Pro (`DECISIONS.md` 284): `compass` 39 s -> 4.2 s cold and
3.1 s warm, `bench` 59 s -> 14.3 s and 6.2 s, and
`cargo test --release -p piano-tuner --test calibration` 161 s -> 41 s and 36 s.
The calibration gate's own subsets are named in that file's header.

## Presets

Every number that voices the instrument — the per-note tables (tuning, inharmonicity, decay, unison detuning, strike position, impedance, damper and hammer parameters), the global constants (polarization balance, couplings, the bridge admittance, hammer felt, soundboard) and the action's own noises — lives in a preset file. `--preset <file.toml>` voices both the live engine and offline renders from it; without it the built-in default is used, which is exactly `presets/default.toml`.

The `f0` table is the tuning, so a stretch-tuned (Railsback) instrument is a preset like any other. The default table is equal temperament.

`presets/salamander-c5.toml` is the first preset *measured* rather than tuned by hand: the tuning, inharmonicity (including the signed fourth-order term the wound bass needs), damping, unison detuning, per-string decay spread, stereo directivity and action noise of the Yamaha C5 recorded as the [Salamander Grand Piano](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html) (Alexander Holm, CC-BY 3.0), estimated from 480 recordings by the tuner. It also carries what only a *second* stage can measure, because it depends on the whole instrument at once rather than on one note: the bridge admittance, the sympathetic coupling, a per-key stereo spread, and the duplex segments of 17 keys, taken from the library's release-resonance recordings at their measured frequencies — a median of 36 cents off the nearest partial of their own note, which is the scatter that makes a duplex sound like one. (Only where the note's own partials are far enough apart for the ±25 cent guard to be a *cut* rather than the whole band: below that the release recording's content in the segment band is the rest of the instrument ringing sympathetically, which the resonance bus already models — `DECISIONS.md` 482. A held note contains far less at those frequencies than a released one suggests, so each is then brought down to what the struck recording has there, and 23 of 79 are left — 672.) Everything the recordings cannot identify — strike position, hammer contact width, felt, soundboard, dampers — is inherited from the default. To reproduce it:

```sh
data/fetch_salamander.sh                       # 707 MiB, checksummed, into the gitignored data/
cargo run --release -p piano-tuner -- survey \
    data/salamander/SalamanderGrandPiano-V3+20200602.sfz \
    --preset presets/default.toml --cache data/cache/salamander \
    --name salamander-c5 --out /tmp/survey.toml \
    --credit 'Salamander Grand Piano V3 (Yamaha C5) by Alexander Holm, CC-BY 3.0'
# here, by hand: the voicing of "Set by hand" below, `sub_fundamental_hpf = true` with it, into /tmp/survey.toml
cargo run --release -p piano-tuner -- fit --stage partials \
    data/salamander/SalamanderGrandPiano-V3+20200602.sfz \
    --preset /tmp/survey.toml --cache data/cache/salamander \
    --out /tmp/salamander-c5.toml   # from the survey's file only: the comb, the dampers and the strike's noise
cargo run --release -p piano-tuner -- sympathetic \
    data/salamander/SalamanderGrandPiano-V3+20200602.sfz \
    --preset /tmp/salamander-c5.toml --out /tmp/salamander-c5.toml
cargo run --release -p piano-tuner -- fit \
    data/salamander/SalamanderGrandPiano-V3+20200602.sfz \
    --preset /tmp/salamander-c5.toml --out /tmp/salamander-c5.toml
cargo run --release -p piano-tuner -- tail \
    data/salamander /tmp/salamander-c5.toml \
    --passes 8 --out /tmp/salamander-c5.toml
cargo run --release -p piano-tuner -- noise \
    data/salamander /tmp/salamander-c5.toml   # a check: what it asks for is not in the recipe
cargo run --release -p piano-tuner -- mics \
    data/salamander /tmp/salamander-c5.toml --out /tmp/salamander-c5.toml
cargo run --release -p piano-tuner -- mics \
    data/salamander /tmp/salamander-c5.toml --stage unison --out /tmp/salamander-c5.toml   # only when named
cargo run --release -p piano-tuner -- level \
    data/salamander /tmp/salamander-c5.toml \
    --passes 3 --out /tmp/salamander-c5.toml   # `fit` re-pins what it writes
cargo run --release -p piano-tuner -- fit \
    data/salamander/SalamanderGrandPiano-V3+20200602.sfz --stage presence \
    --preset /tmp/salamander-c5.toml --out /tmp/salamander-c5.toml   # opt-in, per channel, pins each key's level
cargo run --release -p piano-tuner -- retune \
    data/salamander/SalamanderGrandPiano-V3+20200602.sfz \
    --preset /tmp/salamander-c5.toml --out presets/salamander-c5.toml   # last: the closing stages, and the gates
cargo run --release -p piano-tuner -- ab      # A/B renders into renders/
cargo run --release -p piano-tuner -- stereo  # the stereo A/B into renders/stereo/
cargo run --release -p forensics --bin verify_milestone_b -- [old-preset.toml]
```

**`piano-tuner retune` closes a measured preset**, after the fits above or after any change to the engine's sound.
It sets each key's level, runs `fit --stage presence` where the preset wants it again, sets `soundboard.body_mix`
and `open_plate.stereo_width`, runs `fit --stage ring`, reads the ringing segments off the release recordings again
and caps them, and fits the strike's velocity law where the library allows, in the one order that is right. Then it
reads the test suite's own gates on level, held notes, segments, image, body, pitch, presence and, on Salamander,
the melody board, and writes `--out` only if every one passes; if not it says which failed and by how much, and
leaves the file that was there; `--keep-refused` keeps the refused result, as `<out>.refused`. It takes about a quarter of an hour. Run the whole suite once the preset is saved:
the upper-band, halo and stereo boards are not in it. The order and the reasons are in `tuner/src/tools/retune.rs`
(`DECISIONS.md` 679-681).

**Running it twice does not settle everywhere.** `presence` goes on closing where it is run again, so on
`upright-parlour` every run moves about an eighth of the partials' gains by over 1 dB and lets the plate go wider
(0.40, 0.51, 0.60), without a held note coming closer to its recording. `concert-grand-d` and `salamander-c5`
barely move the second time. Every result passes the gates, so run it once per change, and listen to it.

### Set by hand

These are for voicing by ear. The ranges are what the shipped presets span.

| setting | what it does | range |
|---|---|---|
| `soundboard.shelf_gain_db`, above `shelf_hz` | the whole instrument's brightness | -6 to 3 dB, from 2.3 to 4.5 kHz |
| `soundboard.open_plate.air_shelf_db`, above `air_shelf_hz` | the very top: air, hiss | -8.5 to 0 dB, from 5.5 to 6.5 kHz |
| `soundboard.open_plate.presence_db`, around `presence_hz` | how far forward the middle is | -1.5 to 2.5 dB, at 0.6 to 1.8 kHz |
| `soundboard.open_plate.body_trim_db` | warmth, around 160 Hz | -1 to 1 dB |
| `soundboard.open_plate.lid_mix` | the lid, closed to open | 0.08 to 0.5 |
| `soundboard.open_plate.sub_fundamental_hpf` | takes the thump under a middle note away | on in `salamander-c5`, where a gate asks for it, `warm-grand`, `felt-upright` and `fortepiano` |
| `voicing.longitudinal_gain` | the metal in a loud bass note | 0 to 0.22 |
| `hammer.una_corda_stiffness` | the soft pedal; lower is softer | 0.58 to 0.85, and 0.08 in `fortepiano`, whose pedal puts cloth between |
| `[noise.key_off]`, every `db` by the same amount | the key coming back up | 6 dB either way |

`soundboard.output_gain_db` is not one of them: `piano-tuner voice --loudness` sets it, so that every preset
plays at one loudness. Run it after any change to a preset's sound.

No stage writes them but the last: `noise --stage mechanism` does on Salamander, 8 dB under what it
measures. On a measured preset run `retune` afterwards: these move how loud a key is.

What the recordings cannot say is inherited from the base preset and stays through a refit: strike position,
hammer, string impedance, the rest of the board. It is the instrument's physics, not its voicing: change it and
everything fitted on it has to be fitted again. So the recipe above, which starts from `default`, is a fresh fit of the
same piano and not the shipped file again: that one carries other inherited values (its `plate_mix`, `lf_radiation_hz` and
`felt_hysteresis`, among others).

Everything else is measured or fitted, and a value put in by hand is lost at the next fit: tuning, decay and
unisons by `survey`; the duplex, the halo and the pan by `sympathetic`; the partials' gains and beats by
`fit`, their decay by `tail` and `retune`; the action by `noise`; the microphones by `mics`; the level of each key,
`body_mix` and `stereo_width` by `retune`; `output_gain_db` by `voice --loudness`. A preset without recordings has only its hand-set values.

### Another piano: the library adapter

The factory is not Salamander-shaped any more. What a sample library *is* —
which keys it genuinely recorded, how many velocity layers and where their
bands sit, the rate it was published at, how a file names its key, and where
its key-off thumps and pedal actions are — is one `LibrarySpec` per library in
`tuner/src/adapter.rs`, and `piano-tuner adapt` turns a downloaded tree into a
measurement input from it. Two jobs, both once per library rather than once per
fit: it **writes the instrument definition** a library does not ship (bitKlavier
ships none; VCSL ships one that re-levels its own layers and carries −47 cents
of bad pitch detection, so it is kept and not read), and it **brings a tree
published at another rate onto the engine's clock** in one offline pass of the
crate's own band-limited sinc resampler, so the boundary resampler is not
inside every subsequent measurement of that preset.

Salamander is the first `LibrarySpec` and is deliberately the one nothing is
generated for: it ships its own map, every bar in this repository was measured
through that map, and `adapt salamander` refuses. Its description exists to be
falsified against the shipped file
(`adapter::tests::the_salamander_description_agrees_with_the_shipped_sfz`), and
`tuner/tests/adapter.rs::the_salamander_reference_render_is_bit_exact` pins an
FNV-1a hash of the sampler's render of all six benchmark phrases so that no
adapter change can move the reference the boards are barred against.

```sh
piano-tuner adapt --list                      # the libraries described here
data/fetch_bitklavier.sh                      # 2.59 GiB, md5+sha1+sha256 checked
data/fetch_vcsl_knight_upright.sh             # 625 MiB, sha256 pinned at first fetch
data/fetch_headroom_piano.sh                  # 140 MB, the recordings' sha256 pinned at first fetch
```

Then the same stages, pointed at the new tree — the boards' bars come
from **that library's own** take-to-take floors, because each preset is scored
against its own recordings and never against another piano's:

```sh
piano-tuner survey data/bitklavier-piano-bar/bitklavier-piano-bar.sfz \
    --preset presets/default.toml --cache data/cache/bitklavier \
    --name concert-grand-d --out presets/concert-grand-d.toml --credit '...'
piano-tuner sympathetic  data/bitklavier-piano-bar/bitklavier-piano-bar.sfz ...
piano-tuner fit          data/bitklavier-piano-bar/bitklavier-piano-bar.sfz ...
piano-tuner tail         data/bitklavier-piano-bar presets/concert-grand-d.toml ...
piano-tuner noise        data/bitklavier-piano-bar presets/concert-grand-d.toml ...
piano-tuner mics         data/bitklavier-piano-bar presets/concert-grand-d.toml ...
piano-tuner retune       data/bitklavier-piano-bar/bitklavier-piano-bar.sfz ...   # presence and ring too, by its plan
piano-tuner bench        data/bitklavier-piano-bar renders/realism-grand presets/concert-grand-d.toml
piano-tuner compass      data/bitklavier-piano-bar renders/compass-grand presets/concert-grand-d.toml
piano-tuner listen       data/bitklavier-piano-bar presets/concert-grand-d.toml
```

`small-grand` leaves out what its library does not hold (`DECISIONS.md` 653): `sympathetic`, `noise` and
`mics` are not run, and `fit` is told its stages, without the strike's direction:

```sh
d=$(mktemp -d)
piano-tuner survey data/headroom-piano/headroom-piano.sfz --preset presets/default.toml \
    --cache data/cache/headroom --name small-grand --out $d/1.toml --credit '...'
piano-tuner fit data/headroom-piano/headroom-piano.sfz --preset $d/1.toml --out $d/2.toml \
    --stage false_beat --stage detune --stage partial_gains --stage texture
piano-tuner tail data/headroom-piano $d/2.toml --passes 8 --out $d/3.toml
piano-tuner level data/headroom-piano $d/3.toml --passes 3 --out $d/4.toml
piano-tuner fit data/headroom-piano/headroom-piano.sfz --preset $d/4.toml --out $d/5.toml \
    --stage presence --stage ring
piano-tuner retune data/headroom-piano/headroom-piano.sfz --preset $d/5.toml --out $d/6.toml \
    --keep-refused
# A4 comes out at its limit, 9.0 dB under the recording at 2-4 s, so this may be refused: go on from
# whichever file it wrote. Once more mends A4
[ -e $d/6.toml ] || mv $d/6.toml.refused $d/6.toml
piano-tuner fit data/headroom-piano/headroom-piano.sfz --preset $d/6.toml --out $d/7.toml --stage ring
piano-tuner level data/headroom-piano $d/7.toml --passes 3 --out presets/small-grand.toml
piano-tuner voice --loudness      # and the description, by hand
```

`listen` is the per-preset listening material: the melody line and a pedalled
chord phrase, engine and **that library's own** recordings, each normalised
separately, into `renders/<preset>/` with a `README.md` naming which of the
tune's keys are genuine takes and which are the library's resampler.

`verify_milestone_b` — a `forensics/` instrument, built on demand — re-measures
the sympathetic milestone from rendered audio
with the same code the recordings are measured with — the spectrum census, the
halo isolated by subtraction, render health, neutrality, cost, and what the
between-partial statistic is actually made of. Given the preset as it stood
before a change it prints both columns.

`noise`, with no `--stage`, writes to a scratch file rather than in place: it
measures the hammer's loudness **against the note**, so it has to run on a
finished instrument, and its correction is inverted on the engine's own render
rather than predicted — which makes it re-entrant, and a second pass over its own
output asks for −0.00 dB. Splice its `[noise.strike]` into the preset and run it
again to see that (`DECISIONS.md` 340).

Running after `tail` has a price, and it is written down rather than left to be
rediscovered: `tail` fits its decay correction **on the engine's own render**,
and `noise` then changes that render. Both stages are idempotent on their own —
re-running `tail` against the hammer it was fitted to reproduces the preset with
zero rows differing — but re-running it against the *refitted* hammer moves all
37 drawn `partial_sigma_scale` rows (median cell ×1.004, max ×1.20). So the
shipped preset is one `tail` application short of that stage's fixed point. The
difference is inside every gate's own noise — `mel` 5.10 either way, `attack`
4.39 against 4.42, the compass flagging the same eleven keys, all seven melody
columns passing both ways — so it is reported and not chased; closing the loop
means giving the two stages a shared objective, which is the global optimiser
`TUNING.md` still lists as future work (`DECISIONS.md` 345).

`fit` is stage 2's *motion* half: the within-string false beat (`notes.false_beat`) and the
strike vector's velocity law (`[voicing.strike_direction]`) inverted from the recordings' own beat
depth and rate, `notes.detune_cents` re-fitted where the coupled unison still lets a beat identify
it, and `notes.partial_gains` as the full measured ratio of the recording's time-zero spectrum to
the engine's own render of the same note. Unlike `--stage partials` it is re-entrant: every fit clears
the field it writes from the probe before rendering it. `DECISIONS.md` 239-248.

Its fifth stage, `--stage texture`, is the one that reaches the 58 keys the library never sampled.
A per-partial row and a within-string split are *measurements* and cannot be invented for a key
nobody recorded — but the **distributions** the 28 measured keys carry are statements about the
instrument, and those can be drawn from: how much roughness a row has (register-free, 4.4 dB of
robust spread), how tied neighbouring partials are (lag-1 +0.11), how far up the series a row
reaches, how many splits a wire has and at what rate and depth. Every cell is a draw seeded from
the key number and one named constant, so a re-emitted preset is the same preset; no cell is ever
copied from a neighbour, because the recordings say the roughness is *not* shared between notes at
the same frequency; nothing is drawn that the fitted rows cannot separate from a *colour*, which is
why the tilt is not drawn and a row shorter than four cells is not written; and the drawn rows go
through the same rails, the same power pin and the same close-on-the-render the measured ones do. Which rows were drawn is written down in
`notes.synthesized_texture` so a library that later samples one of those keys can replace them
without guessing. `DECISIONS.md` 284-291.

Its sixth stage, `--stage colour`, opt-in and run only when named, closes what the draw leaves standing on purpose: a drawn row
carries no measured tilt (it is projected out of the long rows, and the short ones carry only the
draw's random one), so above C5 the unsampled keys kept the engine's own excitation colour — **12.5 dB too much 4-8 kHz** through the reference piece,
85 % of it from those keys. For every unsampled key from C5 up the stage renders the note at
velocity 90, groups its partials by their own frequency into the octaves 1-2, 2-4, 4-8 and 8-16 kHz,
and closes each group's share of the first 100 ms on the **same partial numbers** of the two recorded
keys either side, interpolated in key, with a correction that is continuous in log frequency and
covers every partial of the key's bank — continuous, not small: where neighbouring partials are an
octave apart the closure can move them very differently (G5's partial 2 by −34 dB, its partial 1 by
+1), and A#6's row reads rougher than it did; the key's level is put back where the level stage left it,
read the way that stage reads it. Recorded keys are not touched. Unlike the other motion stages it
does not clear its field first — it corrects the row it finds — so running it again continues the
closure rather than repeating it; the shipped preset is one run on the finished parent. Through the piece the 4-8 kHz share
goes from +12.5 to −0.9 dB of the sampled library's; 2-4 kHz goes from −1.0 to −2.8 and 8-16 kHz
from +14.3 to +11.7, the top octave's decay, which no stage fits yet. A key the draw left with no row and
this stage writes one for is added to `notes.synthesized_texture`, because the texture stage clears
that list before it draws. `DECISIONS.md` 543-546.

Its seventh stage, `--stage presence`, opt-in and run in place of `colour` on salamander-c5,
exists because every stage before it read the recordings on the **mono fold-down**, and the spaced
pair Salamander was recorded with cancels partials there — C5's fundamental by 12 dB, F#3's by 18 —
so the rows put those holes into the source: C5's partials 2-4 stood 15-22 dB too strong against
its fundamental per channel. The stage renders every key from A1 up at velocities 35, 55, 75 and 95, reads
**each channel's** power over 0-100 ms, 200-1000 ms and 1-2 s, and closes each partial's gain on the
strike and its decay rate on what is left later, against the key's own recording (or its recorded
neighbours, by partial number), holding each key's level where the level stage put it. What one gain
and one rate per partial cannot follow — the recordings' decay shape and the hammer's velocity law of
colour — is measured and left in `DECISIONS.md` 560-565.

`survey` is stage 1: everything an isolated recorded note can identify.
`sympathetic` is the other half of stage 2, which is render-and-measure — it fits the duplex
segments from the library's release-resonance recordings, the sympathetic
coupling and bridge admittance by rendering the engine and measuring it against
`docs/history/TUNING_REPORT.md`'s own numbers, and the per-key stereo spread by inverting
each key's drift on a line measured on the engine. Run it without `--out` to
measure and print without writing anything, or with `--only duplex` to re-fit
the segments alone and leave the two closed-on-the-render fits beside them
where they are.

## MIDI replay

`render` accepts a standard MIDI file: note on/off on every channel, CC 64 as a *continuous* sustain pedal (half-pedalling survives), CC 66 sostenuto, CC 67 una corda, and the file's tempo map. Events are scheduled against the same event path the keyboard uses, so a replay is a performance the instrument plays rather than a special mode.

## Documentation

The four documents at the root are **live** — each carries a status header
saying what in it is implemented and what is still a plan, and each is expected
to be true of the instrument as it stands today. `docs/history/` holds the
**investigation records**: two long reports that were written to settle a
question, were acted on, and are kept because they are the reasoning and the
measurements behind numbered `DECISIONS.md` items. They describe the instrument
as it was on the day they were written and each says so in a banner at the top.
Where a history document and `DECISIONS.md` disagree, the log wins.

- `SPEC.md` — the model specification and acceptance tests. **Live**, v1 implemented.
- `DECISIONS.md` — the running log of every design decision and deviation. It is the authority: the other documents defer to it.
- `TUNING.md` — the plan for estimating parameters automatically from recordings of real pianos (in progress; stage 1, its self-calibration gate, the first measured preset and most of stage 2 are built, in `tuner/`).
- `PHYSICS.md` — the modelling iterations that are *not* in the instrument yet, ranked, each with the residual it would have to explain. **Live**, and a plan rather than a description.
- `DISTRIBUTION.md` — the plan for turning the engine into an AUv3 plugin. **Live as engineering, moot as commerce**: the project is MIT-licensed and given away, so every pricing, licence-key and in-app-purchase clause in it is dead text and marked as such in its header.
- `docs/history/TUNING_REPORT.md` — **history.** Phase E's measured-vs-model residuals on the Salamander recordings (2026-08-13); acted on in `DECISIONS.md` 98-133, 145-207, 237. The `residuals` subcommand still re-runs the measurements in it.
- `docs/history/FUNDAMENTALS.md` — **history.** The physics review that convicted the free-running unison and derived the coupled one (2026-08-14); acted on in `DECISIONS.md` 223-261 and 296-302. It reviews a string model the engine no longer has.
- `renders/realism/REALISM.md` — the standing realism scoreboard: six fixed phrases rendered from one event list through both the engine and the Salamander recordings, with `TUNING.md`'s stage-2 losses measured over each pair *and* the same measurement between two recordings of the same piano, which is the noise floor that makes the first number readable. It also carries **Columns S**, the one section of it that is *not* a mono sum: per octave band from 63 Hz to 12 kHz, the interchannel correlation at lag zero, the peak |r| over ±5 ms and the lag it sits at, and a mid/side energy ratio — engine against recording, with the recording's own take-pair disagreement beside each one as the floor (`DECISIONS.md` 346-350, 351-358, 359-367, 368-377, 378-379), and **Columns C**, the per-channel spectrum: what each loudspeaker's own band levels do against the same take's mono band levels, engine against recording — the dimension a correlation cannot see, added after a listener found three separate faults in it that every gate here was blind to (`DECISIONS.md` 392-395). And **Columns A and B** (`docs/history/FUNDAMENTALS.md` §II.3): four per-cell measurements of how a single partial *moves* — instantaneous-frequency mismatch and placement, beat-depth error and velocity coherence — over sixteen key × partial cells at three velocities, each with a gate, because every other column on the board is a functional of energy and the artefact those were built to catch is not. All four gates pass on the measured preset (`DECISIONS.md` 253); `cargo run --release -p piano-tuner -- score` is the same four numbers with every cell printed, in seven seconds, for iterating a fit against them. Written by `cargo run --release -p piano-tuner -- bench` (needs `data/fetch_salamander.sh`); the metrics themselves live in `tuner/src/realism.rs` so the scoreboard and the loss an optimizer minimises are one piece of code.
- `renders/stereo/STEREO.md` — **the one board that is not a mono sum.** Two pieces of music, the Ode melody line alone and the pedalled chord phrase, through four things: the pan-pot the engine had before `PHYSICS.md` §8, the virtual capsule pair alone, the shipped preset with the board's mode-controlled band as well, and the Salamander recording of the same music. The three engine takes are matched to **one gain**, because they share a mono sum sample for sample — everything audible between them is side energy, which is the subject, and normalising it per take would normalise away the finding. Beside the audio it prints each take's interchannel correlation per band, its mid-over-side ratio (the statistic a fold-down loses), its peak |r| and the lag it sits at, and the sixth-octave curve those six numbers summarise. Written by `cargo run --release -p piano-tuner -- stereo` (needs `data/fetch_salamander.sh`); the gate under it is `cargo test -p piano-tuner --test stereo`.
- **The melody gate** is the listener's own test, made permanent
  (`DECISIONS.md` 296-298, 330-331): `cargo test -p piano-tuner --test melody`
  plays the Ode to Joy melody line alone — the soprano of the `excerpt` phrase,
  the same notes from the same `realism::ODE_MELODY` — through the engine and
  through the recordings, measures each note's roughness, beating and 2-6 kHz
  share in **two windows** (0.03-0.40 s of the note, and 0.5-2.0 s of it), and
  asserts that no note stands further off the line's own register trend than a
  real instrument's notes do in that register. A fourth column, `strike`, reads
  the one span the other three deliberately exclude — the first 30 ms, where the
  hammer is — and is gated on a different question: not *does a note stand out*
  but *is the mechanism as loud against the note as the piano's is*, which is a
  comparison with a recording and is therefore scored on the recorded keys of
  the register and never on the transposed ones (`DECISIONS.md` 341). It exists because every other
  standing number here is either a *compass* statistic (88 keys struck alone) or
  a mean over a phrase, and neither of those is a tune with one note wrong in it.
  The late window exists because the first regression it failed to catch was a
  *decay* one, and a window that closes at 0.40 s cannot see a decay; it is read
  off the line's own pitches played slowly and legato, because at the melody's
  tempo the late window of a note contains three later strikes and two of them
  are that note's own harmonics.
  Two further columns read the pair rather than the fold-down. `channel`
  (`DECISIONS.md` 392-394) is `10 log10((E_L + E_R) / 2 E_M)` — what the two
  loudspeakers put in the room against what the note's own mono sum says they
  do — and `balance` (`DECISIONS.md` 446-448) is `10 log10(E_L / E_R)` at the
  note's **own fundamental**, heterodyned: *which* loudspeaker the pitch comes
  out of. The second exists because the first cannot see it. `E_L + E_R` is
  symmetric under swapping the two channels, so an instrument that puts every
  fundamental of the tune seven decibels into the left loudspeaker, where the
  recording leans about one and a half right, moves `channel` by nothing — and
  that is measured, not hypothetical: on the shipped preset `channel` reads
  −0.49 against a bar of 0.91 and is green while `balance` reads **+8.84
  against 1.94** and is the fourth documented red. `balance` is also the one
  column here gated on **both** halves, a median over the recorded ladder and
  the line's own spread, because a uniform lean and note-to-note jumps are two
  different defects and neither statistic can see the other.
  `cargo run --release -p piano-tuner -- melody`
  is the same measurement printed in full, with flags that undo one table at a
  time so a failure can be attributed to the table that causes it; it writes
  `renders/melody/MELODY.md` and the rendered lines beside it, because the
  complaint this gate exists for was made by listening to them.
- **The stereo gate** is the loss term item 317 (a) asked for before any
  microphone geometry was built (`DECISIONS.md` 346-350), and the surface the
  §8 milestone is scored on (`DECISIONS.md` 351-358): `cargo test -p
  piano-tuner --test stereo` strikes the 30 keys the library actually recorded,
  alone at velocity 90, and compares the engine's interchannel image with the
  recording's per octave band — correlation at lag zero, peak |r| over ±5 ms and
  its lag, and mid over side energy. The bar per band is made of the recording
  disagreeing with itself: the same statistic on that key's *other velocity
  layer*, against the precision with which 30 keys pin a median, times a quarter
  more. It was red in all six bands; with the microphone pair built and then
  **fitted** (`piano-tuner mics`, `DECISIONS.md` 359-367) it went red in two and
  green in four, and with the board's mode-controlled band as well
  (`DECISIONS.md` 368-377) it went green in all six — **at a window that began
  96 samples after the strike**, which is what `DECISIONS.md` 378 found and what
  put three of them back in the red. The window now opens where the note does,
  by a preroll that is a whole number of engine blocks and asserted to be one
  wherever this material is rendered, and the band is built out of the pair's
  own **sum** rather than the board's difference so that it exists during the
  strike (`DECISIONS.md` 379). Since `DECISIONS.md` 392-395 the same test also
  carries a **per-channel** board — each loudspeaker's own band spectrum against
  the same take's mono band spectrum, engine against recording — because the
  three columns above it are a correlation, a lag and a sum, and none of them
  can see what one channel does on its own. That is not a hypothetical gap: the
  mode-controlled band left the mono sum bit-identical, matched the recording's
  correlation in all six bands, and put one loudspeaker 9 dB up and the other
  21 dB *down* at a single note's fundamental, which a listener heard three
  different ways while every gate here stayed green. Five milestones then went
  looking for a mechanism that could have the recording's per-channel band
  without manufacturing the energy, and none landed (`DECISIONS.md` 393-416); a
  side-injection probe finally refuted the class, because the recording's nodal
  band is asymmetric *in level* between its two capsules — one session's
  microphone placement, which is a property of the reference and not of a piano
  (417). So the stopgap ships: the lift is **railed at one, the null**, where
  channel inversions and the pitch-dependent flip of which loudspeaker carries
  them stop being expressible and the pair can manufacture +3.01 dB instead of
  +6.18. What the rail does *not* remove is the per-channel level loss, and item
  423 is the correction that it makes it *worse*: the band's response is a
  complex `B`, `1 ± B` is smallest where `|B|` is nearest **one**, and a lift of
  0.99 across a wide band takes the deepest one-channel loss from −20.5 dB at
  349.8 Hz to **−33.1 dB at 221.4 Hz, in the left channel**. That residual is
  what the per-channel red measures. The pair is refitted under the
  rail; and the capsule asymmetry is subtracted from the per-channel target and
  **printed by the gate that excludes it** (418-422). What that costs is stated
  rather than hidden: the recording's nodal band asks for more difference than
  sum — which for this construction *is* a lift above the null — so **two bands
  of the correlation board and both per-channel energy columns are now red**,
  and they were green on the artifact. 63-125 Hz — the
  band the whole finding is about, where the recording reads +0.953 and repeats
  itself to 0.007 — still reads +0.945 against a bar of 0.009. The geometry is not a taste: the pair's **spacing** is inverted out of
  the interchannel delays the recording itself carries — 0.112 m by that
  inversion alone, 0.126 m by the render fit that never saw it, agreeing to a
  thousandth of a millisecond of delay residual — and its **height** is the
  12 cm the library's own readme states. `tuner/tests/mics.rs` is the
  self-calibration: a spacing the engine is told to have, recovered from its own
  renders to about a tenth at three spacings an octave apart — from the same
  aligned window, because it too was reading its own window edge and read +28 %
  at 12 cm where the aligned one reads +13 %. Four green controls come with it, because a
  gate that can only fail is no more a gate than one that never does: the
  recording's own image is unmoved by where the window starts, which is what
  licenses reading it from an onset detector while the engine is read from the
  strike; the recording put on the engine's side of the comparison passes every band; the
  recording's own **mono sum put back into two channels** — a pan-pot of the
  piano itself — fails every band above the bass and passes the bass, which is
  exactly the shape of the finding; and the mono fold-down of the new image is
  the pan-pot's own to **0.000 dB in every band**, which is what lets every
  other board in this repository stay comparable across the change. The same
  columns are printed on the six phrases in `REALISM.md`'s Columns S and per key
  in `COMPASS.md`'s stereo line, where the keys on the opposite side of zero
  from the recording went from 46 of 88 to 31.
- **Only recorded reference notes are scored** (`DECISIONS.md` 328-329). The
  Salamander library records 30 of 88 keys, one every minor third, and plays the
  other 58 by resampling the nearest take. Those transposed notes stay in every
  render — they are what a player of this library hears — and they carry no
  *per-note* score: `COMPASS.md`'s `match` column and the melody gate's bars use
  recorded keys only, and everything else is marked `transposed — unscored`
  rather than dropped. On the Ode line that means **only C4 is a recording**;
  D4/E4 are both the D#4 take and F4/G4 are both the F#4 take. The phrase board
  is untouched — a mel distance is a whole performance against a whole
  performance — so the policy appears there as a measured number instead:
  rendering the phrase set through the *second*-nearest take for every
  unrecorded key and scoring it against the first puts **2.67 dB of mel**, 53 %
  of the engine's own distance, on how much of "the reference" at those keys is
  the resampler.
- **Brilliance** has no standing report, because the audit that measured it (`DECISIONS.md` 292-295) moved nothing: `cargo run --release -p piano-tuner -- brilliance` prints, per key and per phrase, how much 2-6 kHz and 6-12 kHz energy the engine carries against the recording of the same note at 0.1 s and at 1 s, each against the reference's own velocity-layer spread. It exists because `COMPASS.md`'s `centroid` is a mean *partial index* and the ear's brightness is absolute. It refused the top octave's decay (the recording's late energy there is its room, 20-30 dB over the note's own partial), acquitted the master shelf on its measured leverage, and convicted the partial envelope above the fitted rows — an error in partial *number* rather than in frequency, and one whose fix is a decay re-fit rather than a filter. The measurements are in `tuner/src/estimate/brilliance.rs`.
### The preset range

Every measured preset here is **parameters estimated from recordings of a real
piano**; the recordings are never redistributed (`ATTRIBUTION.md`), and preset
names are **descriptive rather than brand names** — the instrument, the
library, the author and the licence live in `ATTRIBUTION.md` and in the
preset's own `description` field.

| preset | instrument | library | licence | shape |
|---|---|---|---|---|
| `presets/default.toml` | — | — | — | the hand-tuned v1 instrument, written out in full |
| `presets/salamander-c5.toml` | Yamaha C5 grand | Salamander Grand Piano V3 (Alexander Holm) | CC BY 3.0 | 30 keys at minor thirds, 16 layers, 48 kHz native |
| `presets/concert-grand-d.toml` | Steinway D concert grand, Taplin Auditorium, Princeton | bitKlavier Grand Sample Library, Piano Bar image (Daniel Trueman) | CC BY 4.0 | 30 keys at minor thirds, 16 layers, 48 kHz native |
| `presets/upright-parlour.toml` | Knight upright | VCSL "Upright Piano, Knight" (Versilian Studios / Simon Dalzell) | CC0 1.0 | 45 keys at whole tones + C8, 2 layers, resampled 44.1 → 48 kHz at fetch; compact open-plate spruce soundboard |
| `presets/small-grand.toml` | Yamaha C3 grand | Headroom Piano, close pair (Bengt Nilsson) | CC BY 4.0 | 30 keys at minor thirds, 5 layers, resampled 44.1 → 48 kHz at fetch; its hammers, mechanism, halo and microphones are inherited |
| `presets/felt-intimate.toml` | — | — | MIT | physically voiced soft-felt chamber piano: elevated felt hysteresis, cushioned contact width, warm soundboard roll-off with audible felt overtone detail, close-miked intimate open-plate spruce soundboard |
| `presets/vintage-honkytonk.toml` | — | — | MIT | voiced tack piano: an old bar upright, unisons ~8–10 c apart (0 c on single strings), bounded per-note drift (±2–10 c), a tack in every hammer, short stiff strings, upright cabinet |
| `presets/bright-stage.toml` | — | — | MIT | voiced bright stage grand: hard lacquered hammers that still open with the blow, high lid, presence and treble lift, wide image |
| `presets/warm-grand.toml` | — | from `salamander-c5` | CC BY 3.0 | voiced: needled hammers, half-stick lid, less of the strike, as from further off |
| `presets/felt-upright.toml` | — | from `upright-parlour` | CC0 1.0 | voiced: the practice rail's felt between hammers and strings, close microphones |
| `presets/fortepiano.toml` | — | — | MIT | a Viennese grand of about 1795 computed from published string scales and leather hammers; real compass F1–F6 |

The last five are written by `piano-tuner voice`: one recipe each in
`tuner/src/tools/voice.rs`, a line and its reason per parameter. Change a line,
run `piano-tuner voice <name>`, and the compass and the loudness are closed again;
run it too after refitting a preset one of them is derived from. `voice --loudness`
puts every preset at one loudness.

A session or a standalone set saved with an earlier version holds the whole text of the preset it was saved with,
so it keeps that preset's old sound and level. Choose the preset again to get the new one.

`concert-grand-d` and `upright-parlour` carry **five of the seven factory stages** — survey,
sympathetic, fit, tail, level. `noise` refuses on both libraries (its inversion
rails: their mechanism recordings sit far louder against their own note than
Salamander's attenuated key-off group) so `[noise.strike]` is not a measurement
of either piano (PR 7 gave both a hand-set one; `DECISIONS.md` 540 measures
what it does and leaves it), and `mics` had no
`[voicing.mics]` section to move, so neither carries a fitted capsule pair (the
pair both declare since PR 7 is hand-set, not measured). `DECISIONS.md` 528-530 has the numbers and the
reasons; neither was forced.

The three presets measured first run on the hammer speed law and the compass
`bridge_gain` table their recordings were fitted under, with the soundboard's LF
corner and LF decay chosen by grid against those recordings (`DECISIONS.md` 535-542).
PR 7's hammer law, bridge ramp and LF corner, on a board decay left at a
hand-set value, had tilted the compass against the bass and hardened the
strike, and no board was reading either. `piano-tuner register`
is the board that reads them — level by register at five velocities, the
strike's share above 4 kHz and the band under a sounding note's fundamental — and
`tuner/tests/register.rs` gates salamander-c5 on it. Every column of that board reads only the
keys the library recorded, so it could not see the unsampled treble's colour; `register --upper`
adds the board that does: the shares of 2-4, 4-8 and 8-16 kHz over 0-30, 30-100 and 100-500 ms at
**every** key from C3 up, the unsampled ones against the reference player's transposition of their
neighbour, gated on the same take-to-take floors in the treble's 2-4 and 4-8 kHz and the tenor's 4-8 kHz
over the first 100 ms, with the top octave's 8-16 kHz and the tenor's 2-4 kHz as measured known
gaps (`DECISIONS.md` 545). Those boards first folded the two channels down before they read, and
Salamander's spaced pair cancels partials there by up to 18 dB; every column of all three now reads
**per channel** — each channel's power spectrum summed, the level the mean of the channels'
energies, the onset found on their RMS (`DECISIONS.md` 571) — and so does `level`. `register
--presence` reads each recorded key's 1-2, 2-5, 5-8 and 8-16 kHz shares and its partials 2-4
against its fundamental, over the strike and the sustain, per key and velocity, and gates the
strike's 2-5 kHz in tenor and treble (`DECISIONS.md` 564). The hand-voiced presets
keep PR 7's values; there is nothing to measure them against.

- `presets/default.toml` — the hand-tuned v1 instrument, written out in full.
- `presets/salamander-c5.toml` — the same instrument with everything stage 1 could measure off a real Yamaha C5 written into it. Its `notes.partial_gains` and `notes.false_beat` tables now cover the whole compass: 30 keys measured against their own recordings and 58 **not measured on the key itself**, named in `notes.synthesized_texture`: drawn from the measured keys' distributions (`DECISIONS.md` 284-291, 300) and, from C5 up, their octave balance closed on the recorded keys either side (`DECISIONS.md` 543-544); then every key from A1 up, recorded or not, has its partials' gains and decay rates closed **per channel** on the recordings at four velocities (`DECISIONS.md` 560-565). Both halves of a drawn key are closed on the **render** — the row against the recordings' own roughness of that register and its neighbours' colour, the splits against their own beat depth — which is what a fitted key's row and a fitted key's splits are each closed against too.

## Licence

MIT (`LICENSE`), and the instrument is free: there is no paid tier, no licence
key and no in-app purchase anywhere in the plan, which is why
`DISTRIBUTION.md`'s commercial sections are marked moot rather than deleted —
they are still an accurate account of what the Mac App Store requires of anyone
who does charge.

The **recordings** the measured presets were estimated from are not MIT and are
not distributed here — none of them, in any form, whole or excerpted. The
Salamander Grand Piano V3 is CC BY 3.0 by Alexander Holm; the bitKlavier Grand
Sample Library is CC BY 4.0 by Daniel Trueman of Princeton University; the Headroom Piano
is CC BY 4.0 by Bengt Nilsson; VCSL's
Knight upright is CC0 1.0 by Versilian Studios LLC, sampled by Simon Dalzell.
Each is credited in `ATTRIBUTION.md`, in its preset's own `description` field,
and by the fetch script that downloads it. What ships in this repository is the
*parameters* estimated from those recordings, not the audio.

**The rule is tested rather than remembered.** Any library the pipeline is
pointed at has its licence, its licence URL and its source recorded in
`ATTRIBUTION.md` **and** in its fetch script before its numbers ship in a
preset, and `tuner/tests/adapter.rs` fails if either is missing or if a preset
file does not carry its own provenance. `ATTRIBUTION.md` also records the
libraries that were examined and **refused** — unverifiable public-domain
claims, all-rights-reserved soundfonts, and one otherwise-ideal Steinway
library whose own page prohibits redistribution — so that ground is not walked
twice.

## Live input

A hardware keyboard plays this now, and so does anything else that can send
MIDI. Two pieces, and they are independent: **live input** through Core MIDI in
the command-line REPL (below), and **`ffi/`**, a fifth workspace member — a
`cdylib` + `staticlib` + `rlib` around a small C ABI — which is the boundary
everything above it is built on. `ffi/` is `M0` and `M1` of `DISTRIBUTION.md`;
the AUv3 and the SwiftUI app that hosts it are `M2` and `M3` and they now exist,
in `app/` (see *The plugin and the app*, below). A CLAP is still `M8` and is not
started.

### Playing it from a keyboard

```sh
piano-emulator --midi-list          # what is plugged in
piano-emulator --midi-in            # play from everything, REPL still live
piano-emulator --midi-in SL88       # ... or from one source, matched by name
```

`--midi-in` connects one input port to every MIDI source (or to the ones whose
name contains the argument, case-insensitively) and publishes a virtual
destination called **Piano Emulator**, so a DAW, an iPad or another application
on the same Mac can send to it without any cable. **The REPL keeps running**:
typing `n C4 90` and playing C4 on the keyboard are two producers on the same
queue and the engine cannot tell them apart, so you can hold the pedal from the
terminal while playing with both hands. `Ctrl-D` or `quit` disconnects.

What is read is exactly what the `.mid` reader reads — note on and off with
release velocity, continuous CC 64, CC 66 sostenuto, CC 67 una corda, CC 121
lifting all three, CC 120 and 123, every channel merged into one piano — plus
two things a file cannot carry:

- **CC 64 is slew-limited over 15 ms.** A 7-bit sustain pedal has 128 positions
  and no LSB partner, and this instrument's dampers are continuous, so a slow
  pedal move would arrive as an audible staircase. The limiter turns each step
  into a short ramp at the engine's own block rate; a full stamp still takes
  15 ms, which is faster than any pianist's foot.
- **MIDI 2.0, where the source sends it.** The input port is created with
  `MIDIInputPortCreateWithProtocol(kMIDIProtocol_2_0)`, so a UMP source's
  16-bit velocity and 32-bit CC 64 arrive at full resolution, and a MIDI 1.0
  keyboard is up-translated by macOS itself. Both land on the same continuous
  velocity: `Event`'s velocity is a `u16` whose values `0..=255` are a MIDI 1.0
  velocity, exactly as before, and whose values above that are 1/512 of a MIDI
  step. A 7-bit velocity 90 and its 16-bit spelling play the same hammer speed
  to the bit — `engine/tests/live_midi.rs` asserts it against Core MIDI's real
  translation, using a virtual source created inside the test.

**The SL88 MK2.** The Studiologic SL mk2 is one of the four controllers
confirmed to send UMP at all (`DISTRIBUTION.md`'s MIDI 2.0 verdict), and it is
the keyboard this path was built for. Nothing in this repository has been run
against one — no hardware was available — so the last mile is a manual smoke
test, and it is short:

1. `piano-emulator --midi-list`; the SL88 should appear, and if its firmware is
   in MIDI 2.0 mode the line ends with `— MIDI 2.0`.
2. `piano-emulator --midi-in SL88`, then play. The line it prints is the
   *port's* protocol — 2.0 unless macOS refused it — so step 1's line is the
   one that says whether the keyboard is really sending UMP.
3. Play a slow crescendo of the same note, at the soft end, twenty or so
   repetitions from as quiet as the action allows. A 7-bit controller has about
   thirty usable velocities down there and the ramp is heard to step; a working
   UMP one does not. That is the whole of what MIDI 2.0 buys a piano, and this
   is where it is: expressive playing crowds into velocities 5-35.
4. Half-pedal slowly through a held chord. The damper should open continuously,
   with no steps.

Everything above the hardware — the protocol, the translation, the velocity
map, the pedal ramp, the merge with the REPL — is covered by the suite.

### The C ABI

```sh
cargo build -p piano-emulator-ffi          # target/debug/libpiano_emulator_ffi.{dylib,a}
cargo build --profile dist -p piano-emulator-ffi   # what gets shipped: panic = "abort"
```

The header is committed at `ffi/include/piano_emulator.h`, generated from the
Rust by `ffi/generate-header.sh` (cbindgen) and checked against it by
`ffi/tests/header.rs`, so the Swift of M2 cannot drift from the library it
links. Nineteen entry points — the twelve below, plus seven that only answer
questions (`pe_abi_version`, `pe_host_sample_rate`, `pe_is_bypassed`,
`pe_max_frames`, `pe_active_voices`, `pe_output_level`, `pe_latency_frames`) —
and every one of them states in the header **which thread it belongs on**, which is the reason the
header is written by hand rather than exported as a flat surface:

| | thread | |
|---|---|---|
| `pe_create` / `pe_destroy` / `pe_reset` | main | builds the instrument; allocates, and takes its time about it |
| `pe_load_preset_toml` / `pe_save_state` / `pe_last_error` | main | a preset is parsed **and validated** here, before the audio thread sees a coefficient |
| `pe_render` | audio | allocation-free, lock-free, syscall-free, any block length |
| `pe_render_events` | audio | what a plugin uses: `pe_render` with the host's MIDI, timestamped, for the frames it covers |
| `pe_event` / `pe_set_pedals_silent` | audio | one event at the start of the next render; the pedals put back after a reset, without their noise |
| `pe_post_event` | any one thread | what an app uses: the engine's pre-allocated SPSC queue |
| `pe_set_output_level` | any, even mid-render | the master output level in dB, ahead of the safety limiter; one atomic, ramped over 20 ms |

**Host sample rates.** The engine stays at 48 kHz forever (`DECISIONS.md` 17,
380-381) and the rate conversion lives at the boundary, in `ffi`. At exactly
48 kHz it is **bypassed** — `pe_render` is `Engine::process` and nothing else,
byte-identical to what `render` writes, which is what keeps every number in
`PHYSICS.md` describing the thing a plugin plays. At 44.1 and 96 kHz a 256-tap
polyphase sinc runs instead: folded energy below **−104 dB**, transients moved
by a pure delay of under one engine sample, and 0.7-1.3 % of one core against
the engine's own 31-40 %. Events are later than the signal: the filter reads
ahead, so off 48 kHz each timed one sounds a constant `pe_latency_frames` after
its timestamp (5.7 ms at 44.1 kHz, 5.3 at 96), for the host to compensate
(`DECISIONS.md` 606).

**The harness.** `ffi/harness/render.c` is 570 lines of C that loads a preset,
plays a standard MIDI file through the event API and writes a WAV — the ABI
exercised by a C compiler rather than by Rust pretending to be one:

```sh
cargo build -p piano-emulator-ffi
ffi/harness/build.sh target/debug /tmp/render
/tmp/render presets/default.toml ffi/harness/phrase.mid /tmp/out.wav
cargo run -p piano-emulator -- render /tmp/reference.wav ffi/harness/phrase.mid \
    --preset presets/default.toml
```

Those two WAVs hold the same 321 600 frames, sample for sample, and the same
again through `--queue` (the SPSC path).
`ffi/tests/harness.rs` builds and runs the same program against the CLI's own
code path on every `cargo test`. Pass `--rate 44100` or `--rate 96000` to hear
the boundary resampler doing its work.

The host side is `app/`, below. The velocity widening `SHIPPING.md` §4 asks for
has landed too — `pe_event_t` carries its velocity in 32 bits with the same two
lanes the engine uses, and `PE_ABI_VERSION` went to 2 because values above 127
mean something now. It is **3** since `pe_set_output_level` and
`pe_output_level` were added (`DECISIONS.md` 533).

**The output level.** The instrument's own level is calibrated, not chosen:
`OUTPUT_GAIN` was set to put the loudest thing a pianist can do at the safety
limiter's threshold (today it lands about 9 dB under it; `DECISIONS.md` 534),
so ordinary playing sits far under full scale, and material played
at moderate velocities — a transcribed performance, median velocity around 65
— peaks 15-34 dB under full scale. `pe_set_output_level(engine, dB)` is the host's answer:
a gain on the finished signal **ahead of the limiter**, so a chord it pushes
past full scale is caught by the limiter rather than clipped by the host, and
nothing upstream (the mechanism noise, the culling floors, the calibration)
moves. 0 dB, the default, is bit-identical to an engine without it. +12 dB is
the measured recommendation for transcribed material: on the two voicings and
the fixtures measured, moderate material keeps at least 2.2 dB of headroom,
the bass-and-middle velocity-100 chord and passage are untouched, the same
chord an octave up is shaped by under 1 dB in one or two 10 ms windows (on
salamander-c5 since its recalibration, not at all: `DECISIONS.md` 539), and
fortissimo chords are limited by 1.4-5.3 dB (`DECISIONS.md` 534 has the table;
+9 dB is the conservative choice; the CLI's `--level` and the C harness's
`--level` render the same thing). The limiter bounds the engine's 48 kHz
samples; at another host rate the resampler can overshoot full scale by a
few thousandths of a dB at +12 on the loudest passage, more at the top of the
range.

## The plugin and the app

`app/` is the Swift side: an **AUv3 audio unit** that loads in Logic, and a
**standalone macOS app** that is a playable piano on its own and that hosts the
very same audio unit through `AVAudioEngine`. Everything is built from a
terminal.

```sh
./app/build.sh                  # the library, the project, both bundles, the harness
./app/build.sh --register       # ... and install to /Applications and launch once
./app/build.sh --auval          # ... and run auval
./app/build.sh --clean
./app/test.sh                   # the Swift side's tests: swiftc only, no project
```

You need Xcode (26.2 here) and [XcodeGen](https://github.com/yonaskolb/XcodeGen)
(`brew install xcodegen`). The build produces, in `app/build/`:

```
Piano Emulator.app
  Contents/PlugIns/PianoEmulatorAU.appex     the AUv3 — aumu / Pemu / KsNi
parity-harness                               the offline render harness
```

Everything under `app/build/` and the generated `app/PianoEmulator.xcodeproj`
are gitignored: the project is *generated* from `app/project.yml`, because a four-thousand-line `pbxproj` is a build artifact.

**Run it:**

```sh
open "app/build/Piano Emulator.app"
```

Four playable octaves with an octave shift, velocity from where in the key you
click (low on the key is a fast hammer, high is a slow one), a drag is a
glissando, a continuous sustain slider, sostenuto, una corda, the eleven
factory presets, an output trim (the engine's output level, ahead of its limiter), a
peak meter and a live voice count. It takes Core MIDI in from any
keyboard, and it publishes a virtual destination called **Piano Emulator** so
another app on the same Mac can play it with no cable.

**Use it in a DAW.** An AUv3 is not a file you drop in a plug-ins folder:
PluginKit registers the extension inside a *launched* app, so copy
`Piano Emulator.app` to `/Applications` and run it once (`./app/build.sh
--register` does exactly that). Logic, GarageBand and Live then list it under
its manufacturer, **Kasper Nielsen**. The window tells you which way it is
running — "AUv3 app extension, out of process" is the plugin; the in-process
fallback means PluginKit has not seen the appex yet, and the app plays anyway.

**Signing.** The build is *ad-hoc* signed, which is enough for the sandbox and
for PluginKit on your own machine and nothing to Gatekeeper. Developer ID
signing, notarization and stapling are a separate step and are written out in
the comment at the top of `app/build.sh`.

### Proving the plugin is the same instrument

The claim that matters is that the AUv3 plays what `piano-emulator render`
plays, sample for sample. `app/parity-harness` measures it, with no host, no
window and no GUI session: it drives the audio unit's own render block with
`AURenderEvent` lists at a host's block cadence and hashes the result.

```sh
app/parity.sh app/build/parity-harness                             # built-in, default, salamander-c5
app/parity.sh app/build/parity-harness presets/concert-grand-d.toml
app/parity.sh app/build/parity-harness --component presets/default.toml
```

The last one drives the **registered appex, out of process**, the way a DAW
does. What each run checks:

| | |
|---|---|
| parity | the benchmark phrase, and with the first preset `ffi/harness/cc121.mid`, at 128, 256, 512 and 1024-frame host buffers — all four must be, to the md5, what the C harness renders with the same library (`app/parity.sh` makes that render and passes it as `--reference`) |
| grid | buffers that are *not* a multiple of the engine's 128 frames, where onsets can only land one block late — measured, not assumed |
| rates | 44.1 and 96 kHz through the boundary resampler |
| lifecycle | allocate / deallocate cycles with a sample-rate change between them |
| state | `fullState` round-trip — the whole preset TOML, a schema version, and a refusal to read a state from a newer version (which `fullState` then hands back unchanged, `DECISIONS.md` 615) |
| level | the output trim at -6, +6 and +12 dB is exactly that gain on the parity render, sample for sample, and a ten-note ff chord at +12 reaches the limiter, stays inside full scale and matches `pe_render` at the same level |
| robustness | a parameter event under an address no parameter has, which is what a host reaching us through the AUv2 bridge actually sends |

`auval -v aumu Pemu KsNi` passes with no warnings, out of process, at every
sample rate it tries (11 025 Hz to 192 kHz). It is worth running even though the
harness is stricter: `auval` is a host we did not write, and it found two real
defects that the harness would not have (`DECISIONS.md` 429).

What is **not** done: sub-block note-on offsets in the engine (so a DAW's grid
still meets `DECISIONS.md` 55's 2.7 ms quantisation), signing and notarization,
the App Group preset importer, the App Store, and smoke tests in the four hosts
that need a person at a machine (`DECISIONS.md` 432).
