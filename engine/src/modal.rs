//! Modal resonator bank — the primitive every sounding object is built from.
//!
//! Each mode `k` is a complex one-pole driven by a common real input `x[n]`:
//!
//! ```text
//! s_k[n] = a_k * s_k[n-1] + g_k * x[n],   a_k = r_k * e^(i*w_k)
//! y[n]   = sum_k Im(s_k[n])
//! r_k    = exp(-sigma_k / SAMPLE_RATE),   w_k = 2*pi*f_k / SAMPLE_RATE
//! ```
//!
//! The input gain `g_k` is **complex**. A bank whose modes are the free modes of
//! one object — the duplex segments, the board, one uncoupled string — only ever
//! needs a real one, and [`ModalBank::push_mode`] is that case written as
//! `g_im = 0`. What needs the imaginary half is a bank whose modes are the
//! *eigenmodes of a coupled group*: the strike projects onto a non-orthogonal
//! eigenbasis, so each mode starts at its own phase, and that phase is the
//! difference between a unison that beats once and settles and one that beats
//! forever (`docs/history/FUNDAMENTALS.md` §5.2, `engine::string`). It costs one FMA per mode
//! per sample in [`Chunk::step`].
//!
//! State is stored SoA. The recurrence is serial along the sample axis, so the
//! block loop runs [`LANES`] modes at a time with the state held in registers:
//! the mode axis is the one that vectorizes.

use crate::types::{BLOCK, CULL_AMPLITUDE, IDLE_ENERGY, SAMPLE_RATE};
use std::ops::Range;

/// Modes processed simultaneously by the inner loop — one NEON f32 vector. The
/// mode arrays are padded to a multiple of this with silent entries
/// (`a = 0`, `g = 0`) so the block loop never needs a tail case.
const LANES: usize = 8;

/// One vector of resonators, held in registers for the length of a block.
struct Chunk {
    re: [f32; LANES],
    im: [f32; LANES],
    a_re: [f32; LANES],
    a_im: [f32; LANES],
    g_re: [f32; LANES],
    g_im: [f32; LANES],
}

/// A chunk's side read-out weights `h = h_re + i h_im`, held in registers
/// beside it for a block (`DECISIONS.md` 548).
struct SideWeights {
    re: [f32; LANES],
    im: [f32; LANES],
}

impl SideWeights {
    fn load(bank: &ModalBank, base: usize) -> Self {
        SideWeights {
            re: read4(&bank.h_re, base),
            im: read4(&bank.h_im, base),
        }
    }

    /// Adds `Im(h_l s_l)` for the chunk's freshly stepped states into one
    /// sample's per-lane accumulator. The lanes are summed once per sample at
    /// the end of the block ([`reduce`]), not once per chunk per sample: the
    /// reduction is most of what a per-chunk read would cost.
    #[inline(always)]
    fn accumulate(&self, c: &Chunk, acc: &mut [f32; LANES]) {
        for l in 0..LANES {
            acc[l] += self.re[l] * c.im[l] + self.im[l] * c.re[l];
        }
    }
}

/// Per-chunk relationship between the mid resonator state `(re, im)` and the
/// side read-out state `(side_re, side_im)` (`DECISIONS.md` 590).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SideState {
    /// Normal coupled operation: mid and side read from `(re, im)`.
    Coupled,
    /// Mid was culled or frozen below `IDLE_ENERGY` while the side was still
    /// over `CULL_AMPLITUDE`. `(re, im)` remains identical to a side-less bank,
    /// while `(side_re, side_im)` runs freely for the side tail alone.
    Tail,
    /// Side diverged from `(re, im)` (a spent tail zeroed `(side_re, side_im)`
    /// while `(re, im)` held a frozen mid residue, or a drive arrived
    /// mid-tail). Mid continues from `(re, im)` bit-exact with a side-less
    /// bank, while side evolves continuously from `(side_re, side_im)` until
    /// their difference decays below the floor and the chunk re-couples.
    Decoupled,
}

#[inline(always)]
fn reduce(a: &[f32; LANES]) -> f32 {
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

impl Chunk {
    fn load(bank: &ModalBank, base: usize) -> Self {
        Chunk {
            re: read4(&bank.re, base),
            im: read4(&bank.im, base),
            a_re: read4(&bank.a_re, base),
            a_im: read4(&bank.a_im, base),
            g_re: read4(&bank.g_re, base),
            g_im: read4(&bank.g_im, base),
        }
    }

    /// One sample of the complex recurrence across the lanes.
    ///
    /// Most of what a piano is doing at any instant is *ringing*, not being
    /// driven — a hammer pulse is two milliseconds and a note is seconds — so
    /// the case that decides the budget is the one with no input at all,
    /// `DRIVEN = false`: `s <- a s`, four multiplies and two adds per lane
    /// against the driven six and four. It is also exactly the recurrence, not
    /// an approximation of it: `x` is zero, so the two gain terms are zero.
    #[inline(always)]
    fn step<const DRIVEN: bool>(&mut self, x: f32) {
        for l in 0..LANES {
            let (re, im) = (self.re[l], self.im[l]);
            let mut next_re = self.a_re[l] * re - self.a_im[l] * im;
            let mut next_im = self.a_re[l] * im + self.a_im[l] * re;
            if DRIVEN {
                next_re += self.g_re[l] * x;
                next_im += self.g_im[l] * x;
            }
            self.re[l] = next_re;
            self.im[l] = next_im;
        }
    }

    /// Adds the chunk's contribution to `y[n]`, `Im(s_l)`, into one sample's
    /// per-lane accumulator ([`reduce`] sums the lanes at the end of the block).
    #[inline(always)]
    fn accumulate(&self, acc: &mut [f32; LANES]) {
        for (a, im) in acc.iter_mut().zip(&self.im) {
            *a += im;
        }
    }
}

/// The block loop of [`ModalBank::run_chunks`].
#[inline(always)]
fn step_chunks<const N: usize, const SIDE: bool, const DRIVEN: bool>(
    chunks: &mut [Chunk; N],
    h: &[SideWeights; N],
    input: &[f32],
    mid: &mut [[f32; LANES]],
    acc: &mut [[f32; LANES]],
) {
    if SIDE {
        for ((&x, m), a) in input.iter().zip(mid).zip(acc) {
            for (c, h) in chunks.iter_mut().zip(h) {
                c.step::<DRIVEN>(x);
                c.accumulate(m);
                h.accumulate(c, a);
            }
        }
    } else {
        for (&x, m) in input.iter().zip(mid) {
            for c in chunks.iter_mut() {
                c.step::<DRIVEN>(x);
                c.accumulate(m);
            }
        }
    }
}

pub struct ModalBank {
    // Resonator state, SoA.
    re: Vec<f32>,
    im: Vec<f32>,
    // Current per-sample pole a_k = r_cur * e^(i*w_k).
    a_re: Vec<f32>,
    a_im: Vec<f32>,
    // Input gains, complex: `g_im` is zero for every bank whose modes are the
    // free modes of one object, and non-zero only where the modes are the
    // eigenmodes of a coupled group.
    g_re: Vec<f32>,
    g_im: Vec<f32>,
    // Side read-out weights, complex (`DECISIONS.md` 548): mode `k` adds
    // `Im(h_k s_k)` to a second output beside the `Im(s_k)` it adds to the
    // first. All zero, and never read, unless `has_side`.
    h_re: Vec<f32>,
    h_im: Vec<f32>,
    // What the cull reads mode `k`'s `|s_k|^2` as when the side is being
    // read: `max(1, |h_k|^2)`, the larger of its two read-outs, so a chunk is
    // not dropped while its side is still over the floor its mid has reached
    // (`DECISIONS.md` 590). 1 for a mode with no side weight; never read by a
    // block that does not read the side.
    floor_weight: Vec<f32>,
    // Per mode of a side-tail or decoupled chunk (`SideState::Tail` /
    // `SideState::Decoupled`): the side's own resonator state, evolving
    // continuously without disturbing `(re, im)`, which always stays bit-exact
    // with a bank without side weights.
    side_re: Vec<f32>,
    side_im: Vec<f32>,
    // Unit phasor e^(i*w_k), kept so the pole can be rebuilt from a new radius.
    cos_w: Vec<f32>,
    sin_w: Vec<f32>,
    // Mode descriptions.
    freq: Vec<f32>,
    sigma_base: Vec<f32>,
    sigma_extra: Vec<f32>,
    // Pole radius: undamped, current, and the value `sigma_base + sigma_extra` implies.
    r_base: Vec<f32>,
    r_cur: Vec<f32>,
    r_tgt: Vec<f32>,
    /// Modes in use; the vectors above are padded up to a multiple of `LANES`.
    len: usize,
    /// Some mode's radius has not reached its target yet.
    ramping: bool,
    /// Cached `self.energy() < IDLE_ENERGY` updated at the end of every block
    /// so checking idle voices is O(1) instead of scanning all modes.
    idle: bool,
    /// Some mode carries a non-zero side weight.
    has_side: bool,
    /// The side's per-sample, per-lane accumulator for one block: `BLOCK`
    /// entries once the bank has a side, allocated when the first weight is
    /// set (which is construction, never the render path), empty otherwise.
    side_acc: Vec<[f32; LANES]>,
    /// Per chunk: whether the side reads `(re, im)` directly (`Coupled`),
    /// runs a free tail in `(side_re, side_im)` after the mid went silent
    /// (`Tail`), or tracks its own continuous state in `(side_re, side_im)`
    /// after a tail retired or was interrupted by a drive (`Decoupled`).
    side_state: Vec<SideState>,
    /// Some chunk is running for its side alone: the bank's side outlives its
    /// mid, and `idle` — which is the mid's, to the bit a bank without side
    /// weights — does not say so.
    side_tail: bool,
}

impl ModalBank {
    /// Allocates room for `max_modes`. All later mutation is allocation-free as
    /// long as the mode count stays within this capacity (and a call within
    /// [`BLOCK`], [`ModalBank::process_add`]).
    pub fn with_capacity(max_modes: usize) -> Self {
        let n = padded_len(max_modes);
        let z = || Vec::with_capacity(n);
        ModalBank {
            re: z(),
            im: z(),
            a_re: z(),
            a_im: z(),
            g_re: z(),
            g_im: z(),
            h_re: z(),
            h_im: z(),
            floor_weight: z(),
            side_re: z(),
            side_im: z(),
            cos_w: z(),
            sin_w: z(),
            freq: z(),
            sigma_base: z(),
            sigma_extra: z(),
            r_base: z(),
            r_cur: z(),
            r_tgt: z(),
            len: 0,
            ramping: false,
            idle: true,
            has_side: false,
            side_acc: Vec::new(),
            side_state: Vec::with_capacity(n / LANES),
            side_tail: false,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.re.capacity()
    }

    /// Drops all modes, keeping the allocation.
    pub fn clear(&mut self) {
        for v in self.arrays_mut() {
            v.clear();
        }
        self.side_state.clear();
        self.side_tail = false;
        self.len = 0;
        self.ramping = false;
        self.idle = true;
        self.has_side = false;
    }

    /// Appends a mode: `freq_hz` centre frequency, `sigma` decay rate in 1/s
    /// (T60 = 6.91 / sigma), `gain` the input gain g_k. Real, i.e. the mode
    /// starts at the phase the input hands it.
    pub fn push_mode(&mut self, freq_hz: f32, sigma: f32, gain: f32) {
        self.push_mode_complex(freq_hz, sigma, gain, 0.0);
    }

    /// Appends a mode with a complex input gain `g_re + i g_im`.
    pub fn push_mode_complex(&mut self, freq_hz: f32, sigma: f32, g_re: f32, g_im: f32) {
        let k = self.len;
        if k == self.re.len() {
            for v in self.arrays_mut() {
                v.resize(v.len() + LANES, 0.0);
            }
            self.side_state.push(SideState::Coupled);
        }
        self.len = k + 1;
        self.re[k] = 0.0;
        self.im[k] = 0.0;
        self.sigma_extra[k] = 0.0;
        self.h_re[k] = 0.0;
        self.h_im[k] = 0.0;
        self.floor_weight[k] = 1.0;
        self.write_mode(k, freq_hz, sigma, g_re, g_im);
    }

    /// Redefines mode `k` in place, keeping its resonator state (a retuned
    /// string keeps ringing rather than restarting) and its extra damping.
    pub fn set_mode(&mut self, k: usize, freq_hz: f32, sigma: f32, gain: f32) {
        debug_assert!(k < self.len);
        self.write_mode(k, freq_hz, sigma, gain, 0.0);
    }

    pub fn mode_freq(&self, k: usize) -> f32 {
        self.freq[k]
    }

    pub fn mode_sigma(&self, k: usize) -> f32 {
        self.sigma_base[k]
    }

    /// The modulus of mode `k`'s pole, `|a| = r`, as the recurrence will
    /// actually use it — after the `f32` rounding of `exp(-sigma/SR)` and after
    /// any extra damping.
    ///
    /// A resonator is stable iff this is strictly under one. It is `pub` so
    /// that the construction that builds the eigenmodes can be *tested* on the
    /// property rather than on a proxy for it: `sigma > 0` is the mathematical
    /// condition, `r < 1` is the arithmetic one, and at 48 kHz they are not the
    /// same condition — every `sigma` under about `5.7e-3` rounds to `r = 1`
    /// and rings forever (`string.rs::MIN_MODE_SIGMA`).
    pub fn pole_radius(&self, k: usize) -> f32 {
        self.r_cur[k]
    }

    pub fn mode_gain(&self, k: usize) -> f32 {
        self.g_re[k]
    }

    /// Mode `k`'s present state magnitude `|s_k|` — the peak amplitude it still
    /// contributes to the bank's output, and the quantity [`ModalBank::cull`]
    /// tests.
    ///
    /// `pub` for the same reason [`ModalBank::pole_radius`] is: a threshold that
    /// decides when a note ends has to be checkable against the thing it is
    /// applied to rather than against a proxy for it
    /// (`forensics/src/bin/top_octave.rs`, `DECISIONS.md` 275-276).
    pub fn mode_amplitude(&self, k: usize) -> f32 {
        self.re[k].hypot(self.im[k])
    }

    /// The imaginary half of mode `k`'s input gain; zero on every bank built
    /// with [`ModalBank::push_mode`].
    pub fn mode_gain_im(&self, k: usize) -> f32 {
        self.g_im[k]
    }

    /// Rewrites mode `k`'s complex input gain, leaving its pole and its state
    /// alone — how a strike vector that has changed direction (una corda) is
    /// applied to a group whose eigenmodes have not.
    pub fn set_mode_gain_complex(&mut self, k: usize, g_re: f32, g_im: f32) {
        self.g_re[k] = g_re;
        self.g_im[k] = g_im;
    }

    /// Sets mode `k`'s side read-out weight: from now on it adds `Im(h s_k)`,
    /// `h = h_re + i h_im`, to the side output of
    /// [`ModalBank::process_add_side`]. A bank none of whose modes has one is
    /// exactly the bank it was, and `process_add_side` on it is `process_add`.
    pub fn set_mode_side(&mut self, k: usize, h_re: f32, h_im: f32) {
        debug_assert!(k < self.len);
        self.h_re[k] = h_re;
        self.h_im[k] = h_im;
        self.floor_weight[k] = (h_re * h_re + h_im * h_im).max(1.0);
        self.has_side = self.h_re[..self.len]
            .iter()
            .zip(&self.h_im[..self.len])
            .any(|(&r, &i)| r != 0.0 || i != 0.0);
        if self.has_side && self.side_acc.is_empty() {
            self.side_acc = vec![[0.0; LANES]; BLOCK];
        }
        if !self.has_side {
            // Nothing reads a side any more: `(re, im)` already holds the
            // exact side-less mid state, so just clear the auxiliary side state.
            self.side_re.fill(0.0);
            self.side_im.fill(0.0);
            self.side_state.fill(SideState::Coupled);
            self.side_tail = false;
        }
    }

    /// Mode `k`'s side read-out weight, `(h_re, h_im)`.
    pub fn mode_side(&self, k: usize) -> (f32, f32) {
        (self.h_re[k], self.h_im[k])
    }

    /// Whether any mode carries a side weight.
    pub fn has_side(&self) -> bool {
        self.has_side
    }

    /// Whether some chunk is still running for its side alone after its mid
    /// was culled or the bank went idle (`DECISIONS.md` 590): the bank's side
    /// has a tail its mid — and therefore [`ModalBank::is_idle`] — no longer
    /// has. [`ModalBank::process_side_tail`] renders it.
    pub fn has_side_tail(&self) -> bool {
        self.side_tail
    }

    /// Renders one block of the side's tail alone and **adds** it into `side`
    /// (`DECISIONS.md` 590): only the chunks running for their side, on the
    /// free recurrence, each dropped when its side reaches the floor. Nothing
    /// else in the bank moves — not `(re, im)`, not a pole, not `idle` — so a
    /// bank asked for this while its mid is idle stays bit-exact with a bank
    /// without side weights.
    pub fn process_side_tail(&mut self, side: &mut [f32]) {
        let n = side.len();
        if !self.side_tail || n == 0 || n > self.side_acc.len() {
            return;
        }
        let mut acc = std::mem::take(&mut self.side_acc);
        acc[..n].fill([0.0; LANES]);
        let floor = CULL_AMPLITUDE * CULL_AMPLITUDE;
        let mut tail = false;
        for chunk in 0..self.side_state.len() {
            if self.side_state[chunk] != SideState::Tail {
                continue;
            }
            let base = chunk * LANES;
            let (peak, finite) = self.side_peak_of(&self.side_re, &self.side_im, base);
            if finite && peak >= floor {
                // No damper moves while the strings are not run, so the radius
                // is where it is: no walk, and no snap.
                self.run_side_only(base, false, 0.0, &mut acc[..n]);
                tail = true;
            } else {
                self.retire_side_tail(base);
            }
        }
        for (s, a) in side.iter_mut().zip(&acc[..n]) {
            *s += reduce(a);
        }
        self.side_acc = acc;
        self.side_tail = tail;
    }

    /// How many chunks are running for their side alone.
    #[cfg(test)]
    pub(crate) fn side_only_chunks(&self) -> usize {
        self.side_state
            .iter()
            .filter(|&&s| s == SideState::Tail)
            .count()
    }

    /// Silences the resonators without changing the mode layout.
    pub fn reset_state(&mut self) {
        self.re.iter_mut().for_each(|v| *v = 0.0);
        self.im.iter_mut().for_each(|v| *v = 0.0);
        self.side_re.iter_mut().for_each(|v| *v = 0.0);
        self.side_im.iter_mut().for_each(|v| *v = 0.0);
        self.side_state.iter_mut().for_each(|s| *s = SideState::Coupled);
        self.side_tail = false;
        self.idle = true;
    }

    /// Snaps every pole straight to its current target damping without ramping.
    /// Used at construction and reset so an idle or reset voice carries no
    /// pending damper ramp from a previous gesture.
    pub fn snap_damping(&mut self) {
        for k in 0..self.len {
            self.snap_pole(k);
        }
        self.ramping = false;
    }

    /// Adds `extra_sigma` (1/s) to the base decay rate of the modes in
    /// `k_range`. Cheap: only the pole radius is recomputed, and only when the
    /// requested damping actually changed. The change is ramped in over one
    /// block by `process_add`.
    ///
    /// Negative values are clamped away: a mode may only ever be made to decay
    /// faster, never driven towards instability.
    pub fn set_damping_scale(&mut self, k_range: Range<usize>, extra_sigma: f32) {
        let extra = extra_sigma.max(0.0);
        for k in k_range.start..k_range.end.min(self.len) {
            self.write_damping(k, extra);
        }
    }

    /// Per-mode form of [`set_damping_scale`], for damper profiles that weight
    /// each partial differently. Extra entries beyond the bank are ignored.
    pub fn set_damping_profile(&mut self, extra_sigma: &[f32]) {
        let n = self.len.min(extra_sigma.len());
        for (k, &extra) in extra_sigma[..n].iter().enumerate() {
            self.write_damping(k, extra.max(0.0));
        }
    }

    /// Current extra damping on mode `k`, in 1/s.
    pub fn damping_scale(&self, k: usize) -> f32 {
        self.sigma_extra[k]
    }

    /// Runs one block. `input` is the common excitation x[n]; the summed mode
    /// output is **added** into `out`, which lets a caller accumulate several
    /// banks into one buffer without a scratch copy. At most
    /// [`BLOCK`] samples on a render thread: a longer call, which the engine
    /// never makes, allocates.
    pub fn process_add(&mut self, input: &[f32], out: &mut [f32]) {
        self.run::<false>(input, out, &mut []);
    }

    /// [`ModalBank::process_add`], also adding every mode's side read-out
    /// `Im(h_k s_k)` into `side` (`DECISIONS.md` 548). The states, the culling
    /// and `out` are exactly what `process_add` produces; on a bank with no
    /// side weights it *is* `process_add` and `side` is untouched.
    ///
    /// At most [`BLOCK`] samples, which is what every caller in the engine
    /// renders: the side's accumulator is one block long (a longer slice is a
    /// caller's bug; in release it renders the mid and leaves `side` alone).
    pub fn process_add_side(&mut self, input: &[f32], out: &mut [f32], side: &mut [f32]) {
        debug_assert!(
            out.len() <= BLOCK,
            "process_add_side renders at most BLOCK samples"
        );
        if self.has_side && out.len() <= self.side_acc.len() {
            debug_assert_eq!(side.len(), out.len());
            self.run::<true>(input, out, side);
        } else {
            self.run::<false>(input, out, &mut []);
        }
    }

    fn run<const SIDE: bool>(&mut self, input: &[f32], out: &mut [f32], side: &mut [f32]) {
        debug_assert_eq!(input.len(), out.len());
        let n = input.len();
        if n == 0 || self.len == 0 {
            return;
        }
        // Nothing drives the bank this block, so every mode can only get
        // quieter: the ones already below audibility may be dropped.
        let silent_input = input.iter().all(|&x| x == 0.0);
        let ramping = self.ramping;
        let inv_n = 1.0 / n as f32;
        let mut total_energy = 0.0f32;
        let mut tail = false;
        // Moved out for the block so the chunk loop can borrow `self`; an
        // empty `Vec` in its place allocates nothing.
        let mut acc = if SIDE {
            let mut acc = std::mem::take(&mut self.side_acc);
            acc[..n].fill([0.0; LANES]);
            acc
        } else {
            Vec::new()
        };

        // The same for `out`, on the stack. Chunks are added to it in the order of
        // the bank, paired or not, so the pairing cannot be heard, to the bit.
        // (In `acc` a side's tail goes ahead of a waiting chunk.)
        let (mut block, mut longer) = ([[0.0f32; LANES]; BLOCK], Vec::new());
        let mid = if n <= BLOCK {
            &mut block[..n]
        } else {
            longer.resize(n, [0.0; LANES]);
            &mut longer[..]
        };
        // A coupled chunk waiting for the next one, to be stepped beside it.
        let mut waiting = None;

        let floor = CULL_AMPLITUDE * CULL_AMPLITUDE;
        for base in (0..self.re.len()).step_by(LANES) {
            let chunk = base / LANES;
            if !SIDE && self.has_side && self.side_state[chunk] == SideState::Tail {
                // Mid-only render drops any active side tail but leaves
                // `Decoupled` intact so a spent side tail cannot be revived by
                // an intervening mid-only block.
                self.retire_side_tail(base);
            }

            if silent_input {
                let (mid_live, any_nonzero, any_nonfinite) = self.inspect_mid_chunk(base, floor);
                if !mid_live {
                    if SIDE {
                        match self.side_state[chunk] {
                            SideState::Coupled => {
                                let (side_peak, finite) =
                                    self.side_peak_of(&self.re, &self.im, base);
                                if !any_nonfinite && finite && side_peak >= floor {
                                    self.side_re[base..base + LANES]
                                        .copy_from_slice(&self.re[base..base + LANES]);
                                    self.side_im[base..base + LANES]
                                        .copy_from_slice(&self.im[base..base + LANES]);
                                    self.re[base..base + LANES].fill(0.0);
                                    self.im[base..base + LANES].fill(0.0);
                                    self.side_state[chunk] = SideState::Tail;
                                    self.run_side_only(base, ramping, inv_n, &mut acc[..n]);
                                    tail = true;
                                    continue;
                                }
                            }
                            SideState::Tail | SideState::Decoupled => {
                                self.re[base..base + LANES].fill(0.0);
                                self.im[base..base + LANES].fill(0.0);
                                let (side_peak, finite) =
                                    self.side_peak_of(&self.side_re, &self.side_im, base);
                                if finite && side_peak >= floor {
                                    self.side_state[chunk] = SideState::Tail;
                                    self.run_side_only(base, ramping, inv_n, &mut acc[..n]);
                                    tail = true;
                                    continue;
                                }
                                self.side_re[base..base + LANES].fill(0.0);
                                self.side_im[base..base + LANES].fill(0.0);
                                self.side_state[chunk] = SideState::Coupled;
                            }
                        }
                    } else if self.has_side && self.side_state[chunk] == SideState::Decoupled {
                        // Mid is being dropped to zero; zero side state too so
                        // both are zero and cleanly re-coupled.
                        self.side_re[base..base + LANES].fill(0.0);
                        self.side_im[base..base + LANES].fill(0.0);
                        self.side_state[chunk] = SideState::Coupled;
                    }
                    if any_nonzero || ramping {
                        self.drop_chunk(base);
                    }
                    continue;
                }
            }

            if self.has_side && self.side_state[chunk] != SideState::Coupled {
                // Rare cold path: a drive arrived mid-tail or while the side
                // state was decoupled after retiring a spent tail. Step mid
                // from `(re, im)` (bit-exact with a side-less bank) and side
                // continuously from `(side_re, side_im)` so a spent tail never
                // replays, a mid-tail drive never snaps phase, and an
                // intervening mid-only `process_add` still excites the side.
                if let Some(first) = waiting.take() {
                    self.run_chunks::<1, SIDE>(
                        [first],
                        input,
                        silent_input,
                        mid,
                        &mut acc,
                        &mut total_energy,
                    );
                }
                self.run_decoupled::<SIDE>(
                    base,
                    input,
                    silent_input,
                    mid,
                    ramping,
                    inv_n,
                    if SIDE { &mut acc[..n] } else { &mut [] },
                    floor,
                    &mut total_energy,
                );
                continue;
            }

            if !ramping {
                if let Some(first) = waiting.take() {
                    self.run_chunks::<2, SIDE>(
                        [first, base],
                        input,
                        silent_input,
                        mid,
                        &mut acc,
                        &mut total_energy,
                    );
                } else {
                    waiting = Some(base);
                }
                continue;
            }

            let mut c = Chunk::load(self, base);
            let h = SideWeights::load(self, base);
            // A step in pole radius is audible as a click, so the radius
            // slides linearly across the block to its new value.
            let mut d_re = [0.0f32; LANES];
            let mut d_im = [0.0f32; LANES];
            for l in 0..LANES {
                let dr = (self.r_tgt[base + l] - self.r_cur[base + l]) * inv_n;
                d_re[l] = dr * self.cos_w[base + l];
                d_im[l] = dr * self.sin_w[base + l];
            }
            for (i, &x) in input.iter().enumerate() {
                for l in 0..LANES {
                    c.a_re[l] += d_re[l];
                    c.a_im[l] += d_im[l];
                }
                c.step::<true>(x);
                c.accumulate(&mut mid[i]);
                if SIDE {
                    h.accumulate(&c, &mut acc[i]);
                }
            }
            for l in 0..LANES {
                self.snap_pole(base + l);
            }

            for l in 0..LANES {
                total_energy += c.re[l] * c.re[l] + c.im[l] * c.im[l];
            }
            self.re[base..base + LANES].copy_from_slice(&c.re);
            self.im[base..base + LANES].copy_from_slice(&c.im);
        }
        if let Some(first) = waiting {
            self.run_chunks::<1, SIDE>(
                [first],
                input,
                silent_input,
                mid,
                &mut acc,
                &mut total_energy,
            );
        }
        for (o, m) in out.iter_mut().zip(mid.iter()) {
            *o += reduce(m);
        }
        if SIDE {
            for (s, a) in side.iter_mut().zip(&acc[..n]) {
                *s += reduce(a);
            }
            self.side_acc = acc;
        }
        self.ramping = false;
        self.idle = total_energy < IDLE_ENERGY;
        if SIDE && self.idle {
            // The bank without side weights stops here with whatever is left
            // in its chunks frozen in `(re, im)`, and is not run again until
            // something drives it. A chunk whose side is still over the floor
            // runs on in `(side_re, side_im)` for the side alone without ever
            // touching `(re, im)`.
            for chunk in 0..self.side_state.len() {
                let base = chunk * LANES;
                match self.side_state[chunk] {
                    SideState::Tail => {
                        // Already running a side tail on this block.
                    }
                    SideState::Coupled => {
                        let (peak, finite) = self.side_peak_of(&self.re, &self.im, base);
                        if finite && peak >= floor {
                            self.side_re[base..base + LANES]
                                .copy_from_slice(&self.re[base..base + LANES]);
                            self.side_im[base..base + LANES]
                                .copy_from_slice(&self.im[base..base + LANES]);
                            self.side_state[chunk] = SideState::Tail;
                            tail = true;
                        }
                    }
                    SideState::Decoupled => {
                        let (peak, finite) =
                            self.side_peak_of(&self.side_re, &self.side_im, base);
                        if finite && peak >= floor {
                            self.side_state[chunk] = SideState::Tail;
                            tail = true;
                        } else {
                            self.retire_side_tail(base);
                        }
                    }
                }
            }
        }
        self.side_tail = tail;
    }

    /// One block of `N` coupled chunks on settled poles, stepped side by side.
    /// A chunk's next sample waits for its last one, and that wait, not the
    /// arithmetic, is most of what a chunk stepped alone costs. Two fill it;
    /// three do not fit the registers and are slower (`DECISIONS.md` 645).
    fn run_chunks<const N: usize, const SIDE: bool>(
        &mut self,
        bases: [usize; N],
        input: &[f32],
        silent_input: bool,
        mid: &mut [[f32; LANES]],
        acc: &mut [[f32; LANES]],
        energy: &mut f32,
    ) {
        let mut chunks = bases.map(|base| Chunk::load(self, base));
        let h = bases.map(|base| SideWeights::load(self, base));
        if silent_input {
            step_chunks::<N, SIDE, false>(&mut chunks, &h, input, mid, acc);
        } else {
            step_chunks::<N, SIDE, true>(&mut chunks, &h, input, mid, acc);
        }
        for (c, base) in chunks.iter().zip(bases) {
            for l in 0..LANES {
                *energy += c.re[l] * c.re[l] + c.im[l] * c.im[l];
            }
            self.re[base..base + LANES].copy_from_slice(&c.re);
            self.im[base..base + LANES].copy_from_slice(&c.im);
        }
    }

    /// One silent block of a chunk whose mid has been culled while its side
    /// has not (`DECISIONS.md` 590): runs `(side_re, side_im)` on the free
    /// recurrence without touching `(re, im)`.
    #[cold]
    #[inline(never)]
    fn run_side_only(&mut self, base: usize, ramping: bool, inv_n: f32, acc: &mut [[f32; LANES]]) {
        let mut c = Chunk {
            re: read4(&self.side_re, base),
            im: read4(&self.side_im, base),
            a_re: read4(&self.a_re, base),
            a_im: read4(&self.a_im, base),
            g_re: read4(&self.g_re, base),
            g_im: read4(&self.g_im, base),
        };
        let h = SideWeights::load(self, base);
        if ramping {
            let mut d_re = [0.0f32; LANES];
            let mut d_im = [0.0f32; LANES];
            for l in 0..LANES {
                let dr = (self.r_tgt[base + l] - self.r_cur[base + l]) * inv_n;
                d_re[l] = dr * self.cos_w[base + l];
                d_im[l] = dr * self.sin_w[base + l];
            }
            for a in acc.iter_mut() {
                for l in 0..LANES {
                    c.a_re[l] += d_re[l];
                    c.a_im[l] += d_im[l];
                }
                c.step::<false>(0.0);
                h.accumulate(&c, a);
            }
            for l in 0..LANES {
                self.snap_pole(base + l);
            }
        } else {
            for a in acc.iter_mut() {
                c.step::<false>(0.0);
                h.accumulate(&c, a);
            }
        }
        self.side_re[base..base + LANES].copy_from_slice(&c.re);
        self.side_im[base..base + LANES].copy_from_slice(&c.im);
    }

    /// Cold path for a chunk whose side state is decoupled from `(re, im)`.
    /// Steps mid from `(re, im)` (bit-exact with a side-less bank) and side
    /// from `(side_re, side_im)` using the same pole trajectory and input.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn run_decoupled<const SIDE: bool>(
        &mut self,
        base: usize,
        input: &[f32],
        silent_input: bool,
        out: &mut [[f32; LANES]],
        ramping: bool,
        inv_n: f32,
        acc: &mut [[f32; LANES]],
        floor: f32,
        total_energy: &mut f32,
    ) {
        let mut mid = Chunk::load(self, base);
        let mut side = Chunk {
            re: read4(&self.side_re, base),
            im: read4(&self.side_im, base),
            a_re: mid.a_re,
            a_im: mid.a_im,
            g_re: mid.g_re,
            g_im: mid.g_im,
        };
        let h = SideWeights::load(self, base);
        if ramping {
            let mut d_re = [0.0f32; LANES];
            let mut d_im = [0.0f32; LANES];
            for l in 0..LANES {
                let dr = (self.r_tgt[base + l] - self.r_cur[base + l]) * inv_n;
                d_re[l] = dr * self.cos_w[base + l];
                d_im[l] = dr * self.sin_w[base + l];
            }
            if SIDE {
                for ((o, &x), a) in out.iter_mut().zip(input).zip(acc.iter_mut()) {
                    for l in 0..LANES {
                        mid.a_re[l] += d_re[l];
                        mid.a_im[l] += d_im[l];
                        side.a_re[l] += d_re[l];
                        side.a_im[l] += d_im[l];
                    }
                    mid.step::<true>(x);
                    mid.accumulate(o);
                    side.step::<true>(x);
                    h.accumulate(&side, a);
                }
            } else {
                for (o, &x) in out.iter_mut().zip(input) {
                    for l in 0..LANES {
                        mid.a_re[l] += d_re[l];
                        mid.a_im[l] += d_im[l];
                        side.a_re[l] += d_re[l];
                        side.a_im[l] += d_im[l];
                    }
                    mid.step::<true>(x);
                    mid.accumulate(o);
                    side.step::<true>(x);
                }
            }
            for l in 0..LANES {
                self.snap_pole(base + l);
            }
        } else if silent_input {
            if SIDE {
                for (o, a) in out.iter_mut().zip(acc.iter_mut()) {
                    mid.step::<false>(0.0);
                    mid.accumulate(o);
                    side.step::<false>(0.0);
                    h.accumulate(&side, a);
                }
            } else {
                for o in out.iter_mut() {
                    mid.step::<false>(0.0);
                    mid.accumulate(o);
                    side.step::<false>(0.0);
                }
            }
        } else if SIDE {
            for ((o, &x), a) in out.iter_mut().zip(input).zip(acc.iter_mut()) {
                mid.step::<true>(x);
                mid.accumulate(o);
                side.step::<true>(x);
                h.accumulate(&side, a);
            }
        } else {
            for (o, &x) in out.iter_mut().zip(input) {
                mid.step::<true>(x);
                mid.accumulate(o);
                side.step::<true>(x);
            }
        }
        let mut diff_peak = 0.0f32;
        let mut diff_finite = true;
        for l in 0..LANES {
            // Accumulate into `total_energy` in the exact same lane order as
            // the coupled hot path so `self.idle` cannot diverge by 1 ULP.
            *total_energy += mid.re[l] * mid.re[l] + mid.im[l] * mid.im[l];
            let dr = mid.re[l] - side.re[l];
            let di = mid.im[l] - side.im[l];
            diff_finite &= dr.is_finite() && di.is_finite();
            let d = (dr * dr + di * di) * self.floor_weight[base + l];
            if d > diff_peak {
                diff_peak = d;
            }
        }
        self.re[base..base + LANES].copy_from_slice(&mid.re);
        self.im[base..base + LANES].copy_from_slice(&mid.im);
        if diff_finite && diff_peak < floor * 1.0e-6 {
            self.side_re[base..base + LANES].fill(0.0);
            self.side_im[base..base + LANES].fill(0.0);
            self.side_state[base / LANES] = SideState::Coupled;
        } else {
            self.side_re[base..base + LANES].copy_from_slice(&side.re);
            self.side_im[base..base + LANES].copy_from_slice(&side.im);
            self.side_state[base / LANES] = SideState::Decoupled;
        }
    }

    /// Sum of |s_k|^2 over the bank — a cheap proxy for stored energy.
    pub fn energy(&self) -> f32 {
        self.re
            .iter()
            .zip(&self.im)
            .map(|(&r, &i)| r * r + i * i)
            .sum()
    }

    /// True when the bank is too quiet to matter and can be skipped entirely.
    pub fn is_idle(&self) -> bool {
        self.idle
    }

    /// Checks whether a chunk's mid state `(re, im)` stays above the culling
    /// floor, matching a side-less bank's cull decision exactly.
    fn inspect_mid_chunk(&self, base: usize, floor: f32) -> (bool, bool, bool) {
        let mut peak = 0.0f32;
        let mut any_nonzero = false;
        let mut any_nonfinite = false;
        for k in base..base + LANES {
            let r = self.re[k];
            let i = self.im[k];
            if r != 0.0 || i != 0.0 {
                any_nonzero = true;
            }
            if !r.is_finite() || !i.is_finite() {
                any_nonfinite = true;
            }
            let e = r * r + i * i;
            if e > peak {
                peak = e;
            }
        }
        (!any_nonfinite && peak >= floor, any_nonzero, any_nonfinite)
    }

    /// The larger of each mode's two read-outs over one chunk, squared — the
    /// mid's `|s|^2` and the side's bound `|h|^2 |s|^2` — and whether the
    /// state is finite, evaluated on the given `(re, im)` buffers.
    fn side_peak_of(&self, re: &[f32], im: &[f32], base: usize) -> (f32, bool) {
        let mut peak = 0.0f32;
        let mut finite = true;
        for k in base..base + LANES {
            let (r, i) = (re[k], im[k]);
            finite &= r.is_finite() && i.is_finite();
            let e = (r * r + i * i) * self.floor_weight[k];
            if e > peak {
                peak = e;
            }
        }
        (peak, finite)
    }

    /// Retires a finished side tail by zeroing `(side_re, side_im)` while
    /// leaving `(re, im)` untouched. Re-couples immediately if `(re, im)` is
    /// already zero; otherwise marks the chunk `Decoupled` so a faint drive
    /// cannot replay the frozen mid residue through the side output.
    fn retire_side_tail(&mut self, base: usize) {
        self.side_re[base..base + LANES].fill(0.0);
        self.side_im[base..base + LANES].fill(0.0);
        let mid_zero = (base..base + LANES).all(|k| self.re[k] == 0.0 && self.im[k] == 0.0);
        self.side_state[base / LANES] = if mid_zero {
            SideState::Coupled
        } else {
            SideState::Decoupled
        };
    }

    /// Zeroes one chunk's mid state. A skipped chunk misses the ramp, so its
    /// pole jumps straight to the target. Silent modes cannot click.
    fn drop_chunk(&mut self, base: usize) {
        for k in base..base + LANES {
            self.re[k] = 0.0;
            self.im[k] = 0.0;
            self.snap_pole(k);
        }
    }

    fn write_mode(&mut self, k: usize, freq_hz: f32, sigma: f32, g_re: f32, g_im: f32) {
        let w = std::f32::consts::TAU * freq_hz / SAMPLE_RATE;
        self.cos_w[k] = w.cos();
        self.sin_w[k] = w.sin();
        self.g_re[k] = g_re;
        self.g_im[k] = g_im;
        self.freq[k] = freq_hz;
        self.sigma_base[k] = sigma;
        self.r_base[k] = (-sigma.max(0.0) / SAMPLE_RATE).exp();
        self.refresh_target(k);
        self.snap_pole(k);
    }

    fn write_damping(&mut self, k: usize, extra: f32) {
        if self.sigma_extra[k] == extra {
            return;
        }
        self.sigma_extra[k] = extra;
        self.refresh_target(k);
        if self.r_tgt[k] != self.r_cur[k] {
            self.ramping = true;
        }
    }

    fn refresh_target(&mut self, k: usize) {
        self.r_tgt[k] = self.r_base[k] * decay_factor(self.sigma_extra[k] / SAMPLE_RATE);
    }

    /// Moves mode `k`'s pole to its target radius immediately.
    fn snap_pole(&mut self, k: usize) {
        self.r_cur[k] = self.r_tgt[k];
        self.a_re[k] = self.r_tgt[k] * self.cos_w[k];
        self.a_im[k] = self.r_tgt[k] * self.sin_w[k];
    }

    fn arrays_mut(&mut self) -> [&mut Vec<f32>; 19] {
        [
            &mut self.re,
            &mut self.im,
            &mut self.a_re,
            &mut self.a_im,
            &mut self.g_re,
            &mut self.g_im,
            &mut self.h_re,
            &mut self.h_im,
            &mut self.floor_weight,
            &mut self.side_re,
            &mut self.side_im,
            &mut self.cos_w,
            &mut self.sin_w,
            &mut self.freq,
            &mut self.sigma_base,
            &mut self.sigma_extra,
            &mut self.r_base,
            &mut self.r_cur,
            &mut self.r_tgt,
        ]
    }
}

fn padded_len(modes: usize) -> usize {
    modes.div_ceil(LANES) * LANES
}

#[inline(always)]
fn read4(v: &[f32], base: usize) -> [f32; LANES] {
    let mut out = [0.0; LANES];
    out.copy_from_slice(&v[base..base + LANES]);
    out
}

/// `exp(-u)` for the small `u = extra_sigma / SAMPLE_RATE` a damper produces.
/// Dampers add at most a few hundred 1/s, i.e. u < 0.01, where the cubic Taylor
/// form is exact to f32 precision — this keeps the whole per-partial damper
/// update off the transcendental path while the damper ramps.
fn decay_factor(u: f32) -> f32 {
    if u < 0.05 {
        1.0 - u * (1.0 - 0.5 * u * (1.0 - u / 3.0))
    } else {
        (-u).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Impulse response of a bank, `n` samples long, rendered the way the
    /// engine renders: one `BLOCK` at a time, so damping ramps and per-block
    /// culling behave as they do in the instrument.
    fn impulse_response(bank: &mut ModalBank, n: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; n.div_ceil(BLOCK) * BLOCK];
        let mut x = vec![0.0f32; BLOCK];
        x[0] = 1.0;
        for out in y.chunks_mut(BLOCK) {
            bank.process_add(&x, out);
            x[0] = 0.0;
        }
        y.truncate(n);
        y
    }

    /// Peak magnitude of `y` in a window — a cheap envelope reading, accurate
    /// to well under 1 % as long as the window spans several periods.
    fn envelope(y: &[f32], start: usize, len: usize) -> f32 {
        y[start..start + len]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
    }

    #[test]
    fn resonator_frequency_is_accurate() {
        let f = 1000.0;
        let mut bank = ModalBank::with_capacity(1);
        bank.push_mode(f, 0.0, 1.0);

        let n = 48_000;
        let y = impulse_response(&mut bank, n);

        // Count positive-going zero crossings and interpolate the two ends.
        let mut first = None;
        let mut last = 0.0;
        let mut count = 0u32;
        for i in 1..n {
            if y[i - 1] <= 0.0 && y[i] > 0.0 {
                let frac = -y[i - 1] / (y[i] - y[i - 1]);
                let t = (i - 1) as f32 + frac;
                if first.is_none() {
                    first = Some(t);
                } else {
                    count += 1;
                    last = t;
                }
            }
        }
        let measured = count as f32 * SAMPLE_RATE / (last - first.unwrap());
        assert!(
            (measured - f).abs() < 0.1,
            "measured {measured} Hz, expected {f} Hz"
        );
    }

    #[test]
    fn measured_t60_matches_sigma() {
        for &t60 in &[0.2f32, 1.0, 5.0] {
            let sigma = 6.91 / t60;
            let mut bank = ModalBank::with_capacity(1);
            bank.push_mode(500.0, sigma, 1.0);

            // One period of 500 Hz is 96 samples; 480 spans five.
            let win = 480;
            let n = (SAMPLE_RATE * t60) as usize + win;
            let y = impulse_response(&mut bank, n);

            let a0 = envelope(&y, 0, win);
            let a1 = envelope(&y, n - win, win);
            let dt = (n - win) as f32 / SAMPLE_RATE;
            let measured = 6.91 / ((a0 / a1).ln() / dt);
            assert!(
                (measured / t60 - 1.0).abs() < 0.05,
                "T60 {measured} s, expected {t60} s"
            );
        }
    }

    #[test]
    fn extra_damping_reaches_the_requested_decay() {
        let extra = 40.0;
        let mut bank = ModalBank::with_capacity(1);
        bank.push_mode(500.0, 1.0, 1.0);
        bank.set_damping_scale(0..1, extra);

        let win = 480;
        // 40 dB of decay: far enough to measure, well above the culling floor.
        let n = (SAMPLE_RATE * 4.6 / (1.0 + extra)) as usize + win;
        let y = impulse_response(&mut bank, n);
        let a0 = envelope(&y, 0, win);
        let a1 = envelope(&y, n - win, win);
        let measured = (a0 / a1).ln() / ((n - win) as f32 / SAMPLE_RATE);
        assert!(
            (measured / (1.0 + extra) - 1.0).abs() < 0.05,
            "sigma {measured}, expected {}",
            1.0 + extra
        );
    }

    #[test]
    fn damping_profile_is_per_mode() {
        let mut bank = ModalBank::with_capacity(3);
        for f in [300.0, 600.0, 900.0] {
            bank.push_mode(f, 1.0, 1.0);
        }
        bank.set_damping_profile(&[0.0, 5.0, 50.0]);
        assert_eq!(bank.damping_scale(0), 0.0);
        assert_eq!(bank.damping_scale(1), 5.0);
        assert_eq!(bank.damping_scale(2), 50.0);
    }

    #[test]
    fn damping_ramps_within_a_block_without_a_jump() {
        // The pole slides across the block, so the output must stay smooth even
        // though the damping changed by a lot between blocks.
        let mut bank = ModalBank::with_capacity(1);
        bank.push_mode(440.0, 1.0, 1.0);
        let mut x = [0.0f32; BLOCK];
        x[0] = 1.0;
        let mut warm = [0.0f32; BLOCK];
        bank.process_add(&x, &mut warm);

        bank.set_damping_scale(0..1, 300.0);
        let mut y = [0.0f32; BLOCK];
        bank.process_add(&[0.0; BLOCK], &mut y);
        let step = y
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        // A 440 Hz sine at this amplitude moves at most ~0.06 per sample.
        assert!(step < 0.1, "discontinuity of {step} across the ramp");
    }

    /// The ramp spans the call, however long: a longer slice is not a run of
    /// blocks.
    #[test]
    fn a_ramp_spans_a_call_longer_than_a_block() {
        let mut bank = ModalBank::with_capacity(1);
        bank.push_mode(440.0, 1.0, 1.0);
        impulse_response(&mut bank, BLOCK);
        let (before, from) = (bank.mode_amplitude(0), bank.pole_radius(0));
        bank.set_damping_scale(0..1, 300.0);
        let n = 4 * BLOCK;
        bank.process_add(&vec![0.0; n], &mut vec![0.0; n]);
        let to = bank.pole_radius(0);
        let radius = |i: usize| from + (to - from) * i as f32 / n as f32;
        let want = (1..=n).fold(before, |a, i| a * radius(i));
        let got = bank.mode_amplitude(0);
        assert!((got / want - 1.0).abs() < 0.01, "{got}, expected {want}");
    }

    #[test]
    fn silent_bank_reports_idle() {
        let mut bank = ModalBank::with_capacity(4);
        bank.push_mode(220.0, 5.0, 1.0);
        assert!(bank.is_idle());
        let mut x = [0.0f32; BLOCK];
        x[0] = 1.0;
        let mut y = [0.0f32; BLOCK];
        bank.process_add(&x, &mut y);
        assert!(!bank.is_idle());
    }

    #[test]
    fn decayed_modes_are_culled_to_exact_zero() {
        let mut bank = ModalBank::with_capacity(1);
        bank.push_mode(1000.0, 300.0, 1.0);
        let mut x = [0.0f32; BLOCK];
        x[0] = 1.0;
        let mut y = [0.0f32; BLOCK];
        bank.process_add(&x, &mut y);
        for _ in 0..40 {
            bank.process_add(&[0.0; BLOCK], &mut y);
        }
        assert_eq!(bank.energy(), 0.0);
        y.fill(0.0);
        bank.process_add(&[0.0; BLOCK], &mut y);
        assert!(y.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn a_partially_filled_vector_matches_separate_banks() {
        // Five modes leaves three padding lanes; they must contribute nothing.
        let freqs = [110.0, 221.0, 333.0, 444.0, 555.0];
        let mut bank = ModalBank::with_capacity(freqs.len());
        for (i, &f) in freqs.iter().enumerate() {
            bank.push_mode(f, 2.0 * i as f32, 0.5);
        }
        assert_eq!(bank.len(), freqs.len());
        let mixed = impulse_response(&mut bank, BLOCK);

        let mut sum = vec![0.0f32; BLOCK];
        for (i, &f) in freqs.iter().enumerate() {
            let mut one = ModalBank::with_capacity(1);
            one.push_mode(f, 2.0 * i as f32, 0.5);
            for (s, v) in sum.iter_mut().zip(impulse_response(&mut one, BLOCK)) {
                *s += v;
            }
        }
        for (a, b) in mixed.iter().zip(&sum) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn clear_and_refill_keeps_the_allocation() {
        let mut bank = ModalBank::with_capacity(80);
        let cap = bank.capacity();
        for k in 1..=80 {
            bank.push_mode(20.0 * k as f32, 1.0, 1.0);
        }
        bank.clear();
        assert!(bank.is_empty());
        bank.push_mode(440.0, 1.0, 1.0);
        assert_eq!(bank.len(), 1);
        assert_eq!(bank.capacity(), cap);
    }

    #[test]
    fn decay_factor_agrees_with_exp() {
        for &u in &[0.0f32, 1e-6, 1e-3, 0.049, 0.05, 0.5] {
            let want = (-u).exp();
            assert!((decay_factor(u) / want - 1.0).abs() < 1e-6, "u = {u}");
        }
    }

    #[test]
    fn idle_cache_matches_energy_across_mutation_ramp_and_cull() {
        let mut bank = ModalBank::with_capacity(4);
        bank.push_mode(220.0, 2.0, 1.0);
        bank.push_mode(440.0, 5.0, 0.8);
        assert_eq!(bank.is_idle(), bank.energy() < IDLE_ENERGY);

        let mut x = [0.0f32; BLOCK];
        x[0] = 1.0;
        let mut y = [0.0f32; BLOCK];
        bank.process_add(&x, &mut y);
        assert_eq!(bank.is_idle(), bank.energy() < IDLE_ENERGY);
        assert!(!bank.is_idle());

        // Ramp damping up strongly and decay through cull to silence.
        bank.set_damping_scale(0..2, 180.0);
        for _ in 0..80 {
            y.fill(0.0);
            bank.process_add(&[0.0; BLOCK], &mut y);
            assert_eq!(bank.is_idle(), bank.energy() < IDLE_ENERGY);
        }
        assert!(bank.is_idle());
        assert_eq!(bank.energy(), 0.0);

        // Subnormal state whose square underflows to 0.0 must still be cleared by cull.
        bank.re[0] = f32::MIN_POSITIVE * 0.5;
        bank.im[0] = 0.0;
        y.fill(0.0);
        bank.process_add(&[0.0; BLOCK], &mut y);
        assert_eq!(bank.re[0], 0.0);
        assert_eq!(bank.im[0], 0.0);
        assert!(bank.is_idle());
        assert_eq!(bank.is_idle(), bank.energy() < IDLE_ENERGY);

        // `snap_damping` clears pending ramp and preserves settled target.
        bank.set_damping_scale(0..2, 25.0);
        assert!(bank.ramping);
        bank.snap_damping();
        assert!(!bank.ramping);
    }

    /// The side read-out is `Im(h s_k)` and nothing else: a bank whose modes
    /// carry side weights `h` writes into `side` exactly what a second bank,
    /// driven with gains `g h`, writes into its own output — because the
    /// recurrence is linear and the second bank's state *is* `h s` — and its
    /// own output is bit for bit the bank without any (`DECISIONS.md` 548).
    #[test]
    fn the_side_read_out_is_the_same_modes_driven_through_their_side_weights() {
        let modes = [
            (220.0f32, 3.0f32, 0.8f32, -0.3f32, 0.7f32, 1.9f32),
            (220.4, 2.0, -0.2, 0.5, -1.4, 0.2),
            (660.9, 6.0, 0.3, 0.1, 0.0, -0.6),
            (1321.0, 9.0, 0.1, -0.4, 2.5, 0.0),
        ];
        let mut with_side = ModalBank::with_capacity(modes.len());
        let mut plain = ModalBank::with_capacity(modes.len());
        let mut through = ModalBank::with_capacity(modes.len());
        for (k, &(f, sigma, gr, gi, hr, hi)) in modes.iter().enumerate() {
            with_side.push_mode_complex(f, sigma, gr, gi);
            with_side.set_mode_side(k, hr, hi);
            plain.push_mode_complex(f, sigma, gr, gi);
            through.push_mode_complex(f, sigma, gr * hr - gi * hi, gr * hi + gi * hr);
        }
        assert!(with_side.has_side() && !plain.has_side());
        let mut x = vec![0.0f32; BLOCK];
        let (mut worst, mut level) = (0.0f32, 0.0f32);
        for b in 0..40 {
            x.iter_mut().enumerate().for_each(|(i, v)| {
                *v = if b < 2 {
                    ((i * 7 + b * 13) % 11) as f32 / 11.0 - 0.5
                } else {
                    0.0
                }
            });
            let (mut out, mut side) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
            let (mut ref_out, mut ref_side) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
            with_side.process_add_side(&x, &mut out, &mut side);
            plain.process_add(&x, &mut ref_out);
            through.process_add(&x, &mut ref_side);
            assert_eq!(
                out, ref_out,
                "block {b}: the side read-out moved the bank's own output"
            );
            for (a, r) in side.iter().zip(&ref_side) {
                worst = worst.max((a - r).abs());
                level = level.max(r.abs());
            }
        }
        assert!(level > 1e-3, "the probe is too quiet to prove anything");
        assert!(
            worst < 1e-5 * level,
            "side read-out off by {worst} of {level}"
        );
        // And a bank with no side weights leaves the side buffer untouched.
        let mut side = vec![0.25f32; BLOCK];
        let mut out = vec![0.0f32; BLOCK];
        plain.process_add_side(&x, &mut out, &mut side);
        assert!(side.iter().all(|&v| v == 0.25));
    }

    /// A one-mode bank whose side reads `|h| = 64` times its mid — what a mode
    /// whose strings move against each other carries (`DECISIONS.md` 548) —
    /// struck so that its state starts at `start`.
    fn side_heavy_bank(sigma: f32, start: f32) -> ModalBank {
        let mut bank = ModalBank::with_capacity(1);
        bank.push_mode_complex(440.0, sigma, 1.0, 0.0);
        bank.set_mode_side(0, 64.0, 0.0);
        let mut x = vec![0.0f32; BLOCK];
        x[0] = start;
        let (mut out, mut side) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        bank.process_add_side(&x, &mut out, &mut side);
        bank
    }

    /// The cull drops a chunk that has fallen under the floor — and the floor
    /// is on what the chunk *contributes*, which for a bank that reads a side
    /// is the larger of its two read-outs (`DECISIONS.md` 590). A chunk whose
    /// mid has reached the floor while its side, `|h|` times larger, has not,
    /// is still sounding: dropping it then cuts the side off at `|h|` times the
    /// floor. So the side's last block before it stops must itself be at the
    /// floor, not 36 dB over it.
    #[test]
    fn a_chunk_is_not_culled_while_its_side_is_above_the_floor() {
        let mut bank = side_heavy_bank(30.0, 1.0e-3);
        let x = vec![0.0f32; BLOCK];
        let mut last_side_peak = 0.0f32;
        let mut stopped = false;
        for _ in 0..4000 {
            let (mut out, mut side) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
            bank.process_add_side(&x, &mut out, &mut side);
            let peak = side.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if peak == 0.0 {
                stopped = true;
                break;
            }
            last_side_peak = peak;
        }
        assert!(stopped, "the mode never reached the floor");
        assert!(
            last_side_peak < 2.0 * CULL_AMPLITUDE,
            "the side was cut off at {:.1} dB over the cull floor",
            20.0 * (last_side_peak / CULL_AMPLITUDE).log10()
        );
    }

    /// ... and while it runs for its side alone the bank's mid — its output,
    /// and `idle`, which is what decides whether a voice renders its strings —
    /// is to the bit a side-less bank's. That the side has outlived the mid
    /// is said separately, by `has_side_tail`, for as long as it has.
    #[test]
    fn the_mid_is_idle_when_a_side_less_banks_is_and_the_side_says_it_has_a_tail() {
        let mut with_side = side_heavy_bank(30.0, 1.0e-3);
        let mut plain = ModalBank::with_capacity(1);
        plain.push_mode_complex(440.0, 30.0, 1.0, 0.0);
        let mut x = vec![0.0f32; BLOCK];
        x[0] = 1.0e-3;
        let mut out = vec![0.0f32; BLOCK];
        plain.process_add(&x, &mut out);
        x[0] = 0.0;
        let (mut tail_blocks, mut ended) = (0, false);
        for block in 0..4000 {
            let (mut out, mut side, mut want) = (
                vec![0.0f32; BLOCK],
                vec![0.0f32; BLOCK],
                vec![0.0f32; BLOCK],
            );
            with_side.process_add_side(&x, &mut out, &mut side);
            plain.process_add(&x, &mut want);
            assert_eq!(out, want, "block {block}: the side moved the mid");
            assert_eq!(with_side.is_idle(), plain.is_idle(), "block {block}");
            let sounding = side.iter().any(|&v| v != 0.0);
            assert_eq!(
                with_side.has_side_tail(),
                plain.is_idle() && sounding,
                "block {block}"
            );
            if with_side.has_side_tail() {
                tail_blocks += 1;
            }
            if plain.is_idle() && !sounding {
                ended = true;
                break;
            }
        }
        assert!(ended, "the side never reached the floor");
        // `|h| = 64` is 36 dB, and at 30/s that is 0.14 s — 52 blocks — of
        // side past the mid.
        assert!(
            (45..60).contains(&tail_blocks),
            "the side outlived the mid by {tail_blocks} blocks"
        );
    }

    /// Two copies of a bank of two chunks — a side-heavy mode in the first,
    /// `|h|` = `side` (none in `plain`), and a fast one in the second — with
    /// their states set directly.
    fn two_chunk_banks(side: f32, s0: f32, s8: f32) -> (ModalBank, ModalBank) {
        let build = |h: f32| {
            let mut bank = ModalBank::with_capacity(2 * LANES);
            for k in 0..2 * LANES {
                let sigma = if k == LANES { 3000.0 } else { 30.0 };
                bank.push_mode_complex(440.0 + 37.0 * k as f32, sigma, 1.0, 0.0);
            }
            if h != 0.0 {
                bank.set_mode_side(0, h, 0.0);
            }
            bank.re[0] = s0;
            bank.re[LANES] = s8;
            bank
        };
        (build(side), build(0.0))
    }

    /// Runs both banks one block on `x`, the field's reading its side, and
    /// asserts their mids agree to the bit.
    fn both(fielded: &mut ModalBank, plain: &mut ModalBank, x: &[f32], what: &str) -> Vec<f32> {
        let (mut out, mut side, mut want) = (
            vec![0.0f32; BLOCK],
            vec![0.0f32; BLOCK],
            vec![0.0f32; BLOCK],
        );
        fielded.process_add_side(x, &mut out, &mut side);
        plain.process_add(x, &mut want);
        assert_eq!(out, want, "{what}: the side moved the mid");
        assert_eq!(fielded.is_idle(), plain.is_idle(), "{what}: idle");
        side
    }

    /// A bank can go idle in a block that drives it — the bus's last weak
    /// block — and is then not run again: its residue is frozen under the
    /// idle floor, where no cull ever looks at it. The side of that residue
    /// can still be `|h|` times over the cull floor; it is a tail too, and is
    /// rendered to the floor (`DECISIONS.md` 590) — and a later drive finds
    /// the mid's frozen residue exactly where the bank without a side left it.
    #[test]
    fn a_bank_that_goes_idle_while_driven_keeps_its_sides_tail() {
        let s0 = 5.0e-9;
        assert!(
            s0 * s0 < IDLE_ENERGY,
            "the residue must be under the idle floor"
        );
        assert!(
            256.0 * s0 > 2.0 * CULL_AMPLITUDE,
            "and its side over the cull floor"
        );
        let (mut fielded, mut plain) = two_chunk_banks(256.0, s0, 0.0);
        let faint = vec![1.0e-15f32; BLOCK];
        both(&mut fielded, &mut plain, &faint, "the driven block");
        assert!(plain.is_idle());
        assert!(
            fielded.has_side_tail(),
            "the side's tail was dropped with the mid's idle"
        );
        let mut tail_blocks = 0;
        while fielded.has_side_tail() {
            let mut side = vec![0.0f32; BLOCK];
            fielded.process_side_tail(&mut side);
            if side.iter().all(|&v| v == 0.0) {
                // The block in which the side is found under the floor.
                assert!(!fielded.has_side_tail(), "a tail block rendered nothing");
                break;
            }
            tail_blocks += 1;
            assert!(tail_blocks < 2000, "the tail never ended");
        }
        // `256 s0` is 6.8 dB over the floor, and at 30/s (261 dB/s) that is
        // 26 ms: ten blocks.
        assert!(
            (8..=11).contains(&tail_blocks),
            "the tail lasted {tail_blocks} blocks"
        );
        for block in 0..4 {
            let side = both(
                &mut fielded,
                &mut plain,
                &faint,
                &format!("re-driven block {block}"),
            );
            let side_peak = side.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            assert!(
                side_peak < 1.0e-9,
                "re-driven block {block}: spent side tail replayed at peak {side_peak:e}"
            );
            assert!(
                !fielded.has_side_tail(),
                "re-driven block {block}: faint drive re-armed spent side tail"
            );
        }
        // An intervening mid-only `process_add` block must not revive the spent
        // side tail when stereo rendering resumes...
        let mut mid_only = vec![0.0f32; BLOCK];
        let mut plain_mid = vec![0.0f32; BLOCK];
        fielded.process_add(&faint, &mut mid_only);
        plain.process_add(&faint, &mut plain_mid);
        assert_eq!(mid_only, plain_mid);
        let resumed = both(&mut fielded, &mut plain, &faint, "resumed stereo block");
        let resumed_peak = resumed.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(
            resumed_peak < 1.0e-9 && !fielded.has_side_tail(),
            "intervening process_add revived spent side tail: peak={resumed_peak:e}"
        );

        // ...and a genuine impulse delivered during a mid-only `process_add`
        // block must still excite the decoupled side state so resuming stereo
        // renders the same side as a continuous stereo path.
        let mut impulse = vec![0.0f32; BLOCK];
        impulse[0] = 1.0e-3;
        let (mut ref_fielded, mut ref_plain) = two_chunk_banks(256.0, s0, 0.0);
        both(&mut ref_fielded, &mut ref_plain, &faint, "ref initial");
        while ref_fielded.has_side_tail() {
            let mut s = vec![0.0f32; BLOCK];
            ref_fielded.process_side_tail(&mut s);
        }
        for _ in 0..6 {
            both(&mut ref_fielded, &mut ref_plain, &faint, "ref settle");
        }
        // Apply impulse via mid-only `process_add` on `fielded`, vs stereo on `ref_fielded`.
        mid_only.fill(0.0);
        plain_mid.fill(0.0);
        fielded.process_add(&impulse, &mut mid_only);
        plain.process_add(&impulse, &mut plain_mid);
        assert_eq!(mid_only, plain_mid);
        both(&mut ref_fielded, &mut ref_plain, &impulse, "ref impulse");
        // Next block in stereo on both must agree tightly.
        let silent = vec![0.0f32; BLOCK];
        let side_after_mid = both(&mut fielded, &mut plain, &silent, "resumed after impulse");
        let side_ref = both(&mut ref_fielded, &mut ref_plain, &silent, "ref after impulse");
        let ref_peak = side_ref.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let err = side_after_mid
            .iter()
            .zip(&side_ref)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(ref_peak > 0.1, "expected strong stereo impulse response: {ref_peak:e}");
        assert!(
            err < 1.0e-6,
            "mid-only impulse lost decoupled side excitation: err={err:e} vs peak={ref_peak:e}"
        );
    }

    /// A faint drive arriving mid-tail must continue the side's decayed phase
    /// and amplitude smoothly rather than snapping back to the frozen mid
    /// residue, while keeping the mid output bit-exact with a side-less bank.
    #[test]
    fn a_drive_arriving_mid_tail_continues_side_without_phase_snap() {
        let s0 = 5.0e-9;
        let (mut fielded, mut plain) = two_chunk_banks(256.0, s0, 0.0);
        // Uninterrupted reference bank starting from the exact same state.
        let (mut ref_fielded, _) = two_chunk_banks(256.0, s0, 0.0);

        let faint = vec![1.0e-15f32; BLOCK];
        let mut ref_mid = vec![0.0f32; BLOCK];
        let mut ref_side = vec![0.0f32; BLOCK];
        both(&mut fielded, &mut plain, &faint, "initial driven block");
        ref_fielded.process_add_side(&faint, &mut ref_mid, &mut ref_side);
        assert!(fielded.has_side_tail() && ref_fielded.has_side_tail());

        // Advance both 4 tail blocks into the decay.
        for _ in 0..4 {
            let mut s1 = vec![0.0f32; BLOCK];
            let mut s2 = vec![0.0f32; BLOCK];
            fielded.process_side_tail(&mut s1);
            ref_fielded.process_side_tail(&mut s2);
            assert_eq!(s1, s2);
        }
        assert!(fielded.has_side_tail());

        // Now deliver a faint drive to `fielded` while `ref_fielded` continues
        // its free tail. The side must match the uninterrupted tail closely
        // (no backward jump in amplitude or phase to the initial `s0`), while
        // mid still matches `plain` bit-for-bit.
        let driven_side = both(&mut fielded, &mut plain, &faint, "mid-tail faint drive");
        let mut free_side = vec![0.0f32; BLOCK];
        ref_fielded.process_side_tail(&mut free_side);

        let free_peak = free_side.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let max_err = driven_side
            .iter()
            .zip(&free_side)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(free_peak > CULL_AMPLITUDE, "reference tail already ended");
        assert!(
            max_err < 1.0e-9,
            "mid-tail drive snapped side state: max_err={max_err:e}, free_peak={free_peak:e}"
        );
        // Remaining tail finishes cleanly and does not replay afterwards.
        while fielded.has_side_tail() {
            let mut s = vec![0.0f32; BLOCK];
            fielded.process_side_tail(&mut s);
        }
        let after = both(&mut fielded, &mut plain, &faint, "post-tail faint drive");
        let after_peak = after.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(
            after_peak < 1.0e-9 && !fielded.has_side_tail(),
            "post-tail faint drive replayed side: peak={after_peak:e}"
        );
    }

    /// The tail moves only what is running for the side: another chunk's
    /// frozen residue, under the floor but not zero, stays where the bank
    /// without a side froze it, so a weak blow afterwards lands on the same
    /// state in both.
    #[test]
    fn the_sides_tail_leaves_every_other_chunk_frozen() {
        // Chunk 0's mid under the cull floor and its side 32 times over it;
        // chunk 1 just over it and decaying 3000/s, which one block takes
        // under the idle floor without zeroing it.
        let (mut fielded, mut plain) = two_chunk_banks(64.0, 0.5 * CULL_AMPLITUDE, 2.0e-6);
        let silent = vec![0.0f32; BLOCK];
        both(&mut fielded, &mut plain, &silent, "the last live block");
        assert!(plain.is_idle(), "the plain bank did not go idle");
        assert!(
            plain.re[LANES] != 0.0 || plain.im[LANES] != 0.0,
            "chunk 1 left nothing"
        );
        assert!(fielded.has_side_tail());
        while fielded.has_side_tail() {
            let mut side = vec![0.0f32; BLOCK];
            fielded.process_side_tail(&mut side);
        }
        assert_eq!(fielded.re[LANES..2 * LANES], plain.re[LANES..2 * LANES]);
        assert_eq!(fielded.im[LANES..2 * LANES], plain.im[LANES..2 * LANES]);
        let mut blow = vec![0.0f32; BLOCK];
        blow[0] = 1.0e-9;
        both(&mut fielded, &mut plain, &blow, "the blow");
        both(&mut fielded, &mut plain, &silent, "after the blow");
    }

    /// Taking the last side weight away ends every side-only run: the state
    /// goes back to the side-less bank's, and a later drive cannot bring the
    /// tail into the mid.
    #[test]
    fn clearing_the_side_weights_puts_the_mids_rest_back() {
        let (mut fielded, mut plain) = two_chunk_banks(64.0, 0.5 * CULL_AMPLITUDE, 0.0);
        let silent = vec![0.0f32; BLOCK];
        both(&mut fielded, &mut plain, &silent, "the cull");
        assert_eq!(fielded.side_only_chunks(), 1);
        fielded.set_mode_side(0, 0.0, 0.0);
        assert!(!fielded.has_side() && !fielded.has_side_tail());
        let mut x = vec![0.0f32; BLOCK];
        x[0] = 1.0e-9;
        let (mut out, mut want) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        fielded.process_add(&x, &mut out);
        plain.process_add(&x, &mut want);
        assert_eq!(out, want, "the tail reached the mid");
    }

    /// ... and once that tail has been rendered to the floor, the frozen
    /// residue the chunk holds again is the mid's, whose side has been heard:
    /// the next silent block culls it as the side-less bank's cull does, and
    /// does not play the tail a second time.
    #[test]
    fn a_spent_tail_does_not_play_again() {
        let (mut fielded, mut plain) = two_chunk_banks(256.0, 5.0e-9, 0.0);
        let faint = vec![1.0e-15f32; BLOCK];
        both(&mut fielded, &mut plain, &faint, "the driven block");
        assert!(fielded.has_side_tail());
        while fielded.has_side_tail() {
            let mut side = vec![0.0f32; BLOCK];
            fielded.process_side_tail(&mut side);
        }
        let silent = vec![0.0f32; BLOCK];
        for block in 0..3 {
            let side = both(
                &mut fielded,
                &mut plain,
                &silent,
                &format!("silent block {block}"),
            );
            assert!(
                side.iter().all(|&v| v == 0.0),
                "silent block {block}: the spent tail played again"
            );
            assert!(!fielded.has_side_tail());
        }
        assert!(
            plain.re[0] == 0.0 && plain.im[0] == 0.0,
            "the residue was not culled"
        );
    }

    /// Stepping chunks in pairs changes nothing but the time it takes. A random
    /// bank is run beside one bank per chunk, which never has a pair to make:
    /// the states and the poles agree to the bit, `out` and `side` to rounding.
    /// Beside it runs the same bank without side weights, whose pairs differ
    /// whenever a chunk of the first is decoupled: its `out` agrees to the bit.
    #[test]
    fn paired_chunks_are_the_chunks_run_one_by_one() {
        let mut seed = 1u32;
        let mut rnd = move |lo: f32, hi: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            lo + (hi - lo) * (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let (mut decoupled, mut tails, mut ramps, mut culls) = (0, 0, 0, 0);
        for case in 0..60 {
            // Every length from one mode to six chunks, every other bank with a side.
            let modes = 1 + (case * 7) % (6 * LANES);
            let sided = case % 2 == 0;
            let mut bank = ModalBank::with_capacity(modes);
            let mut plain = ModalBank::with_capacity(modes);
            let mut alone: Vec<ModalBank> = (0..modes.div_ceil(LANES))
                .map(|_| ModalBank::with_capacity(LANES))
                .collect();
            for k in 0..modes {
                let (f, sigma) = (rnd(50.0, 15_000.0), rnd(0.5, 30.0));
                // Whole chunks of slow and of fast modes, so that some are
                // culled long before their neighbours.
                let sigma = sigma * [1.0, 40.0, 8.0][(k / LANES + case) % 3];
                let (g_re, g_im) = (rnd(-1.0, 1.0), rnd(-1.0, 1.0));
                let (h_re, h_im) = (rnd(-60.0, 60.0), rnd(-60.0, 60.0));
                plain.push_mode_complex(f, sigma, g_re, g_im);
                for (bank, k) in [(&mut bank, k), (&mut alone[k / LANES], k % LANES)] {
                    bank.push_mode_complex(f, sigma, g_re, g_im);
                    if sided {
                        bank.set_mode_side(k, h_re, h_im);
                    }
                }
            }
            for block in 0..150 {
                // Blows a few blocks long, silence, and drives too faint to be
                // heard, which are what decouples a side from its mid.
                let level = match block % 50 {
                    0..=2 => 1.0e-3,
                    b if b % 16 == 15 => 1.0e-15,
                    _ => 0.0,
                };
                let x: Vec<f32> = (0..BLOCK).map(|_| level * rnd(-1.0, 1.0)).collect();
                if block % 11 == 4 {
                    // A damper on part of the bank, or off it.
                    let extra = [0.0, 60.0, 300.0][(block / 11) % 3];
                    let to = rnd(0.0, modes as f32) as usize + 1;
                    bank.set_damping_scale(0..to, extra);
                    plain.set_damping_scale(0..to, extra);
                    for (c, one) in alone.iter_mut().enumerate() {
                        one.set_damping_scale(0..to.saturating_sub(c * LANES), extra);
                    }
                    ramps += usize::from(bank.ramping);
                }
                let zero = || vec![0.0f32; BLOCK];
                let (mut out, mut side, mut out_plain) = (zero(), zero(), zero());
                let (mut out_alone, mut side_alone) = (zero(), zero());
                bank.process_add_side(&x, &mut out, &mut side);
                plain.process_add(&x, &mut out_plain);
                for one in &mut alone {
                    one.process_add_side(&x, &mut out_alone, &mut side_alone);
                }

                let what = format!("{modes} modes, side {sided}, block {block}");
                for y in [&out, &side, &out_alone, &side_alone] {
                    assert!(y.iter().all(|v| v.is_finite()), "{what}");
                }
                assert_eq!(out, out_plain, "{what}");
                assert_eq!(bank.is_idle(), plain.is_idle(), "{what}");
                assert_eq!(bank.is_idle(), bank.energy() < IDLE_ENERGY, "{what}");
                let mut sum_h = 0.0f32;
                for (c, one) in alone.iter().enumerate() {
                    let r = c * LANES..(c + 1) * LANES;
                    assert_eq!(bank.re[r.clone()], one.re, "{what}, chunk {c}");
                    assert_eq!(bank.im[r.clone()], one.im, "{what}, chunk {c}");
                    assert_eq!(bank.a_re[r.clone()], one.a_re, "{what}, chunk {c}");
                    assert_eq!(bank.a_im[r.clone()], one.a_im, "{what}, chunk {c}");
                    culls += usize::from(one.energy() == 0.0);
                    sum_h += one.floor_weight.iter().map(|w| w.sqrt()).sum::<f32>();
                }
                decoupled += bank
                    .side_state
                    .iter()
                    .filter(|&&s| s == SideState::Decoupled)
                    .count();
                tails += bank.side_only_chunks();
                // Rounding, of a sum over the modes; and a bank alone may end
                // its side a block off the whole one's, at the cull floor.
                let peak = |y: &[f32]| y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let off = |a: &[f32], b: &[f32]| {
                    a.iter()
                        .zip(b)
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
                };
                let (mid_off, side_off) = (off(&out, &out_alone), off(&side, &side_alone));
                assert!(
                    mid_off <= 1.0e-6 * peak(&out) + 1.0e-6 * CULL_AMPLITUDE,
                    "{what}: out off by {mid_off:e} of {:e}",
                    peak(&out)
                );
                assert!(
                    side_off <= 1.0e-6 * peak(&side) + 1.0e-6 * sum_h * CULL_AMPLITUDE,
                    "{what}: side off by {side_off:e} of {:e}",
                    peak(&side)
                );
            }
        }
        assert!(
            decoupled > 0 && tails > 0 && ramps > 0 && culls > 0,
            "never reached: {decoupled} decoupled, {tails} tails, {ramps} ramps, {culls} culls"
        );
    }
}
