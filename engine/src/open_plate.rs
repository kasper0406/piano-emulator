//! Clean-room 42.7 ms open spruce soundboard + open-lid stereo radiator (`open_plate_v1`).
//!
//! Replaces the boxy 8-line prime FDN (`3.1–14.2 ms` delays, modal overlap `M << 1`)
//! and sparse 6-tap early-reflection comb filter with a zero-latency, zero-allocation
//! uniform-partitioned FFT stereo soundboard radiator:
//!
//! ```text
//! M = h * x,       S = d * x + h * s,       L = M + S,       R = M - S
//! ```
//!
//! where `x` is the pan-law mid bus and `s` is the mic-pair / pan-law difference bus.
//! Because `(L + R) / 2 = h * x` identically, the mono fold-down remains strictly
//! invariant to `[voicing.mics]` across the linear operating range.
//!
//! The 2048-sample (`42.7 ms` at `48 kHz`) kernels `(h, d)` are synthesized
//! deterministically at preset load from a clean-room physical model:
//! 1. Simply supported orthotropic spruce plate modes (`65–1650 Hz`, `Lx = 1.42 m`,
//!    `Ly = 1.12 m`) summed across 8 radiating plate patches + open-lid mirror
//!    aperture to two close mic capsules.
//! 2. Multi-band exponentially decaying rib-bay diffuse spruce tail (`T60_lf / mid / hf`)
//!    tapered smoothly to exact zero over the final `10 ms` (`42.7 ms` hard horizon —
//!    strictly instrument body + lid, never late room reverb).
//! 3. Causal spectral flattening of `h` + exact 2nd-order Linkwitz-Riley matched-phase
//!    crossover (`HP2 - LP2` vs `HP2`) and Niemitalo 4+4 real-pole allpass 90-degree
//!    phase splitter so both ears `|H + D|` and `|H - D|` stay smooth (`p95 - p5 <= 3 dB`),
//!    L/R balanced, comb-free (`max|autocorr| < 0.01`), and naturally decorrelated above
//!    `stereo_corner_hz` while staying mono-coherent in the bass. Below `SIDE_SPLIT_HZ` the
//!    quadrature side alternates in sign (`side_gain`), so that neither ear leads.
//! 4. Exact unity broadband RMS normalization: `||h||_2^2 + ||d||_2^2 == 1.0`.

use crate::preset::{MicVoicing, OpenPlateVoicing};
use crate::types::{BLOCK, SAMPLE_RATE};
use std::f64::consts::{PI, TAU};

/// Length of the open-plate impulse responses in samples (`42.7 ms` at `48 kHz`).
pub const OPEN_PLATE_LEN: usize = 2048;

/// Number of `BLOCK`-sized uniform partitions (`2048 / 128 = 16`).
const PARTITIONS: usize = OPEN_PLATE_LEN / BLOCK;

/// Overlap-add FFT length (`2 * BLOCK = 256`).
const FFT_N: usize = BLOCK * 2;

/// Padded unique-bin count (`FFT_N / 2 + 1 = 129`, rounded up to a multiple of 8)
/// for branchless SIMD auto-vectorization of split real/imaginary (`SoA`) MACs.
const BINS_PAD: usize = 136;

/// Half-length complex FFT size used by the packed real FFT (`FFT_N / 2 = 128`).
const HALF_N: usize = FFT_N / 2;

/// Construction-time FFT length for causal spectral conditioning of the 2048-sample kernels.
const DESIGN_FFT: usize = 8192;

/// Validated parameter rails for `[soundboard.open_plate]` (re-exported from
/// the shared wire schema crate).
pub use piano_emulator_schema::{
    OPEN_PLATE_AIR_DB, OPEN_PLATE_AIR_HZ, OPEN_PLATE_LID_MIX, OPEN_PLATE_MIX,
    OPEN_PLATE_PRESENCE_HZ, OPEN_PLATE_STEREO_CORNER_HZ, OPEN_PLATE_STEREO_WIDTH,
    OPEN_PLATE_T60_HF, OPEN_PLATE_T60_LF, OPEN_PLATE_T60_MID, OPEN_PLATE_TRIM_DB,
    OPEN_PLATE_UPRIGHT_CABINET,
};

/// Peak floor below which a block is considered silent for the idle fast-path.
const QUIET_THRESHOLD: f32 = 1.0e-20;

/// Fixed deterministic seed for clean-room grand plate modal phases and rib-bay tail.
const PLATE_SEED: u64 = 0x5049_414E_4F50_4C54;

/// Fixed deterministic seed for clean-room upright plate modal phases and diffuse body.
const UPRIGHT_PLATE_SEED: u64 = 0x5550_5249_4748_5433;

/// Zero-allocation radix-2 256-point real FFT implemented via a packed 128-point complex FFT.
#[derive(Clone)]
struct RealFft256 {
    /// Bit-reversal permutation table for length `HALF_N = 128`.
    bitrev: [usize; HALF_N],
    /// Complex FFT twiddles `exp(-j * 2pi * k / HALF_N)` for `k = 0..HALF_N/2`.
    tw_re: [f32; HALF_N / 2],
    tw_im: [f32; HALF_N / 2],
    /// Real-FFT unpack twiddles `exp(-j * 2pi * k / FFT_N)` for `k = 0..HALF_N`.
    rtw_re: [f32; HALF_N],
    rtw_im: [f32; HALF_N],
    /// Scratch complex buffers (allocated once inside struct, zero runtime alloc).
    buf_re: [f32; HALF_N],
    buf_im: [f32; HALF_N],
}

impl RealFft256 {
    fn new() -> Self {
        let mut bitrev = [0usize; HALF_N];
        let bits = HALF_N.trailing_zeros();
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }
        let mut tw_re = [0.0f32; HALF_N / 2];
        let mut tw_im = [0.0f32; HALF_N / 2];
        for k in 0..HALF_N / 2 {
            let ang = -TAU * k as f64 / HALF_N as f64;
            tw_re[k] = ang.cos() as f32;
            tw_im[k] = ang.sin() as f32;
        }
        let mut rtw_re = [0.0f32; HALF_N];
        let mut rtw_im = [0.0f32; HALF_N];
        for k in 0..HALF_N {
            let ang = -TAU * k as f64 / FFT_N as f64;
            rtw_re[k] = ang.cos() as f32;
            rtw_im[k] = ang.sin() as f32;
        }
        RealFft256 {
            bitrev,
            tw_re,
            tw_im,
            rtw_re,
            rtw_im,
            buf_re: [0.0; HALF_N],
            buf_im: [0.0; HALF_N],
        }
    }

    /// In-place 128-point complex radix-2 FFT (`inverse = false`: forward, `true`: unscaled inverse).
    fn cfft128(&mut self, inverse: bool) {
        for i in 0..HALF_N {
            let j = self.bitrev[i];
            if i < j {
                self.buf_re.swap(i, j);
                self.buf_im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        let mut half = 1usize;
        while half < HALF_N {
            let step = half << 1;
            let tw_stride = HALF_N / step;
            let mut base = 0;
            while base < HALF_N {
                for j in 0..half {
                    let tw_idx = j * tw_stride;
                    let wr = self.tw_re[tw_idx];
                    let wi = sign * self.tw_im[tw_idx];
                    let i0 = base + j;
                    let i1 = i0 + half;
                    let xr = self.buf_re[i1];
                    let xi = self.buf_im[i1];
                    let tr = wr * xr - wi * xi;
                    let ti = wr * xi + wi * xr;
                    let ur = self.buf_re[i0];
                    let ui = self.buf_im[i0];
                    self.buf_re[i0] = ur + tr;
                    self.buf_im[i0] = ui + ti;
                    self.buf_re[i1] = ur - tr;
                    self.buf_im[i1] = ui - ti;
                }
                base += step;
            }
            half = step;
        }
    }

    /// Forward 256-point real FFT: `input[0..256]` -> split SoA `re[0..129], im[0..129]`.
    fn forward_soa(
        &mut self,
        input: &[f32; FFT_N],
        spec_re: &mut [f32; BINS_PAD],
        spec_im: &mut [f32; BINS_PAD],
    ) {
        for k in 0..HALF_N {
            self.buf_re[k] = input[2 * k];
            self.buf_im[k] = input[2 * k + 1];
        }
        self.cfft128(false);

        let z0r = self.buf_re[0];
        let z0i = self.buf_im[0];
        spec_re[0] = z0r + z0i;
        spec_im[0] = 0.0;
        spec_re[HALF_N] = z0r - z0i;
        spec_im[HALF_N] = 0.0;

        for k in 1..HALF_N / 2 {
            let nk = HALF_N - k;
            let ar = self.buf_re[k];
            let ai = self.buf_im[k];
            let br = self.buf_re[nk];
            let bi = self.buf_im[nk];

            let er = 0.5 * (ar + br);
            let ei = 0.5 * (ai - bi);
            let or_ = 0.5 * (ai + bi);
            let oi = 0.5 * (br - ar);

            let wr = self.rtw_re[k];
            let wi = self.rtw_im[k];
            let tr = wr * or_ - wi * oi;
            let ti = wr * oi + wi * or_;

            spec_re[k] = er + tr;
            spec_im[k] = ei + ti;
            spec_re[nk] = er - tr;
            spec_im[nk] = -(ei - ti);
        }

        let q = HALF_N / 2;
        spec_re[q] = self.buf_re[q];
        spec_im[q] = -self.buf_im[q];
    }

    /// Inverse 256-point real FFT: split SoA `spec_re, spec_im` -> `output[0..256]` (normalized by `1 / 256`).
    fn inverse_soa(
        &mut self,
        spec_re: &[f32; BINS_PAD],
        spec_im: &[f32; BINS_PAD],
        output: &mut [f32; FFT_N],
    ) {
        let dc = spec_re[0];
        let nyq = spec_re[HALF_N];
        self.buf_re[0] = 0.5 * (dc + nyq);
        self.buf_im[0] = 0.5 * (dc - nyq);

        for k in 1..HALF_N / 2 {
            let nk = HALF_N - k;
            let xr = spec_re[k];
            let xi = spec_im[k];
            let yr = spec_re[nk];
            let yi = spec_im[nk];

            let er = 0.5 * (xr + yr);
            let ei = 0.5 * (xi - yi);
            let dr = 0.5 * (xr - yr);
            let di = 0.5 * (xi + yi);

            let wr = self.rtw_re[k];
            let wi = -self.rtw_im[k];
            let or_ = wr * dr - wi * di;
            let oi = wr * di + wi * dr;

            self.buf_re[k] = er - oi;
            self.buf_im[k] = ei + or_;
            self.buf_re[nk] = er + oi;
            self.buf_im[nk] = or_ - ei;
        }

        let q = HALF_N / 2;
        self.buf_re[q] = spec_re[q];
        self.buf_im[q] = -spec_im[q];

        self.cfft128(true);
        let scale = 1.0 / HALF_N as f32;
        for k in 0..HALF_N {
            output[2 * k] = self.buf_re[k] * scale;
            output[2 * k + 1] = self.buf_im[k] * scale;
        }
    }
}

/// Zero-latency, zero-allocation 42.7 ms open spruce soundboard + lid radiator.
///
/// Any smooth contour voicing (`body_trim_db`, `presence_db`, `air_shelf_db`) is baked
/// into both kernels `(h, d)` during construction before the final smooth taper to
/// exact zero at sample [`OPEN_PLATE_LEN`], guaranteeing a hard 2048-sample tail horizon
/// and strict independence of `M = h * mid` from the `side` bus.
pub struct OpenPlateRadiator {
    fft: RealFft256,
    h_re: Box<[[f32; BINS_PAD]; PARTITIONS]>,
    h_im: Box<[[f32; BINS_PAD]; PARTITIONS]>,
    d_re: Box<[[f32; BINS_PAD]; PARTITIONS]>,
    d_im: Box<[[f32; BINS_PAD]; PARTITIONS]>,
    xm_re: Box<[[f32; BINS_PAD]; PARTITIONS]>,
    xm_im: Box<[[f32; BINS_PAD]; PARTITIONS]>,
    xs_re: Box<[[f32; BINS_PAD]; PARTITIONS]>,
    xs_im: Box<[[f32; BINS_PAD]; PARTITIONS]>,
    hist_pos: usize,
    ov_m: [f32; BLOCK],
    ov_s: [f32; BLOCK],
    fft_in: [f32; FFT_N],
    fft_out: [f32; FFT_N],
    acc_m_re: [f32; BINS_PAD],
    acc_m_im: [f32; BINS_PAD],
    acc_s_re: [f32; BINS_PAD],
    acc_s_im: [f32; BINS_PAD],
    quiet_blocks: usize,
    side_quiet_blocks: usize,
}

impl OpenPlateRadiator {
    pub fn new(voicing: &OpenPlateVoicing) -> Self {
        Self::with_mics(voicing, None)
    }

    /// Builds a radiator with optional virtual mic geometry for opt-in
    /// mic-position-dependent spectral coloration (`MicVoicing::position_coloration`).
    pub fn with_mics(voicing: &OpenPlateVoicing, mics: Option<&MicVoicing>) -> Self {
        let (h, d) = synthesize_kernels_with_mics(voicing, mics);
        Self::from_kernels(&h, &d)
    }

    /// Builds a radiator directly from explicit `(h, d)` kernels (used by `new` and tests).
    pub(crate) fn from_kernels(
        h: &[f32; OPEN_PLATE_LEN],
        d: &[f32; OPEN_PLATE_LEN],
    ) -> Self {
        let mut fft = RealFft256::new();
        let alloc_part = || -> Box<[[f32; BINS_PAD]; PARTITIONS]> {
            vec![[0.0f32; BINS_PAD]; PARTITIONS]
                .into_boxed_slice()
                .try_into()
                .expect("exact partition count")
        };
        let mut h_re = alloc_part();
        let mut h_im = alloc_part();
        let mut d_re = alloc_part();
        let mut d_im = alloc_part();
        let xm_re = alloc_part();
        let xm_im = alloc_part();
        let xs_re = alloc_part();
        let xs_im = alloc_part();

        let mut pad = [0.0f32; FFT_N];
        for p in 0..PARTITIONS {
            let start = p * BLOCK;
            pad[..BLOCK].copy_from_slice(&h[start..start + BLOCK]);
            pad[BLOCK..].fill(0.0);
            fft.forward_soa(&pad, &mut h_re[p], &mut h_im[p]);

            pad[..BLOCK].copy_from_slice(&d[start..start + BLOCK]);
            pad[BLOCK..].fill(0.0);
            fft.forward_soa(&pad, &mut d_re[p], &mut d_im[p]);
        }

        OpenPlateRadiator {
            fft,
            h_re,
            h_im,
            d_re,
            d_im,
            xm_re,
            xm_im,
            xs_re,
            xs_im,
            hist_pos: 0,
            ov_m: [0.0; BLOCK],
            ov_s: [0.0; BLOCK],
            fft_in: [0.0; FFT_N],
            fft_out: [0.0; FFT_N],
            acc_m_re: [0.0; BINS_PAD],
            acc_m_im: [0.0; BINS_PAD],
            acc_s_re: [0.0; BINS_PAD],
            acc_s_im: [0.0; BINS_PAD],
            quiet_blocks: PARTITIONS + 1,
            side_quiet_blocks: PARTITIONS + 1,
        }
    }

    pub fn clear(&mut self) {
        for p in 0..PARTITIONS {
            self.xm_re[p].fill(0.0);
            self.xm_im[p].fill(0.0);
            self.xs_re[p].fill(0.0);
            self.xs_im[p].fill(0.0);
        }
        self.hist_pos = 0;
        self.ov_m.fill(0.0);
        self.ov_s.fill(0.0);
        self.quiet_blocks = PARTITIONS + 1;
        self.side_quiet_blocks = PARTITIONS + 1;
    }

    /// Processes one `BLOCK` (`128` samples) with zero latency and zero heap allocations:
    /// `M = h * mid`, `S = d * mid + h * side`, `L = M + S`, `R = M - S`.
    pub fn process(
        &mut self,
        mid: &[f32; BLOCK],
        side: &[f32; BLOCK],
        out_l: &mut [f32; BLOCK],
        out_r: &mut [f32; BLOCK],
    ) {
        let mut mid_peak = 0.0f32;
        let mut side_peak = 0.0f32;
        for i in 0..BLOCK {
            mid_peak = mid_peak.max(mid[i].abs());
            side_peak = side_peak.max(side[i].abs());
        }
        let peak = mid_peak.max(side_peak);

        if peak < QUIET_THRESHOLD {
            if self.quiet_blocks > PARTITIONS {
                out_l.fill(0.0);
                out_r.fill(0.0);
                return;
            }
            self.quiet_blocks += 1;
        } else {
            self.quiet_blocks = 0;
        }

        // 1. Forward 256-point real FFT of `mid` (and of `side` only when non-silent).
        self.fft_in[..BLOCK].copy_from_slice(mid);
        self.fft_in[BLOCK..].fill(0.0);
        self.fft.forward_soa(
            &self.fft_in,
            &mut self.xm_re[self.hist_pos],
            &mut self.xm_im[self.hist_pos],
        );

        let side_active = if side_peak < QUIET_THRESHOLD {
            self.xs_re[self.hist_pos].fill(0.0);
            self.xs_im[self.hist_pos].fill(0.0);
            if self.side_quiet_blocks <= PARTITIONS {
                self.side_quiet_blocks += 1;
            }
            self.side_quiet_blocks <= PARTITIONS
        } else {
            self.side_quiet_blocks = 0;
            self.fft_in[..BLOCK].copy_from_slice(side);
            self.fft_in[BLOCK..].fill(0.0);
            self.fft.forward_soa(
                &self.fft_in,
                &mut self.xs_re[self.hist_pos],
                &mut self.xs_im[self.hist_pos],
            );
            true
        };

        // 2. Auto-vectorized SoA partitioned spectral MAC across all 16 partitions.
        self.acc_m_re.fill(0.0);
        self.acc_m_im.fill(0.0);
        self.acc_s_re.fill(0.0);
        self.acc_s_im.fill(0.0);
        let mut idx = self.hist_pos;
        if side_active {
            for p in 0..PARTITIONS {
                let xmr = &self.xm_re[idx];
                let xmi = &self.xm_im[idx];
                let xsr = &self.xs_re[idx];
                let xsi = &self.xs_im[idx];
                let hr = &self.h_re[p];
                let hi = &self.h_im[p];
                let dr = &self.d_re[p];
                let di = &self.d_im[p];
                for k in 0..BINS_PAD {
                    self.acc_m_re[k] += xmr[k] * hr[k] - xmi[k] * hi[k];
                    self.acc_m_im[k] += xmr[k] * hi[k] + xmi[k] * hr[k];
                    self.acc_s_re[k] +=
                        (xmr[k] * dr[k] - xmi[k] * di[k]) + (xsr[k] * hr[k] - xsi[k] * hi[k]);
                    self.acc_s_im[k] +=
                        (xmr[k] * di[k] + xmi[k] * dr[k]) + (xsr[k] * hi[k] + xsi[k] * hr[k]);
                }
                idx = if idx == 0 { PARTITIONS - 1 } else { idx - 1 };
            }
        } else {
            for p in 0..PARTITIONS {
                let xmr = &self.xm_re[idx];
                let xmi = &self.xm_im[idx];
                let hr = &self.h_re[p];
                let hi = &self.h_im[p];
                let dr = &self.d_re[p];
                let di = &self.d_im[p];
                for k in 0..BINS_PAD {
                    self.acc_m_re[k] += xmr[k] * hr[k] - xmi[k] * hi[k];
                    self.acc_m_im[k] += xmr[k] * hi[k] + xmi[k] * hr[k];
                    self.acc_s_re[k] += xmr[k] * dr[k] - xmi[k] * di[k];
                    self.acc_s_im[k] += xmr[k] * di[k] + xmi[k] * dr[k];
                }
                idx = if idx == 0 { PARTITIONS - 1 } else { idx - 1 };
            }
        }
        self.hist_pos = if self.hist_pos + 1 == PARTITIONS {
            0
        } else {
            self.hist_pos + 1
        };

        // 3. Inverse FFT for M = h * mid and overlap-add into `out_l` (temporarily storing M).
        self.fft
            .inverse_soa(&self.acc_m_re, &self.acc_m_im, &mut self.fft_out);
        for i in 0..BLOCK {
            out_l[i] = self.fft_out[i] + self.ov_m[i];
        }
        self.ov_m.copy_from_slice(&self.fft_out[BLOCK..]);

        // 4. Inverse FFT for S = d * mid + h * side, combine L = M + S, R = M - S.
        self.fft
            .inverse_soa(&self.acc_s_re, &self.acc_s_im, &mut self.fft_out);
        for i in 0..BLOCK {
            let m = out_l[i];
            let s = self.fft_out[i] + self.ov_s[i];
            out_l[i] = m + s;
            out_r[i] = m - s;
        }
        self.ov_s.copy_from_slice(&self.fft_out[BLOCK..]);
    }
}

// ---------------------------------------------------------------------------
// Clean-room deterministic kernel synthesis (runs once at preset load)
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    fn uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal draw via Box-Muller.
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform01().max(1.0e-15);
        let u2 = self.uniform01();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// General power-of-2 radix-2 `f64` complex FFT used only during preset-load kernel synthesis.
fn fft_f64_in_place(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut half = 1usize;
    while half < n {
        let step = half << 1;
        let base_ang = sign * TAU / step as f64;
        let (w_step_im, w_step_re) = base_ang.sin_cos();
        let mut base = 0;
        while base < n {
            let (mut wr, mut wi) = (1.0f64, 0.0f64);
            for j in 0..half {
                let i0 = base + j;
                let i1 = i0 + half;
                let xr = re[i1];
                let xi = im[i1];
                let tr = wr * xr - wi * xi;
                let ti = wr * xi + wi * xr;
                let ur = re[i0];
                let ui = im[i0];
                re[i0] = ur + tr;
                im[i0] = ui + ti;
                re[i1] = ur - tr;
                im[i1] = ui - ti;
                let next_wr = wr * w_step_re - wi * w_step_im;
                wi = wr * w_step_im + wi * w_step_re;
                wr = next_wr;
            }
            base += step;
        }
        half = step;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Construction-time `f64` biquad filter (direct form II transposed).
#[derive(Clone, Copy, Debug)]
struct DesignBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl DesignBiquad {
    fn butter_2nd(hz: f64, high: bool) -> Self {
        let w = (TAU * hz / f64::from(SAMPLE_RATE)).clamp(1.0e-6, PI - 1.0e-6);
        let (sin, cos) = w.sin_cos();
        let alpha = sin / std::f64::consts::SQRT_2;
        let a0 = 1.0 + alpha;
        let (b0, b1, b2) = if high {
            let g = 0.5 * (1.0 + cos);
            (g, -2.0 * g, g)
        } else {
            let g = 0.5 * (1.0 - cos);
            (g, 2.0 * g, g)
        };
        DesignBiquad {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn peaking(hz: f64, q: f64, gain_db: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w = (TAU * hz / f64::from(SAMPLE_RATE)).clamp(1.0e-6, 3.0);
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        DesignBiquad {
            b0: (1.0 + alpha * a) / a0,
            b1: -2.0 * cos / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha / a) / a0,
        }
    }

    /// 2nd-order RBJ low shelf (slope `1.0` = maximally flat Butterworth transition).
    fn low_shelf(hz: f64, gain_db: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w = (TAU * hz / f64::from(SAMPLE_RATE)).clamp(1.0e-6, 3.0);
        let (sin, cos) = w.sin_cos();
        let alpha = 0.5 * sin * std::f64::consts::SQRT_2;
        let sq_a = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cos + sq_a;
        DesignBiquad {
            b0: a * ((a + 1.0) - (a - 1.0) * cos + sq_a) / a0,
            b1: 2.0 * a * ((a - 1.0) - (a + 1.0) * cos) / a0,
            b2: a * ((a + 1.0) - (a - 1.0) * cos - sq_a) / a0,
            a1: -2.0 * ((a - 1.0) + (a + 1.0) * cos) / a0,
            a2: ((a + 1.0) + (a - 1.0) * cos - sq_a) / a0,
        }
    }

    /// 2nd-order RBJ high shelf (slope `1.0` = maximally flat Butterworth transition).
    fn high_shelf(hz: f64, gain_db: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w = (TAU * hz / f64::from(SAMPLE_RATE)).clamp(1.0e-6, 3.0);
        let (sin, cos) = w.sin_cos();
        let alpha = 0.5 * sin * std::f64::consts::SQRT_2;
        let sq_a = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos + sq_a;
        DesignBiquad {
            b0: a * ((a + 1.0) + (a - 1.0) * cos + sq_a) / a0,
            b1: -2.0 * a * ((a - 1.0) + (a + 1.0) * cos) / a0,
            b2: a * ((a + 1.0) + (a - 1.0) * cos - sq_a) / a0,
            a1: 2.0 * ((a - 1.0) - (a + 1.0) * cos) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cos - sq_a) / a0,
        }
    }

    /// Squared magnitude response `|H(e^{j 2pi hz / fs})|^2`.
    fn mag_sq_at(&self, hz: f64) -> f64 {
        let w = TAU * hz / f64::from(SAMPLE_RATE);
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let num_re = self.b0 + self.b1 * c1 + self.b2 * c2;
        let num_im = -(self.b1 * s1 + self.b2 * s2);
        let den_re = 1.0 + self.a1 * c1 + self.a2 * c2;
        let den_im = -(self.a1 * s1 + self.a2 * s2);
        (num_re * num_re + num_im * num_im) / (den_re * den_re + den_im * den_im).max(1.0e-30)
    }

    fn filter_vec(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; x.len()];
        let (mut s1, mut s2) = (0.0, 0.0);
        for (i, &inp) in x.iter().enumerate() {
            let y = self.b0 * inp + s1;
            s1 = self.b1 * inp - self.a1 * y + s2;
            s2 = self.b2 * inp - self.a2 * y;
            out[i] = y;
        }
        out
    }

    fn filter_in_place(&self, x: &mut [f64]) {
        let (mut s1, mut s2) = (0.0, 0.0);
        for v in x.iter_mut() {
            let inp = *v;
            let y = self.b0 * inp + s1;
            s1 = self.b1 * inp - self.a1 * y + s2;
            s2 = self.b2 * inp - self.a2 * y;
            *v = y;
        }
    }
}

/// Piano-band probe frequencies (Hz) and power weights shared between
/// `ColorationTransfer` level matching and `variation.rs` Section 7 headroom calibration.
pub(crate) const COLORATION_PROBE_HZ: [f64; 8] = [
    80.0, 160.0, 315.0, 630.0, 1_250.0, 2_500.0, 5_000.0, 10_000.0,
];
pub(crate) const COLORATION_PROBE_W: [f64; 8] =
    [0.06, 0.14, 0.22, 0.21, 0.17, 0.12, 0.06, 0.02];

/// Analytic transfer `g * C(f)` of the opt-in upright cabinet and mic-position
/// coloration biquads (shared between kernel synthesis, `variation.rs` Section 7
/// headroom calibration, and smoothness/transfer unit tests).
#[derive(Clone, Debug)]
pub(crate) struct ColorationTransfer {
    sections: Vec<DesignBiquad>,
    /// Broadband normalization gain `g` (bounded to `+-1 dB` around unity).
    pub(crate) norm_gain: f64,
}

impl ColorationTransfer {
    /// Builds the opt-in cabinet + mic coloration transfer, returning `None`
    /// when both are inactive/neutral so legacy presets stay bit-identical.
    pub(crate) fn from_voicing(
        voicing: &OpenPlateVoicing,
        mics: Option<&MicVoicing>,
    ) -> Option<Self> {
        let mut sections = Vec::with_capacity(7);

        // 1. Upright cabinet enclosure coloration (scaled by `min(1, plate_mix)`
        //    so `plate_mix == 0` stays strictly dry). Uses exact `> 0.0` to match
        //    Step 2b's upright-body activation with no threshold gap.
        let c = f64::from(voicing.upright_cabinet);
        let b = c * f64::from(voicing.plate_mix).min(1.0);
        if b > 0.0 {
            sections.push(DesignBiquad::low_shelf(85.0, -2.0 * b));
            sections.push(DesignBiquad::peaking(300.0, 0.72, 2.6 * b));
            sections.push(DesignBiquad::peaking(960.0, 0.80, 1.6 * b));
            sections.push(DesignBiquad::high_shelf(5_200.0, -2.0 * b));
        }

        // 2. Opt-in mic-position-dependent spectral coloration.
        if let Some(m) = mics {
            let p = f64::from(m.position_coloration);
            if p > 0.0 {
                // Promote reference literals from `f32` so the nominal pose
                // (`height_m = 0.24`, `spacing_m = 0.36`, `span_m = 1.45`)
                // evaluates to exact zero.
                let ref_h = f64::from(0.24_f32);
                let ref_ratio = f64::from(0.36_f32) / (2.0 * f64::from(1.45_f32));
                let x = ((ref_h / f64::from(m.height_m)).ln() / 3.0_f64.ln()).clamp(-1.0, 1.0);
                let norm_sp = f64::from(m.spacing_m) / (2.0 * f64::from(m.span_m));
                let y = (norm_sp / ref_ratio - 1.0).clamp(-1.0, 1.0);
                let l = f64::from(voicing.lid_mix) / 0.8;

                let g_prox = p * (1.25 * x + 0.35 * y);
                let g_pres = p * ((1.05 + 0.30 * l + 0.15 * c) * x - 0.20 * y);
                let g_air = p * ((2.15 + 0.45 * l - 0.30 * c) * x - 0.75 * y);

                if g_prox != 0.0 {
                    sections.push(DesignBiquad::peaking(240.0, 0.70, g_prox));
                }
                if g_pres != 0.0 {
                    sections.push(DesignBiquad::peaking(1_900.0, 0.75, g_pres));
                }
                if g_air != 0.0 {
                    sections.push(DesignBiquad::high_shelf(6_200.0, g_air));
                }
            }
        }

        if sections.is_empty() {
            return None;
        }

        // Piano-band-weighted power mean of |C(f)|^2 across 80 Hz..10 kHz so
        // cabinet shading and close/overhead mic tilt stay loudness-matched
        // within ±1 dB of the base preset without HF shelf cuts over-boosting
        // the midrange.
        let eval_c_sq = |hz: f64| -> f64 {
            let mut p = 1.0_f64;
            for sec in &sections {
                p *= sec.mag_sq_at(hz);
            }
            p
        };
        let mut mean_p = 0.0_f64;
        for (&hz, &w) in COLORATION_PROBE_HZ.iter().zip(&COLORATION_PROBE_W) {
            mean_p += w * eval_c_sq(hz);
        }
        let mean_db = 10.0 * mean_p.max(1.0e-30).log10();
        let norm_gain = 10.0_f64.powf(-mean_db.clamp(-2.0, 2.0) / 20.0);

        Some(ColorationTransfer {
            sections,
            norm_gain,
        })
    }

    /// Squared magnitude `|g * C(hz)|^2`.
    pub(crate) fn mag_sq_at(&self, hz: f64) -> f64 {
        let mut p = self.norm_gain * self.norm_gain;
        for sec in &self.sections {
            p *= sec.mag_sq_at(hz);
        }
        p
    }

    fn apply_in_place(&self, h: &mut [f64], d: &mut [f64]) {
        for sec in &self.sections {
            sec.filter_in_place(h);
            sec.filter_in_place(d);
        }
        let g = self.norm_gain;
        for v in h.iter_mut() {
            *v *= g;
        }
        for v in d.iter_mut() {
            *v *= g;
        }
    }
}

/// Evaluates the full intended post-polish contour magnitude squared (legacy
/// contours times new `g * C(f)`) at `hz`, used by spectral-smoothness tests.
#[cfg(test)]
pub(crate) fn intended_contour_mag_sq_at(
    voicing: &OpenPlateVoicing,
    mics: Option<&MicVoicing>,
    hz: f64,
) -> f64 {
    let mut p = 1.0_f64;
    if voicing.body_trim_db.abs() >= 1.0e-4 {
        p *= DesignBiquad::peaking(160.0, 0.8, f64::from(voicing.body_trim_db)).mag_sq_at(hz);
    }
    if voicing.presence_db.abs() >= 1.0e-4 {
        p *= DesignBiquad::peaking(
            f64::from(voicing.presence_hz),
            0.75,
            f64::from(voicing.presence_db),
        )
        .mag_sq_at(hz);
    }
    if voicing.air_shelf_db.abs() >= 1.0e-4 {
        p *= DesignBiquad::high_shelf(
            f64::from(voicing.air_shelf_hz),
            f64::from(voicing.air_shelf_db),
        )
        .mag_sq_at(hz);
    }
    if let Some(color) = ColorationTransfer::from_voicing(voicing, mics) {
        p *= color.mag_sq_at(hz);
    }
    p
}

/// Bakes optional smooth L/R-identical contour voicing (legacy contours plus
/// opt-in upright cabinet and mic-position coloration) into `(h, d)` in `f64`,
/// followed by a single smooth 4 ms cosine tail taper inside [`OPEN_PLATE_LEN`],
/// so the radiator keeps a strict 2048-sample hard tail horizon with zero
/// runtime IIR state.
fn apply_baked_contours(
    h: &mut [f64],
    d: &mut [f64],
    voicing: &OpenPlateVoicing,
    mics: Option<&MicVoicing>,
    apply_new_coloration: bool,
) {
    let mut legacy_active = false;
    if voicing.body_trim_db.abs() >= 1.0e-4 {
        let f = DesignBiquad::peaking(160.0, 0.8, f64::from(voicing.body_trim_db));
        f.filter_in_place(h);
        f.filter_in_place(d);
        legacy_active = true;
    }
    if voicing.presence_db.abs() >= 1.0e-4 {
        let f = DesignBiquad::peaking(
            f64::from(voicing.presence_hz),
            0.75,
            f64::from(voicing.presence_db),
        );
        f.filter_in_place(h);
        f.filter_in_place(d);
        legacy_active = true;
    }
    if voicing.air_shelf_db.abs() >= 1.0e-4 {
        let f = DesignBiquad::high_shelf(
            f64::from(voicing.air_shelf_hz),
            f64::from(voicing.air_shelf_db),
        );
        f.filter_in_place(h);
        f.filter_in_place(d);
        legacy_active = true;
    }

    let new_transfer = if apply_new_coloration {
        ColorationTransfer::from_voicing(voicing, mics)
    } else {
        None
    };
    let new_active = if let Some(ref color) = new_transfer {
        color.apply_in_place(h, d);
        true
    } else {
        false
    };

    if legacy_active || new_active {
        // Smooth 4 ms (192-sample) half-cosine fade to exact zero at OPEN_PLATE_LEN.
        let fade_len = 192usize;
        let fade_start = OPEN_PLATE_LEN - fade_len;
        for i in fade_start..OPEN_PLATE_LEN {
            let u = (i - fade_start + 1) as f64 / fade_len as f64;
            let w = 0.5 * (1.0 + (PI * u).cos());
            h[i] *= w;
            d[i] *= w;
        }
        d[0] = 0.0;
        if new_active {
            h[OPEN_PLATE_LEN - 1] = 0.0;
            d[OPEN_PLATE_LEN - 1] = 0.0;
        }
    }
}

/// Niemitalo's 4+4 2nd-order real-pole allpass 90-degree causal phase splitter.
///
/// Each section is `H(z) = (a^2 - z^-2) / (1 - a^2 z^-2)` (`|H(e^{jw})| == 1`).
/// Returns `(y_prompt, y_quad)` where `y_prompt` is nonzero at sample 0 and
/// `y_quad` (delayed by `z^-1`) is identically 0 at sample 0, with
/// `arg(Y_prompt) - arg(Y_quad) = +90.0 +/- 0.7 deg` across `60 Hz .. 20 kHz`.
fn hilbert_allpass_pair(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    const A1: [f64; 4] = [0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737];
    const A2: [f64; 4] = [0.4021921162426, 0.8561710882420, 0.9722909545651, 0.9952884791278];

    let apply_chain = |src: &[f64], poles: &[f64; 4]| -> Vec<f64> {
        let mut cur = src.to_vec();
        let mut nxt = vec![0.0f64; src.len()];
        for &a in poles {
            let c = a * a;
            let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
            for (i, &x0) in cur.iter().enumerate() {
                let y0 = c * x0 - x2 + c * y2;
                nxt[i] = y0;
                x2 = x1;
                x1 = x0;
                y2 = y1;
                y1 = y0;
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        cur
    };

    let y1 = apply_chain(x, &A1);
    let y2 = apply_chain(x, &A2);
    let mut y1_del = vec![0.0f64; x.len()];
    if x.len() > 1 {
        y1_del[1..].copy_from_slice(&y1[..x.len() - 1]);
    }
    (y2, y1_del)
}

/// Above this the side keeps one quadrature sign (Hz). The ear does not follow fine
/// structure there, and a constant phase has no group delay, so it moves nothing. It also
/// sets which partials below it lean which way, and within 1.5-2 kHz it was picked for the
/// fitted preset's gates (`DECISIONS.md` 620).
const SIDE_SPLIT_HZ: f64 = 1_850.0;

/// Period of the side's alternation below [`SIDE_SPLIT_HZ`], octaves. Not a divisor of an
/// octave, so a note's first partials fall on both sides.
const SIDE_CYCLE_OCT: f64 = 0.8;

/// Cycles after which the side is off, at one of its own nulls (175 Hz). Further down a
/// cycle is too narrow for the kernel's length.
const SIDE_CYCLES: f64 = 4.25;

/// Most time the side is designed to put between the ears for one steady partial (s);
/// cutting the kernel to length makes it up to 400 us. At low frequencies a partial cannot
/// be both wide and centred: with side-to-mid ratio `jq` it arrives `2 atan(q) / (2 pi f)`
/// apart, whatever the sign. Chosen for a steady image; recorded keys lag far more
/// (`DECISIONS.md` 620).
const SIDE_MAX_LAG_S: f64 = 300.0e-6;

/// Real gain on the quadrature side, whose ratio to the mid is `q` at `hz`. With one sign at
/// every frequency the left ear lagged the right by a median 170-330 us.
fn side_gain(hz: f64, q: f64) -> f64 {
    let octaves_below = (SIDE_SPLIT_HZ / hz.max(1.0)).log2();
    if octaves_below <= 0.0 {
        return 1.0;
    }
    let cycles = octaves_below / SIDE_CYCLE_OCT;
    if cycles >= SIDE_CYCLES {
        return 0.0;
    }
    let bound = (PI * hz.max(1.0) * SIDE_MAX_LAG_S).min(1.3).tan();
    (TAU * cycles).cos() * (bound / q).min(1.0)
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

/// Deterministically synthesizes the clean-room 2048-sample `(h, d)` stereo open-plate kernels
/// with no virtual microphone coloration.
pub fn synthesize_kernels(voicing: &OpenPlateVoicing) -> ([f32; OPEN_PLATE_LEN], [f32; OPEN_PLATE_LEN]) {
    synthesize_kernels_with_mics(voicing, None)
}

/// Deterministically synthesizes the clean-room 2048-sample `(h, d)` stereo open-plate kernels
/// with optional upright cabinet radiation (`voicing.upright_cabinet`) and opt-in
/// mic-position-dependent spectral coloration (`mics.position_coloration`).
pub fn synthesize_kernels_with_mics(
    voicing: &OpenPlateVoicing,
    mics: Option<&MicVoicing>,
) -> ([f32; OPEN_PLATE_LEN], [f32; OPEN_PLATE_LEN]) {
    synthesize_kernels_inner(voicing, mics, true)
}

#[cfg(test)]
pub(crate) fn synthesize_kernels_without_new_eq(
    voicing: &OpenPlateVoicing,
    mics: Option<&MicVoicing>,
) -> ([f32; OPEN_PLATE_LEN], [f32; OPEN_PLATE_LEN]) {
    synthesize_kernels_inner(voicing, mics, false)
}

fn synthesize_kernels_inner(
    voicing: &OpenPlateVoicing,
    mics: Option<&MicVoicing>,
    apply_new_coloration: bool,
) -> ([f32; OPEN_PLATE_LEN], [f32; OPEN_PLATE_LEN]) {
    let sr = f64::from(SAMPLE_RATE);
    let mut rng = SplitMix64(PLATE_SEED);

    let plate_mix = f64::from(voicing.plate_mix);
    let q_max = f64::from(voicing.stereo_width);
    let r0_corner_hz = f64::from(voicing.stereo_corner_hz);
    let t60_lf = f64::from(voicing.t60_lf_s);
    let t60_mid = f64::from(voicing.t60_mid_s);
    let t60_hf = f64::from(voicing.t60_hf_s);
    let lid_mix = f64::from(voicing.lid_mix);
    let upright_c = f64::from(voicing.upright_cabinet);

    // Pure dry shortcut if both plate body and stereo width are zero (still honors contours + mics).
    if plate_mix <= 1.0e-6 && q_max <= 1.0e-6 {
        let mut h = vec![0.0f64; OPEN_PLATE_LEN];
        let mut d = vec![0.0f64; OPEN_PLATE_LEN];
        h[0] = 1.0;
        apply_baked_contours(&mut h, &mut d, voicing, mics, apply_new_coloration);
        let mut h_out = [0.0f32; OPEN_PLATE_LEN];
        for i in 0..OPEN_PLATE_LEN {
            h_out[i] = h[i] as f32;
        }
        return (h_out, [0.0f32; OPEN_PLATE_LEN]);
    }

    let mut t = vec![0.0f64; OPEN_PLATE_LEN];
    let mut taper = vec![1.0f64; OPEN_PLATE_LEN];
    let mut win_causal = vec![1.0f64; OPEN_PLATE_LEN];
    const TAPER_LEN: usize = 480; // 10 ms smooth raised-cosine fade to exact zero at 42.7 ms
    for i in 0..OPEN_PLATE_LEN {
        let ti = i as f64 / sr;
        t[i] = ti;
        let tap = if i >= OPEN_PLATE_LEN - TAPER_LEN {
            let u = (i - (OPEN_PLATE_LEN - TAPER_LEN)) as f64 / TAPER_LEN as f64;
            0.5 * (1.0 + (PI * u).cos())
        } else {
            1.0
        };
        taper[i] = tap;
        let late = if ti > 0.031 {
            (-6.907_755_278_982_137 * (ti - 0.031) / 0.032).exp()
        } else {
            1.0
        };
        win_causal[i] = tap * late;
    }

    // 1. Orthotropic spruce soundboard modal prior + open-lid mirror aperture (grand).
    const LX: f64 = 1.42;
    const LY: f64 = 1.12;
    const F_SCALE: f64 = 34.0;
    const ALPHA_ORTH: f64 = 0.38;
    const BETA_ORTH: f64 = 1.0 / 11.0;
    const C_AIR: f64 = 343.0;
    const LID_OFFSET_Z: f64 = 0.92;
    const PATCH_XY: [[f64; 2]; 8] = [
        [0.25, 0.30],
        [0.55, 0.28],
        [0.85, 0.32],
        [1.15, 0.35],
        [0.30, 0.72],
        [0.60, 0.75],
        [0.92, 0.70],
        [1.18, 0.68],
    ];
    const BRIDGE_XY: [[f64; 2]; 3] = [[0.42, 0.42], [0.78, 0.50], [1.05, 0.58]];
    const MIC_L: [f64; 3] = [0.56, 0.52, 0.22];
    const MIC_R: [f64; 3] = [0.82, 0.52, 0.22];

    let dist3 = |a: [f64; 3], b: [f64; 3]| -> f64 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let mut d_min = f64::INFINITY;
    for &[px, py] in &PATCH_XY {
        let p3 = [px, py, 0.0];
        d_min = d_min.min(dist3(p3, MIC_L)).min(dist3(p3, MIC_R));
    }

    // Precompute per-patch direct and open-lid arrival delays & 1/r weights to each capsule.
    let mut patch_geom = Vec::with_capacity(PATCH_XY.len());
    for &[px, py] in &PATCH_XY {
        let p3 = [px, py, 0.0];
        let p3_lid = [px, py + 0.25, LID_OFFSET_Z + 0.22 * (py / LY)];
        let dl = dist3(p3, MIC_L);
        let dr = dist3(p3, MIC_R);
        let dll = dist3(p3_lid, MIC_L);
        let drl = dist3(p3_lid, MIC_R);
        patch_geom.push((
            px,
            py,
            (dl - d_min) / C_AIR * sr,
            1.0 / (dl + 0.15),
            (dr - d_min) / C_AIR * sr,
            1.0 / (dr + 0.15),
            (dll - d_min) / C_AIR * sr,
            lid_mix / (dll + 0.25),
            (drl - d_min) / C_AIR * sr,
            lid_mix / (drl + 0.25),
        ));
    }

    let mut p_l = vec![0.0f64; OPEN_PLATE_LEN];
    let mut p_r = vec![0.0f64; OPEN_PLATE_LEN];
    let mut sig = vec![0.0f64; OPEN_PLATE_LEN];

    let add_delayed = |acc: &mut [f64], src: &[f64], tau: f64, gain: f64| {
        let i0 = tau.floor() as usize;
        let fr = tau - i0 as f64;
        if i0 + 1 < OPEN_PLATE_LEN {
            let g0 = gain * (1.0 - fr);
            let g1 = gain * fr;
            let len = OPEN_PLATE_LEN - i0;
            for k in 0..len - 1 {
                let s = src[k];
                acc[i0 + k] += g0 * s;
                acc[i0 + k + 1] += g1 * s;
            }
            acc[OPEN_PLATE_LEN - 1] += g0 * src[len - 1];
        }
    };

    for m in 1..14 {
        let mf = m as f64;
        let m2 = mf * mf;
        let m4 = m2 * m2;
        for n in 1..18 {
            let nf = n as f64;
            let n2 = nf * nf;
            let n4 = n2 * n2;
            let f_mn = F_SCALE * (m4 + 2.0 * ALPHA_ORTH * m2 * n2 + BETA_ORTH * n4).sqrt();
            if !(65.0..=1650.0).contains(&f_mn) {
                continue;
            }
            let mut b_amp = 0.0;
            for &[bx, by] in &BRIDGE_XY {
                b_amp += (mf * PI * bx / LX).sin() * (nf * PI * by / LY).sin();
            }
            b_amp /= BRIDGE_XY.len() as f64;
            if b_amp.abs() < 0.05 {
                continue;
            }
            let t60 = if f_mn < 350.0 {
                t60_lf
            } else if f_mn >= 1000.0 {
                t60_mid
            } else {
                let frac = (f_mn / 350.0).ln() / (1000.0f64 / 350.0).ln();
                t60_lf + (t60_mid - t60_lf) * frac
            };
            let w_mode = b_amp / (f_mn / 200.0).sqrt();
            let phase = (rng.uniform01() * 0.6) - 0.3;
            let decay_step = (-6.907_755_278_982_137 / (t60 * sr)).exp();
            let omega = TAU * f_mn / sr;
            let (d_sin, d_cos) = omega.sin_cos();
            let (mut s_val, mut c_val) = phase.sin_cos();
            let mut env = w_mode;
            for slot in sig.iter_mut() {
                *slot = env * s_val;
                env *= decay_step;
                let next_s = s_val * d_cos + c_val * d_sin;
                c_val = c_val * d_cos - s_val * d_sin;
                s_val = next_s;
            }

            for &(px, py, tau_dl, g_dl, tau_dr, g_dr, tau_ll, g_ll, tau_lr, g_lr) in &patch_geom {
                let pm = (mf * PI * px / LX).sin() * (nf * PI * py / LY).sin();
                add_delayed(&mut p_l, &sig, tau_dl, pm * g_dl);
                add_delayed(&mut p_r, &sig, tau_dr, pm * g_dr);
                if lid_mix > 0.0 {
                    add_delayed(&mut p_l, &sig, tau_ll, pm * g_ll);
                    add_delayed(&mut p_r, &sig, tau_lr, pm * g_lr);
                }
            }
        }
    }

    let mut p_mid_modal = vec![0.0f64; OPEN_PLATE_LEN];
    let mut p_side_modal = vec![0.0f64; OPEN_PLATE_LEN];
    for i in 0..OPEN_PLATE_LEN {
        p_mid_modal[i] = 0.5 * (p_l[i] + p_r[i]);
        p_side_modal[i] = 0.5 * (p_l[i] - p_r[i]);
    }
    let pm_n = l2_norm(&p_mid_modal).max(1.0e-12);
    let ps_n = l2_norm(&p_side_modal).max(1.0e-12);
    for i in 0..OPEN_PLATE_LEN {
        p_mid_modal[i] /= pm_n;
        p_side_modal[i] /= ps_n;
    }

    // 2. Dense multi-band spruce plate decay tail (5-40 ms open body).
    let lp450 = DesignBiquad::butter_2nd(450.0, false);
    let hp450 = DesignBiquad::butter_2nd(450.0, true);
    let lp2400 = DesignBiquad::butter_2nd(2400.0, false);
    let hp2400 = DesignBiquad::butter_2nd(2400.0, true);
    let lp1100 = DesignBiquad::butter_2nd(1100.0, false);

    let make_diffuse_tail =
        |rng: &mut SplitMix64, tl: f64, tm: f64, th: f64, attack_tau: f64| -> Vec<f64> {
            let w_raw: Vec<f64> = (0..OPEN_PLATE_LEN).map(|_| rng.normal()).collect();
            let b_lo = lp450.filter_vec(&w_raw);
            let b_md = lp2400.filter_vec(&hp450.filter_vec(&w_raw));
            let b_hi = hp2400.filter_vec(&w_raw);
            let mut y = vec![0.0f64; OPEN_PLATE_LEN];
            for i in 1..OPEN_PLATE_LEN {
                let ti = t[i];
                let attack = 1.0 - (-ti / attack_tau).exp();
                let e_lo = (-6.907_755_278_982_137 * ti / tl).exp();
                let e_md = (-6.907_755_278_982_137 * ti / tm).exp();
                let e_hi = (-6.907_755_278_982_137 * ti / th).exp();
                y[i] = (0.85 * b_lo[i] * e_lo + b_md[i] * e_md + 0.85 * b_hi[i] * e_hi)
                    * attack
                    * taper[i];
            }
            let yn = l2_norm(&y).max(1.0e-12);
            for v in &mut y {
                *v /= yn;
            }
            y
        };

    let tail_mid = make_diffuse_tail(&mut rng, t60_lf, t60_mid, t60_hf, 0.004);
    let tail_side = make_diffuse_tail(&mut rng, t60_lf, t60_mid, t60_hf, 0.004);

    let p_mid_lp = lp1100.filter_vec(&p_mid_modal);
    let p_side_lp = lp1100.filter_vec(&p_side_modal);
    let mut body_mid = vec![0.0f64; OPEN_PLATE_LEN];
    let mut body_side = vec![0.0f64; OPEN_PLATE_LEN];
    for i in 1..OPEN_PLATE_LEN {
        body_mid[i] = (0.40 * p_mid_lp[i] + 0.92 * tail_mid[i]) * taper[i];
        body_side[i] = (0.40 * p_side_lp[i] + 0.92 * tail_side[i]) * taper[i];
    }
    let bm_n = l2_norm(&body_mid).max(1.0e-12);
    let bs_n = l2_norm(&body_side).max(1.0e-12);
    for i in 0..OPEN_PLATE_LEN {
        body_mid[i] /= bm_n;
        body_side[i] /= bs_n;
    }

    // 2b. Upright cabinet early-body prior (smaller/stiffer vertical spruce plate
    //     with front/rear dipole radiation + top-opening image), mixed continuously
    //     with the grand body vector when `upright_cabinet > 0`.
    if upright_c > 0.0 && plate_mix > 0.0 {
        const LX_U: f64 = 1.18;
        const LY_U: f64 = 0.86;
        const SX: f64 = LX_U / LX;
        const SY: f64 = LY_U / LY;
        const F_SCALE_U: f64 = 43.0;
        const ALPHA_ORTH_U: f64 = 0.44;
        const BETA_ORTH_U: f64 = 0.12;
        const MIC_LU: [f64; 3] = [MIC_L[0] * SX, MIC_L[1] * SY, 0.22];
        const MIC_RU: [f64; 3] = [MIC_R[0] * SX, MIC_R[1] * SY, 0.22];

        let t60_lf_u = 0.96 * t60_lf;
        let t60_mid_u = 0.86 * t60_mid;
        let t60_hf_u = 0.75 * t60_hf;
        let top_gain_scale = 0.08 + 0.20 * lid_mix;

        let mut d_min_u = f64::INFINITY;
        for &[gx, gy] in &PATCH_XY {
            let px = gx * SX;
            let py = gy * SY;
            let p_front = [px, py, 0.0];
            let p_rear = [px, py, -0.16];
            let p_top = [px, 0.80 * LY_U + 0.20 * py, -0.08];
            for p3 in [p_front, p_rear, p_top] {
                d_min_u = d_min_u.min(dist3(p3, MIC_LU)).min(dist3(p3, MIC_RU));
            }
        }

        let mut patch_geom_u = Vec::with_capacity(PATCH_XY.len());
        for &[gx, gy] in &PATCH_XY {
            let px = gx * SX;
            let py = gy * SY;
            let p_front = [px, py, 0.0];
            let p_rear = [px, py, -0.16];
            let p_top = [px, 0.80 * LY_U + 0.20 * py, -0.08];

            let dl_f = dist3(p_front, MIC_LU);
            let dr_f = dist3(p_front, MIC_RU);
            let dl_r = dist3(p_rear, MIC_LU);
            let dr_r = dist3(p_rear, MIC_RU);
            let dl_t = dist3(p_top, MIC_LU);
            let dr_t = dist3(p_top, MIC_RU);

            patch_geom_u.push((
                px,
                py,
                (dl_f - d_min_u) / C_AIR * sr,
                1.0 / (dl_f + 0.15),
                (dr_f - d_min_u) / C_AIR * sr,
                1.0 / (dr_f + 0.15),
                (dl_r - d_min_u) / C_AIR * sr,
                -0.18 / (dl_r + 0.20),
                (dr_r - d_min_u) / C_AIR * sr,
                -0.18 / (dr_r + 0.20),
                (dl_t - d_min_u) / C_AIR * sr,
                top_gain_scale / (dl_t + 0.25),
                (dr_t - d_min_u) / C_AIR * sr,
                top_gain_scale / (dr_t + 0.25),
            ));
        }

        let mut rng_u = SplitMix64(UPRIGHT_PLATE_SEED);
        let mut pu_l = vec![0.0f64; OPEN_PLATE_LEN];
        let mut pu_r = vec![0.0f64; OPEN_PLATE_LEN];

        for m in 1..14 {
            let mf = m as f64;
            let m2 = mf * mf;
            let m4 = m2 * m2;
            for n in 1..18 {
                let nf = n as f64;
                let n2 = nf * nf;
                let n4 = n2 * n2;
                let f_mn =
                    F_SCALE_U * (m4 + 2.0 * ALPHA_ORTH_U * m2 * n2 + BETA_ORTH_U * n4).sqrt();
                if !(90.0..=1650.0).contains(&f_mn) {
                    continue;
                }
                let mut b_amp = 0.0;
                for &[gbx, gby] in &BRIDGE_XY {
                    let bx = gbx * SX;
                    let by = gby * SY;
                    b_amp += (mf * PI * bx / LX_U).sin() * (nf * PI * by / LY_U).sin();
                }
                b_amp /= BRIDGE_XY.len() as f64;
                if b_amp.abs() < 0.05 {
                    continue;
                }
                let t60 = if f_mn < 350.0 {
                    t60_lf_u
                } else if f_mn >= 1000.0 {
                    t60_mid_u
                } else {
                    let frac = (f_mn / 350.0).ln() / (1000.0f64 / 350.0).ln();
                    t60_lf_u + (t60_mid_u - t60_lf_u) * frac
                };
                let w_mode = b_amp / (f_mn / 200.0).sqrt();
                let phase = (rng_u.uniform01() * 0.6) - 0.3;
                let decay_step = (-6.907_755_278_982_137 / (t60 * sr)).exp();
                let omega = TAU * f_mn / sr;
                let (d_sin, d_cos) = omega.sin_cos();
                let (mut s_val, mut c_val) = phase.sin_cos();
                let mut env = w_mode;
                for slot in sig.iter_mut() {
                    *slot = env * s_val;
                    env *= decay_step;
                    let next_s = s_val * d_cos + c_val * d_sin;
                    c_val = c_val * d_cos - s_val * d_sin;
                    s_val = next_s;
                }

                for &(
                    px,
                    py,
                    tau_fl,
                    g_fl,
                    tau_fr,
                    g_fr,
                    tau_rl,
                    g_rl,
                    tau_rr,
                    g_rr,
                    tau_tl,
                    g_tl,
                    tau_tr,
                    g_tr,
                ) in &patch_geom_u
                {
                    let pm = (mf * PI * px / LX_U).sin() * (nf * PI * py / LY_U).sin();
                    add_delayed(&mut pu_l, &sig, tau_fl, pm * g_fl);
                    add_delayed(&mut pu_r, &sig, tau_fr, pm * g_fr);
                    add_delayed(&mut pu_l, &sig, tau_rl, pm * g_rl);
                    add_delayed(&mut pu_r, &sig, tau_rr, pm * g_rr);
                    add_delayed(&mut pu_l, &sig, tau_tl, pm * g_tl);
                    add_delayed(&mut pu_r, &sig, tau_tr, pm * g_tr);
                }
            }
        }

        let mut pu_mid_modal = vec![0.0f64; OPEN_PLATE_LEN];
        let mut pu_side_modal = vec![0.0f64; OPEN_PLATE_LEN];
        for i in 0..OPEN_PLATE_LEN {
            pu_mid_modal[i] = 0.5 * (pu_l[i] + pu_r[i]);
            pu_side_modal[i] = 0.5 * (pu_l[i] - pu_r[i]);
        }
        let pm_un = l2_norm(&pu_mid_modal).max(1.0e-12);
        let ps_un = l2_norm(&pu_side_modal).max(1.0e-12);
        for i in 0..OPEN_PLATE_LEN {
            pu_mid_modal[i] /= pm_un;
            pu_side_modal[i] /= ps_un;
        }

        let tail_mid_u = make_diffuse_tail(&mut rng_u, t60_lf_u, t60_mid_u, t60_hf_u, 0.003);
        let tail_side_u = make_diffuse_tail(&mut rng_u, t60_lf_u, t60_mid_u, t60_hf_u, 0.003);

        let pu_mid_lp = lp1100.filter_vec(&pu_mid_modal);
        let pu_side_lp = lp1100.filter_vec(&pu_side_modal);
        let mut body_mid_u = vec![0.0f64; OPEN_PLATE_LEN];
        let mut body_side_u = vec![0.0f64; OPEN_PLATE_LEN];
        for i in 1..OPEN_PLATE_LEN {
            body_mid_u[i] = (0.40 * pu_mid_lp[i] + 0.92 * tail_mid_u[i]) * taper[i];
            body_side_u[i] = (0.40 * pu_side_lp[i] + 0.92 * tail_side_u[i]) * taper[i];
        }
        let bmu_n = l2_norm(&body_mid_u).max(1.0e-12);
        let bsu_n = l2_norm(&body_side_u).max(1.0e-12);
        for i in 0..OPEN_PLATE_LEN {
            body_mid_u[i] /= bmu_n;
            body_side_u[i] /= bsu_n;
        }

        let w_g = 1.0 - upright_c;
        for i in 0..OPEN_PLATE_LEN {
            body_mid[i] = w_g * body_mid[i] + upright_c * body_mid_u[i];
            body_side[i] = w_g * body_side[i] + upright_c * body_side_u[i];
        }
        let mix_mn = l2_norm(&body_mid).max(1.0e-12);
        let mix_sn = l2_norm(&body_side).max(1.0e-12);
        for i in 0..OPEN_PLATE_LEN {
            body_mid[i] /= mix_mn;
            body_side[i] /= mix_sn;
        }
    }

    // 3. Causal spectral flattening of common plate response h0 around prompt direct arrival.
    const DIRECT_WEIGHT: f64 = 0.65;
    let mut h0 = vec![0.0f64; OPEN_PLATE_LEN];
    h0[0] = DIRECT_WEIGHT;
    for i in 0..OPEN_PLATE_LEN {
        h0[i] = (h0[i] + plate_mix * body_mid[i]) * win_causal[i];
    }

    let mut re = vec![0.0f64; DESIGN_FFT];
    let mut im = vec![0.0f64; DESIGN_FFT];
    let reg_w = (upright_c * 50.0).min(1.0);
    for _ in 0..12 {
        re[..OPEN_PLATE_LEN].copy_from_slice(&h0);
        re[OPEN_PLATE_LEN..].fill(0.0);
        im.fill(0.0);
        fft_f64_in_place(&mut re, &mut im, false);
        // When blending grand + upright priors (`upright_c > 0`), smoothly nudge
        // any near-unit-circle zero crossing toward the minimum-phase interior
        // (`(+Im dZ/dw, -Re dZ/dw)`) over positive frequencies and mirror to
        // negative frequencies so conjugate symmetry is preserved by construction.
        if reg_w > 0.0 {
            const ZERO_THRESH: f64 = 0.50;
            let orig_re = re.clone();
            let orig_im = im.clone();
            for k in 1..DESIGN_FFT / 2 {
                let mag = orig_re[k].hypot(orig_im[k]);
                if mag < ZERO_THRESH {
                    let vr = orig_re[k + 1] - orig_re[k - 1];
                    let vi = orig_im[k + 1] - orig_im[k - 1];
                    let vnorm = vr.hypot(vi).max(1.0e-12);
                    let t = 1.0 - mag / ZERO_THRESH;
                    let push = ZERO_THRESH * reg_w * t * t;
                    re[k] += push * (vi / vnorm);
                    im[k] += push * (-vr / vnorm);
                    let nk = DESIGN_FFT - k;
                    re[nk] = re[k];
                    im[nk] = -im[k];
                }
            }
        }
        for k in 0..DESIGN_FFT {
            let mag = re[k].hypot(im[k]).max(1.0e-12);
            re[k] /= mag;
            im[k] /= mag;
        }
        fft_f64_in_place(&mut re, &mut im, true);
        for i in 0..OPEN_PLATE_LEN {
            h0[i] = re[i] * win_causal[i];
        }
    }

    // 4. Exact 4th-order Linkwitz-Riley (LR4, -24 dB/oct) matched-phase crossover +
    //    Niemitalo 90-degree splitter.
    // LP4 + HP4 is an exact 2nd-order allpass (`|LP4 + HP4| == 1` everywhere) with
    // exact 0-degree phase difference to HP4, while `-24 dB/oct` keeps `40-160 Hz`
    // bass ITD / mic geometry free of quadrature phase bias!
    let lp2 = DesignBiquad::butter_2nd(r0_corner_hz, false);
    let hp2 = DesignBiquad::butter_2nd(r0_corner_hz, true);
    let h_lp4 = lp2.filter_vec(&lp2.filter_vec(&h0));
    let h_hp4 = hp2.filter_vec(&hp2.filter_vec(&h0));
    let mut h_matched = vec![0.0f64; OPEN_PLATE_LEN];
    for i in 0..OPEN_PLATE_LEN {
        h_matched[i] = h_lp4[i] + h_hp4[i];
    }

    let (h_a1, _) = hilbert_allpass_pair(&h_matched);
    let (_, d_a2) = hilbert_allpass_pair(&h_hp4);
    let side_hp = hp2.filter_vec(&hp2.filter_vec(&body_side));

    const PLATE_SIDE_BLEND: f64 = 0.06;
    let body_side_scale = PLATE_SIDE_BLEND * q_max * plate_mix.min(1.0);
    let mut re_d = vec![0.0f64; DESIGN_FFT];
    let mut im_d = vec![0.0f64; DESIGN_FFT];
    for i in 0..OPEN_PLATE_LEN {
        re_d[i] = q_max * d_a2[i] * win_causal[i];
    }
    fft_f64_in_place(&mut re_d, &mut im_d, false);
    // Where `side_gain` takes power out of the side the ears keep their level, and the mid
    // gives two fifths of the difference.
    let mut mid_tgt = vec![1.0f64; DESIGN_FFT];
    // Cutting the kernel at time zero spills side into the bass. Each pass halves it there.
    let mut side_hold = vec![1.0f64; DESIGN_FFT];
    let mut ear_tgt = vec![1.0f64; DESIGN_FFT];
    for (k, slot) in ear_tgt.iter_mut().enumerate() {
        let bin = if k <= DESIGN_FFT / 2 { k } else { DESIGN_FFT - k };
        let f = bin as f64 * sr / DESIGN_FFT as f64;
        let xf = f / r0_corner_hz;
        let xf2 = xf * xf;
        let xf4 = xf2 * xf2;
        let q_eff = q_max * xf4 / (1.0 + xf4);
        *slot = (1.0 + q_eff * q_eff).sqrt();
        let gain = side_gain(f, q_eff);
        mid_tgt[k] = ((1.0 + q_eff * q_eff) / (1.0 + (gain * q_eff).powi(2))).powf(0.2);
        if gain == 0.0 {
            side_hold[k] = 0.5;
        }
        re_d[k] *= gain;
        im_d[k] *= gain;
    }
    fft_f64_in_place(&mut re_d, &mut im_d, true);

    let mut h = vec![0.0f64; OPEN_PLATE_LEN];
    let mut d = vec![0.0f64; OPEN_PLATE_LEN];
    for i in 0..OPEN_PLATE_LEN {
        h[i] = h_a1[i] * win_causal[i];
        d[i] = (re_d[i] + body_side_scale * side_hp[i] * win_causal[i]) * win_causal[i];
    }
    d[0] = 0.0;

    // 5. Four-pass causal spectral polish to remove low-frequency window truncation ripple
    //    while keeping L and R ears balanced and smooth (`p95 - p5 <= 2 dB`).
    for _ in 0..4 {
        re[..OPEN_PLATE_LEN].copy_from_slice(&h);
        re[OPEN_PLATE_LEN..].fill(0.0);
        im.fill(0.0);
        fft_f64_in_place(&mut re, &mut im, false);

        re_d[..OPEN_PLATE_LEN].copy_from_slice(&d);
        re_d[OPEN_PLATE_LEN..].fill(0.0);
        im_d.fill(0.0);
        fft_f64_in_place(&mut re_d, &mut im_d, false);

        for k in 0..DESIGN_FFT {
            let h_mag = re[k].hypot(im[k]).max(1.0e-12);
            let h_scale = (mid_tgt[k] / h_mag).powf(0.70);
            let hr = re[k] * h_scale;
            let hi = im[k] * h_scale;
            let dr = re_d[k] * side_hold[k];
            let di = im_d[k] * side_hold[k];

            let (mut lr, mut li) = (hr + dr, hi + di);
            let (mut rr, mut ri) = (hr - dr, hi - di);
            let tgt = ear_tgt[k];
            let ls = (tgt / lr.hypot(li).max(1.0e-12)).powf(0.45);
            let rs = (tgt / rr.hypot(ri).max(1.0e-12)).powf(0.45);
            lr *= ls;
            li *= ls;
            rr *= rs;
            ri *= rs;

            re[k] = 0.5 * (lr + rr);
            im[k] = 0.5 * (li + ri);
            re_d[k] = 0.5 * (lr - rr);
            im_d[k] = 0.5 * (li - ri);
        }

        fft_f64_in_place(&mut re, &mut im, true);
        fft_f64_in_place(&mut re_d, &mut im_d, true);
        for i in 0..OPEN_PLATE_LEN {
            h[i] = re[i] * win_causal[i];
            d[i] = re_d[i] * win_causal[i];
        }
        d[0] = 0.0;
    }

    // When stereo_width == 0, keep d strictly zero so mono-radiating plates stay centered.
    if q_max <= 1.0e-6 {
        d.fill(0.0);
    }

    // 6. Exact unity broadband RMS normalization: ||h||_2^2 + ||d||_2^2 == 1.0,
    //    followed by optional L/R-identical baked smooth contour voicing inside OPEN_PLATE_LEN.
    let energy: f64 = h.iter().map(|&x| x * x).sum::<f64>() + d.iter().map(|&x| x * x).sum::<f64>();
    let inv_norm = 1.0 / energy.sqrt().max(1.0e-12);
    for i in 0..OPEN_PLATE_LEN {
        h[i] *= inv_norm;
        d[i] *= inv_norm;
    }
    apply_baked_contours(&mut h, &mut d, voicing, mics, apply_new_coloration);

    let mut h_out = [0.0f32; OPEN_PLATE_LEN];
    let mut d_out = [0.0f32; OPEN_PLATE_LEN];
    for i in 0..OPEN_PLATE_LEN {
        h_out[i] = h[i] as f32;
        d_out[i] = d[i] as f32;
    }
    (h_out, d_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_cfg() -> OpenPlateVoicing {
        OpenPlateVoicing::default()
    }

    #[test]
    fn real_fft256_round_trips_arbitrary_signal() {
        let mut fft = RealFft256::new();
        let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
        let mut x = [0.0f32; FFT_N];
        for v in &mut x {
            *v = rng.normal() as f32;
        }
        let mut spec_re = [0.0f32; BINS_PAD];
        let mut spec_im = [0.0f32; BINS_PAD];
        let mut y = [0.0f32; FFT_N];
        fft.forward_soa(&x, &mut spec_re, &mut spec_im);
        fft.inverse_soa(&spec_re, &spec_im, &mut y);
        let max_err = x
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1.0e-5, "RealFft256 round-trip error {max_err:e}");
    }

    #[test]
    fn partitioned_convolver_matches_direct_convolution_at_all_block_offsets() {
        let cfg = default_cfg();
        let (h, d) = synthesize_kernels(&cfg);
        let side = [0.0f32; BLOCK];

        for offset in [0usize, 1, 17, 127, 128, 255] {
            let mut rad = OpenPlateRadiator::from_kernels(&h, &d);
            let total_blocks = PARTITIONS + 4;
            let mut got_l = Vec::with_capacity(total_blocks * BLOCK);
            let mut got_r = Vec::with_capacity(total_blocks * BLOCK);
            let (mut ol, mut or_) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);

            for b in 0..total_blocks {
                let mut mid = [0.0f32; BLOCK];
                let block_start = b * BLOCK;
                if offset >= block_start && offset < block_start + BLOCK {
                    mid[offset - block_start] = 1.0;
                }
                rad.process(&mid, &side, &mut ol, &mut or_);
                got_l.extend_from_slice(&ol);
                got_r.extend_from_slice(&or_);
            }

            // Sample-exact direct convolution reference for unit impulse at `offset`.
            let mut max_err = 0.0f32;
            for n in 0..got_l.len() {
                let (exp_l, exp_r) = if n >= offset && n - offset < OPEN_PLATE_LEN {
                    let k = n - offset;
                    (h[k] + d[k], h[k] - d[k])
                } else {
                    (0.0, 0.0)
                };
                max_err = max_err
                    .max((got_l[n] - exp_l).abs())
                    .max((got_r[n] - exp_r).abs());
            }
            assert!(
                max_err < 2.0e-5,
                "offset {offset}: partitioned vs direct convolution max_err = {max_err:e}"
            );
            // Zero-latency guarantee: first nonzero sample is strictly at `offset`.
            assert!(
                got_l[offset].abs() > 1.0e-3,
                "offset {offset}: expected nonzero sample at exact impulse index, got {}",
                got_l[offset]
            );
            if offset > 0 {
                // Within the impulse's own block, f32 FFT rounding leaves ~1e-8 noise;
                // strictly earlier blocks must be exact zero.
                assert!(
                    got_l[offset - 1].abs() < 1.0e-6,
                    "pre-impulse sample {} too large",
                    got_l[offset - 1]
                );
                if offset >= BLOCK {
                    assert_eq!(got_l[offset - 1 - (offset % BLOCK)], 0.0);
                }
            }
        }
    }

    #[test]
    fn open_plate_kernels_meet_all_acoustic_gates() {
        let cfg = default_cfg();
        let (h, d) = synthesize_kernels(&cfg);

        // 1. Unity broadband energy ||h||^2 + ||d||^2 == 1.0 and prompt sample 0.
        let e_h: f64 = h.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let e_d: f64 = d.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let gain_db = 10.0 * (e_h + e_d).log10();
        assert!(gain_db.abs() < 0.05, "broadband gain {gain_db:+.4} dB off unity");
        assert!(h[0] > 0.02, "sample 0 prompt arrival too small: {}", h[0]);
        assert_eq!(d[0], 0.0, "sample 0 side must be centered");

        // 2. Time-domain energy windows: 35-70% in 0-1ms, >=10% in 5-40ms, <=2% in 50-64ms.
        let win_e = |a: usize, b: usize| -> f64 {
            (a..b)
                .map(|i| f64::from(h[i]).powi(2) + f64::from(d[i]).powi(2))
                .sum::<f64>()
                / (e_h + e_d)
        };
        let e_0_1 = win_e(0, 48);
        let e_5_40 = win_e(240, 1920);
        let e_40_end = win_e(1920, OPEN_PLATE_LEN);
        assert!(
            (0.35..=0.70).contains(&e_0_1),
            "0-1 ms energy {:.1}% outside 35-70%",
            e_0_1 * 100.0
        );
        assert!(
            e_5_40 >= 0.10,
            "5-40 ms body energy {:.1}% below 10%",
            e_5_40 * 100.0
        );
        assert!(
            e_40_end <= 0.02,
            "40-42.7 ms tail energy {:.2}% above 2%",
            e_40_end * 100.0
        );

        // 3. Spectral ripple (unsmoothed 16384-pt FFT): Mid p95-p5 <= 2.0 dB, Ear L/R <= 3.0 dB.
        const N: usize = 16384;
        let mut h_re = vec![0.0f64; N];
        let mut h_im = vec![0.0f64; N];
        let mut d_re = vec![0.0f64; N];
        let mut d_im = vec![0.0f64; N];
        for i in 0..OPEN_PLATE_LEN {
            h_re[i] = f64::from(h[i]);
            d_re[i] = f64::from(d[i]);
        }
        fft_f64_in_place(&mut h_re, &mut h_im, false);
        fft_f64_in_place(&mut d_re, &mut d_im, false);

        let p95_p5 = |mut vals: Vec<f64>| -> f64 {
            vals.sort_by(f64::total_cmp);
            let n = vals.len();
            vals[(n * 95) / 100] - vals[(n * 5) / 100]
        };

        for (lo, hi) in [(125.0, 350.0), (400.0, 1250.0), (1250.0, 3150.0)] {
            let mut m_db = Vec::new();
            let mut l_db = Vec::new();
            let mut r_db = Vec::new();
            for k in 1..N / 2 {
                let f = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
                if f >= lo && f < hi {
                    m_db.push(20.0 * h_re[k].hypot(h_im[k]).max(1e-12).log10());
                    l_db.push(
                        20.0 * (h_re[k] + d_re[k])
                            .hypot(h_im[k] + d_im[k])
                            .max(1e-12)
                            .log10(),
                    );
                    r_db.push(
                        20.0 * (h_re[k] - d_re[k])
                            .hypot(h_im[k] - d_im[k])
                            .max(1e-12)
                            .log10(),
                    );
                }
            }
            let rm = p95_p5(m_db);
            let rl = p95_p5(l_db);
            let rr = p95_p5(r_db);
            assert!(rm <= 2.0, "{lo}-{hi} Hz mid ripple {rm:.2} dB > 2.0");
            assert!(rl <= 3.0, "{lo}-{hi} Hz L ear ripple {rl:.2} dB > 3.0");
            assert!(rr <= 3.0, "{lo}-{hi} Hz R ear ripple {rr:.2} dB > 3.0");
        }

        // 4. Autocorrelation peak over 3-15 ms <= 0.035 (stretch goal) for Mid, L, and R.
        let max_ac = |ir: &[f64]| -> f64 {
            let norm: f64 = ir.iter().map(|&x| x * x).sum();
            let mut best = 0.0f64;
            for lag in 144..=720 {
                let mut acc = 0.0;
                for i in 0..ir.len() - lag {
                    acc += ir[i] * ir[i + lag];
                }
                best = best.max((acc / norm).abs());
            }
            best
        };
        let ir_m: Vec<f64> = h.iter().map(|&x| f64::from(x)).collect();
        let ir_l: Vec<f64> = h.iter().zip(&d).map(|(&a, &b)| f64::from(a + b)).collect();
        let ir_r: Vec<f64> = h.iter().zip(&d).map(|(&a, &b)| f64::from(a - b)).collect();
        for (name, ir) in [("mid", &ir_m), ("L", &ir_l), ("R", &ir_r)] {
            let peak = max_ac(ir);
            assert!(
                peak <= 0.035,
                "{name} IR 3-15 ms autocorr peak {peak:.4} > 0.035"
            );
        }
    }

    #[test]
    fn side_only_impulse_matches_direct_convolution_at_block_boundaries() {
        let cfg = default_cfg();
        let (h, d) = synthesize_kernels(&cfg);
        let mid = [0.0f32; BLOCK];

        for offset in [0usize, 17, 127] {
            let mut rad = OpenPlateRadiator::from_kernels(&h, &d);
            let total_blocks = PARTITIONS + 4;
            let mut got_l = Vec::with_capacity(total_blocks * BLOCK);
            let mut got_r = Vec::with_capacity(total_blocks * BLOCK);
            let (mut ol, mut or_) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);

            for b in 0..total_blocks {
                let mut side = [0.0f32; BLOCK];
                let block_start = b * BLOCK;
                if offset >= block_start && offset < block_start + BLOCK {
                    side[offset - block_start] = 1.0;
                }
                rad.process(&mid, &side, &mut ol, &mut or_);
                got_l.extend_from_slice(&ol);
                got_r.extend_from_slice(&or_);
            }

            let mut max_err = 0.0f32;
            for n in 0..got_l.len() {
                let (exp_l, exp_r) = if n >= offset && n - offset < OPEN_PLATE_LEN {
                    let k = n - offset;
                    (h[k], -h[k])
                } else {
                    (0.0, 0.0)
                };
                max_err = max_err
                    .max((got_l[n] - exp_l).abs())
                    .max((got_r[n] - exp_r).abs());
            }
            assert!(
                max_err < 2.0e-5,
                "side-only offset {offset}: max_err = {max_err:e}"
            );
        }
    }

    #[test]
    fn baked_contours_respect_hard_tail_horizon_and_side_independent_mono() {
        let cfg = OpenPlateVoicing {
            body_trim_db: -3.0,
            presence_hz: 1_400.0,
            presence_db: 2.0,
            air_shelf_hz: 5_800.0,
            air_shelf_db: -6.0,
            ..default_cfg()
        };

        for offset in [0usize, 127] {
            let mut rad_quiet_side = OpenPlateRadiator::new(&cfg);
            let mut rad_loud_side = OpenPlateRadiator::new(&cfg);
            let total_blocks = PARTITIONS + 6;
            let mut mono_q = Vec::with_capacity(total_blocks * BLOCK);
            let mut mono_l = Vec::with_capacity(total_blocks * BLOCK);
            let (mut l1, mut r1) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            let (mut l2, mut r2) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            let zero_side = [0.0f32; BLOCK];

            for b in 0..total_blocks {
                let mut mid = [0.0f32; BLOCK];
                let block_start = b * BLOCK;
                if offset >= block_start && offset < block_start + BLOCK {
                    mid[offset - block_start] = 1.0;
                }
                // Continuing loud side signal that keeps the radiator awake past sample 2048.
                let mut loud_side = [0.0f32; BLOCK];
                for i in 0..BLOCK {
                    let t = (block_start + i) as f32 * 0.07;
                    loud_side[i] = 0.25 * t.sin();
                }

                rad_quiet_side.process(&mid, &zero_side, &mut l1, &mut r1);
                rad_loud_side.process(&mid, &loud_side, &mut l2, &mut r2);
                for i in 0..BLOCK {
                    mono_q.push(0.5 * (l1[i] + r1[i]));
                    mono_l.push(0.5 * (l2[i] + r2[i]));
                }
            }

            // Hard 2048-sample tail bound: strictly zero (within f32 FFT rounding in the
            // boundary overlap block, and exact 0.0 thereafter) past offset + OPEN_PLATE_LEN,
            // even with continuing loud side input!
            let tail_end = offset + OPEN_PLATE_LEN;
            let exact_zero_from = ((tail_end / BLOCK) + 2) * BLOCK;
            for n in tail_end..mono_q.len() {
                assert!(
                    mono_q[n].abs() < 1.0e-6,
                    "offset {offset}: quiet-side mono outlived 2048 samples at n={n}: {}",
                    mono_q[n]
                );
                assert!(
                    mono_l[n].abs() < 1.0e-6,
                    "offset {offset}: loud-side mono leaked past 2048 samples at n={n}: {}",
                    mono_l[n]
                );
                if n >= exact_zero_from {
                    assert_eq!(
                        mono_q[n], 0.0,
                        "offset {offset}: quiet-side mono not exact zero at n={n}: {}",
                        mono_q[n]
                    );
                }
            }

            // Mono fold-down must stay independent of continuing side input across the entire render.
            let max_diff = mono_q
                .iter()
                .zip(&mono_l)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1.0e-6,
                "offset {offset}: mono fold-down differed with continuing side by {max_diff:e}"
            );
        }
    }

    #[test]
    fn plate_mix_zero_does_not_admit_body_decay_or_lid() {
        let a = OpenPlateVoicing {
            plate_mix: 0.0,
            stereo_width: 0.72,
            t60_lf_s: 0.05,
            t60_mid_s: 0.03,
            t60_hf_s: 0.015,
            lid_mix: 0.0,
            ..default_cfg()
        };
        let b = OpenPlateVoicing {
            plate_mix: 0.0,
            stereo_width: 0.72,
            t60_lf_s: 0.18,
            t60_mid_s: 0.12,
            t60_hf_s: 0.07,
            lid_mix: 0.75,
            ..default_cfg()
        };
        let (ha, da) = synthesize_kernels(&a);
        let (hb, db) = synthesize_kernels(&b);
        assert_eq!(ha, hb, "plate_mix=0 h depended on t60/lid_mix");
        assert_eq!(da, db, "plate_mix=0 d depended on t60/lid_mix");
    }

    fn test_mic(height_m: f32, spacing_m: f32, position_coloration: f32) -> MicVoicing {
        MicVoicing {
            spacing_m,
            height_m,
            span_m: 1.45,
            width: 0.28,
            diffuse_coherence: 2.0,
            source_extent_m: 0.20,
            position_coloration,
            modal: None,
            unison_field: None,
        }
    }

    fn fft_mag_db_16384(ir: &[f32; OPEN_PLATE_LEN]) -> Vec<f64> {
        const N: usize = 16_384;
        let mut re = vec![0.0f64; N];
        let mut im = vec![0.0f64; N];
        for i in 0..OPEN_PLATE_LEN {
            re[i] = f64::from(ir[i]);
        }
        fft_f64_in_place(&mut re, &mut im, false);
        (0..=N / 2)
            .map(|k| 20.0 * re[k].hypot(im[k]).max(1.0e-12).log10())
            .collect()
    }

    #[test]
    fn upright_cabinet_changes_both_early_body_waveform_and_spectral_tilt() {
        let grand = OpenPlateVoicing {
            plate_mix: 0.74,
            upright_cabinet: 0.0,
            ..default_cfg()
        };
        let upright = OpenPlateVoicing {
            plate_mix: 0.74,
            upright_cabinet: 1.0,
            ..default_cfg()
        };

        let (hg, dg) = synthesize_kernels(&grand);
        let (hu, du) = synthesize_kernels(&upright);
        assert_eq!(hu[OPEN_PLATE_LEN - 1], 0.0, "upright h last tap not exact zero");
        assert_eq!(du[OPEN_PLATE_LEN - 1], 0.0, "upright d last tap not exact zero");
        assert_eq!(dg[0], 0.0);
        assert_eq!(du[0], 0.0);

        // 1. Spectral cabinet tilt: 250-400 Hz over 6-10 kHz ratio must rise by >= 2.0 dB.
        const N: usize = 16_384;
        let band_ratio_db = |ir: &[f32; OPEN_PLATE_LEN]| -> f64 {
            let mut re = vec![0.0f64; N];
            let mut im = vec![0.0f64; N];
            for i in 0..OPEN_PLATE_LEN {
                re[i] = f64::from(ir[i]);
            }
            fft_f64_in_place(&mut re, &mut im, false);
            let (mut lo_e, mut hi_e) = (0.0f64, 0.0f64);
            for k in 1..N / 2 {
                let f = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
                let p = re[k] * re[k] + im[k] * im[k];
                if (250.0..=400.0).contains(&f) {
                    lo_e += p;
                } else if (6_000.0..=10_000.0).contains(&f) {
                    hi_e += p;
                }
            }
            10.0 * (lo_e / hi_e.max(1.0e-30)).log10()
        };
        let delta_ratio = band_ratio_db(&hu) - band_ratio_db(&hg);
        assert!(
            delta_ratio >= 2.0,
            "upright 250-400 Hz / 6-10 kHz ratio only rose {delta_ratio:+.2} dB (< 2.0 dB)"
        );

        // 2. Time-domain early-body identity with new EQ bypassed: 5-35 ms normalized
        //    Mid body waveforms must differ by >= 10% relative L2.
        let (hg_raw, _) = synthesize_kernels_without_new_eq(&grand, None);
        let (hu_raw, _) = synthesize_kernels_without_new_eq(&upright, None);
        let slice_g = &hg_raw[240..1680];
        let slice_u = &hu_raw[240..1680];
        let norm_g = slice_g.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let norm_u = slice_u.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let diff_l2 = slice_g
            .iter()
            .zip(slice_u)
            .map(|(&a, &b)| (f64::from(a) / norm_g - f64::from(b) / norm_u).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            diff_l2 >= 0.10,
            "upright 5-35 ms Mid body waveform relative L2 diff {diff_l2:.4} < 0.10 (EQ-only)"
        );
    }

    #[test]
    fn mic_position_coloration_matches_analytic_transfer_and_bypasses_neutrally() {
        for c in [0.0_f32, 1.0] {
            let cfg = OpenPlateVoicing {
                upright_cabinet: c,
                ..default_cfg()
            };
            let base = synthesize_kernels_with_mics(&cfg, None);
            for (h, sp) in [(0.08, 0.36), (0.24, 0.36), (0.80, 0.36), (0.24, 0.18), (0.24, 0.72)] {
                let m = test_mic(h, sp, 0.0);
                let got = synthesize_kernels_with_mics(&cfg, Some(&m));
                assert_eq!(
                    got, base,
                    "p=0 must produce bit-identical kernels for c={c}, h={h}, sp={sp}"
                );
            }
        }

        // Exact neutral pose bypass at p=1.0 on grand plate.
        let grand = default_cfg();
        let neutral_mic = test_mic(0.24, 0.36, 1.0);
        assert_eq!(
            synthesize_kernels_with_mics(&grand, Some(&neutral_mic)),
            synthesize_kernels_with_mics(&grand, None),
            "neutral mic pose (h=0.24, sp=0.36, span=1.45) must bypass bit-identically"
        );

        // Verify FFT transfer ratios match analytic `g * C(f)` within 0.25 dB at
        // 240 Hz, 1900 Hz, and 6200 Hz across height & spacing sweeps.
        const N: usize = 16_384;
        let (h_base, _) = synthesize_kernels_with_mics(&grand, None);
        let mag_base = fft_mag_db_16384(&h_base);

        let air_to_mid_db = |h: &[f32; OPEN_PLATE_LEN]| -> f64 {
            let mut re = vec![0.0f64; N];
            let mut im = vec![0.0f64; N];
            for i in 0..OPEN_PLATE_LEN {
                re[i] = f64::from(h[i]);
            }
            fft_f64_in_place(&mut re, &mut im, false);
            let (mut mid_e, mut air_e) = (0.0f64, 0.0f64);
            for k in 1..N / 2 {
                let f = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
                let p = re[k] * re[k] + im[k] * im[k];
                if (400.0..=1_000.0).contains(&f) {
                    mid_e += p;
                } else if (5_000.0..=12_000.0).contains(&f) {
                    air_e += p;
                }
            }
            10.0 * (air_e / mid_e.max(1.0e-30)).log10()
        };

        let mut height_ratios = Vec::new();
        for h_m in [0.08_f32, 0.24, 0.80] {
            let m = test_mic(h_m, 0.36, 1.0);
            let (h_col, d_col) = synthesize_kernels_with_mics(&grand, Some(&m));
            let mag_col = fft_mag_db_16384(&h_col);
            let transfer = ColorationTransfer::from_voicing(&grand, Some(&m));
            if transfer.is_some() {
                assert_eq!(h_col[OPEN_PLATE_LEN - 1], 0.0);
                assert_eq!(d_col[OPEN_PLATE_LEN - 1], 0.0);
            }
            for &fc in &[240.0_f64, 1_900.0, 6_200.0] {
                let bin = (fc * N as f64 / f64::from(SAMPLE_RATE)).round() as usize;
                let meas_db = mag_col[bin] - mag_base[bin];
                let exp_db = transfer
                    .as_ref()
                    .map_or(0.0, |t| 10.0 * t.mag_sq_at(fc).log10());
                assert!(
                    (meas_db - exp_db).abs() <= 0.25,
                    "h={h_m} at {fc} Hz: measured {meas_db:+.3} dB vs analytic {exp_db:+.3} dB"
                );
            }
            height_ratios.push(air_to_mid_db(&h_col));
        }
        assert!(
            height_ratios[0] > height_ratios[1] + 0.8 && height_ratios[1] > height_ratios[2] + 0.8,
            "air/mid ratio must decrease monotonically with height: {height_ratios:?}"
        );

        let mut spacing_ratios = Vec::new();
        for sp_m in [0.18_f32, 0.36, 0.72] {
            let m = test_mic(0.24, sp_m, 1.0);
            let (h_col, _) = synthesize_kernels_with_mics(&grand, Some(&m));
            let mag_col = fft_mag_db_16384(&h_col);
            let transfer = ColorationTransfer::from_voicing(&grand, Some(&m));
            for &fc in &[240.0_f64, 1_900.0, 6_200.0] {
                let bin = (fc * N as f64 / f64::from(SAMPLE_RATE)).round() as usize;
                let meas_db = mag_col[bin] - mag_base[bin];
                let exp_db = transfer
                    .as_ref()
                    .map_or(0.0, |t| 10.0 * t.mag_sq_at(fc).log10());
                assert!(
                    (meas_db - exp_db).abs() <= 0.25,
                    "sp={sp_m} at {fc} Hz: measured {meas_db:+.3} dB vs analytic {exp_db:+.3} dB"
                );
            }
            spacing_ratios.push(air_to_mid_db(&h_col));
        }
        assert!(
            spacing_ratios[0] > spacing_ratios[1] + 0.2 && spacing_ratios[1] > spacing_ratios[2] + 0.4,
            "air/mid ratio must decrease monotonically with spacing: {spacing_ratios:?}"
        );

        // Pure dry shortcut honors opted-in mic coloration with zero cabinet coloration.
        let dry_cfg = OpenPlateVoicing {
            plate_mix: 0.0,
            stereo_width: 0.0,
            upright_cabinet: 1.0,
            ..default_cfg()
        };
        let (h_dry_base, d_dry_base) = synthesize_kernels_with_mics(&dry_cfg, None);
        assert_eq!(h_dry_base[0], 1.0, "dry shortcut without mics must be unit impulse");
        assert!(h_dry_base[1..].iter().all(|&v| v == 0.0));
        assert!(d_dry_base.iter().all(|&v| v == 0.0));

        let close_m = test_mic(0.08, 0.36, 1.0);
        let (h_dry_col, d_dry_col) = synthesize_kernels_with_mics(&dry_cfg, Some(&close_m));
        assert!(d_dry_col.iter().all(|&v| v == 0.0));
        assert_eq!(h_dry_col[OPEN_PLATE_LEN - 1], 0.0);
        let mag_dry_base = fft_mag_db_16384(&h_dry_base);
        let mag_dry_col = fft_mag_db_16384(&h_dry_col);
        let dry_transfer = ColorationTransfer::from_voicing(&dry_cfg, Some(&close_m))
            .expect("dry shortcut with close mic must build coloration transfer");
        for &fc in &[240.0_f64, 1_900.0, 6_200.0] {
            let bin = (fc * N as f64 / f64::from(SAMPLE_RATE)).round() as usize;
            let meas_db = mag_dry_col[bin] - mag_dry_base[bin];
            let exp_db = 10.0 * dry_transfer.mag_sq_at(fc).log10();
            assert!(
                (meas_db - exp_db).abs() <= 0.25,
                "dry shortcut at {fc} Hz: measured {meas_db:+.3} dB vs analytic {exp_db:+.3} dB"
            );
        }
        assert!(
            air_to_mid_db(&h_dry_col) > air_to_mid_db(&h_dry_base) + 0.8,
            "dry shortcut close mic air/mid ({:+.2}) must exceed flat dry ({:+.2}) by >0.8 dB",
            air_to_mid_db(&h_dry_col),
            air_to_mid_db(&h_dry_base)
        );

        // Tiny positive upright_cabinet (1e-7) must still finalize tap 2047 to exact zero
        // without introducing a discontinuity against c=0.
        let tiny_cab = OpenPlateVoicing {
            upright_cabinet: 1.0e-7,
            ..default_cfg()
        };
        let (h_zero, d_zero) = synthesize_kernels(&default_cfg());
        let (h_tiny, d_tiny) = synthesize_kernels(&tiny_cab);
        assert_eq!(h_tiny[OPEN_PLATE_LEN - 1], 0.0, "c=1e-7 h[2047] not exact zero");
        assert_eq!(d_tiny[OPEN_PLATE_LEN - 1], 0.0, "c=1e-7 d[2047] not exact zero");
        let tiny_l2 = h_zero
            .iter()
            .zip(&h_tiny)
            .chain(d_zero.iter().zip(&d_tiny))
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            tiny_l2 < 1.0e-4,
            "c=1e-7 vs c=0 kernel L2 jump {tiny_l2:e} >= 1e-4"
        );
    }

    #[test]
    fn colored_upright_and_mic_kernels_preserve_smoothness_and_low_autocorrelation() {
        const N: usize = 16_384;
        let mut cases: Vec<(String, OpenPlateVoicing, Option<MicVoicing>)> = Vec::new();
        for pct in 1..=100 {
            let c = pct as f32 / 100.0;
            cases.push((
                format!("default_c{pct}"),
                OpenPlateVoicing {
                    upright_cabinet: c,
                    ..default_cfg()
                },
                None,
            ));
        }
        for c in [0.005_f32, 0.015, 0.146, 0.588] {
            cases.push((
                format!("default_c{c:.3}"),
                OpenPlateVoicing {
                    upright_cabinet: c,
                    ..default_cfg()
                },
                None,
            ));
        }
        cases.extend([
            (
                "upright_parlour_like".to_string(),
                OpenPlateVoicing {
                    plate_mix: 0.74,
                    stereo_width: 0.40,
                    stereo_corner_hz: 310.0,
                    t60_lf_s: 0.078,
                    t60_mid_s: 0.046,
                    t60_hf_s: 0.022,
                    lid_mix: 0.14,
                    presence_hz: 680.0,
                    presence_db: 0.8,
                    air_shelf_hz: 6_000.0,
                    air_shelf_db: -2.0,
                    upright_cabinet: 0.85,
                    ..default_cfg()
                },
                Some(MicVoicing {
                    spacing_m: 0.44,
                    height_m: 0.20,
                    span_m: 1.32,
                    width: 0.30,
                    diffuse_coherence: 1.9,
                    source_extent_m: 0.18,
                    position_coloration: 0.65,
                    modal: None,
                    unison_field: None,
                }),
            ),
            (
                "vintage_honkytonk_like".to_string(),
                OpenPlateVoicing {
                    plate_mix: 0.70,
                    stereo_width: 0.49,
                    stereo_corner_hz: 285.0,
                    t60_lf_s: 0.072,
                    t60_mid_s: 0.043,
                    t60_hf_s: 0.020,
                    lid_mix: 0.12,
                    body_trim_db: -0.5,
                    presence_hz: 1_250.0,
                    presence_db: 1.6,
                    air_shelf_db: -2.0,
                    upright_cabinet: 1.0,
                    ..default_cfg()
                },
                Some(MicVoicing {
                    spacing_m: 0.40,
                    height_m: 0.16,
                    span_m: 1.32,
                    width: 0.26,
                    diffuse_coherence: 0.40,
                    source_extent_m: 0.14,
                    position_coloration: 0.75,
                    modal: None,
                    unison_field: None,
                }),
            ),
            (
                "grand_close_mic".to_string(),
                default_cfg(),
                Some(test_mic(0.08, 0.36, 1.0)),
            ),
            (
                "grand_overhead_wide_mic".to_string(),
                default_cfg(),
                Some(test_mic(0.80, 0.72, 1.0)),
            ),
        ]);

        let p95_p5 = |mut vals: Vec<f64>| -> f64 {
            vals.sort_by(f64::total_cmp);
            let n = vals.len();
            vals[(n * 95) / 100] - vals[(n * 5) / 100]
        };

        let max_ac = |ir: &[f64]| -> f64 {
            let norm: f64 = ir.iter().map(|&x| x * x).sum();
            let mut best = 0.0f64;
            for lag in 144..=720 {
                let mut acc = 0.0;
                for i in 0..ir.len() - lag {
                    acc += ir[i] * ir[i + lag];
                }
                best = best.max((acc / norm).abs());
            }
            best
        };

        for (label, cfg, mics) in cases {
            let (h, d) = synthesize_kernels_with_mics(&cfg, mics.as_ref());
            assert_eq!(h[OPEN_PLATE_LEN - 1], 0.0, "{label}: h last tap nonzero");
            assert_eq!(d[OPEN_PLATE_LEN - 1], 0.0, "{label}: d last tap nonzero");
            assert_eq!(d[0], 0.0, "{label}: d[0] nonzero");

            // 1. Residual spectral ripple after subtracting analytic intended contour.
            let mut h_re = vec![0.0f64; N];
            let mut h_im = vec![0.0f64; N];
            let mut d_re = vec![0.0f64; N];
            let mut d_im = vec![0.0f64; N];
            for i in 0..OPEN_PLATE_LEN {
                h_re[i] = f64::from(h[i]);
                d_re[i] = f64::from(d[i]);
            }
            fft_f64_in_place(&mut h_re, &mut h_im, false);
            fft_f64_in_place(&mut d_re, &mut d_im, false);

            let mut res_m_all = vec![0.0f64; N / 2];
            for k in 1..N / 2 {
                let f = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
                let intend_db = 10.0 * intended_contour_mag_sq_at(&cfg, mics.as_ref(), f).log10();
                res_m_all[k] = 20.0 * h_re[k].hypot(h_im[k]).max(1.0e-12).log10() - intend_db;
            }

            for (lo, hi) in [(125.0, 350.0), (400.0, 1_250.0), (1_250.0, 3_150.0)] {
                let mut m_db = Vec::new();
                let mut l_db = Vec::new();
                let mut r_db = Vec::new();
                for k in 1..N / 2 {
                    let f = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
                    if f >= lo && f < hi {
                        let intend_db =
                            10.0 * intended_contour_mag_sq_at(&cfg, mics.as_ref(), f).log10();
                        m_db.push(res_m_all[k]);
                        l_db.push(
                            20.0 * (h_re[k] + d_re[k])
                                .hypot(h_im[k] + d_im[k])
                                .max(1.0e-12)
                                .log10()
                                - intend_db,
                        );
                        r_db.push(
                            20.0 * (h_re[k] - d_re[k])
                                .hypot(h_im[k] - d_im[k])
                                .max(1.0e-12)
                                .log10()
                                - intend_db,
                        );
                    }
                }
                let rm = p95_p5(m_db);
                let rl = p95_p5(l_db);
                let rr = p95_p5(r_db);
                assert!(rm <= 2.0, "{label} {lo}-{hi} Hz residual mid ripple {rm:.2} dB > 2.0");
                assert!(rl <= 3.0, "{label} {lo}-{hi} Hz residual L ripple {rl:.2} dB > 3.0");
                assert!(rr <= 3.0, "{label} {lo}-{hi} Hz residual R ripple {rr:.2} dB > 3.0");
            }

            // 2. Max absolute deviation from 1/3-octave local mean over 125 Hz - 12 kHz <= 3.0 dB.
            let half_third = 2.0_f64.powf(1.0 / 6.0);
            let mut max_dev = 0.0_f64;
            for k in 1..N / 2 {
                let f = k as f64 * f64::from(SAMPLE_RATE) / N as f64;
                if !(125.0..=12_000.0).contains(&f) {
                    continue;
                }
                let k_lo = ((f / half_third) * N as f64 / f64::from(SAMPLE_RATE))
                    .floor()
                    .max(1.0) as usize;
                let k_hi = ((f * half_third) * N as f64 / f64::from(SAMPLE_RATE))
                    .ceil()
                    .min((N / 2 - 1) as f64) as usize;
                let count = (k_hi - k_lo + 1) as f64;
                let mean = res_m_all[k_lo..=k_hi].iter().sum::<f64>() / count;
                max_dev = max_dev.max((res_m_all[k] - mean).abs());
            }
            assert!(
                max_dev <= 3.0,
                "{label}: max deviation from 1/3-oct local mean {max_dev:.2} dB > 3.0"
            );

            // 3. 3-15 ms autocorrelation < 0.03 for Mid, L, and R.
            let ir_m: Vec<f64> = h.iter().map(|&x| f64::from(x)).collect();
            let ir_l: Vec<f64> = h.iter().zip(&d).map(|(&a, &b)| f64::from(a + b)).collect();
            let ir_r: Vec<f64> = h.iter().zip(&d).map(|(&a, &b)| f64::from(a - b)).collect();
            for (ch, ir) in [("mid", &ir_m), ("L", &ir_l), ("R", &ir_r)] {
                let peak = max_ac(ir);
                assert!(
                    peak < 0.03,
                    "{label} {ch} IR 3-15 ms autocorr {peak:.4} >= 0.03"
                );
            }
        }
    }
}
