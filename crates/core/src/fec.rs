//! Systematic GF(256) Cauchy Reed-Solomon FEC and adaptive redundancy controller.
//!
//! - Uses irreducible polynomial `0x11D` (`x^8 + x^4 + x^3 + x^2 + 1`) over GF(2^8).
//! - Cauchy encoding matrix `C[r][k] = 1 / (r ^ (128 + k))` guarantees every square submatrix is
//!   invertible for any `data_count <= 128` and `parity_count <= 128` (protocol caps at 48 / 12).
//! - Hot-path `mul_add_slice` uses AVX2 `vpshufb` nibble lookup tables on x86_64 when available
//!   (> 10 GB/s), falling back to an L1-friendly scalar multiply table on other architectures.

use crate::proto::{FEC_MAX_DATA_SHARDS, FEC_MAX_PARITY_SHARDS};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

struct GfTables {
    exp: [u8; 512],
    log: [u8; 256],
    mul_lo: [[u8; 16]; 256],
    mul_hi: [[u8; 16]; 256],
    mul: [[u8; 256]; 256],
}

static GF: OnceLock<GfTables> = OnceLock::new();

fn tables() -> &'static GfTables {
    GF.get_or_init(|| {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x: u16 = 1;
        for i in 0..255usize {
            exp[i] = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11D;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        let mut mul = [[0u8; 256]; 256];
        let mut mul_lo = [[0u8; 16]; 256];
        let mut mul_hi = [[0u8; 16]; 256];
        for a in 1..256usize {
            let la = log[a] as usize;
            for b in 1..256usize {
                mul[a][b] = exp[la + log[b] as usize];
            }
            for j in 0..16usize {
                mul_lo[a][j] = mul[a][j];
                mul_hi[a][j] = mul[a][j << 4];
            }
        }
        GfTables {
            exp,
            log,
            mul_lo,
            mul_hi,
            mul,
        }
    })
}

#[inline]
fn gf_mul(t: &GfTables, a: u8, b: u8) -> u8 {
    t.mul[a as usize][b as usize]
}

#[inline]
fn gf_inv(t: &GfTables, a: u8) -> u8 {
    debug_assert!(a != 0);
    t.exp[255 - t.log[a as usize] as usize]
}

/// Cauchy matrix entry `C[parity_idx][data_idx]` — independent of total K/R as long as both <= 128.
#[inline]
fn cauchy_coeff(t: &GfTables, parity_idx: usize, data_idx: usize) -> u8 {
    debug_assert!(parity_idx < 128 && data_idx < 128);
    gf_inv(t, (parity_idx as u8) ^ (128u8 + data_idx as u8))
}

#[inline]
fn xor_slice(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let a = u64::from_ne_bytes(dst[i..i + 8].try_into().unwrap());
        let b = u64::from_ne_bytes(src[i..i + 8].try_into().unwrap());
        dst[i..i + 8].copy_from_slice(&(a ^ b).to_ne_bytes());
        i += 8;
    }
    while i < n {
        dst[i] ^= src[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_add_slice_avx2(dst: &mut [u8], src: &[u8], lo_tbl: &[u8; 16], hi_tbl: &[u8; 16]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let t_lo128 = _mm_loadu_si128(lo_tbl.as_ptr() as *const __m128i);
    let t_hi128 = _mm_loadu_si128(hi_tbl.as_ptr() as *const __m128i);
    let t_lo = _mm256_broadcastsi128_si256(t_lo128);
    let t_hi = _mm256_broadcastsi128_si256(t_hi128);
    let mask_0f = _mm256_set1_epi8(0x0f);

    let mut i = 0usize;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    while i + 32 <= n {
        let v = _mm256_loadu_si256(sp.add(i) as *const __m256i);
        let lo = _mm256_and_si256(v, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        let prod = _mm256_xor_si256(_mm256_shuffle_epi8(t_lo, lo), _mm256_shuffle_epi8(t_hi, hi));
        let cur = _mm256_loadu_si256(dp.add(i) as *const __m256i);
        _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_xor_si256(cur, prod));
        i += 32;
    }
    while i < n {
        let b = *sp.add(i);
        let p = lo_tbl[(b & 0x0f) as usize] ^ hi_tbl[(b >> 4) as usize];
        *dp.add(i) ^= p;
        i += 1;
    }
}

/// Computes `dst[i] ^= gf_mul(coeff, src[i])` for `i in 0..min(dst.len(), src.len())`.
/// Trailing bytes beyond `src.len()` are implicitly treated as zero.
pub fn mul_add_slice(dst: &mut [u8], src: &[u8], coeff: u8) {
    if coeff == 0 || src.is_empty() || dst.is_empty() {
        return;
    }
    if coeff == 1 {
        xor_slice(dst, src);
        return;
    }
    let t = tables();
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified at runtime; slices are bounded by `n`.
        unsafe {
            mul_add_slice_avx2(
                &mut dst[..n],
                &src[..n],
                &t.mul_lo[coeff as usize],
                &t.mul_hi[coeff as usize],
            );
        }
        return;
    }
    let row = &t.mul[coeff as usize];
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d ^= row[s as usize];
    }
}

/// Encodes `parity_count` parity shards (each `shard_len` bytes) from `data_shards`.
///
/// Any data shard shorter than `shard_len` (such as a frame's final fragment) is implicitly
/// zero-padded to `shard_len`. `parity_out` must have length `>= parity_count * shard_len` and
/// will be overwritten with contiguous `[parity_0 | parity_1 | ... | parity_{R-1}]`.
pub fn encode_parity(
    data_shards: &[&[u8]],
    shard_len: usize,
    parity_count: usize,
    parity_out: &mut [u8],
) {
    let k = data_shards.len();
    debug_assert!(k >= 1 && k <= FEC_MAX_DATA_SHARDS);
    debug_assert!(parity_count >= 1 && parity_count <= FEC_MAX_PARITY_SHARDS);
    debug_assert!(parity_out.len() >= parity_count * shard_len);
    let t = tables();
    parity_out[..parity_count * shard_len].fill(0);
    for r in 0..parity_count {
        let p_dst = &mut parity_out[r * shard_len..(r + 1) * shard_len];
        for (idx, shard) in data_shards.iter().enumerate() {
            let coeff = cauchy_coeff(t, r, idx);
            mul_add_slice(p_dst, shard, coeff);
        }
    }
}

/// Inverts an `m x m` matrix over GF(256) in place via Gauss-Jordan elimination.
/// Returns `None` if singular (cannot happen for valid distinct Cauchy rows/cols).
fn invert_matrix(mat: &mut [u8], m: usize, t: &GfTables) -> Option<Vec<u8>> {
    let mut inv = vec![0u8; m * m];
    for i in 0..m {
        inv[i * m + i] = 1;
    }
    for col in 0..m {
        let mut pivot = col;
        while pivot < m && mat[pivot * m + col] == 0 {
            pivot += 1;
        }
        if pivot == m {
            return None;
        }
        if pivot != col {
            for c in 0..m {
                mat.swap(col * m + c, pivot * m + c);
                inv.swap(col * m + c, pivot * m + c);
            }
        }
        let diag = mat[col * m + col];
        if diag != 1 {
            let inv_diag = gf_inv(t, diag);
            for c in 0..m {
                mat[col * m + c] = gf_mul(t, mat[col * m + c], inv_diag);
                inv[col * m + c] = gf_mul(t, inv[col * m + c], inv_diag);
            }
        }
        for row in 0..m {
            if row == col {
                continue;
            }
            let factor = mat[row * m + col];
            if factor == 0 {
                continue;
            }
            for c in 0..m {
                let mv = mat[col * m + c];
                if mv != 0 {
                    mat[row * m + c] ^= gf_mul(t, factor, mv);
                }
                let iv = inv[col * m + c];
                if iv != 0 {
                    inv[row * m + c] ^= gf_mul(t, factor, iv);
                }
            }
        }
    }
    Some(inv)
}

/// Recovers missing data shards for a single FEC group using received data and parity shards.
///
/// - `data_count`: `K` (`1..=FEC_MAX_DATA_SHARDS`)
/// - `shard_len`: full shard length (`chunk_size`)
/// - `present_data`: slice of `(local_idx, data_slice)` where `local_idx < data_count`;
///   a shorter final shard is implicitly zero-padded to `shard_len`.
/// - `missing_data`: sorted unique missing local indices (`1 <= M <= present_parity.len()`).
/// - `present_parity`: slice of `(parity_idx, parity_slice)` where each `parity_slice.len() == shard_len`.
///
/// Returns `Some(Vec<Vec<u8>>)` containing the recovered `shard_len`-byte buffers aligned 1:1 with
/// `missing_data`, or `None` if inputs are insufficient or malformed.
pub fn decode_missing(
    data_count: usize,
    shard_len: usize,
    present_data: &[(usize, &[u8])],
    missing_data: &[usize],
    present_parity: &[(u8, &[u8])],
) -> Option<Vec<Vec<u8>>> {
    let m = missing_data.len();
    if m == 0
        || data_count == 0
        || data_count > FEC_MAX_DATA_SHARDS
        || m > FEC_MAX_PARITY_SHARDS
        || present_parity.len() < m
    {
        return None;
    }
    let t = tables();
    // Use the first `m` distinct parity shards.
    let used_parity = &present_parity[..m];
    let mut syndromes: Vec<Vec<u8>> = Vec::with_capacity(m);
    for &(r, p_bytes) in used_parity {
        if r as usize >= FEC_MAX_PARITY_SHARDS || p_bytes.len() < shard_len {
            return None;
        }
        let mut syn = p_bytes[..shard_len].to_vec();
        for &(k, d_bytes) in present_data {
            if k >= data_count {
                return None;
            }
            let coeff = cauchy_coeff(t, r as usize, k);
            mul_add_slice(&mut syn, d_bytes, coeff);
        }
        syndromes.push(syn);
    }

    // Build M x M Cauchy submatrix A[i][j] = C[r_i][missing_data[j]] and invert it.
    let mut a = vec![0u8; m * m];
    for i in 0..m {
        let r = used_parity[i].0 as usize;
        for (j, &miss_k) in missing_data.iter().enumerate() {
            if miss_k >= data_count {
                return None;
            }
            a[i * m + j] = cauchy_coeff(t, r, miss_k);
        }
    }
    let a_inv = invert_matrix(&mut a, m, t)?;

    // Recover each missing shard: X[j] = sum_i A_inv[j][i] * syndrome[i].
    let mut out = vec![vec![0u8; shard_len]; m];
    for j in 0..m {
        for i in 0..m {
            let coeff = a_inv[j * m + i];
            mul_add_slice(&mut out[j], &syndromes[i], coeff);
        }
    }
    Some(out)
}

/// One FEC super-block covering contiguous fragment indices `[start..end)` partitioned into
/// `stride` interleaved RS lanes so consecutive burst losses spread evenly across groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FecSuperBlock {
    pub start: usize,
    pub end: usize,
    pub stride: usize,
}

impl FecSuperBlock {
    /// Returns `(group_start, data_count)` for interleaved `lane` in `0..self.stride`.
    #[inline]
    pub fn lane(&self, lane: usize) -> (usize, usize) {
        debug_assert!(lane < self.stride);
        let sb_len = self.end - self.start;
        let group_start = self.start + lane;
        let data_count = (sb_len - 1 - lane) / self.stride + 1;
        (group_start, data_count)
    }
}

/// Plans contiguous (`stride = 1`) or interleaved (`stride = 2 | 4`) FEC super-blocks covering
/// `0..total_pkts`.
///
/// Interleaving spreads a consecutive burst loss of `B` packets across `stride` independent RS
/// groups (`<= ceil(B / stride)` erasures per group) at zero additional bandwidth overhead.
pub fn plan_fec_superblocks(total_pkts: usize, allow_interleave: bool) -> Vec<FecSuperBlock> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    // Cap interleaved super-blocks at 96 packets (4 lanes x 24 data shards) so parity shards
    // arrive promptly without waiting for a huge frame tail.
    const INTERLEAVED_SUPER_MAX: usize = 96;
    while pos < total_pkts {
        let rem = total_pkts - pos;
        let sb_len = if allow_interleave && rem >= 12 {
            rem.min(INTERLEAVED_SUPER_MAX)
        } else {
            rem.min(FEC_MAX_DATA_SHARDS)
        };
        let stride = if !allow_interleave {
            1
        } else if sb_len >= 32 {
            4
        } else if sb_len >= 12 {
            2
        } else {
            1
        };
        out.push(FecSuperBlock {
            start: pos,
            end: pos + sb_len,
            stride,
        });
        pos += sb_len;
    }
    out
}

/// Adaptive FEC + tail-duplication controller on the host send path.
///
/// Stays completely silent (`0` parity packets) on clean wired LANs, ramps up immediately when
/// NACKs or telemetry report loss, and caps redundancy at 25% so heavy congestion isn't amplified.
pub struct FecController {
    /// Optional fixed percentage override from `UULAN_FEC_PERCENT` (0..=50).
    env_override_pct: Option<u32>,
    /// Smoothed loss fraction from telemetry and NACK observations (`0.0..=1.0`).
    loss_ewma: f64,
    /// Last telemetry `(expected, missing)` baseline for delta calculation.
    prev_telem: Option<(u32, u32)>,
    /// Recent packet counts for fast NACK-driven loss estimation between 500 ms telemetry reports.
    window_start: Instant,
    window_sent_pkts: u64,
    window_nack_pkts: u64,
    last_nack_at: Option<Instant>,
}

const LOSS_DECAY_IDLE: Duration = Duration::from_secs(3);
const MAX_ADAPTIVE_RATIO: f64 = 0.25;

impl FecController {
    pub fn new(now: Instant) -> Self {
        let env_override_pct = std::env::var("UULAN_FEC_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|p| p.min(50));
        Self::with_override(now, env_override_pct)
    }

    pub fn with_override(now: Instant, env_override_pct: Option<u32>) -> Self {
        Self {
            env_override_pct,
            loss_ewma: 0.0,
            prev_telem: None,
            window_start: now,
            window_sent_pkts: 0,
            window_nack_pkts: 0,
            last_nack_at: None,
        }
    }

    pub fn reset(&mut self, now: Instant) {
        self.loss_ewma = 0.0;
        self.prev_telem = None;
        self.window_start = now;
        self.window_sent_pkts = 0;
        self.window_nack_pkts = 0;
        self.last_nack_at = None;
    }

    pub fn note_sent_pkts(&mut self, pkts: usize, now: Instant) {
        self.window_sent_pkts = self.window_sent_pkts.saturating_add(pkts as u64);
        self.maybe_roll_window(now);
    }

    /// Immediate signal when the viewer NACKs missing packets: reacts in < 1 RTT without waiting
    /// for the 500 ms telemetry cadence.
    pub fn on_nack(&mut self, missing_pkts: usize, now: Instant) {
        let m = missing_pkts.max(1) as u64;
        self.window_nack_pkts = self.window_nack_pkts.saturating_add(m);
        self.last_nack_at = Some(now);
        let denom = self.window_sent_pkts.max(m).max(20) as f64;
        let inst_loss = (self.window_nack_pkts as f64 / denom).min(0.5);
        // Fast attack so the very next frame gets FEC protection.
        self.loss_ewma = self.loss_ewma.max(inst_loss.max(0.015));
        self.maybe_roll_window(now);
    }

    /// Authoritative loss update from 500 ms `U_TELEMETRY` counters.
    pub fn on_telemetry(&mut self, expected: u32, missing: u32, now: Instant) {
        let Some((prev_exp, prev_miss)) = self.prev_telem.replace((expected, missing)) else {
            return;
        };
        let dexp = expected.wrapping_sub(prev_exp);
        let dmiss = missing.wrapping_sub(prev_miss).min(dexp);
        if dexp < 10 {
            return;
        }
        let sample = dmiss as f64 / dexp as f64;
        if sample > self.loss_ewma {
            // Fast rise
            self.loss_ewma = 0.6 * sample + 0.4 * self.loss_ewma;
        } else {
            // Gentle decay
            self.loss_ewma = 0.35 * sample + 0.65 * self.loss_ewma;
        }
        if self.loss_ewma < 0.0005 {
            self.loss_ewma = 0.0;
        }
        let _ = now;
    }

    fn maybe_roll_window(&mut self, now: Instant) {
        if now.saturating_duration_since(self.window_start) >= Duration::from_millis(500) {
            if self.window_nack_pkts == 0 {
                // Clean 500 ms window: decay smoothly toward 0.
                self.loss_ewma *= 0.6;
                if self.loss_ewma < 0.0005 {
                    self.loss_ewma = 0.0;
                }
            }
            self.window_start = now;
            self.window_sent_pkts = 0;
            self.window_nack_pkts = 0;
        }
    }

    pub fn loss_rate(&self, now: Instant) -> f64 {
        let recent_nack = self
            .last_nack_at
            .is_some_and(|t| now.saturating_duration_since(t) < LOSS_DECAY_IDLE);
        if !recent_nack && self.loss_ewma < 0.001 {
            0.0
        } else {
            self.loss_ewma
        }
    }

    /// Number of RS parity shards `R` to attach to a FEC group of `k` data shards (`0` = disabled).
    pub fn parity_for_group(&self, k: usize, is_key: bool, now: Instant) -> usize {
        if k < 2 {
            return 0;
        }
        let k = k.min(FEC_MAX_DATA_SHARDS);
        let max_r = FEC_MAX_PARITY_SHARDS.min(k.div_ceil(2));
        if let Some(pct) = self.env_override_pct {
            if pct == 0 {
                return 0;
            }
            let r = ((k * pct as usize).div_ceil(100)).max(1);
            return r.min(max_r);
        }
        let loss = self.loss_rate(now);
        let recent_nack = self
            .last_nack_at
            .is_some_and(|t| now.saturating_duration_since(t) < LOSS_DECAY_IDLE);
        if loss < 0.001 && !recent_nack {
            return 0;
        }
        let eff_ratio = (loss * 1.6).min(MAX_ADAPTIVE_RATIO);
        let mut r = (k as f64 * eff_ratio).ceil() as usize;
        if recent_nack || is_key {
            r = r.max(1);
        }
        r.min(max_r)
    }

    /// Number of UEP RS parity shards protecting PyroWave's critical Level 4 prefix (`0..crit_pkts`).
    ///
    /// Returns `0` when `crit_pkts < 2` (single critical packet uses temporal duplication instead) or
    /// when `UULAN_FEC_PERCENT=0`. On lossy links ramps higher than normal data so Level 4 survives
    /// burst loss and keeps `allow_partial` decoding smoothly.
    pub fn uep_crit_parity(&self, crit_pkts: usize, now: Instant) -> usize {
        if crit_pkts < 2 {
            return 0;
        }
        let k = crit_pkts.min(FEC_MAX_DATA_SHARDS);
        let max_r = FEC_MAX_PARITY_SHARDS.min(k);
        if let Some(pct) = self.env_override_pct {
            if pct == 0 {
                return 0;
            }
            let r = ((k * pct as usize).div_ceil(100)).max(1);
            return r.min(max_r);
        }
        let loss = self.loss_rate(now);
        let recent_nack = self
            .last_nack_at
            .is_some_and(|t| now.saturating_duration_since(t) < LOSS_DECAY_IDLE);
        if loss >= 0.001 || recent_nack {
            self.parity_for_group(k, true, now).max(2).min(max_r)
        } else {
            // Even on clean links, 1 tiny parity shard shields multi-packet Level 4 prefixes
            // (e.g. 4K keyframes) from single-packet drops without doubling all critical packets.
            1.min(max_r)
        }
    }

    /// Number of duplicate tail packets to transmit at the end of a frame (P0 tail protection).
    ///
    /// Tail packets cannot be detected by `kPacketThreshold` on same-frame packets, so protecting
    /// them removes the longest tail-latency spikes on keyframes and lossy Wi-Fi links.
    pub fn tail_dup_count(&self, is_key: bool, pyrowave: bool, now: Instant) -> usize {
        let loss = self.loss_rate(now);
        let recent_nack = self
            .last_nack_at
            .is_some_and(|t| now.saturating_duration_since(t) < LOSS_DECAY_IDLE);
        if loss >= 0.03 {
            2
        } else if recent_nack || loss >= 0.002 {
            1
        } else if is_key && !pyrowave {
            // Inter-frame keyframes are rare and high-value: always protect their tail packet.
            1
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_shards(k: usize, shard_len: usize, last_len: usize) -> Vec<Vec<u8>> {
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let len = if i + 1 == k { last_len } else { shard_len };
            let mut s = vec![0u8; len];
            for b in &mut s {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *b = state as u8;
            }
            out.push(s);
        }
        out
    }

    #[test]
    fn mul_add_matches_scalar_across_lengths_and_coeffs() {
        let t = tables();
        for len in [1, 7, 16, 31, 32, 33, 64, 137, 1376, 4096] {
            let src: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            for coeff in [0u8, 1, 2, 3, 17, 127, 128, 255] {
                let mut got: Vec<u8> = (0..len).map(|i| ((i * 29 + 5) & 0xff) as u8).collect();
                let mut want = got.clone();
                mul_add_slice(&mut got, &src, coeff);
                for i in 0..len {
                    want[i] ^= gf_mul(t, coeff, src[i]);
                }
                assert_eq!(got, want, "len={len} coeff={coeff}");
            }
        }
    }

    #[test]
    fn rs_roundtrip_recovers_multi_erasures_including_short_last_shard() {
        let k = 24usize;
        let r = 6usize;
        let shard_len = 1368usize;
        let last_len = 417usize;
        let shards = make_shards(k, shard_len, last_len);
        let refs: Vec<&[u8]> = shards.iter().map(|s| s.as_slice()).collect();
        let mut parity = vec![0u8; r * shard_len];
        encode_parity(&refs, shard_len, r, &mut parity);

        // Lose 6 data shards including index 0 and the shorter last shard (k - 1).
        let missing = [0usize, 3, 7, 15, 22, k - 1];
        let present_data: Vec<(usize, &[u8])> = shards
            .iter()
            .enumerate()
            .filter(|(i, _)| !missing.contains(i))
            .map(|(i, s)| (i, s.as_slice()))
            .collect();
        let present_parity: Vec<(u8, &[u8])> = (0..r)
            .map(|p| (p as u8, &parity[p * shard_len..(p + 1) * shard_len]))
            .collect();

        let recovered = decode_missing(k, shard_len, &present_data, &missing, &present_parity)
            .expect("RS decode should succeed for M == R erasures");
        assert_eq!(recovered.len(), missing.len());
        for (&idx, rec) in missing.iter().zip(&recovered) {
            if idx + 1 == k {
                assert_eq!(&rec[..last_len], shards[idx].as_slice());
                assert!(rec[last_len..].iter().all(|&b| b == 0));
            } else {
                assert_eq!(rec.as_slice(), shards[idx].as_slice());
            }
        }
    }

    #[test]
    fn rs_recovers_with_subset_of_non_contiguous_parity_shards() {
        let k = 48usize;
        let r = 12usize;
        let shard_len = 1400usize;
        let shards = make_shards(k, shard_len, 100);
        let refs: Vec<&[u8]> = shards.iter().map(|s| s.as_slice()).collect();
        let mut parity = vec![0u8; r * shard_len];
        encode_parity(&refs, shard_len, r, &mut parity);

        // Lose 4 data shards, and also lose parity shards 0, 1, 4, 6, 8, 9, 10, 11 (only 2, 3, 5, 7 survive).
        let missing = [1usize, 12, 33, 47];
        let present_data: Vec<(usize, &[u8])> = shards
            .iter()
            .enumerate()
            .filter(|(i, _)| !missing.contains(i))
            .map(|(i, s)| (i, s.as_slice()))
            .collect();
        let surviving_p = [2u8, 3, 5, 7];
        let present_parity: Vec<(u8, &[u8])> = surviving_p
            .iter()
            .map(|&p| (p, &parity[p as usize * shard_len..(p as usize + 1) * shard_len]))
            .collect();

        let recovered = decode_missing(k, shard_len, &present_data, &missing, &present_parity)
            .expect("RS decode should succeed with any M parity shards");
        assert_eq!(&recovered[0][..], shards[1].as_slice());
        assert_eq!(&recovered[1][..], shards[12].as_slice());
        assert_eq!(&recovered[2][..], shards[33].as_slice());
        assert_eq!(&recovered[3][..100], shards[47].as_slice());
    }

    #[test]
    fn fec_controller_silent_on_clean_link_and_ramps_on_nack() {
        let t0 = Instant::now();
        let mut ctrl = FecController::with_override(t0, None);
        // Clean link: 0 parity, keyframe still gets 1 tail dup for H.264/HEVC.
        assert_eq!(ctrl.parity_for_group(20, false, t0), 0);
        assert_eq!(ctrl.parity_for_group(20, true, t0), 0);
        assert_eq!(ctrl.tail_dup_count(false, false, t0), 0);
        assert_eq!(ctrl.tail_dup_count(true, false, t0), 1);
        assert_eq!(ctrl.tail_dup_count(true, true, t0), 0);

        // Sudden packet loss via NACK -> instant FEC activation + tail dup.
        ctrl.note_sent_pkts(50, t0);
        ctrl.on_nack(2, t0 + Duration::from_millis(10));
        let t1 = t0 + Duration::from_millis(20);
        assert!(ctrl.parity_for_group(20, false, t1) >= 1);
        assert!(ctrl.tail_dup_count(false, true, t1) >= 1);

        // After clean telemetry and idle decay, FEC returns to 0.
        ctrl.on_telemetry(1000, 0, t1);
        let t2 = t0 + Duration::from_secs(5);
        for step in 1..=10 {
            let ts = t2 + Duration::from_millis(500 * step);
            ctrl.on_telemetry(1000 + step as u32 * 500, 0, ts);
            ctrl.note_sent_pkts(500, ts);
        }
        let t3 = t2 + Duration::from_secs(6);
        assert_eq!(ctrl.parity_for_group(20, false, t3), 0);
    }

    #[test]
    fn interleaved_superblocks_recover_eight_consecutive_burst_losses() {
        let total = 64usize;
        let shard_len = 1368usize;
        let last_len = 511usize;
        let shards = make_shards(total, shard_len, last_len);
        let sbs = plan_fec_superblocks(total, true);
        assert_eq!(sbs.len(), 1);
        assert_eq!(sbs[0].stride, 4);

        // Drop 8 consecutive packets (10..18) — a burst loss that breaks contiguous R=2 FEC,
        // but spreads to only 2 erasures per lane across 4 interleaved lanes.
        let burst: Vec<usize> = (10..18).collect();
        for lane in 0..sbs[0].stride {
            let (start, k) = sbs[0].lane(lane);
            let lane_indices: Vec<usize> = (0..k).map(|l| start + l * sbs[0].stride).collect();
            let lane_refs: Vec<&[u8]> = lane_indices.iter().map(|&i| shards[i].as_slice()).collect();
            let r = 2usize;
            let mut parity = vec![0u8; r * shard_len];
            encode_parity(&lane_refs, shard_len, r, &mut parity);

            let mut present_data = Vec::new();
            let mut missing_local = Vec::new();
            for (local, &gidx) in lane_indices.iter().enumerate() {
                if burst.contains(&gidx) {
                    missing_local.push(local);
                } else {
                    present_data.push((local, shards[gidx].as_slice()));
                }
            }
            assert_eq!(missing_local.len(), 2);
            let present_parity: Vec<(u8, &[u8])> = (0..r)
                .map(|p| (p as u8, &parity[p * shard_len..(p + 1) * shard_len]))
                .collect();
            let rec = decode_missing(k, shard_len, &present_data, &missing_local, &present_parity)
                .expect("each interleaved lane should recover its 2 erasures in 0 RTT");
            for (&local, buf) in missing_local.iter().zip(&rec) {
                let gidx = lane_indices[local];
                assert_eq!(buf.as_slice(), shards[gidx].as_slice());
            }
        }
    }
}

mod far_rs {
//! Repair packets sent along with a frame on a far link, where asking for a lost one again takes a
//! whole round trip: any `e` lost fragments of a block come back from any `e` of its repair packets
//! (Reed-Solomon over GF(256) with a Cauchy matrix).
//!
//! Fragment `i` of a frame is in block `i % blocks`, repair packet `j` in block `j % blocks` (its row
//! `j / blocks`), so that packets lost one after another hit different blocks.

/// Fragments and repair packets of one block: their numbers must stay apart in GF(256).
pub const MAX_BLOCK: usize = 128;
pub const MAX_ROWS: usize = 64;

const EXP: [u8; 512] = tables().0;
const LOG: [u8; 256] = tables().1;

const fn tables() -> ([u8; 512], [u8; 256]) {
    let (mut exp, mut log) = ([0u8; 512], [0u8; 256]);
    let (mut x, mut i) = (1u16, 0);
    while i < 255 {
        exp[i] = x as u8;
        exp[i + 255] = x as u8;
        log[x as usize] = i as u8;
        x <<= 1;
        if x & 0x100 != 0 {
            x ^= 0x11D;
        }
        i += 1;
    }
    (exp, log)
}

fn mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 { 0 } else { EXP[LOG[a as usize] as usize + LOG[b as usize] as usize] }
}

fn inv(a: u8) -> u8 {
    EXP[255 - LOG[a as usize] as usize]
}

/// What fragment `k` of a block counts for in its repair packet `row`.
fn weight(row: usize, k: usize) -> u8 {
    inv((255 - row) as u8 ^ k as u8)
}

/// `to` += `from` * `c`.
fn add(to: &mut [u8], from: &[u8], c: u8) {
    if c == 0 {
        return;
    }
    let (mut lo, mut hi) = ([0u8; 16], [0u8; 16]);
    for i in 0..16 {
        lo[i] = mul(c, i as u8);
        hi[i] = mul(c, (i as u8) << 4);
    }
    for (t, f) in to.iter_mut().zip(from) {
        *t ^= lo[(f & 15) as usize] ^ hi[(f >> 4) as usize];
    }
}

/// How many blocks a frame of `count` fragments is cut into.
pub fn blocks(count: usize) -> usize {
    count.div_ceil(MAX_BLOCK)
}

/// The repair packets of a frame: `rows` for each block. As long as a fragment (the whole frame, if
/// that is shorter).
pub fn repair(data: &[u8], unit: usize, rows: usize) -> Vec<Vec<u8>> {
    let blocks = blocks(data.len().div_ceil(unit).max(1));
    let mut out = vec![vec![0u8; data.len().min(unit)]; blocks * rows];
    for (i, fragment) in data.chunks(unit).enumerate() {
        for row in 0..rows {
            add(&mut out[row * blocks + i % blocks], fragment, weight(row, i / blocks));
        }
    }
    out
}

/// Gets the lost fragments of block `b` back into `data` (all fragments `unit` long, what isn't
/// there 0) with `repair`: packets of that block and their rows. False: too few of them.
pub fn recover(data: &mut [u8], unit: usize, have: &[bool], blocks: usize, b: usize, repair: &[(usize, &[u8])]) -> bool {
    let lost: Vec<usize> = (b..have.len()).step_by(blocks).filter(|&i| !have[i]).collect();
    let n = lost.len();
    if n == 0 || repair.len() < n || have.len().div_ceil(blocks) > MAX_BLOCK || repair.iter().any(|(r, _)| *r >= MAX_ROWS) {
        return n == 0;
    }
    // What the lost ones add up to in each repair packet.
    let mut sums: Vec<Vec<u8>> = repair[..n]
        .iter()
        .map(|&(row, p)| {
            let mut s = vec![0u8; unit];
            s[..p.len().min(unit)].copy_from_slice(&p[..p.len().min(unit)]);
            for i in (b..have.len()).step_by(blocks).filter(|&i| have[i]) {
                add(&mut s, &data[i * unit..(i + 1) * unit], weight(row, i / blocks));
            }
            s
        })
        .collect();
    // Solved for each of them (Gauss-Jordan; every square part of a Cauchy matrix can be).
    let mut m: Vec<Vec<u8>> = repair[..n].iter().map(|&(row, _)| lost.iter().map(|&i| weight(row, i / blocks)).collect()).collect();
    for c in 0..n {
        let Some(p) = (c..n).find(|&r| m[r][c] != 0) else { return false };
        m.swap(c, p);
        sums.swap(c, p);
        let k = inv(m[c][c]);
        m[c].iter_mut().for_each(|x| *x = mul(*x, k));
        let mut scaled = vec![0u8; unit];
        add(&mut scaled, &sums[c], k);
        sums[c] = scaled;
        let (row, sum) = (m[c].clone(), sums[c].clone());
        for r in (0..n).filter(|&r| r != c) {
            let k = m[r][c];
            add(&mut m[r], &row, k);
            add(&mut sums[r], &sum, k);
        }
    }
    for (i, s) in lost.iter().zip(sums) {
        data[i * unit..(i + 1) * unit].copy_from_slice(&s);
    }
    true
}

/// The most that repairing may take: half as much as the picture, and three quarters on a link that
/// loses really many. Where that isn't enough, more of it would only leave less for the picture.
pub fn most_rows(k: usize, loss: f64) -> usize {
    let most = if loss > 0.08 { (3 * k).div_ceil(4) } else { k.div_ceil(2) };
    most.clamp(1, MAX_ROWS)
}

/// How much a round trip for a lost packet hurts, next to one of 50 ms.
pub fn trips(rtt_us: u64) -> f64 {
    (rtt_us as f64 / 50_000.0).clamp(1.0, 4.0)
}

/// Repair packets for a block of `k` fragments on a link that loses `loss` (0..1) of them, so that
/// about one frame in 100 still needs more; one in 1000 for a keyframe (`key`), and the fewer the
/// longer the round trip is that each of them takes. At least one, at most [`most_rows`].
pub fn rows_for(k: usize, loss: f64, key: bool, rtt_us: u64) -> usize {
    // Losses come in bunches, and the measure lags behind.
    let p = (loss * 1.5).clamp(0.005, 0.25);
    let enough = 1.0 - (0.01 / trips(rtt_us).powi(2)).min(if key { 0.001 } else { 0.01 });
    let most = most_rows(k, loss);
    (1..most).find(|&rows| {
        let n = (k + rows) as f64;
        // P(at most `rows` of n lost)
        let mut term = (1.0 - p).powf(n);
        let mut sum = term;
        for i in 0..rows {
            term *= (n - i as f64) / (i as f64 + 1.0) * p / (1.0 - p);
            sum += term;
        }
        sum >= enough
    })
    .unwrap_or(most)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_loss_up_to_the_repair_packets_comes_back() {
        let mut rng = 0x1234_5678_9ABC_DEFFu64;
        let mut next = |n: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 8) as usize % n
        };
        for (len, unit, rows) in [(1usize, 1176usize, 1usize), (900, 1376, 1), (1376, 1376, 1), (20_000, 1376, 3), (176_128, 1376, 9), (400_001, 1176, 20)] {
            let data: Vec<u8> = (0..len).map(|_| next(256) as u8).collect();
            let count = len.div_ceil(unit);
            let blocks = blocks(count);
            let packets = repair(&data, unit, rows);
            assert_eq!(packets.len(), blocks * rows);
            for _ in 0..20 {
                let mut have = vec![true; count];
                let mut got = data.clone();
                got.resize(count * unit, 0);
                let mut kept: Vec<usize> = (0..packets.len()).collect();
                // As many lost as can be, fragments and repair packets.
                for b in 0..blocks {
                    let members: Vec<usize> = (b..count).step_by(blocks).collect();
                    let mut gone = 0;
                    while gone < rows {
                        if next(3) == 0 {
                            let j = next(rows) * blocks + b;
                            if kept.contains(&j) {
                                kept.retain(|x| *x != j);
                                gone += 1;
                            }
                        } else if members.iter().any(|&i| have[i]) {
                            let i = members[next(members.len())];
                            if std::mem::take(&mut have[i]) {
                                got[i * unit..(i + 1) * unit].fill(0);
                                gone += 1;
                            }
                        } else {
                            break;
                        }
                    }
                }
                for b in 0..blocks {
                    let of_block: Vec<(usize, &[u8])> =
                        kept.iter().filter(|j| **j % blocks == b).map(|&j| (j / blocks, &packets[j][..])).collect();
                    assert!(recover(&mut got, unit, &have, blocks, b, &of_block));
                }
                assert!(got[..len] == data[..], "{len} bytes");
            }
        }
        // One more than that: not made up.
        let packets = repair(&[7; 3000], 1000, 1);
        assert!(!recover(&mut [0; 3000], 1000, &[false, false, true], 1, 0, &[(0, &packets[0])]));
    }

    #[test]
    fn more_loss_more_repair_packets() {
        assert_eq!([1, 2, 14, 60].map(|k| rows_for(k, 0.0, false, 50_000)), [1, 1, 1, 2]);
        let at = |loss| rows_for(14, loss, false, 50_000);
        assert!(at(0.01) == 2 && (2..=3).contains(&at(0.03)) && at(0.05) > at(0.02) && at(0.08) <= 7 && at(0.3) == 11, "{:?}", [0.01, 0.02, 0.03, 0.05].map(at));
        assert!(rows_for(100, 0.02, true, 0) > rows_for(100, 0.02, false, 0));
        assert!(rows_for(20, 0.02, false, 200_000) > rows_for(20, 0.02, false, 60_000));
    }

    /// What it costs, `cargo test --release -p uulan-core fec_speed -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn fec_speed() {
        let data = vec![7u8; 40_000];
        let t = std::time::Instant::now();
        for _ in 0..1000 {
            std::hint::black_box(repair(&data, 1376, 3));
        }
        println!("a frame of 40 KB with 3 repair packets: {:.0} us", t.elapsed().as_micros() as f64 / 1000.0);
    }
}
}

pub use far_rs::{blocks, most_rows, recover, repair, rows_for, trips, MAX_BLOCK, MAX_ROWS};
