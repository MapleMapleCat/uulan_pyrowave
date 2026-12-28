//! HT-PyroPaCo v2 32×32 块级 O(1) 码率估计、打包与解包（与 GPU `ht_pack.comp`/`ht_dequant.comp` 逐比特一致）。
//!
//! # 32×32 块包二进制格式（完全兼容 `uulan_pyrowave::bitstream::BlockHeader`）
//!
//! - `[0..8)`：`BlockHeader`（8 字节小端，`ballot`、`payload_words`、`sequence`、`quant_code`、`block_index`、`is_tdc`）。
//!   - 当 `ballot == 0` 时为显式 TDC CLEAR 块（固定 8 字节，`payload_words == 2`）。
//! - `[8]`：`block_flags`（1 字节）：
//!   - `0x00`：v1 Raw 回退（`N × u16 LE` 控制字、`N × u8` `(qscale<<4 | q_bits)`、MSB-first 4×2 位平面字节、LSB-first 符号位、0..3 B 零填充）；
//!   - `0x01`：HT-PyroPaCo v2（`N × u8` `[qscale:4 | (max_p-1):4]`、`N × u8` 槽字节长、各活跃槽自包含字节对齐流、0..3 B 零填充）；
//!   - 其他取值视为非法标志位。
//! - 单槽自包含流（`flags == 0x01`，LSB-first 位打包，单槽上限 64 B；超限或体积不优于 v1 自动整块回退 v1 Raw）：
//!   1. 按平面 `p = max_p - 1` 递减至 `0`：
//!      - 先写本层已显著系数的行内细化位（按 8×8 光栅顺序）；
//!      - 再写 4×4 零跳过 `tmask`（6-bit VLC）→ 各活跃 4×4 的 2×2 `qmask`（6-bit VLC）→ 各活跃 2×2 未显著位图案（6-bit VLC / 固定短码）；
//!   2. 紧接同一比特流末尾写出全部非零系数符号位（按 8×8 光栅顺序），末尾零填充对齐至整字节。

use uulan_pyrowave::bitstream::{BlockHeader, BLOCK_HEADER_SIZE};
use uulan_pyrowave::dwt::Band;
use uulan_pyrowave::error::{Error, Result};
use uulan_pyrowave::geometry::{BandLayout, Block32Layout};
use uulan_pyrowave::quant::block::{dequantize_coefficient, QuantizedBlock, RD_POINTS};
use uulan_pyrowave::quant::scale::{
    base_quant_code, decode_quant, modify_quant_code, quantize_code_word,
};
use uulan_pyrowave::rdo::Block32Rate;
use uulan_pyrowave::EncodedBlock;

use crate::entropy::{dec_lut_lookup, HT_ENC_U16};

/// `block_flags` 标志位常量。
pub const FLAG_MODE_V1_RAW: u8 = 0x00;
pub const FLAG_MODE_HT_V2: u8 = 0x01;

/// 单槽 HT-v2 流最大字节数（64 B = 16 × u32，匹配 GPU 4.1 KB SLM 缓冲）。
pub const MAX_HT_SLOT_BYTES: usize = 64;

#[inline(always)]
fn sig_row8(lo: u32, hi: u32, y: usize) -> u32 {
    let w = if y < 4 { lo } else { hi };
    (w >> ((y & 3) * 8)) & 0xff
}

#[inline(always)]
fn extract_quad4(lo: u32, hi: u32, tx: usize, ty: usize, qx: usize, qy: usize) -> usize {
    let x0 = tx * 4 + qx * 2;
    let y0 = ty * 4 + qy * 2;
    let r0 = (sig_row8(lo, hi, y0) >> x0) & 3;
    let r1 = (sig_row8(lo, hi, y0 + 1) >> x0) & 3;
    (r0 | (r1 << 2)) as usize
}

#[inline(always)]
fn pack_insig_bits(new4: usize, old4: usize) -> usize {
    let mut insig = (!old4) & 0xf;
    let mut sym = 0usize;
    let mut pos = 0usize;
    while insig != 0 {
        let b = insig.trailing_zeros() as usize;
        insig &= insig - 1;
        sym |= ((new4 >> b) & 1) << pos;
        pos += 1;
    }
    sym
}

#[inline(always)]
fn unpack_insig_bits(sym: usize, old4: usize) -> usize {
    let mut insig = (!old4) & 0xf;
    let mut pat = 0usize;
    let mut pos = 0usize;
    while insig != 0 {
        let b = insig.trailing_zeros() as usize;
        insig &= insig - 1;
        if ((sym >> pos) & 1) != 0 {
            pat |= 1usize << b;
        }
        pos += 1;
    }
    pat
}

/// 将 `QuantizedBlock` 转换为 8×8 行优先位平面掩码（与 GPU `ht_quant.comp` 逐位一致）。
#[inline]
fn slot_bitplanes(blk: &QuantizedBlock, q: u32, max_p: u32) -> ([u32; 16], [u32; 16], u32, u32) {
    let mut pl_lo = [0u32; 16];
    let mut pl_hi = [0u32; 16];
    let mut signs_lo = 0u32;
    let mut signs_hi = 0u32;
    let max_p_usize = (max_p as usize).min(16);
    for s in 0..8usize {
        let bx = 4 * (s >> 2);
        let by = 2 * (s & 3);
        let sb = s * 8;
        for k in 0..8usize {
            let x = bx + (k >> 1);
            let y = by + (k & 1);
            let idx = y * 8 + x;
            let mut m = blk.magnitudes[sb + k] >> q;
            while m != 0 {
                let p = m.trailing_zeros() as usize;
                m &= m - 1;
                if p < max_p_usize {
                    if idx < 32 {
                        pl_lo[p] |= 1u32 << idx;
                    } else {
                        pl_hi[p] |= 1u32 << (idx - 32);
                    }
                }
            }
            if ((blk.signs >> (sb + k)) & 1) != 0 {
                if idx < 32 {
                    signs_lo |= 1u32 << idx;
                } else {
                    signs_hi |= 1u32 << (idx - 32);
                }
            }
        }
    }
    (pl_lo, pl_hi, signs_lo, signs_hi)
}

/// 单个 8×8 槽位的 O(1) `nz(q)` HT-v2 码率估计（零位平面扫描，与 GPU `ht_quant.comp` 一致）。
///
/// 返回每档 `q = 0..16` 的有效槽比特成本（已含槽头，且单调不增）。
#[inline]
pub fn estimate_slot_ht_cost_o1(blk: &QuantizedBlock, band_type: usize) -> [u32; RD_POINTS] {
    let mut out = [0u32; RD_POINTS];
    if blk.code_word == 0 || blk.num_planes == 0 {
        return out;
    }
    let alpha = match band_type {
        0 => 0.90f32,
        1 | 2 => 0.93f32,
        _ => 0.96f32,
    };
    let msb = (blk.num_planes.min(RD_POINTS as u32) - 1) as usize;
    let mut nz = [0u32; RD_POINTS + 1];
    let mut v1_slot_bits = [0u32; RD_POINTS];
    for q in 0..=msb {
        let cw = quantize_code_word(blk.code_word, q as u32);
        if (cw & 0xffff) == 0 {
            continue;
        }
        let pb = QuantizedBlock::plane_bytes_for_code(cw) as u32;
        let cb = blk.cost_bits[q];
        nz[q] = cb.saturating_sub(pb * 8);
        v1_slot_bits[q] = cb + 24;
    }

    let mut cum_bits = 0.0f32;
    for b in (0..=msb).rev() {
        let prev = nz[b + 1];
        let cur = nz[b];
        let new_sig = cur.saturating_sub(prev) as f32;
        let n_insig = (64u32.saturating_sub(prev)) as f32;
        let n_ref = prev as f32;
        let h_sig = if new_sig > 0.0 && new_sig < n_insig {
            let p = new_sig / n_insig;
            let q1 = 1.0 - p;
            alpha * n_insig * (-p * p.log2() - q1 * q1.log2())
        } else if new_sig == 0.0 && n_insig > 0.0 {
            1.5
        } else {
            0.0
        };
        cum_bits += n_ref + h_sig;
        if v1_slot_bits[b] != 0 {
            let payload_bits = cum_bits.ceil() as u32 + cur + 4;
            let ht_bits = if payload_bits <= (MAX_HT_SLOT_BYTES as u32) * 8 {
                16 + payload_bits
            } else {
                v1_slot_bits[b]
            };
            out[b] = ht_bits.min(v1_slot_bits[b]);
        }
    }
    for q in 1..RD_POINTS {
        if out[q] > out[q - 1] {
            out[q] = out[q - 1];
        }
    }
    out
}

/// 聚合 16 个 8×8 槽为 32×32 块的率失真曲线（O(1) `nz(q)` 估计，与 GPU RDO 同源）。
pub fn analyze_block32_rate(slots: &[QuantizedBlock], band_type: usize) -> Block32Rate {
    debug_assert_eq!(slots.len(), 16);
    let mut slot_est = [[0u32; RD_POINTS]; 16];
    for s in 0..16 {
        if slots[s].code_word != 0 {
            slot_est[s] = estimate_slot_ht_cost_o1(&slots[s], band_type);
        }
    }

    let mut rate = Block32Rate::default();
    for q in 0..RD_POINTS {
        let mut total_bits = 0u32;
        let mut dist = 0.0f32;
        for s in 0..16 {
            let blk = &slots[s];
            let idx = (q as u32).min(blk.num_planes) as usize;
            let pt = blk.rd(idx);
            dist += pt.distortion;
            if pt.cost_bits != 0 {
                total_bits += slot_est[s][q];
            }
        }
        if total_bits != 0 {
            // 64b BlockHeader + 8b block_flags + 活跃槽字节，向上对齐 32-bit 字。
            rate.words[q] = (72 + total_bits).div_ceil(32);
        }
        rate.distortion[q] = dist;
    }

    for q in 1..RD_POINTS {
        if rate.words[q] > rate.words[q - 1] {
            rate.words[q] = rate.words[q - 1];
        }
    }
    rate
}

/// 槽私有 LSB-first 位写入器（直接写入 64 B 栈缓冲，零堆分配，与 GPU `SlotBitOut` 逐比特一致）。
struct SlotBitWriter {
    buf: [u8; MAX_HT_SLOT_BYTES],
    byte_pos: usize,
    bit_pos: u32,
    overflow: bool,
}

impl SlotBitWriter {
    #[inline(always)]
    fn new() -> Self {
        Self {
            buf: [0u8; MAX_HT_SLOT_BYTES],
            byte_pos: 0,
            bit_pos: 0,
            overflow: false,
        }
    }

    #[inline(always)]
    fn push(&mut self, code: u32, len: u32) {
        if self.overflow || len == 0 {
            return;
        }
        let mut v = code;
        let mut rem = len;
        while rem > 0 {
            if self.byte_pos >= MAX_HT_SLOT_BYTES {
                self.overflow = true;
                return;
            }
            let avail = 8 - self.bit_pos;
            let take = rem.min(avail);
            let mask = (1u32 << take) - 1;
            self.buf[self.byte_pos] |= ((v & mask) as u8) << self.bit_pos;
            v >>= take;
            rem -= take;
            self.bit_pos += take;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
        }
    }

    #[inline(always)]
    fn finish_len(&self) -> usize {
        self.byte_pos + usize::from(self.bit_pos > 0)
    }
}

/// LSB-first 位读取器（与 GPU `BitIn` 逐比特一致）。
struct SlotBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> SlotBitReader<'a> {
    #[inline(always)]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len() * 8,
        }
    }

    #[inline(always)]
    fn peek6(&self) -> u32 {
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let b0 = self.data.get(byte_idx).copied().unwrap_or(0) as u32;
        let b1 = self.data.get(byte_idx + 1).copied().unwrap_or(0) as u32;
        ((b0 | (b1 << 8)) >> bit_off) & 0x3f
    }

    #[inline(always)]
    fn consume(&mut self, len: usize) -> bool {
        if self.bit_pos + len > self.total_bits {
            return false;
        }
        self.bit_pos += len;
        true
    }

    #[inline(always)]
    fn read1(&mut self) -> Option<u32> {
        if self.bit_pos >= self.total_bits {
            return None;
        }
        let b = (self.data[self.bit_pos >> 3] >> (self.bit_pos & 7)) & 1;
        self.bit_pos += 1;
        Some(b as u32)
    }
}

/// 打包一个显式 TDC CLEAR 块（8 字节空头，`ballot == 0`）。
pub fn pack_clear_block32(block_index: u32, sequence: u8) -> EncodedBlock {
    let hdr = BlockHeader::with_tdc(0, 2, sequence, 0, block_index, false);
    EncodedBlock {
        block_index,
        bytes: hdr.to_bytes().to_vec(),
    }
}

/// 打包单个非空 32×32 块：单遍 HT-PyroPaCo v2 编码并自动与 v1 Raw 比较，严格取更小者。
///
/// 返回 `Some((EncodedBlock, used_ht))`；若截断后整块为空或超出 12-bit `payload_words` 上限返回 `None`。
pub fn pack_block32(
    slots: &[QuantizedBlock],
    band: &BandLayout,
    block_index: u32,
    q: u32,
    sequence: u8,
    is_tdc: bool,
) -> Option<(EncodedBlock, bool)> {
    debug_assert_eq!(slots.len(), 16);

    let mut ballot = 0u16;
    let mut active_slots = [0usize; 16];
    let mut active_cws = [0u32; 16];
    let mut active_max_p = [0u32; 16];
    let mut active_qscale = [0u8; 16];
    let mut slot_bufs = [[0u8; MAX_HT_SLOT_BYTES]; 16];
    let mut slot_lens = [0usize; 16];
    let mut num_active = 0usize;
    let mut v1_plane_bytes = 0usize;
    let mut total_sign_bits = 0usize;
    let mut total_ht_bytes = 0usize;
    let mut any_overflow = false;
    let band_type = band.band;

    for slot in 0..16usize {
        let blk = &slots[slot];
        if blk.code_word == 0 {
            continue;
        }
        let cw = quantize_code_word(blk.code_word, q);
        if (cw & 0xffff) == 0 {
            continue;
        }
        let q_bits = (cw >> 16) & 0xf;
        let mut max_p = 0u32;
        for s in 0..8usize {
            max_p = max_p.max(q_bits + ((cw >> (2 * s)) & 0x3));
        }
        if max_p == 0 {
            continue;
        }

        ballot |= 1u16 << slot;
        active_slots[num_active] = slot;
        active_cws[num_active] = cw;
        active_max_p[num_active] = max_p;
        active_qscale[num_active] = ((cw >> 20) & 0xf) as u8;
        v1_plane_bytes += QuantizedBlock::plane_bytes_for_code(cw);

        let (pl_lo, pl_hi, signs_lo, signs_hi) = slot_bitplanes(blk, q, max_p);
        let mut w = SlotBitWriter::new();
        let mut sig_lo = 0u32;
        let mut sig_hi = 0u32;

        for p in (0..max_p as usize).rev() {
            let rel_depth = (max_p as usize - 1) - p;
            let plo = pl_lo[p];
            let phi = pl_hi[p];

            // (a) 行内细化位
            let mut m0 = sig_lo;
            while m0 != 0 {
                let idx = m0.trailing_zeros();
                m0 &= m0 - 1;
                w.push((plo >> idx) & 1, 1);
            }
            let mut m1 = sig_hi;
            while m1 != 0 {
                let idx = m1.trailing_zeros();
                m1 &= m1 - 1;
                w.push((phi >> idx) & 1, 1);
            }

            // (b) 4×4 零跳过 + 2×2 Quad 6-bit 限长 VLC
            let new_lo = plo & !sig_lo;
            let new_hi = phi & !sig_hi;
            let tmask = (((new_lo & 0x0f0f0f0f) != 0) as usize)
                | ((((new_lo & 0xf0f0f0f0) != 0) as usize) << 1)
                | ((((new_hi & 0x0f0f0f0f) != 0) as usize) << 2)
                | ((((new_hi & 0xf0f0f0f0) != 0) as usize) << 3);
            let te = HT_ENC_U16[(band_type * 3 + rel_depth.min(2)) * 16 + tmask];
            w.push((te & 0xff) as u32, (te >> 8) as u32);

            let mut tm = tmask;
            while tm != 0 {
                let t = tm.trailing_zeros() as usize;
                tm &= tm - 1;
                let tx = t & 1;
                let ty = t >> 1;
                let nq = [
                    extract_quad4(new_lo, new_hi, tx, ty, 0, 0),
                    extract_quad4(new_lo, new_hi, tx, ty, 1, 0),
                    extract_quad4(new_lo, new_hi, tx, ty, 0, 1),
                    extract_quad4(new_lo, new_hi, tx, ty, 1, 1),
                ];
                let qmask = ((nq[0] != 0) as usize)
                    | (((nq[1] != 0) as usize) << 1)
                    | (((nq[2] != 0) as usize) << 2)
                    | (((nq[3] != 0) as usize) << 3);
                let qe =
                    HT_ENC_U16[192 + (band_type * 2 + usize::from(rel_depth > 0)) * 16 + qmask];
                w.push((qe & 0xff) as u32, (qe >> 8) as u32);

                let mut qm = qmask;
                while qm != 0 {
                    let qq = qm.trailing_zeros() as usize;
                    qm &= qm - 1;
                    let old4 = extract_quad4(sig_lo, sig_hi, tx, ty, qq & 1, qq >> 1);
                    let k_insig = 4 - old4.count_ones() as usize;
                    match k_insig {
                        4 => {
                            let pe = HT_ENC_U16[320 + band_type * 16 + nq[qq]];
                            w.push((pe & 0xff) as u32, (pe >> 8) as u32);
                        }
                        3 => {
                            let pe = HT_ENC_U16[384 + pack_insig_bits(nq[qq], old4)];
                            w.push((pe & 0xff) as u32, (pe >> 8) as u32);
                        }
                        2 => {
                            let sym = pack_insig_bits(nq[qq], old4);
                            if sym == 1 {
                                w.push(0, 1);
                            } else if sym == 2 {
                                w.push(1, 2);
                            } else {
                                w.push(3, 2);
                            }
                        }
                        _ => {}
                    }
                }
            }
            sig_lo |= new_lo;
            sig_hi |= new_hi;
        }

        // (c) 紧接槽尾写出全部符号位
        let mut m0 = sig_lo;
        while m0 != 0 {
            let idx = m0.trailing_zeros();
            m0 &= m0 - 1;
            w.push((signs_lo >> idx) & 1, 1);
        }
        let mut m1 = sig_hi;
        while m1 != 0 {
            let idx = m1.trailing_zeros();
            m1 &= m1 - 1;
            w.push((signs_hi >> idx) & 1, 1);
        }

        total_sign_bits += (sig_lo.count_ones() + sig_hi.count_ones()) as usize;
        let slen = w.finish_len();
        if w.overflow || slen > MAX_HT_SLOT_BYTES {
            any_overflow = true;
        } else {
            slot_bufs[num_active] = w.buf;
            slot_lens[num_active] = slen;
            total_ht_bytes += slen;
        }
        num_active += 1;
    }

    if num_active == 0 {
        return None;
    }

    let base_code = base_quant_code(band.level, band.component, band.band);
    let header_code = modify_quant_code(base_code, q);

    let v1_sign_bytes = total_sign_bits.div_ceil(8);
    let v1_padded = (BLOCK_HEADER_SIZE + 1 + 3 * num_active + v1_plane_bytes + v1_sign_bytes + 3) & !3;
    let ht_padded = (BLOCK_HEADER_SIZE + 1 + 2 * num_active + total_ht_bytes + 3) & !3;
    let use_ht = !any_overflow && ht_padded < v1_padded;
    let padded_len = if use_ht { ht_padded } else { v1_padded };
    let payload_words = padded_len / 4;
    if payload_words > 0x0fff {
        return None;
    }

    let hdr = BlockHeader::with_tdc(
        ballot,
        payload_words as u16,
        sequence,
        header_code,
        block_index,
        is_tdc,
    );
    let mut bytes = Vec::with_capacity(padded_len);
    bytes.extend_from_slice(&hdr.to_bytes());

    if use_ht {
        bytes.push(FLAG_MODE_HT_V2);
        for i in 0..num_active {
            let mp_code = ((active_max_p[i] - 1) & 0xf) as u8;
            bytes.push(mp_code | ((active_qscale[i] & 0xf) << 4));
        }
        for &len in &slot_lens[..num_active] {
            bytes.push(len as u8);
        }
        for i in 0..num_active {
            bytes.extend_from_slice(&slot_bufs[i][..slot_lens[i]]);
        }
        bytes.resize(padded_len, 0);
        Some((EncodedBlock { block_index, bytes }, true))
    } else {
        bytes.push(FLAG_MODE_V1_RAW);
        for &cw in &active_cws[..num_active] {
            bytes.extend_from_slice(&(cw as u16).to_le_bytes());
        }
        for &cw in &active_cws[..num_active] {
            bytes.push(((cw >> 16) & 0xff) as u8);
        }
        let mut sign_buf = Vec::with_capacity(v1_sign_bytes);
        let mut s_cur = 0u8;
        let mut s_bits = 0u8;
        for i in 0..num_active {
            let blk = &slots[active_slots[i]];
            let cw = active_cws[i];
            let q_bits = (cw >> 16) & 0xf;
            for s in 0..8usize {
                let planes = q_bits + ((cw >> (2 * s)) & 0x3);
                let sb = s * 8;
                let mut mags = [0u32; 8];
                for k in 0..8usize {
                    let m = blk.magnitudes[sb + k] >> q;
                    mags[k] = m;
                    if m != 0 {
                        s_cur |= (((blk.signs >> (sb + k)) & 1) as u8) << s_bits;
                        s_bits += 1;
                        if s_bits == 8 {
                            sign_buf.push(s_cur);
                            s_cur = 0;
                            s_bits = 0;
                        }
                    }
                }
                for bit in (0..planes).rev() {
                    let mut byte = 0u8;
                    for k in 0..8usize {
                        byte |= (((mags[k] >> bit) & 1) as u8) << k;
                    }
                    bytes.push(byte);
                }
            }
        }
        if s_bits > 0 {
            sign_buf.push(s_cur);
        }
        bytes.extend_from_slice(&sign_buf);
        bytes.resize(padded_len, 0);
        Some((EncodedBlock { block_index, bytes }, false))
    }
}

/// 解码单个 32×32 块包并反量化写入目标子带平面 `plane`（支持 Intra 覆写、TDC 累加与 CLEAR 清零）。
pub fn decode_block32_into_plane(
    packet: &[u8],
    layout: &Block32Layout,
    band: &BandLayout,
    is_tdc_frame: bool,
    plane: &mut Band,
) -> Result<()> {
    let header = BlockHeader::from_bytes(packet)?;
    let expected_bytes = header.payload_words as usize * 4;
    if expected_bytes < BLOCK_HEADER_SIZE || expected_bytes > packet.len() {
        return Err(Error::InvalidBitstream("truncated pyropaco block packet"));
    }
    let pkt = &packet[..expected_bytes];

    let bx0 = layout.x as usize * 32;
    let by0 = layout.y as usize * 32;
    let x_end = (bx0 + 32).min(plane.width);
    let y_end = (by0 + 32).min(plane.height);

    // TDC 帧里的非 TDC 块（Intra 覆写或 CLEAR）需先清零旧参考系数。
    if is_tdc_frame && !header.is_tdc {
        for y in by0..y_end {
            let row = y * plane.width;
            plane.data[row + bx0..row + x_end].fill(0.0);
        }
    }

    if header.ballot == 0 {
        return Ok(());
    }

    if pkt.len() < BLOCK_HEADER_SIZE + 1 {
        return Err(Error::InvalidBitstream("missing pyropaco block_flags"));
    }
    let flags = pkt[BLOCK_HEADER_SIZE];
    let block_scale = decode_quant(header.quant_code);
    let payload = &pkt[BLOCK_HEADER_SIZE + 1..];

    match flags {
        FLAG_MODE_V1_RAW => decode_v1_fallback(
            payload,
            header.ballot,
            block_scale,
            header.is_tdc && is_tdc_frame,
            bx0,
            by0,
            plane,
        ),
        FLAG_MODE_HT_V2 => decode_ht_v2(
            payload,
            header.ballot,
            band.band,
            block_scale,
            header.is_tdc && is_tdc_frame,
            bx0,
            by0,
            plane,
        ),
        _ => Err(Error::InvalidBitstream("invalid pyropaco block_flags")),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_ht_v2(
    payload: &[u8],
    ballot: u16,
    band_type: usize,
    block_scale: f32,
    accumulate: bool,
    bx0: usize,
    by0: usize,
    plane: &mut Band,
) -> Result<()> {
    let mut active_slots = [0usize; 16];
    let mut num_active = 0usize;
    for s in 0..16usize {
        if ((ballot >> s) & 1) != 0 {
            active_slots[num_active] = s;
            num_active += 1;
        }
    }
    let header_bytes = num_active * 2;
    if payload.len() < header_bytes {
        return Err(Error::InvalidBitstream("truncated HT-v2 slot headers"));
    }

    let mut pos = header_bytes;
    for i in 0..num_active {
        let slot = active_slots[i];
        let meta_b = payload[i];
        let mp = ((meta_b & 0xf) + 1) as usize;
        let qsc = (meta_b >> 4) & 0xf;
        let slot_bytes = payload[num_active + i] as usize;
        if pos + slot_bytes > payload.len() {
            return Err(Error::InvalidBitstream("truncated HT-v2 slot stream"));
        }
        let stream = &payload[pos..pos + slot_bytes];
        pos += slot_bytes;

        let mut rdr = SlotBitReader::new(stream);
        let mut mag = [0u16; 64];
        let mut sig_lo = 0u32;
        let mut sig_hi = 0u32;

        for p in (0..mp).rev() {
            let pbit = 1u16 << p;
            let rel_depth = (mp - 1) - p;

            // (a) 行内细化位
            let mut m0 = sig_lo;
            while m0 != 0 {
                let idx = m0.trailing_zeros() as usize;
                m0 &= m0 - 1;
                if rdr
                    .read1()
                    .ok_or(Error::InvalidBitstream("truncated HT-v2 refinement"))?
                    != 0
                {
                    mag[idx] |= pbit;
                }
            }
            let mut m1 = sig_hi;
            while m1 != 0 {
                let idx = m1.trailing_zeros() as usize;
                m1 &= m1 - 1;
                if rdr
                    .read1()
                    .ok_or(Error::InvalidBitstream("truncated HT-v2 refinement"))?
                    != 0
                {
                    mag[32 + idx] |= pbit;
                }
            }

            // (b) 4×4 零跳过 + 2×2 Quad 6-bit 查表
            let (tm_u8, tlen) = dec_lut_lookup(band_type * 3 + rel_depth.min(2), rdr.peek6());
            if tlen == 0 || !rdr.consume(tlen as usize) {
                return Err(Error::InvalidBitstream("truncated HT-v2 tmask"));
            }
            let mut tm = tm_u8 as usize;
            let mut new_lo = 0u32;
            let mut new_hi = 0u32;

            while tm != 0 {
                let t = tm.trailing_zeros() as usize;
                tm &= tm - 1;
                let tx = t & 1;
                let ty = t >> 1;

                let (qm_u8, qlen) =
                    dec_lut_lookup(12 + band_type * 2 + usize::from(rel_depth > 0), rdr.peek6());
                if qlen == 0 || !rdr.consume(qlen as usize) {
                    return Err(Error::InvalidBitstream("truncated HT-v2 qmask"));
                }
                let mut qm = qm_u8 as usize;

                while qm != 0 {
                    let qq = qm.trailing_zeros() as usize;
                    qm &= qm - 1;
                    let qx = qq & 1;
                    let qy = qq >> 1;
                    let old4 = extract_quad4(sig_lo, sig_hi, tx, ty, qx, qy);
                    let k_insig = 4 - old4.count_ones() as usize;
                    let pat = match k_insig {
                        4 => {
                            let (p_u8, plen) = dec_lut_lookup(20 + band_type, rdr.peek6());
                            if plen == 0 || !rdr.consume(plen as usize) {
                                return Err(Error::InvalidBitstream("truncated HT-v2 qpat4"));
                            }
                            p_u8 as usize
                        }
                        3 => {
                            let (p_u8, plen) = dec_lut_lookup(24, rdr.peek6());
                            if plen == 0 || !rdr.consume(plen as usize) {
                                return Err(Error::InvalidBitstream("truncated HT-v2 qpat3"));
                            }
                            unpack_insig_bits(p_u8 as usize, old4)
                        }
                        2 => {
                            let p2 = rdr.peek6();
                            let sym = if (p2 & 1) == 0 {
                                if !rdr.consume(1) {
                                    return Err(Error::InvalidBitstream("truncated HT-v2 qpat2"));
                                }
                                1
                            } else {
                                if !rdr.consume(2) {
                                    return Err(Error::InvalidBitstream("truncated HT-v2 qpat2"));
                                }
                                2 + ((p2 >> 1) & 1) as usize
                            };
                            unpack_insig_bits(sym, old4)
                        }
                        _ => (!old4) & 0xf,
                    };

                    let x0 = tx * 4 + qx * 2;
                    let y0 = ty * 4 + qy * 2;
                    let lo2 = (pat & 3) as u32;
                    let hi2 = ((pat >> 2) & 3) as u32;
                    if lo2 != 0 {
                        if (lo2 & 1) != 0 {
                            mag[y0 * 8 + x0] |= pbit;
                        }
                        if (lo2 & 2) != 0 {
                            mag[y0 * 8 + x0 + 1] |= pbit;
                        }
                        let sh0 = (y0 & 3) * 8;
                        if y0 < 4 {
                            new_lo |= (lo2 << x0) << sh0;
                        } else {
                            new_hi |= (lo2 << x0) << sh0;
                        }
                    }
                    if hi2 != 0 {
                        let y1 = y0 + 1;
                        if (hi2 & 1) != 0 {
                            mag[y1 * 8 + x0] |= pbit;
                        }
                        if (hi2 & 2) != 0 {
                            mag[y1 * 8 + x0 + 1] |= pbit;
                        }
                        let sh1 = (y1 & 3) * 8;
                        if y1 < 4 {
                            new_lo |= (hi2 << x0) << sh1;
                        } else {
                            new_hi |= (hi2 << x0) << sh1;
                        }
                    }
                }
            }
            sig_lo |= new_lo;
            sig_hi |= new_hi;
        }

        // (c) 读取槽尾符号并反量化写回子带平面
        let sx = bx0 + (slot & 3) * 8;
        let sy = by0 + (slot >> 2) * 8;
        for ly in 0..8usize {
            let py = sy + ly;
            let row = py * plane.width;
            for lx in 0..8usize {
                let m = mag[ly * 8 + lx] as u32;
                if m == 0 {
                    continue;
                }
                let neg = rdr
                    .read1()
                    .ok_or(Error::InvalidBitstream("truncated HT-v2 sign"))?
                    != 0;
                let px = sx + lx;
                if py < plane.height && px < plane.width {
                    let val = dequantize_coefficient(m, neg, block_scale, qsc);
                    if accumulate {
                        plane.data[row + px] += val;
                    } else {
                        plane.data[row + px] = val;
                    }
                }
            }
        }
    }
    Ok(())
}

fn decode_v1_fallback(
    payload: &[u8],
    ballot: u16,
    block_scale: f32,
    accumulate: bool,
    bx0: usize,
    by0: usize,
    plane: &mut Band,
) -> Result<()> {
    let mut active_slots = [0usize; 16];
    let mut num_active = 0usize;
    for s in 0..16usize {
        if ((ballot >> s) & 1) != 0 {
            active_slots[num_active] = s;
            num_active += 1;
        }
    }
    let meta_bytes = num_active * 3;
    if payload.len() < meta_bytes {
        return Err(Error::InvalidBitstream("truncated v1 fallback metadata"));
    }

    let mut cws = [0u32; 16];
    let mut total_plane_bytes = 0usize;
    for i in 0..num_active {
        let lo = u16::from_le_bytes([payload[i * 2], payload[i * 2 + 1]]) as u32;
        let hi = payload[num_active * 2 + i] as u32;
        cws[i] = lo | (hi << 16);
        total_plane_bytes += QuantizedBlock::plane_bytes_for_code(cws[i]);
    }
    let sign_byte_off = meta_bytes + total_plane_bytes;
    if sign_byte_off > payload.len() {
        return Err(Error::InvalidBitstream("truncated v1 fallback planes"));
    }

    let mut ppos = meta_bytes;
    let mut sign_rdr = SlotBitReader::new(&payload[sign_byte_off..]);

    for i in 0..num_active {
        let slot = active_slots[i];
        let cw = cws[i];
        let q_bits = (cw >> 16) & 0xf;
        let qsc = ((cw >> 20) & 0xf) as u8;
        let sx = bx0 + (slot & 3) * 8;
        let sy = by0 + (slot >> 2) * 8;

        for s in 0..8usize {
            let planes = q_bits + ((cw >> (2 * s)) & 0x3);
            if planes == 0 {
                continue;
            }
            let mut mags = [0u32; 8];
            for _ in 0..planes {
                let b = payload[ppos];
                ppos += 1;
                for k in 0..8usize {
                    mags[k] = (mags[k] << 1) | (((b >> k) & 1) as u32);
                }
            }
            let sb_x = sx + 4 * (s >> 2);
            let sb_y = sy + 2 * (s & 3);
            for k in 0..8usize {
                let m = mags[k];
                if m == 0 {
                    continue;
                }
                let neg = sign_rdr
                    .read1()
                    .ok_or(Error::InvalidBitstream("truncated v1 fallback sign"))?
                    != 0;
                let px = sb_x + (k >> 1);
                let py = sb_y + (k & 1);
                if py < plane.height && px < plane.width {
                    let val = dequantize_coefficient(m, neg, block_scale, qsc);
                    if accumulate {
                        plane.data[py * plane.width + px] += val;
                    } else {
                        plane.data[py * plane.width + px] = val;
                    }
                }
            }
        }
    }
    Ok(())
}
