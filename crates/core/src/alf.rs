//! PyroWave v1 Application-Layer Framing (ALF) block-aligned packetizer & UEP planner.
//!
//! Instead of slicing a PyroWave bitstream at arbitrary byte offsets (which breaks 32x32 block
//! boundaries and forces 100% frame reassembly before decode), this module partitions the frame
//! strictly on `SequenceHeader` / `BlockHeader` boundaries so every `U_PYRO_BLK` UDP datagram is a
//! self-contained, independently parseable PyroWave v1 packet buffer.
//!
//! Packets `0..crit_pkts` hold the `SequenceHeader` and coarse Level 4 blocks (`block_index <
//! level4_end`), enabling Unequal Error Protection (UEP) on the sender and fast partial decode
//! (`allow_partial`) on the receiver without waiting for NACK RTTs on lost high-frequency blocks.

/// One contiguous byte range inside the original PyroWave bitstream forming a single `U_PYRO_BLK`
/// packet payload (zero-copy view).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlfPacket {
    /// Start byte offset in the source bitstream.
    pub start: usize,
    /// Exclusive end byte offset in the source bitstream.
    pub end: usize,
    /// Number of 32x32 coefficient blocks inside `[start..end]` (excluding the 8 B SequenceHeader).
    pub blocks: u16,
    /// True if this packet contains the SequenceHeader and/or coarse Level 4 critical blocks.
    pub critical: bool,
    /// True if `[start..start+8]` is the frame's `SequenceHeader`.
    pub has_seq_hdr: bool,
}

impl AlfPacket {
    #[inline]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.end == self.start
    }
}

/// Complete block-aligned packetization plan for one PyroWave v1 frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlfPlan {
    pub width: u32,
    pub height: u32,
    /// True if this frame is a 32x32 delta frame (`EXTENDED_CODE_DELTA_FRAME = 1`).
    /// Delta frames require 100% block delivery; full keyframes (`delta == false`) support partial decode.
    pub delta: bool,
    /// Total 32x32 blocks declared in the `SequenceHeader`.
    pub total_blocks: u32,
    /// True if `!delta` and every Level 4 critical block (`0..level4_end`) is present in the
    /// bitstream, guaranteeing `pyrowave-codec`'s `frame_ready(true)` accepts partial decode.
    pub partial_ok: bool,
    /// Number of leading critical packets (`packets[0..crit_pkts]` all have `critical == true`).
    pub crit_pkts: u16,
    pub packets: Vec<AlfPacket>,
}

/// Exact number of Level 4 (coarsest) 32x32 blocks in PyroWave v1 geometry (`Geometry::level4_end`).
///
/// Matches `crates/pyrowave-codec/src/geometry.rs`: at level 4, both 4:2:0 and 4:4:4 emit all 3
/// components and all 4 subbands (LL, HL, LH, HH) at `(aligned_dim >> 5)`.
#[inline]
pub fn pyrowave_level4_end(width: u32, height: u32) -> u32 {
    let aligned_w = ((width.saturating_add(31)) & !31).max(128);
    let aligned_h = ((height.saturating_add(31)) & !31).max(128);
    let sub_w = (aligned_w >> 5) as usize;
    let sub_h = (aligned_h >> 5) as usize;
    let per_band = sub_w.div_ceil(32) * sub_h.div_ceil(32);
    (12 * per_band) as u32
}

/// Partitions a PyroWave v1 frame bitstream into block-aligned UDP payloads <= `max_payload` bytes.
///
/// Returns `None` if the bitstream is malformed, has trailing bytes, exceeds `u16::MAX` packets,
/// or contains a single 32x32 block larger than `max_payload` (callers transparently fall back to
/// byte-sliced `U_VIDEO`).
pub fn packetize_pyrowave(bitstream: &[u8], max_payload: usize) -> Option<AlfPlan> {
    if bitstream.len() < 8 || max_payload < 16 {
        return None;
    }
    let w0 = u32::from_le_bytes(bitstream[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(bitstream[4..8].try_into().unwrap());
    if (w0 >> 31) == 0 {
        return None;
    }
    let code = ((w1 >> 24) & 0x3) as u8;
    let delta = match code {
        0 => false,
        1 => true,
        _ => return None,
    };
    let width = (w0 & 0x3fff) + 1;
    let height = ((w0 >> 14) & 0x3fff) + 1;
    let total_blocks = w1 & 0x00ff_ffff;
    let level4_end = pyrowave_level4_end(width, height);

    let mut packets: Vec<AlfPacket> = Vec::with_capacity(bitstream.len().div_ceil(max_payload).max(1));

    // Packet 0 always starts at offset 0 with the 8-byte SequenceHeader and is marked critical.
    let mut cur = AlfPacket {
        start: 0,
        end: 8,
        blocks: 0,
        critical: true,
        has_seq_hdr: true,
    };

    let mut offset = 8usize;
    let mut seen_non_critical = false;
    let mut emitted_crit_blocks = 0u32;

    while offset + 8 <= bitstream.len() {
        let bw0 = u32::from_le_bytes(bitstream[offset..offset + 4].try_into().unwrap());
        let bw1 = u32::from_le_bytes(bitstream[offset + 4..offset + 8].try_into().unwrap());
        if (bw0 >> 31) != 0 {
            return None; // unexpected extended header mid-frame
        }
        let payload_words = ((bw0 >> 16) & 0x0fff) as usize;
        if payload_words < 2 {
            return None;
        }
        let blk_len = payload_words * 4;
        if offset + blk_len > bitstream.len() || blk_len > max_payload {
            return None;
        }
        let block_index = bw1 >> 8;
        let is_crit = block_index < level4_end;
        if is_crit {
            emitted_crit_blocks = emitted_crit_blocks.saturating_add(1);
        }

        // Keep critical Level 4 blocks strictly separated at the front (0..crit_pkts) so UEP
        // duplication only touches tiny coarse-level packets and never pulls in high-freq blocks.
        if is_crit && seen_non_critical {
            // Unexpected non-monotonic block order: still safe, just don't break crit_pkts prefix.
            return None;
        }

        let need_split = (cur.critical && !is_crit)
            || (cur.len() + blk_len > max_payload)
            || (cur.blocks == u16::MAX);

        if need_split {
            packets.push(cur);
            if packets.len() >= u16::MAX as usize {
                return None;
            }
            if !is_crit {
                seen_non_critical = true;
            }
            cur = AlfPacket {
                start: offset,
                end: offset + blk_len,
                blocks: 1,
                critical: is_crit,
                has_seq_hdr: false,
            };
        } else {
            cur.end = offset + blk_len;
            cur.blocks += 1;
        }
        offset += blk_len;
    }

    if offset != bitstream.len() {
        return None;
    }

    packets.push(cur);
    if packets.len() > u16::MAX as usize {
        return None;
    }

    let crit_pkts = packets.iter().take_while(|p| p.critical).count() as u16;
    debug_assert!(crit_pkts >= 1);

    Some(AlfPlan {
        width,
        height,
        delta,
        total_blocks,
        partial_ok: !delta && emitted_crit_blocks == level4_end,
        crit_pkts,
        packets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_seq_hdr(w: u32, h: u32, seq: u8, total_blocks: u32, delta: bool) -> [u8; 8] {
        let word0 = ((w - 1) & 0x3fff)
            | (((h - 1) & 0x3fff) << 14)
            | (((seq as u32) & 0x7) << 28)
            | (1u32 << 31);
        let word1 = (total_blocks & 0x00ff_ffff) | ((delta as u32) << 24);
        let mut out = [0u8; 8];
        out[0..4].copy_from_slice(&word0.to_le_bytes());
        out[4..8].copy_from_slice(&word1.to_le_bytes());
        out
    }

    fn push_block(buf: &mut Vec<u8>, seq: u8, block_index: u32, words: u16) {
        let word0 = 0x0001u32
            | (((words & 0x0fff) as u32) << 16)
            | (((seq as u32) & 0x7) << 28);
        let word1 = 10u32 | ((block_index & 0x00ff_ffff) << 8);
        buf.extend_from_slice(&word0.to_le_bytes());
        buf.extend_from_slice(&word1.to_le_bytes());
        for i in 2..words as usize {
            buf.extend_from_slice(&(i as u32).to_le_bytes());
        }
    }

    #[test]
    fn level4_end_matches_expected_resolutions() {
        // 1920x1080 -> aligned 1920x1088 -> >>5 = 60x34 -> ceil(/32) = 2x2 -> 12*4 = 48
        assert_eq!(pyrowave_level4_end(1920, 1080), 48);
        // 640x360 -> aligned 640x384 -> >>5 = 20x12 -> ceil(/32) = 1x1 -> 12*1 = 12
        assert_eq!(pyrowave_level4_end(640, 360), 12);
        // 3840x2160 -> aligned 3840x2176 -> >>5 = 120x68 -> ceil(/32) = 4x3 -> 12*12 = 144
        assert_eq!(pyrowave_level4_end(3840, 2160), 144);
    }

    #[test]
    fn packetizes_blocks_separating_critical_prefix_without_splitting_blocks() {
        // 640x360 has level4_end = 12. Emit 12 critical blocks + 20 non-critical blocks.
        let mut bs = Vec::new();
        bs.extend_from_slice(&make_seq_hdr(640, 360, 1, 32, false));
        for idx in 0..12u32 {
            push_block(&mut bs, 1, idx, 40); // 160 B each -> 12*160 + 8 = 1928 B
        }
        for idx in 12..32u32 {
            push_block(&mut bs, 1, idx, 64); // 256 B each -> 20*256 = 5120 B
        }

        let plan = packetize_pyrowave(&bs, 1300).expect("valid bitstream");
        assert!(!plan.delta);
        assert_eq!(plan.total_blocks, 32);
        assert_eq!(plan.crit_pkts, 2); // pkt0: 8 + 8*160 = 1288 B, pkt1: 4*160 = 640 B
        assert!(plan.packets[0].has_seq_hdr);
        assert!(plan.packets[0].critical);
        assert!(plan.packets[1].critical);
        assert!(!plan.packets[2].critical);

        // Reconcatenating all packet slices must reproduce the exact original bitstream.
        let mut rebuilt = Vec::new();
        let mut blocks_sum = 0u32;
        for p in &plan.packets {
            assert!(p.len() <= 1300);
            rebuilt.extend_from_slice(&bs[p.start..p.end]);
            blocks_sum += p.blocks as u32;
        }
        assert_eq!(rebuilt, bs);
        assert_eq!(blocks_sum, 32);
    }

    #[test]
    fn empty_delta_frame_produces_single_critical_packet() {
        let bs = make_seq_hdr(1920, 1080, 3, 0, true);
        let plan = packetize_pyrowave(&bs, 1300).expect("empty delta frame is valid");
        assert!(plan.delta);
        assert_eq!(plan.total_blocks, 0);
        assert_eq!(plan.crit_pkts, 1);
        assert_eq!(plan.packets.len(), 1);
        assert!(plan.packets[0].has_seq_hdr);
        assert_eq!(plan.packets[0].len(), 8);
    }

    #[test]
    fn oversized_single_block_falls_back_gracefully() {
        let mut bs = Vec::new();
        bs.extend_from_slice(&make_seq_hdr(640, 360, 0, 1, false));
        push_block(&mut bs, 0, 0, 400); // 1600 B > max_payload 1300
        assert!(packetize_pyrowave(&bs, 1300).is_none());
    }
}
