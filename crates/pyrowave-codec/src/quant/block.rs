//! 8x8 系数块的量化、控制字构造与率失真（RD）统计。
//!
//! 一个 8x8 块被切成 8 个 4x2 子块：
//!
//! ```text
//! subblock order:      pixel order inside a 4x2 subblock:
//! 0 4                  0 2 4 6
//! 1 5                  1 3 5 7
//! 2 6
//! 3 7
//! ```
//!
//! 每个子块把 8 个系数的同一 bit-plane 拼成一个字节；符号位单独在最后
//! 紧密打包。控制字低 16 位保存 8 个子块的额外平面数，bit16..19 保存
//! 公共平面数，bit20..23 保存块自适应缩放码。
//!
//! `QuantizedBlock` 的内存布局与 GPU 着色器 `QuantBlock` 完全一致：
//! 64 个幅值、8 字节符号位、控制字、平面数、16 档位数、16 档失真。
//! 这样 Vulkan 回读缓冲可以直接按 `&[QuantizedBlock]` 使用，不做任何
//! 逐块转换。

use crate::quant::scale::{block_adaptive_scale, decode_quant_scale, floor_log2_u32};

/// 单个子带的死区量化与反量化重建参数。
///
/// - **LL 子带（`band == 0`）**：系数在量化区间内近似均匀分布，保持双倍死区（`z = 1.0`）
///   与区间中点重建（`p = 0.50`），避免平滑灰阶出现 DC 漂移；
/// - **高频细节子带（`band != 0`，HL / LH / HH）**：系数服从重尾广义高斯/拉普拉斯分布，
///   采用 7/8（`z = 0.875`）零进位缩窄死区阈值配合分档质心重建（`m == 1` 取 `p1 = 0.25`，
///   `m >= 2` 取 `p+ = 0.45`），将死区跳变悬崖从 `0 ↔ 1.50 Δ_q` 压低至 `0 ↔ 1.25 Δ_q`，
///   抑制边缘吉布斯振铃过冲与运动时域闪烁，且高位平面零进位。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandQuantParams {
    /// 是否启用 7/8（0.875）零进位缩窄死区阈值。
    pub narrow_deadzone: bool,
    /// `m == 1` 时的重建偏置 `p1`（重建值为 `(1 + p1) * scale`）。
    pub recon_bias_m1: f32,
    /// `m >= 2` 时的重建偏置 `p+`（重建值为 `(m + p+) * scale`）。
    pub recon_bias_hi: f32,
}

impl BandQuantParams {
    /// LL 子带（`band == 0`）参数：双倍硬死区 `z = 1.0` + 中点重建 `p = 0.50`。
    pub const LL: Self = Self {
        narrow_deadzone: false,
        recon_bias_m1: 0.5,
        recon_bias_hi: 0.5,
    };

    /// 高频细节子带（`band != 0`）参数：零进位 `z = 0.875` 死区 + 分档质心 `(0.25, 0.45)`。
    pub const DETAIL: Self = Self {
        narrow_deadzone: true,
        recon_bias_m1: 0.25,
        recon_bias_hi: 0.45,
    };

    /// 嵌套位平面编码器（HT-PyroPaCo v2）高频细节子带参数：
    /// 全档位统一双倍硬死区 `z = 1.0` + 拉普拉斯 MMSE 质心 `(0.40, 0.45)`，
    /// 确保所有截断档位 `q >= 0` 的量化区间 `[1.0, 2.0) * 2^q` 与重建质心严格一致。
    pub const NESTED_DETAIL: Self = Self {
        narrow_deadzone: false,
        recon_bias_m1: 0.40,
        recon_bias_hi: 0.45,
    };

    /// 根据子带号（`0 = LL`，`1..=3 = HL/LH/HH`）返回对应的量化/反量化参数。
    #[inline]
    pub const fn for_band(band: usize) -> Self {
        if band == 0 {
            Self::LL
        } else {
            Self::DETAIL
        }
    }

    /// 嵌套位平面编码器（HT-PyroPaCo v2）按子带号返回量化/反量化参数。
    #[inline]
    pub const fn for_nested_band(band: usize) -> Self {
        if band == 0 {
            Self::LL
        } else {
            Self::NESTED_DETAIL
        }
    }

    /// 死区空块早退阈值（LL 为 `1.0`，细节带为 `0.875`）。
    #[inline]
    pub const fn deadzone_threshold(self) -> f32 {
        if self.narrow_deadzone {
            0.875
        } else {
            1.0
        }
    }

    /// 计算 `q = 0` 存储幅值与低档位（`q = 1 / 2`）提升标记位。
    ///
    /// 在 `narrow_deadzone == true` 下：
    /// - `|v| ∈ [0.875, 1.0)` 提升为 `m0 = 1` 且 `promote_low = false`；
    /// - `|v| ∈ [1.75, 2.0)` 保持 `m0 = 1` 且 `promote_low = true`（供 `q = 1` 精确判定）；
    /// - `|v| ∈ [3.5, 4.0)` 保持 `m0 = 3` 且 `promote_low = true`（供 `q = 2` 精确判定）；
    /// - `q >= 3` 时 `0.875 * 2^q = 7 * 2^(q-3)` 为精确整数，仅凭 `m0` 即可精确判定。
    #[inline]
    pub fn quantize_q0(self, abs_val: f32) -> (u32, bool) {
        let raw = abs_val.min(4_294_967_040.0).trunc() as u32;
        if !self.narrow_deadzone {
            return (raw, false);
        }
        if raw == 0 {
            (u32::from(abs_val >= 0.875), false)
        } else {
            let promote = (raw == 1 && abs_val >= 1.75) || (raw == 3 && abs_val >= 3.5);
            (raw, promote)
        }
    }

    /// 根据 `q = 0` 存储幅值与低档提升标记，精确求截断档位 `q ∈ 0..=15` 下的量化幅值。
    #[inline]
    pub fn quantize_mag(self, m0: u32, promote_low: bool, q: u32) -> u32 {
        if q == 0 {
            return m0;
        }
        let base = m0 >> q;
        if !self.narrow_deadzone || base != 0 {
            return base;
        }
        match q {
            1 => u32::from(m0 == 1 && promote_low),
            2 => u32::from(m0 == 3 && promote_low),
            _ => u32::from(m0 >= (7u32 << (q - 3))),
        }
    }

    /// 按子带分档质心偏置反量化非负整数幅值。
    #[inline]
    pub fn reconstruct_abs(self, qmag: u32, scale: f32) -> f32 {
        if qmag == 0 {
            return 0.0;
        }
        let bias = if qmag == 1 {
            self.recon_bias_m1
        } else {
            self.recon_bias_hi
        };
        (qmag as f32 + bias) * scale
    }
}

/// 根据某截断档位 `q` 下的 8 个子块实际最大幅值构造 24-bit 控制字（保留原 `scale_code`）。
#[inline]
pub(crate) fn code_word_from_subblock_max(sub_max: &[u32; SUBBLOCKS_PER_BLOCK], scale_code: u8) -> u32 {
    let mut max_mag = 0u32;
    for &m in sub_max {
        max_mag = max_mag.max(m);
    }
    if max_mag == 0 {
        return 0;
    }
    let msb = floor_log2_u32(max_mag);
    let quality_planes = msb.saturating_sub(2);
    let mut cw = (quality_planes << 16) | ((scale_code as u32 & 0xf) << 20);
    for (s, &sm) in sub_max.iter().enumerate() {
        let shifted = sm >> quality_planes;
        let pc = if shifted > 0 {
            floor_log2_u32(shifted) + 1
        } else {
            0
        };
        cw |= pc << (2 * s);
    }
    cw
}

/// 计算给定 8 个子块实际最大幅值对应的位平面字节总数。
#[inline]
fn plane_bytes_for_sub_max_q(sub_max: &[u32; SUBBLOCKS_PER_BLOCK]) -> u32 {
    let mut max_mag = 0u32;
    for &m in sub_max {
        max_mag = max_mag.max(m);
    }
    if max_mag == 0 {
        return 0;
    }
    let msb = floor_log2_u32(max_mag);
    let has_quality = msb >= 3;
    let quality = if has_quality { msb - 2 } else { 0 };
    let mut bytes = 0u32;
    for &sm in sub_max {
        let mut b4 = sm;
        let mut early = u32::from(b4 > 0);
        if has_quality {
            early = quality + 1;
            b4 >>= quality;
        }
        if b4 > 0 {
            early += floor_log2_u32(b4) + 1;
        }
        bytes += early.saturating_sub(1);
    }
    bytes
}

/// 每个 8x8 块包含的 4x2 子块数。
pub const SUBBLOCKS_PER_BLOCK: usize = 8;
/// 每个 4x2 子块包含的系数数。
pub const COEFFS_PER_SUBBLOCK: usize = 8;
/// RD 曲线的档位数（q=0..15）。
pub const RD_POINTS: usize = 16;

/// 8x8 块 RD 曲线上的一个点。
#[derive(Clone, Copy, Debug, Default)]
pub struct RdPoint {
    /// 该截断档位下的加权平方误差（已乘 CSF/噪声功率权重）。
    pub distortion: f32,
    /// 该档位最终打包后的位数（位平面字节 ×8 + 非零符号位）。
    pub cost_bits: u16,
}

/// 一个 8x8 块在满质量（q=0）下的量化结果。
///
/// 字段顺序、大小与 `quant.comp` 的 `QuantBlock` 一一对应，且没有填充；
/// GPU 回读缓冲区可以直接零拷贝解释成这个类型。
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QuantizedBlock {
    /// 按 payload 顺序（子块 0..7，子块内系数 0..7）保存的幅值。
    pub magnitudes: [u32; 64],
    /// 按 payload 顺序保存的符号位；第 k 位为 1 表示负系数。
    pub signs: u64,
    /// 低 16 位：8 个 4x2 子块各 2 位额外平面数。
    /// bit16..19：公共位平面数。
    /// bit20..23：块自适应 4 位缩放码。
    pub code_word: u32,
    /// 最大幅值的位平面数（空块为 0）。
    pub num_planes: u32,
    /// q=0..15 的打包位数。
    pub cost_bits: [u32; RD_POINTS],
    /// q=0..15 的加权失真。
    pub distortion: [f32; RD_POINTS],
}

impl Default for QuantizedBlock {
    /// 空块/越界块的默认值：无控制字、无幅值、RD 全零。
    fn default() -> Self {
        Self {
            magnitudes: [0; 64],
            signs: 0,
            code_word: 0,
            num_planes: 0,
            cost_bits: [0; RD_POINTS],
            distortion: [0.0; RD_POINTS],
        }
    }
}

impl QuantizedBlock {
    /// 返回第 `q` 档的 RD 点；`q` 超出 15 时返回全零。
    #[inline]
    pub fn rd(&self, q: usize) -> RdPoint {
        if q >= RD_POINTS {
            return RdPoint::default();
        }
        RdPoint {
            distortion: self.distortion[q],
            cost_bits: self.cost_bits[q].min(u16::MAX as u32) as u16,
        }
    }

    /// 返回截断 `q` 层后的打包位数；q 超出 15 时视为 0。
    #[inline]
    pub fn payload_bits_at(&self, q: u32) -> u32 {
        if q as usize >= RD_POINTS {
            return 0;
        }
        self.cost_bits[q as usize]
    }

    /// 统计截断 `q` 层后仍非零、需要符号位的系数数量。
    pub fn sign_bits_at(&self, q: u32) -> u32 {
        self.magnitudes.iter().filter(|&&m| (m >> q) != 0).count() as u32
    }

    /// 根据控制字计算实际传输的幅值字节数（不含控制字和符号位）。
    pub fn plane_bytes_for_code(code_word: u32) -> usize {
        // 公共平面数对每个子块都存在，因此乘以 8。
        let q_bits = ((code_word >> 16) & 0xf) as usize;
        let mut bytes = q_bits * SUBBLOCKS_PER_BLOCK;
        // 再加上每个子块的 2 位额外平面数。
        for s in 0..SUBBLOCKS_PER_BLOCK {
            bytes += ((code_word >> (2 * s)) & 0x3) as usize;
        }
        bytes
    }
}

/// 将 `[0.0, 60000.0]` 范围内的非负 `f32` 按 IEEE-754 binary16 最近偶数舍入为 16 位位模式，
/// 与 GPU GLSL `packHalf2x16` 逐位一致。
#[inline]
pub(crate) fn round_f16_bits(v: f32) -> u16 {
    if !(v > 0.0) {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    let unbiased = exp - 127;
    if unbiased >= -14 {
        // 正规 half（指数 >= -14）：保留高 10 位尾数，按第 13 位（LSB）的奇偶做
        // round-to-nearest-even；若尾数全 1 进位会自然溢入 h_exp 低位（指数 +1）。
        let h_exp = (unbiased + 15) as u32;
        let round_inc = 0x0fff + ((mant >> 13) & 1);
        let rounded = (h_exp << 10) + ((mant + round_inc) >> 13);
        rounded as u16
    } else if unbiased >= -25 {
        // 次正规 half（指数 -25..=-15）：显式补回隐含前导 1，再右移对齐到 2^-24 刻度，
        // 同样按 round-to-nearest-even 处理半位舍入（2^-25 偶数舍入到 0）。
        let sig = 0x80_0000 | mant;
        let shift = (-1 - unbiased) as u32; // 14..=24
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let q = sig >> shift;
        let h_bits = if rem > half || (rem == half && (q & 1) != 0) {
            q + 1
        } else {
            q
        };
        h_bits as u16
    } else {
        // 严格小于 2^-25（半个最小次正规步长），直接下溢为 0。
        0
    }
}

/// 将非负 IEEE-754 binary16 位模式还原为 `f32`，与 `round_f16` 逐位一致。
#[inline]
pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
    if h == 0 {
        return 0.0;
    }
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        // 次正规半精度数：mant * 2^-24
        (mant as f32) * (1.0f32 / 16_777_216.0f32)
    } else {
        let out_exp = (exp - 15 + 127) as u32;
        f32::from_bits((out_exp << 23) | (mant << 13))
    }
}

/// 将 `[0.0, 60000.0]` 范围内的非负 `f32` 按 IEEE-754 binary16 最近偶数舍入再还原为 `f32`，
/// 与 GPU GLSL `packHalf2x16` / `unpackHalf2x16` 逐位一致。
#[inline]
pub fn round_f16(v: f32) -> f32 {
    f16_bits_to_f32(round_f16_bits(v))
}

/// CPU 编码工作区专用的紧凑 8x8 量化块（224 字节，较 400 B 的 `QuantizedBlock` 缩减 44%）。
///
/// - 把热点元数据 `code_word`/`num_planes` 放在首字节，RDO 跳过空块仅触碰首条缓存行；
/// - `cost_bits`（最大 1088 bit）与 `distortion_f16`（原已 `round_f16` 化）均存 `u16`；
/// - `magnitudes` 存低 16 位，极罕见幅值 `>= 65536` 时把高 2 位（bit 16..17）存入 `hi_mag`，
///   完整覆盖 v1 码流 18-bit 上限且零溢出、零堆分配。
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompactQuantBlock {
    /// 与 [`QuantizedBlock::code_word`] 布局相同的 24 位控制字（低 16 位额外平面 + bit16..19 公共平面 + bit20..23 缩放码）。
    pub code_word: u32,
    /// 最大幅值所需位平面总数（`msb + 1`；空块为 0）。
    pub num_planes: u8,
    /// 是否存在幅值 `>= 65536` 的系数；为 0 时 [`Self::magnitude_at`] 跳过 `hi_mag` 读取。
    pub has_hi_mag: u8,
    /// 按 payload 顺序（子块 0..7，子块内 0..7）紧密打包的 64 个符号位，1 表示负数。
    pub signs: u64,
    /// 各截断档位 `q = 0..15` 的总编码位数（位平面字节×8 + 非零符号位）。
    pub cost_bits: [u16; RD_POINTS],
    /// 各截断档位 `q = 0..15` 的 IEEE-754 binary16 位模式失真（非负、已裁剪至 `60000.0`）。
    pub distortion_f16: [u16; RD_POINTS],
    /// 64 个按 payload 顺序存放的幅值低 16 位。
    pub magnitudes: [u16; 64],
    /// 细节带 7/8 缩窄死区在低档位（`q = 1 / 2`）的 64-bit 提升位图（每系数 1 bit）。
    pub promote_low: u64,
    /// 幅值高 2 位（bit 16..17）的 2-bit 紧凑表：每字节打包 4 个系数，仅在 `has_hi_mag != 0` 时有效。
    pub hi_mag: [u8; 16],
}

impl Default for CompactQuantBlock {
    /// 空块默认构造：控制字、位平面数与 RD 曲线全零。
    fn default() -> Self {
        Self {
            code_word: 0,
            num_planes: 0,
            has_hi_mag: 0,
            signs: 0,
            cost_bits: [0; RD_POINTS],
            distortion_f16: [0; RD_POINTS],
            magnitudes: [0; 64],
            promote_low: 0,
            hi_mag: [0; 16],
        }
    }
}

impl CompactQuantBlock {
    /// 返回截断 `q` 层后的打包位数；`q >= RD_POINTS` 时视为整块丢弃返回 0。
    #[inline]
    pub(crate) fn payload_bits_at(&self, q: u32) -> u32 {
        if q as usize >= RD_POINTS {
            return 0;
        }
        self.cost_bits[q as usize] as u32
    }

    /// 还原 payload 索引 `k`（`0..64`）处的完整幅值（低 16 位 + 可选高 2 位）。
    #[inline]
    pub(crate) fn magnitude_at(&self, k: usize) -> u32 {
        let lo = self.magnitudes[k] as u32;
        if self.has_hi_mag == 0 {
            lo
        } else {
            // 每字节存 4 个系数的 bit 16..17，按小端 2-bit 槽位索引 `(k & 3) * 2`。
            let hi = ((self.hi_mag[k >> 2] >> ((k & 3) * 2)) & 0x3) as u32;
            lo | (hi << 16)
        }
    }

    /// 仅重置 RDO 与打包阶段会访问的头字段，实现空块零成本早退（免除 128 B 幅值清零）。
    #[inline]
    fn write_empty(&mut self) {
        self.code_word = 0;
        self.num_planes = 0;
        self.has_hi_mag = 0;
        self.cost_bits[0] = 0;
        self.distortion_f16[0] = 0;
    }
}

/// 运行时检测当前 x86_64 CPU 是否支持 AVX2 指令集（用于选择量化内核）。
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// 非 x86_64 架构恒返回 `false`，统一走标量路径。
#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub(crate) fn has_avx2() -> bool {
    false
}

/// 标量紧凑版 8x8 量化，写入 `CompactQuantBlock`（与 [`quantize_block_into`] 逐位一致）。
pub(crate) fn quantize_block_compact_scalar(
    coeffs: &[f32; 64],
    quant_resolution: f32,
    rdo_distortion_scale: f32,
    params: BandQuantParams,
    out: &mut CompactQuantBlock,
) {
    // 1) 乘频带基础量化分辨率并寻找块最大绝对值。
    let mut scaled = [0.0f32; 64];
    let mut max_scaled = 0.0f32;
    for (dst, &src) in scaled.iter_mut().zip(coeffs) {
        let value = src * quant_resolution;
        *dst = value;
        max_scaled = max_scaled.max(value.abs());
    }

    // 死区空块早退：LL 阈值 1.0，细节带 7/8 缩窄死区阈值 0.875。
    if !max_scaled.is_finite() || max_scaled < params.deadzone_threshold() {
        out.write_empty();
        return;
    }

    // 2) 根据块最大值选择 4-bit 自适应缩放码，使最大幅值尽量贴近 2^e - 0.25 减少高位浪费。
    let (quant_scale_code, quant_scale) = block_adaptive_scale(max_scaled);
    let overall_quant_scale = quant_resolution * quant_scale;
    let inv_quant = if overall_quant_scale > 0.0 {
        1.0 / overall_quant_scale
    } else {
        0.0
    };

    // 3) 按 8 个 4×2 子块（左列 0..3、右列 4..7，子块内偶/奇索引交错两行）重排并量化，
    //    同步统计子块能量、子块最大幅值、低档位提升位图以及最高有效位直方图。
    let mut abs_payload = [0.0f32; 64];
    let mut mag_u32 = [0u32; 64];
    let mut signs = 0u64;
    let mut promote_low = 0u64;
    let mut subblock_max = [0u32; SUBBLOCKS_PER_BLOCK];
    let mut sub_energy = [0.0f32; SUBBLOCKS_PER_BLOCK];
    let mut msb_hist = [0u32; RD_POINTS];
    let mut max_magnitude = 0u32;

    for subblock in 0..SUBBLOCKS_PER_BLOCK {
        let base_x = 4 * (subblock >> 2);
        let base_y = 2 * (subblock & 3);
        let row0 = base_y * 8 + base_x;
        let row1 = row0 + 8;
        let dst_base = subblock * COEFFS_PER_SUBBLOCK;
        let mut sub_max = 0u32;
        let mut energy = 0.0f32;
        for k in 0..COEFFS_PER_SUBBLOCK {
            let raster = if (k & 1) == 0 {
                row0 + (k >> 1)
            } else {
                row1 + (k >> 1)
            };
            let value = scaled[raster] * quant_scale;
            let abs_val = value.abs();
            abs_payload[dst_base + k] = abs_val;
            energy += abs_val * abs_val;

            let (magnitude, promo) = params.quantize_q0(abs_val);
            mag_u32[dst_base + k] = magnitude;
            out.magnitudes[dst_base + k] = magnitude as u16;
            if value < 0.0 {
                signs |= 1u64 << (dst_base + k);
            }
            if promo {
                promote_low |= 1u64 << (dst_base + k);
            }
            if magnitude != 0 {
                let b = floor_log2_u32(magnitude).min(RD_POINTS as u32 - 1) as usize;
                msb_hist[b] += 1;
                sub_max = sub_max.max(magnitude);
            }
        }
        subblock_max[subblock] = sub_max;
        sub_energy[subblock] = energy;
        max_magnitude = max_magnitude.max(sub_max);
    }

    out.signs = signs;
    out.promote_low = promote_low;
    if max_magnitude == 0 {
        out.write_empty();
        return;
    }

    // 罕见超大系数（>= 65536）把 bit 16..17 拆入 hi_mag，保持 18-bit 满动态范围。
    if max_magnitude > u16::MAX as u32 {
        out.has_hi_mag = 1;
        out.hi_mag = [0u8; 16];
        for (k, &m) in mag_u32.iter().enumerate() {
            let hi = (m >> 16) & 0x3;
            if hi != 0 {
                out.hi_mag[k >> 2] |= (hi as u8) << ((k & 3) * 2);
            }
        }
    } else {
        out.has_hi_mag = 0;
    }

    // 后缀和把 msb_hist[q] 转为截断 q 位后仍非零的系数个数，即 q 档所需符号位数。
    for q in (0..RD_POINTS - 1).rev() {
        msb_hist[q] += msb_hist[q + 1];
    }

    // 4) 构造 24-bit 控制字：公共平面数取 msb - 2，使每子块剩余高位平面数落在 0..=3（2 bit）。
    let msb = floor_log2_u32(max_magnitude);
    let quality_planes = msb.saturating_sub(2);
    debug_assert!(
        quality_planes <= 15,
        "block magnitude exceeds the v1 bit-plane field"
    );

    let mut code_word = quality_planes << 16;
    code_word |= (quant_scale_code as u32 & 0xf) << 20;
    for (subblock, &sub_max) in subblock_max.iter().enumerate() {
        let shifted = sub_max >> quality_planes;
        let plane_code = if shifted > 0 {
            floor_log2_u32(shifted) + 1
        } else {
            0
        };
        code_word |= plane_code << (2 * subblock);
    }

    // 5) 计算 q = 0..15 的率失真曲线：8 子块各自累加后再按固定二叉树规约，与 GPU `quant.comp` 逐 ULP 一致。
    let inv_squared = inv_quant * inv_quant;
    let factor = rdo_distortion_scale * inv_squared;

    out.cost_bits[0] = (plane_bytes_at(0, msb, &subblock_max) * 8 + msb_hist[0]) as u16;
    out.distortion_f16[0] = 0;

    if !params.narrow_deadzone {
        let q_limit = msb.min(RD_POINTS as u32 - 1);
        for q in 1..=q_limit {
            let qi = q as usize;
            out.cost_bits[qi] = (plane_bytes_at(q, msb, &subblock_max) * 8 + msb_hist[qi]) as u16;

            let scale_q = (1u64 << q) as f32;
            let mut sub_err = [0.0f32; SUBBLOCKS_PER_BLOCK];
            for s in 0..SUBBLOCKS_PER_BLOCK {
                if (subblock_max[s] >> q) == 0 {
                    sub_err[s] = sub_energy[s];
                    continue;
                }
                let base = s * COEFFS_PER_SUBBLOCK;
                let abs_s = &abs_payload[base..base + COEFFS_PER_SUBBLOCK];
                let mag_s = &mag_u32[base..base + COEFFS_PER_SUBBLOCK];
                let mut lane_sum = 0.0f32;
                for k in 0..COEFFS_PER_SUBBLOCK {
                    let qmag = mag_s[k] >> q;
                    let reconstructed = params.reconstruct_abs(qmag, scale_q);
                    let error = abs_s[k] - reconstructed;
                    lane_sum += error * error;
                }
                sub_err[s] = lane_sum;
            }
            let sum = ((sub_err[0] + sub_err[1]) + (sub_err[2] + sub_err[3]))
                + ((sub_err[4] + sub_err[5]) + (sub_err[6] + sub_err[7]));
            out.distortion_f16[qi] = round_f16_bits((sum * factor).min(60_000.0));
        }

        let discard_index = (msb + 1) as usize;
        if discard_index < RD_POINTS {
            let sum = ((sub_energy[0] + sub_energy[1]) + (sub_energy[2] + sub_energy[3]))
                + ((sub_energy[4] + sub_energy[5]) + (sub_energy[6] + sub_energy[7]));
            let discard = round_f16_bits((sum * factor).min(60_000.0));
            for q in discard_index..RD_POINTS {
                out.cost_bits[q] = 0;
                out.distortion_f16[q] = discard;
            }
        }
        out.code_word = code_word;
        out.num_planes = (msb + 1).min(u8::MAX as u32) as u8;
    } else {
        // 7/8 缩窄死区：最远可能延展到 `q = msb + 1`（`q = msb + 2` 必然全零）。
        let q_max_check = (msb + 1).min(RD_POINTS as u32 - 1);
        let mut last_nonzero_q = 0u32;
        for q in 1..=q_max_check {
            let qi = q as usize;
            let scale_q = (1u64 << q) as f32;
            let mut sub_max_q = [0u32; SUBBLOCKS_PER_BLOCK];
            let mut sub_err = [0.0f32; SUBBLOCKS_PER_BLOCK];
            let mut sign_bits_q = 0u32;
            let mut max_q = 0u32;
            for s in 0..SUBBLOCKS_PER_BLOCK {
                let base = s * COEFFS_PER_SUBBLOCK;
                let abs_s = &abs_payload[base..base + COEFFS_PER_SUBBLOCK];
                let mag_s = &mag_u32[base..base + COEFFS_PER_SUBBLOCK];
                let mut sm = 0u32;
                let mut lane_sum = 0.0f32;
                for k in 0..COEFFS_PER_SUBBLOCK {
                    let promo = ((promote_low >> (base + k)) & 1) != 0;
                    let qmag = params.quantize_mag(mag_s[k], promo, q);
                    if qmag != 0 {
                        sign_bits_q += 1;
                        sm = sm.max(qmag);
                    }
                    let reconstructed = params.reconstruct_abs(qmag, scale_q);
                    let error = abs_s[k] - reconstructed;
                    lane_sum += error * error;
                }
                sub_max_q[s] = sm;
                max_q = max_q.max(sm);
                sub_err[s] = lane_sum;
            }
            if max_q == 0 {
                break;
            }
            last_nonzero_q = q;
            let pb = plane_bytes_for_sub_max_q(&sub_max_q);
            out.cost_bits[qi] = (pb * 8 + sign_bits_q) as u16;
            let sum = ((sub_err[0] + sub_err[1]) + (sub_err[2] + sub_err[3]))
                + ((sub_err[4] + sub_err[5]) + (sub_err[6] + sub_err[7]));
            out.distortion_f16[qi] = round_f16_bits((sum * factor).min(60_000.0));
        }

        let num_planes = if msb + 1 >= RD_POINTS as u32 {
            // 超高动态范围（msb >= 15）：判断 msb + 1 是否仍存在提升非零系数
            let q_ext = msb + 1;
            let has_ext = mag_u32.iter().any(|&m| m >= (7u32 << (q_ext - 3)));
            if has_ext { msb + 2 } else { msb + 1 }
        } else {
            last_nonzero_q + 1
        };
        let discard_index = num_planes as usize;
        if discard_index < RD_POINTS {
            let sum = ((sub_energy[0] + sub_energy[1]) + (sub_energy[2] + sub_energy[3]))
                + ((sub_energy[4] + sub_energy[5]) + (sub_energy[6] + sub_energy[7]));
            let discard = round_f16_bits((sum * factor).min(60_000.0));
            for q in discard_index..RD_POINTS {
                out.cost_bits[q] = 0;
                out.distortion_f16[q] = discard;
            }
        }
        out.code_word = code_word;
        out.num_planes = num_planes.min(u8::MAX as u32) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_quant {
    use std::arch::x86_64::*;

    use super::{
        block_adaptive_scale, floor_log2_u32, plane_bytes_at, quantize_block_compact_scalar,
        round_f16_bits, BandQuantParams, CompactQuantBlock, RD_POINTS, SUBBLOCKS_PER_BLOCK,
    };

    /// 将 4 个行向量（各含左 4 列 + 右 4 列）在 128-bit lane 内原地转置为 4 个跨子块向量：
    /// `out[j]` 的 8 个 lane 分别为子块 `0..7` 的第 `j` 个偶/奇系数，零 cross-lane shuffle。
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_4x4_in_lanes(
        r0: __m256,
        r1: __m256,
        r2: __m256,
        r3: __m256,
    ) -> [__m256; 4] {
        let t0 = _mm256_unpacklo_ps(r0, r1);
        let t1 = _mm256_unpackhi_ps(r0, r1);
        let t2 = _mm256_unpacklo_ps(r2, r3);
        let t3 = _mm256_unpackhi_ps(r2, r3);
        [
            _mm256_shuffle_ps(t0, t2, 0x44),
            _mm256_shuffle_ps(t0, t2, 0xEE),
            _mm256_shuffle_ps(t1, t3, 0x44),
            _mm256_shuffle_ps(t1, t3, 0xEE),
        ]
    }

    /// AVX2 计算单向量 `q = 0` 存储幅值与低档位（`q = 1 / 2`）提升掩码（lane 值 `0` 或 `-1`）。
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn quantize_q0_vec(
        abs_v: __m256,
        narrow: bool,
        vzero_i: __m256i,
        vone_i: __m256i,
        vthree_i: __m256i,
        v0875: __m256,
        v175: __m256,
        v350: __m256,
    ) -> (__m256i, __m256i) {
        let raw = _mm256_cvttps_epi32(abs_v);
        if !narrow {
            return (raw, vzero_i);
        }
        let is_zero = _mm256_cmpeq_epi32(raw, vzero_i);
        let ge_0875 = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(abs_v, v0875));
        let q0_promo = _mm256_and_si256(is_zero, ge_0875);
        let mag = _mm256_or_si256(raw, _mm256_and_si256(q0_promo, vone_i));

        let p1 = _mm256_and_si256(
            _mm256_cmpeq_epi32(raw, vone_i),
            _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(abs_v, v175)),
        );
        let p2 = _mm256_and_si256(
            _mm256_cmpeq_epi32(raw, vthree_i),
            _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(abs_v, v350)),
        );
        (mag, _mm256_or_si256(p1, p2))
    }

    /// AVX2 融合量化内核：直接从 8 行源平面（或连续 8×8 缓冲）寄存器内完成：
    /// 1. 零拷贝空块早退（LL `< 1.0`、细节带 `< 0.875` 直接返回，跳过全部重排/写幅值/RD）；
    /// 2. 跨 8 子块并行（每 YMM 对应 8 个子块的同位置 `k`），严格保持每个子块内 `k=0..7`
    ///    的累加顺序与标量/GPU `quant.comp` 逐 ULP 一致；
    /// 3. 支持高频细节带 7/8 零进位缩窄死区与分档质心重建 `(0.25, 0.45)`。
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn quantize_block_rows_avx2(
        base_ptr: *const f32,
        row_stride: usize,
        quant_resolution: f32,
        rdo_distortion_scale: f32,
        params: BandQuantParams,
        out: &mut CompactQuantBlock,
    ) {
        let vres = _mm256_set1_ps(quant_resolution);
        let vsign = _mm256_set1_ps(-0.0);

        // 1) 直接从源平面读 8 行到 YMM 并乘 quant_resolution，同步求全块最大绝对值。
        let s0 = _mm256_mul_ps(_mm256_loadu_ps(base_ptr), vres);
        let s1 = _mm256_mul_ps(_mm256_loadu_ps(base_ptr.add(row_stride)), vres);
        let s2 = _mm256_mul_ps(_mm256_loadu_ps(base_ptr.add(row_stride * 2)), vres);
        let s3 = _mm256_mul_ps(_mm256_loadu_ps(base_ptr.add(row_stride * 3)), vres);
        let s4 = _mm256_mul_ps(_mm256_loadu_ps(base_ptr.add(row_stride * 4)), vres);
        let s5 = _mm256_mul_ps(_mm256_loadu_ps(base_ptr.add(row_stride * 5)), vres);
        let s6 = _mm256_mul_ps(_mm256_loadu_ps(base_ptr.add(row_stride * 6)), vres);
        let s7 = _mm256_mul_ps(_mm256_loadu_ps(base_ptr.add(row_stride * 7)), vres);

        let m01 = _mm256_max_ps(_mm256_andnot_ps(vsign, s0), _mm256_andnot_ps(vsign, s1));
        let m23 = _mm256_max_ps(_mm256_andnot_ps(vsign, s2), _mm256_andnot_ps(vsign, s3));
        let m45 = _mm256_max_ps(_mm256_andnot_ps(vsign, s4), _mm256_andnot_ps(vsign, s5));
        let m67 = _mm256_max_ps(_mm256_andnot_ps(vsign, s6), _mm256_andnot_ps(vsign, s7));
        let m0123 = _mm256_max_ps(m01, m23);
        let m4567 = _mm256_max_ps(m45, m67);
        let m_all = _mm256_max_ps(m0123, m4567);

        let hi128 = _mm256_extractf128_ps(m_all, 1);
        let lo128 = _mm256_castps256_ps128(m_all);
        let m128 = _mm_max_ps(lo128, hi128);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let max_scaled = _mm_cvtss_f32(m32);

        // 检查 NaN/Inf：`_CMP_LT_OQ` 对 NaN 与 +Inf 均返回 false，只要任意 lane 非有限值即回退标量路径，
        // 严格保持与标量 `!max_scaled.is_finite()` 一致。
        let vinf = _mm256_set1_ps(f32::INFINITY);
        let any_nonfinite =
            _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(m_all, vinf)) != 0xff;
        if any_nonfinite {
            let mut coeffs = [0.0f32; 64];
            for ly in 0..8usize {
                std::ptr::copy_nonoverlapping(
                    base_ptr.add(ly * row_stride),
                    coeffs.as_mut_ptr().add(ly * 8),
                    8,
                );
            }
            quantize_block_compact_scalar(&coeffs, quant_resolution, rdo_distortion_scale, params, out);
            return;
        }

        // 空块早退：零拷贝、零写 magnitudes、零 RD 计算。
        if max_scaled < params.deadzone_threshold() {
            out.write_empty();
            return;
        }

        let (quant_scale_code, quant_scale) = block_adaptive_scale(max_scaled);
        if max_scaled * quant_scale >= 2_147_483_520.0 {
            // 2_147_483_520.0 是小于 2^31 的最大可精确表示为 f32 的整数；超过此值时
            // `_mm256_cvttps_epi32` 会返回 0x8000_0000 哨兵，需回退标量 u32 饱和路径。
            let mut coeffs = [0.0f32; 64];
            for ly in 0..8usize {
                std::ptr::copy_nonoverlapping(
                    base_ptr.add(ly * row_stride),
                    coeffs.as_mut_ptr().add(ly * 8),
                    8,
                );
            }
            quantize_block_compact_scalar(&coeffs, quant_resolution, rdo_distortion_scale, params, out);
            return;
        }

        let overall_quant_scale = quant_resolution * quant_scale;
        let inv_quant = if overall_quant_scale > 0.0 {
            1.0 / overall_quant_scale
        } else {
            0.0
        };

        // 2) 乘上块自适应缩放，同时得到按 payload 顺序的子块向量（用于写 magnitudes / signs / promote_low）
        // 以及按 k=0..7 转置的跨子块向量（用于 8-wide 无分支 RD 曲线与严格顺序累加）。
        let vqscale = _mm256_set1_ps(quant_scale);
        let v0 = _mm256_mul_ps(s0, vqscale);
        let v1 = _mm256_mul_ps(s1, vqscale);
        let v2 = _mm256_mul_ps(s2, vqscale);
        let v3 = _mm256_mul_ps(s3, vqscale);
        let v4 = _mm256_mul_ps(s4, vqscale);
        let v5 = _mm256_mul_ps(s5, vqscale);
        let v6 = _mm256_mul_ps(s6, vqscale);
        let v7 = _mm256_mul_ps(s7, vqscale);

        let vzero = _mm256_setzero_ps();
        let vzero_i = _mm256_setzero_si256();
        let vone_i = _mm256_set1_epi32(1);
        let vthree_i = _mm256_set1_epi32(3);
        let v0875 = _mm256_set1_ps(0.875);
        let v175 = _mm256_set1_ps(1.75);
        let v350 = _mm256_set1_ps(3.5);
        let narrow = params.narrow_deadzone;

        let pair_rows = [(v0, v1), (v2, v3), (v4, v5), (v6, v7)];
        let mut signs = 0u64;
        let mut promote_low = 0u64;
        let mut sub_mags_i32 = [vzero_i; 8];
        let mut max_mag_v = vzero_i;

        for (p, &(ra, rb)) in pair_rows.iter().enumerate() {
            let lo = _mm256_unpacklo_ps(ra, rb);
            let hi = _mm256_unpackhi_ps(ra, rb);
            let sub_l = _mm256_permute2f128_ps(lo, hi, 0x20); // subblock p (0..3)
            let sub_r = _mm256_permute2f128_ps(lo, hi, 0x31); // subblock p+4 (4..7)

            let sl_bits = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(sub_l, vzero)) as u64;
            let sr_bits = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(sub_r, vzero)) as u64;
            signs |= sl_bits << (p * 8);
            signs |= sr_bits << ((p + 4) * 8);

            let (ml, pl) = quantize_q0_vec(
                _mm256_andnot_ps(vsign, sub_l),
                narrow,
                vzero_i,
                vone_i,
                vthree_i,
                v0875,
                v175,
                v350,
            );
            let (mr, pr) = quantize_q0_vec(
                _mm256_andnot_ps(vsign, sub_r),
                narrow,
                vzero_i,
                vone_i,
                vthree_i,
                v0875,
                v175,
                v350,
            );
            if narrow {
                promote_low |= (_mm256_movemask_ps(_mm256_castsi256_ps(pl)) as u64) << (p * 8);
                promote_low |= (_mm256_movemask_ps(_mm256_castsi256_ps(pr)) as u64) << ((p + 4) * 8);
            }
            sub_mags_i32[p] = ml;
            sub_mags_i32[p + 4] = mr;
            max_mag_v = _mm256_max_epu32(max_mag_v, _mm256_max_epu32(ml, mr));
        }

        // 水平求 max_magnitude。
        let mm_hi = _mm256_extracti128_si256(max_mag_v, 1);
        let mm_lo = _mm256_castsi256_si128(max_mag_v);
        let mm4 = _mm_max_epu32(mm_lo, mm_hi);
        let mm2 = _mm_max_epu32(mm4, _mm_shuffle_epi32(mm4, 0xEE));
        let mm1 = _mm_max_epu32(mm2, _mm_shuffle_epi32(mm2, 0x55));
        let max_magnitude = _mm_cvtsi128_si32(mm1) as u32;

        out.signs = signs;
        out.promote_low = promote_low;
        if max_magnitude == 0 {
            out.write_empty();
            return;
        }

        // 写出紧凑 magnitudes (u16)：相邻两个子块 16 个 u32 打包成 16 个 u16 一次 32B 写回。
        let mp = out.magnitudes.as_mut_ptr();
        let mask_u16 = _mm256_set1_epi32(0xffff);
        if max_magnitude <= u16::MAX as u32 {
            out.has_hi_mag = 0;
            for pair in 0..4usize {
                let a = sub_mags_i32[pair * 2];
                let b = sub_mags_i32[pair * 2 + 1];
                let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(a, b), 0xD8);
                _mm256_storeu_si256(mp.add(pair * 16) as *mut __m256i, packed);
            }
        } else {
            out.has_hi_mag = 1;
            out.hi_mag = [0u8; 16];
            let mut tmp = [0u32; 8];
            for s in 0..8usize {
                let a = sub_mags_i32[s];
                let lo16 = _mm256_and_si256(a, mask_u16);
                let packed128 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(
                    _mm256_packus_epi32(lo16, vzero_i),
                    0xD8,
                ));
                _mm_storeu_si128(mp.add(s * 8) as *mut __m128i, packed128);
                _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, a);
                for k in 0..8usize {
                    let hi = (tmp[k] >> 16) & 0x3;
                    if hi != 0 {
                        let idx = s * 8 + k;
                        out.hi_mag[idx >> 2] |= (hi as u8) << ((idx & 3) * 2);
                    }
                }
            }
        }

        // 3) 4×4 lane 内转置得到跨 8 子块的 abs_k[0..8]、mag_k[0..8] 与 promo_k[0..8]。
        let even_k = transpose_4x4_in_lanes(
            _mm256_andnot_ps(vsign, v0),
            _mm256_andnot_ps(vsign, v2),
            _mm256_andnot_ps(vsign, v4),
            _mm256_andnot_ps(vsign, v6),
        );
        let odd_k = transpose_4x4_in_lanes(
            _mm256_andnot_ps(vsign, v1),
            _mm256_andnot_ps(vsign, v3),
            _mm256_andnot_ps(vsign, v5),
            _mm256_andnot_ps(vsign, v7),
        );
        let abs_k = [
            even_k[0], odd_k[0], even_k[1], odd_k[1], even_k[2], odd_k[2], even_k[3], odd_k[3],
        ];
        let mut mag_k = [vzero_i; 8];
        let mut promo_k = [vzero_i; 8];
        let mut sub_energy_v = vzero;
        let mut sub_max_v = vzero_i;
        let mut sign_bits_q0 = 0u32;

        for k in 0..8usize {
            let ak = abs_k[k];
            // 保持非 FMA 两次舍入，与标量 `energy += abs_val * abs_val` 逐 ULP 一致。
            sub_energy_v = _mm256_add_ps(sub_energy_v, _mm256_mul_ps(ak, ak));
            let (mk, pk) = quantize_q0_vec(ak, narrow, vzero_i, vone_i, vthree_i, v0875, v175, v350);
            mag_k[k] = mk;
            promo_k[k] = pk;
            sub_max_v = _mm256_max_epu32(sub_max_v, mk);
            let is_zero = _mm256_cmpeq_epi32(mk, vzero_i);
            sign_bits_q0 += (!(_mm256_movemask_ps(_mm256_castsi256_ps(is_zero))) & 0xff).count_ones();
        }

        let mut subblock_max = [0u32; SUBBLOCKS_PER_BLOCK];
        _mm256_storeu_si256(subblock_max.as_mut_ptr() as *mut __m256i, sub_max_v);

        let msb = floor_log2_u32(max_magnitude);
        let quality_planes = msb.saturating_sub(2);
        debug_assert!(
            quality_planes <= 15,
            "block magnitude exceeds the v1 bit-plane field"
        );

        let mut code_word = quality_planes << 16;
        code_word |= (quant_scale_code as u32 & 0xf) << 20;
        for (subblock, &sub_max) in subblock_max.iter().enumerate() {
            let shifted = sub_max >> quality_planes;
            let plane_code = if shifted > 0 {
                floor_log2_u32(shifted) + 1
            } else {
                0
            };
            code_word |= plane_code << (2 * subblock);
        }

        // 4) 跨 8 子块并行计算 q=0..qmax 的成本与加权失真曲线（每 lane 严格 k=0..7 累加）。
        let inv_squared = inv_quant * inv_quant;
        let factor = rdo_distortion_scale * inv_squared;

        out.cost_bits[0] = (plane_bytes_at(0, msb, &subblock_max) * 8 + sign_bits_q0) as u16;
        out.distortion_f16[0] = 0;

        let vbias_m1 = _mm256_set1_ps(params.recon_bias_m1);
        let vbias_hi = _mm256_set1_ps(params.recon_bias_hi);
        let mut sub_err = [0.0f32; SUBBLOCKS_PER_BLOCK];

        if !narrow {
            let q_limit = msb.min(RD_POINTS as u32 - 1);
            for q in 1..=q_limit {
                let qi = q as usize;
                let vq = _mm_cvtsi32_si128(q as i32);
                let vscale_q = _mm256_set1_ps((1u64 << q) as f32);
                let mut lane_sum = vzero;
                let mut sign_bits_q = 0u32;

                for k in 0..8usize {
                    let qmag = _mm256_srl_epi32(mag_k[k], vq);
                    let is_zero = _mm256_castsi256_ps(_mm256_cmpeq_epi32(qmag, vzero_i));
                    sign_bits_q += (!(_mm256_movemask_ps(is_zero)) & 0xff).count_ones();
                    let is_one = _mm256_castsi256_ps(_mm256_cmpeq_epi32(qmag, vone_i));
                    let vbias = _mm256_blendv_ps(vbias_hi, vbias_m1, is_one);
                    let rec = _mm256_andnot_ps(
                        is_zero,
                        _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(qmag), vbias), vscale_q),
                    );
                    let err = _mm256_sub_ps(abs_k[k], rec);
                    lane_sum = _mm256_add_ps(lane_sum, _mm256_mul_ps(err, err));
                }

                out.cost_bits[qi] = (plane_bytes_at(q, msb, &subblock_max) * 8 + sign_bits_q) as u16;
                _mm256_storeu_ps(sub_err.as_mut_ptr(), lane_sum);
                let sum = ((sub_err[0] + sub_err[1]) + (sub_err[2] + sub_err[3]))
                    + ((sub_err[4] + sub_err[5]) + (sub_err[6] + sub_err[7]));
                out.distortion_f16[qi] = round_f16_bits((sum * factor).min(60_000.0));
            }

            let discard_index = (msb + 1) as usize;
            if discard_index < RD_POINTS {
                let mut sub_energy = [0.0f32; SUBBLOCKS_PER_BLOCK];
                _mm256_storeu_ps(sub_energy.as_mut_ptr(), sub_energy_v);
                let sum = ((sub_energy[0] + sub_energy[1]) + (sub_energy[2] + sub_energy[3]))
                    + ((sub_energy[4] + sub_energy[5]) + (sub_energy[6] + sub_energy[7]));
                let discard = round_f16_bits((sum * factor).min(60_000.0));
                for q in discard_index..RD_POINTS {
                    out.cost_bits[q] = 0;
                    out.distortion_f16[q] = discard;
                }
            }
            out.code_word = code_word;
            out.num_planes = (msb + 1).min(u8::MAX as u32) as u8;
        } else {
            let q_max_check = (msb + 1).min(RD_POINTS as u32 - 1);
            let mut last_nonzero_q = 0u32;
            let mut sub_max_q = [0u32; SUBBLOCKS_PER_BLOCK];
            for q in 1..=q_max_check {
                let qi = q as usize;
                let vq = _mm_cvtsi32_si128(q as i32);
                let vscale_q = _mm256_set1_ps((1u64 << q) as f32);
                let vthr = if q >= 3 {
                    _mm256_set1_epi32((7u32 << (q - 3)) as i32)
                } else {
                    vzero_i
                };
                let mut lane_sum = vzero;
                let mut sign_bits_q = 0u32;
                let mut sub_max_q_v = vzero_i;

                for k in 0..8usize {
                    let mk = mag_k[k];
                    let base = _mm256_srl_epi32(mk, vq);
                    let base_is_zero = _mm256_cmpeq_epi32(base, vzero_i);
                    let promo_mask = match q {
                        1 => _mm256_and_si256(_mm256_cmpeq_epi32(mk, vone_i), promo_k[k]),
                        2 => _mm256_and_si256(_mm256_cmpeq_epi32(mk, vthree_i), promo_k[k]),
                        _ => {
                            let ge_thr = _mm256_cmpeq_epi32(_mm256_min_epu32(mk, vthr), vthr);
                            _mm256_and_si256(base_is_zero, ge_thr)
                        }
                    };
                    let qmag = _mm256_or_si256(base, _mm256_and_si256(promo_mask, vone_i));
                    sub_max_q_v = _mm256_max_epu32(sub_max_q_v, qmag);

                    let is_zero = _mm256_castsi256_ps(_mm256_cmpeq_epi32(qmag, vzero_i));
                    sign_bits_q += (!(_mm256_movemask_ps(is_zero)) & 0xff).count_ones();
                    let is_one = _mm256_castsi256_ps(_mm256_cmpeq_epi32(qmag, vone_i));
                    let vbias = _mm256_blendv_ps(vbias_hi, vbias_m1, is_one);
                    let rec = _mm256_andnot_ps(
                        is_zero,
                        _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(qmag), vbias), vscale_q),
                    );
                    let err = _mm256_sub_ps(abs_k[k], rec);
                    lane_sum = _mm256_add_ps(lane_sum, _mm256_mul_ps(err, err));
                }

                if sign_bits_q == 0 {
                    break;
                }
                last_nonzero_q = q;
                _mm256_storeu_si256(sub_max_q.as_mut_ptr() as *mut __m256i, sub_max_q_v);
                let pb = super::plane_bytes_for_sub_max_q(&sub_max_q);
                out.cost_bits[qi] = (pb * 8 + sign_bits_q) as u16;
                _mm256_storeu_ps(sub_err.as_mut_ptr(), lane_sum);
                let sum = ((sub_err[0] + sub_err[1]) + (sub_err[2] + sub_err[3]))
                    + ((sub_err[4] + sub_err[5]) + (sub_err[6] + sub_err[7]));
                out.distortion_f16[qi] = round_f16_bits((sum * factor).min(60_000.0));
            }

            let num_planes = if msb + 1 >= RD_POINTS as u32 {
                let q_ext = msb + 1;
                let has_ext = max_magnitude >= (7u32 << (q_ext - 3));
                if has_ext { msb + 2 } else { msb + 1 }
            } else {
                last_nonzero_q + 1
            };
            let discard_index = num_planes as usize;
            if discard_index < RD_POINTS {
                let mut sub_energy = [0.0f32; SUBBLOCKS_PER_BLOCK];
                _mm256_storeu_ps(sub_energy.as_mut_ptr(), sub_energy_v);
                let sum = ((sub_energy[0] + sub_energy[1]) + (sub_energy[2] + sub_energy[3]))
                    + ((sub_energy[4] + sub_energy[5]) + (sub_energy[6] + sub_energy[7]));
                let discard = round_f16_bits((sum * factor).min(60_000.0));
                for q in discard_index..RD_POINTS {
                    out.cost_bits[q] = 0;
                    out.distortion_f16[q] = discard;
                }
            }
            out.code_word = code_word;
            out.num_planes = num_planes.min(u8::MAX as u32) as u8;
        }
    }
}

/// 从带行跨距的平面指针直接量化一个完全在界内的 8x8 块（支持 AVX2 零拷贝空块早退）。
///
/// # Safety
/// 调用方必须保证 `base_ptr` 起连续 8 行、每行至少 8 个 `f32`（跨距 `row_stride`）均可读。
#[inline]
pub(crate) unsafe fn quantize_block_strided_compact_into(
    base_ptr: *const f32,
    row_stride: usize,
    quant_resolution: f32,
    rdo_distortion_scale: f32,
    params: BandQuantParams,
    use_avx2: bool,
    out: &mut CompactQuantBlock,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        avx2_quant::quantize_block_rows_avx2(
            base_ptr,
            row_stride,
            quant_resolution,
            rdo_distortion_scale,
            params,
            out,
        );
        return;
    }
    let _ = use_avx2;
    let mut coeffs = [0.0f32; 64];
    for ly in 0..8usize {
        std::ptr::copy_nonoverlapping(
            base_ptr.add(ly * row_stride),
            coeffs.as_mut_ptr().add(ly * 8),
            8,
        );
    }
    quantize_block_compact_scalar(&coeffs, quant_resolution, rdo_distortion_scale, params, out);
}

/// 量化一个已补零的 8x8 块并写入 `CompactQuantBlock`（支持 AVX2 加速）。
#[inline]
pub(crate) fn quantize_block_compact_into(
    coeffs: &[f32; 64],
    quant_resolution: f32,
    rdo_distortion_scale: f32,
    params: BandQuantParams,
    use_avx2: bool,
    out: &mut CompactQuantBlock,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: coeffs 是连续 64 个 f32（8 行 × 跨距 8）。
        unsafe {
            avx2_quant::quantize_block_rows_avx2(
                coeffs.as_ptr(),
                8,
                quant_resolution,
                rdo_distortion_scale,
                params,
                out,
            );
        }
        return;
    }
    let _ = use_avx2;
    quantize_block_compact_scalar(coeffs, quant_resolution, rdo_distortion_scale, params, out);
}

/// 量化一个 8x8 块并直接写入 `out`（避免 400 B 返回拷贝；空块只清零必要头字段）。
///
/// `coeffs` 是 8x8 内部的行优先顺序；越界系数必须由调用方补 0。
/// `quant_resolution` 是该频带基础解码 scale 的倒数（量化时乘上去）；
/// `rdo_distortion_scale` 是 CSF/噪声功率权重，已包含参考实现的 1/256。
pub fn quantize_block_into(
    coeffs: &[f32; 64],
    quant_resolution: f32,
    rdo_distortion_scale: f32,
    out: &mut QuantizedBlock,
) {
    // 第一步：把系数乘上频带基础分辨率，并求块内最大绝对值。
    let mut scaled = [0.0f32; 64];
    let mut max_scaled = 0.0f32;
    for (dst, &src) in scaled.iter_mut().zip(coeffs) {
        let value = src * quant_resolution;
        *dst = value;
        max_scaled = max_scaled.max(value.abs());
    }

    // 空块早退：max_scaled < 1.0 时 block_adaptive_scale 恒返回 1.0，全部截断为 0。
    // 仅重置 RDO 与打包读取的头字段，跳过 256 B magnitudes 清零与全部 RD 计算。
    if !max_scaled.is_finite() || max_scaled < 1.0 {
        out.code_word = 0;
        out.num_planes = 0;
        out.cost_bits[0] = 0;
        out.distortion[0] = 0.0;
        return;
    }

    // 第二步：根据块最大值选择 4 位自适应缩放，目标是把最大值压到 2^e-0.25。
    let (quant_scale_code, quant_scale) = block_adaptive_scale(max_scaled);
    let overall_quant_scale = quant_resolution * quant_scale;
    let inv_quant = if overall_quant_scale > 0.0 {
        1.0 / overall_quant_scale
    } else {
        0.0
    };

    // 第三步：按 payload 顺序（子块 0..7，子块内 k 0..7）同步完成缩放、截断、
    // 连续 abs_payload 重排、子块能量与 16 槽 MSB 直方图统计。
    let mut abs_payload = [0.0f32; 64];
    let mut signs = 0u64;
    let mut subblock_max = [0u32; SUBBLOCKS_PER_BLOCK];
    let mut sub_energy = [0.0f32; SUBBLOCKS_PER_BLOCK];
    let mut msb_hist = [0u32; RD_POINTS];
    let mut max_magnitude = 0u32;

    for subblock in 0..SUBBLOCKS_PER_BLOCK {
        let base_x = 4 * (subblock >> 2);
        let base_y = 2 * (subblock & 3);
        let row0 = base_y * 8 + base_x;
        let row1 = row0 + 8;
        let dst_base = subblock * COEFFS_PER_SUBBLOCK;
        let mut sub_max = 0u32;
        let mut energy = 0.0f32;
        for k in 0..COEFFS_PER_SUBBLOCK {
            let raster = if (k & 1) == 0 {
                row0 + (k >> 1)
            } else {
                row1 + (k >> 1)
            };
            let value = scaled[raster] * quant_scale;
            let abs_val = value.abs();
            abs_payload[dst_base + k] = abs_val;
            energy += abs_val * abs_val;

            let magnitude = abs_val.trunc().min(u32::MAX as f32) as u32;
            out.magnitudes[dst_base + k] = magnitude;
            if value < 0.0 {
                signs |= 1u64 << (dst_base + k);
            }
            if magnitude != 0 {
                let b = floor_log2_u32(magnitude).min(RD_POINTS as u32 - 1) as usize;
                msb_hist[b] += 1;
                sub_max = sub_max.max(magnitude);
            }
        }
        subblock_max[subblock] = sub_max;
        sub_energy[subblock] = energy;
        max_magnitude = max_magnitude.max(sub_max);
    }

    out.signs = signs;

    // 浮点边界极端情况（scaled * quant_scale 后截断全 0）。
    if max_magnitude == 0 {
        out.code_word = 0;
        out.num_planes = 0;
        out.cost_bits[0] = 0;
        out.distortion[0] = 0.0;
        return;
    }

    // 后缀和：msb_hist[q] 变为所有满足 (mag >> q) != 0 的系数个数（即 q 档符号位数）。
    for q in (0..RD_POINTS - 1).rev() {
        msb_hist[q] += msb_hist[q + 1];
    }

    // 第四步：构造控制字。公共平面数取 msb-2（至少 0），
    // 这样每个子块最多再需要 2 位额外平面，正好塞进 2 bit 字段。
    let msb = floor_log2_u32(max_magnitude);
    let quality_planes = msb.saturating_sub(2);
    debug_assert!(
        quality_planes <= 15,
        "block magnitude exceeds the v1 bit-plane field"
    );

    let mut code_word = quality_planes << 16;
    code_word |= (quant_scale_code as u32 & 0xf) << 20;
    for (subblock, &sub_max) in subblock_max.iter().enumerate() {
        let shifted = sub_max >> quality_planes;
        let plane_code = if shifted > 0 {
            floor_log2_u32(shifted) + 1
        } else {
            0
        };
        code_word |= plane_code << (2 * subblock);
    }

    // 第五步：为 q=0..=msb 计算成本/失真曲线。
    // 失真按 8 个 4x2 子块各自累加后再做 8-lane 二叉树归约，与 GPU `quant.comp`
    // 零 SLM 寄存器归约保持逐 ULP 一致。
    let inv_squared = inv_quant * inv_quant;
    let factor = rdo_distortion_scale * inv_squared;
    let q_limit = msb.min(RD_POINTS as u32 - 1);

    out.cost_bits[0] = plane_bytes_at(0, msb, &subblock_max) * 8 + msb_hist[0];
    out.distortion[0] = 0.0;

    for q in 1..=q_limit {
        let qi = q as usize;
        out.cost_bits[qi] = plane_bytes_at(q, msb, &subblock_max) * 8 + msb_hist[qi];

        let scale_q = (1u64 << q) as f32;
        let mut sub_err = [0.0f32; SUBBLOCKS_PER_BLOCK];
        for s in 0..SUBBLOCKS_PER_BLOCK {
            // 子块截断后全零时，重建值恒为 0，误差平方和严格等于预计算的 sub_energy[s]。
            if (subblock_max[s] >> q) == 0 {
                sub_err[s] = sub_energy[s];
                continue;
            }
            let base = s * COEFFS_PER_SUBBLOCK;
            let abs_s = &abs_payload[base..base + COEFFS_PER_SUBBLOCK];
            let mag_s = &out.magnitudes[base..base + COEFFS_PER_SUBBLOCK];
            let mut lane_sum = 0.0f32;
            for k in 0..COEFFS_PER_SUBBLOCK {
                let qmag = mag_s[k] >> q;
                let reconstructed = if qmag != 0 {
                    (qmag as f32 + 0.5) * scale_q
                } else {
                    0.0
                };
                let error = abs_s[k] - reconstructed;
                lane_sum += error * error;
            }
            sub_err[s] = lane_sum;
        }
        let sum = ((sub_err[0] + sub_err[1]) + (sub_err[2] + sub_err[3]))
            + ((sub_err[4] + sub_err[5]) + (sub_err[6] + sub_err[7]));
        out.distortion[qi] = round_f16((sum * factor).min(60_000.0));
    }

    // q=msb+1 表示整块丢弃：成本 0，失真是全部系数能量（直接复用 sub_energy）。
    let discard_index = (msb + 1) as usize;
    if discard_index < RD_POINTS {
        let sum = ((sub_energy[0] + sub_energy[1]) + (sub_energy[2] + sub_energy[3]))
            + ((sub_energy[4] + sub_energy[5]) + (sub_energy[6] + sub_energy[7]));
        let discard = round_f16((sum * factor).min(60_000.0));
        for q in discard_index..RD_POINTS {
            out.cost_bits[q] = 0;
            out.distortion[q] = discard;
        }
    }

    out.code_word = code_word;
    out.num_planes = (msb + 1).min(u8::MAX as u32);
}

/// 嵌套位平面版 8x8 块量化（供 HT-PyroPaCo v2 等单趟嵌套位平面编码器使用）：
/// - 全档位（`q >= 0`）统一双倍硬死区 `z = 1.0` 与嵌套右移截断 `m >> q`；
/// - 高频细节带按拉普拉斯 MMSE 质心 `(0.40, 0.45)`、LL 按中点 `0.5` 估算 RD 失真。
pub fn quantize_block_nested_for_band_into(
    coeffs: &[f32; 64],
    quant_resolution: f32,
    rdo_distortion_scale: f32,
    band: usize,
    out: &mut QuantizedBlock,
) {
    let params = BandQuantParams::for_nested_band(band);
    let mut scaled = [0.0f32; 64];
    let mut max_scaled = 0.0f32;
    for (dst, &src) in scaled.iter_mut().zip(coeffs) {
        let value = src * quant_resolution;
        *dst = value;
        max_scaled = max_scaled.max(value.abs());
    }
    if !max_scaled.is_finite() || max_scaled < params.deadzone_threshold() {
        out.code_word = 0;
        out.num_planes = 0;
        out.cost_bits[0] = 0;
        out.distortion[0] = 0.0;
        return;
    }

    let (quant_scale_code, quant_scale) = block_adaptive_scale(max_scaled);
    let overall_quant_scale = quant_resolution * quant_scale;
    let inv_quant = if overall_quant_scale > 0.0 {
        1.0 / overall_quant_scale
    } else {
        0.0
    };

    let mut abs_payload = [0.0f32; 64];
    let mut signs = 0u64;
    let mut subblock_max = [0u32; SUBBLOCKS_PER_BLOCK];
    let mut sub_energy = [0.0f32; SUBBLOCKS_PER_BLOCK];
    let mut msb_hist = [0u32; RD_POINTS];
    let mut max_magnitude = 0u32;

    for subblock in 0..SUBBLOCKS_PER_BLOCK {
        let base_x = 4 * (subblock >> 2);
        let base_y = 2 * (subblock & 3);
        let row0 = base_y * 8 + base_x;
        let row1 = row0 + 8;
        let dst_base = subblock * COEFFS_PER_SUBBLOCK;
        let mut sub_max = 0u32;
        let mut energy = 0.0f32;
        for k in 0..COEFFS_PER_SUBBLOCK {
            let raster = if (k & 1) == 0 {
                row0 + (k >> 1)
            } else {
                row1 + (k >> 1)
            };
            let value = scaled[raster] * quant_scale;
            let abs_val = value.abs();
            abs_payload[dst_base + k] = abs_val;
            energy += abs_val * abs_val;

            let (magnitude, _) = params.quantize_q0(abs_val);
            out.magnitudes[dst_base + k] = magnitude;
            if value < 0.0 {
                signs |= 1u64 << (dst_base + k);
            }
            if magnitude != 0 {
                let b = floor_log2_u32(magnitude).min(RD_POINTS as u32 - 1) as usize;
                msb_hist[b] += 1;
                sub_max = sub_max.max(magnitude);
            }
        }
        subblock_max[subblock] = sub_max;
        sub_energy[subblock] = energy;
        max_magnitude = max_magnitude.max(sub_max);
    }

    out.signs = signs;
    if max_magnitude == 0 {
        out.code_word = 0;
        out.num_planes = 0;
        out.cost_bits[0] = 0;
        out.distortion[0] = 0.0;
        return;
    }

    for q in (0..RD_POINTS - 1).rev() {
        msb_hist[q] += msb_hist[q + 1];
    }

    let msb = floor_log2_u32(max_magnitude);
    let quality_planes = msb.saturating_sub(2);
    let mut code_word = quality_planes << 16;
    code_word |= (quant_scale_code as u32 & 0xf) << 20;
    for (subblock, &sub_max) in subblock_max.iter().enumerate() {
        let shifted = sub_max >> quality_planes;
        let plane_code = if shifted > 0 {
            floor_log2_u32(shifted) + 1
        } else {
            0
        };
        code_word |= plane_code << (2 * subblock);
    }

    let inv_squared = inv_quant * inv_quant;
    let factor = rdo_distortion_scale * inv_squared;
    let q_limit = msb.min(RD_POINTS as u32 - 1);

    out.cost_bits[0] = plane_bytes_at(0, msb, &subblock_max) * 8 + msb_hist[0];
    out.distortion[0] = 0.0;

    for q in 1..=q_limit {
        let qi = q as usize;
        out.cost_bits[qi] = plane_bytes_at(q, msb, &subblock_max) * 8 + msb_hist[qi];

        let scale_q = (1u64 << q) as f32;
        let mut sub_err = [0.0f32; SUBBLOCKS_PER_BLOCK];
        for s in 0..SUBBLOCKS_PER_BLOCK {
            if (subblock_max[s] >> q) == 0 {
                sub_err[s] = sub_energy[s];
                continue;
            }
            let base = s * COEFFS_PER_SUBBLOCK;
            let abs_s = &abs_payload[base..base + COEFFS_PER_SUBBLOCK];
            let mag_s = &out.magnitudes[base..base + COEFFS_PER_SUBBLOCK];
            let mut lane_sum = 0.0f32;
            for k in 0..COEFFS_PER_SUBBLOCK {
                let qmag = mag_s[k] >> q;
                let reconstructed = params.reconstruct_abs(qmag, scale_q);
                let error = abs_s[k] - reconstructed;
                lane_sum += error * error;
            }
            sub_err[s] = lane_sum;
        }
        let sum = ((sub_err[0] + sub_err[1]) + (sub_err[2] + sub_err[3]))
            + ((sub_err[4] + sub_err[5]) + (sub_err[6] + sub_err[7]));
        out.distortion[qi] = round_f16((sum * factor).min(60_000.0));
    }

    let discard_index = (msb + 1) as usize;
    if discard_index < RD_POINTS {
        let sum = ((sub_energy[0] + sub_energy[1]) + (sub_energy[2] + sub_energy[3]))
            + ((sub_energy[4] + sub_energy[5]) + (sub_energy[6] + sub_energy[7]));
        let discard = round_f16((sum * factor).min(60_000.0));
        for q in discard_index..RD_POINTS {
            out.cost_bits[q] = 0;
            out.distortion[q] = discard;
        }
    }

    out.code_word = code_word;
    out.num_planes = (msb + 1).min(u8::MAX as u32);
}

/// 量化一个 8x8 块。
///
/// `coeffs` 是 8x8 内部的行优先顺序；越界系数必须由调用方补 0。
/// `quant_resolution` 是该频带基础解码 scale 的倒数（量化时乘上去）；
/// `rdo_distortion_scale` 是 CSF/噪声功率权重，已包含参考实现的 1/256。
pub fn quantize_block(
    coeffs: &[f32; 64],
    quant_resolution: f32,
    rdo_distortion_scale: f32,
) -> QuantizedBlock {
    let mut out = QuantizedBlock::default();
    quantize_block_into(coeffs, quant_resolution, rdo_distortion_scale, &mut out);
    out
}

/// 计算某个截断档位 `q` 下所有子块的位平面字节数（不含控制字和符号位）。
///
/// 复刻参考 shader 的 `early - 1` 技巧：
/// - `msb_shift = msb - q` 为截断后块内最高有效位下标；当 `msb_shift >= 3` 时存在公共位平面
///   `quality = msb_shift - 2`，否则全由子块各自的 2-bit 额外平面表达；
/// - `early` 以 `+1` 哨兵统一处理“有公共平面”和“仅部分子块非零”两种情况，最后 `saturating_sub(1)`
///   扣掉哨兵即得该子块需要传输的精确位平面字节数。
#[inline]
fn plane_bytes_at(q: u32, msb: u32, subblock_max: &[u32; SUBBLOCKS_PER_BLOCK]) -> u32 {
    let msb_shift = msb as i32 - q as i32;
    let has_quality = msb_shift >= 3;
    let quality = if has_quality {
        (msb_shift - 2) as u32
    } else {
        0
    };
    let mut plane_bytes = 0u32;

    for &sub_max in subblock_max {
        let mut b4 = sub_max >> q;
        let mut early = u32::from(b4 > 0);
        if has_quality {
            early = quality + 1;
            b4 >>= quality;
        }
        if b4 > 0 {
            early += floor_log2_u32(b4) + 1;
        }
        plane_bytes += early.saturating_sub(1);
    }

    plane_bytes
}

/// 按指定子带（`0 = LL`，`1..=3 = HL/LH/HH`）参数量化一个 8x8 块（含 7/8 细节死区与分档质心 RD）。
pub fn quantize_block_for_band(
    coeffs: &[f32; 64],
    quant_resolution: f32,
    rdo_distortion_scale: f32,
    band: usize,
) -> QuantizedBlock {
    let params = BandQuantParams::for_band(band);
    let mut cmp = CompactQuantBlock::default();
    quantize_block_compact_scalar(coeffs, quant_resolution, rdo_distortion_scale, params, &mut cmp);
    let mut out = QuantizedBlock {
        magnitudes: [0; 64],
        signs: cmp.signs,
        code_word: cmp.code_word,
        num_planes: cmp.num_planes as u32,
        cost_bits: [0; RD_POINTS],
        distortion: [0.0; RD_POINTS],
    };
    if cmp.code_word != 0 {
        for k in 0..64 {
            out.magnitudes[k] = cmp.magnitude_at(k);
        }
        for q in 0..RD_POINTS {
            out.cost_bits[q] = cmp.cost_bits[q] as u32;
            out.distortion[q] = f16_bits_to_f32(cmp.distortion_f16[q]);
        }
    }
    out
}

/// 按子带反量化一个系数（LL 用中点 `0.5`，高频细节带用分档质心 `0.25 / 0.45`）。
#[inline]
pub fn dequantize_coefficient_for_band(
    magnitude: u32,
    negative: bool,
    block_scale: f32,
    quant_scale_code: u8,
    band: usize,
) -> f32 {
    if magnitude == 0 {
        return 0.0;
    }
    let scale = block_scale * decode_quant_scale(quant_scale_code);
    let value = BandQuantParams::for_band(band).reconstruct_abs(magnitude, scale);
    if negative {
        -value
    } else {
        value
    }
}

/// 按子带反量化嵌套位平面（HT-PyroPaCo v2）系数（LL 用中点 `0.5`，高频细节带用拉普拉斯 MMSE 质心 `0.40 / 0.45`）。
#[inline]
pub fn dequantize_coefficient_for_nested_band(
    magnitude: u32,
    negative: bool,
    block_scale: f32,
    quant_scale_code: u8,
    band: usize,
) -> f32 {
    if magnitude == 0 {
        return 0.0;
    }
    let scale = block_scale * decode_quant_scale(quant_scale_code);
    let value = BandQuantParams::for_nested_band(band).reconstruct_abs(magnitude, scale);
    if negative {
        -value
    } else {
        value
    }
}

/// 反量化一个系数（测试/校验用，LL 标准中点重建）。
///
/// 非零幅值加 0.5 做死区中点重建，再乘块基础 32x32 scale 和 8x8 缩放码。
#[inline]
pub fn dequantize_coefficient(
    magnitude: u32,
    negative: bool,
    block_scale: f32,
    quant_scale_code: u8,
) -> f32 {
    dequantize_coefficient_for_band(magnitude, negative, block_scale, quant_scale_code, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 全零块必须是空块，且 q=0 成本为 0。
    #[test]
    fn quantize_empty_block() {
        let block = quantize_block(&[0.0; 64], 256.0, 1.0);
        assert_eq!(block.code_word, 0);
        assert_eq!(block.num_planes, 0);
        assert_eq!(block.rd(0).cost_bits, 0);
    }

    /// 简单非零块应产生控制字/平面数，并且截断后成本不增加。
    #[test]
    fn quantize_simple_block() {
        let mut coeffs = [0.0f32; 64];
        coeffs[0] = 800.0;
        coeffs[1] = -400.0;
        coeffs[9] = 100.0;
        let block = quantize_block(&coeffs, 1.0, 1.0);
        assert!(block.code_word & 0xffff != 0);
        assert!(block.num_planes > 0);
        assert!(block.rd(0).cost_bits > 0);
        let q = 1u32;
        assert!(block.payload_bits_at(q) <= block.payload_bits_at(0));
    }

    /// `round_f16` 必须覆盖正规数、次正规数、最近偶数舍入与边界零值。
    #[test]
    fn round_f16_matches_ieee_binary16() {
        assert_eq!(round_f16(0.0), 0.0);
        assert_eq!(round_f16(1.0), 1.0);
        assert_eq!(round_f16(60_000.0), 60_000.0);
        // 最小次正规 half = 2^-24；一半处（2^-25）最近偶数应舍入到 0，略大于一半则进位到 2^-24。
        assert_eq!(round_f16(2.0f32.powi(-25)), 0.0);
        assert_eq!(round_f16(2.0f32.powi(-25) * 1.5), 2.0f32.powi(-24));
        // 3 * 2^-25（1.5 个最小单位）最近偶数应进位到 2 * 2^-24。
        assert_eq!(round_f16(3.0 * 2.0f32.powi(-25)), 2.0 * 2.0f32.powi(-24));
        // 正规数尾数进位到指数域（2.0 - 2^-12 -> 2.0）。
        assert_eq!(round_f16(2.0 - 2.0f32.powi(-12)), 2.0);
    }

    /// 验证紧凑布局 + AVX2 量化内核与标量 `quantize_block_into` 逐位完全一致。
    #[test]
    fn avx2_compact_quant_matches_scalar() {
        let cases: [([f32; 64], f32, f32); 4] = [
            // 1) 空块（含 -0.0）
            ([-0.0; 64], 256.0, 0.5),
            // 2) 混合正负非空块
            (
                std::array::from_fn(|i| ((i as f32 * 0.37).sin() - 0.12) * 1.4),
                512.0,
                0.75,
            ),
            // 3) 稀疏小幅值块
            (
                std::array::from_fn(|i| if i % 9 == 0 { -0.01 * (i as f32 + 1.0) } else { 0.0 }),
                256.0,
                1.25,
            ),
            // 4) 超 u16 幅值块（测试 hi_mag 18-bit 路径）
            (
                std::array::from_fn(|i| if i == 5 { 90_000.0 } else if i == 37 { -70_000.0 } else { (i as f32) * 3.0 }),
                1.0,
                0.25,
            ),
        ];

        for (idx, (coeffs, qres, rdo)) in cases.iter().enumerate() {
            let mut ref_blk = QuantizedBlock::default();
            quantize_block_into(coeffs, *qres, *rdo, &mut ref_blk);

            let mut cmp_blk = CompactQuantBlock::default();
            quantize_block_compact_into(
                coeffs,
                *qres,
                *rdo,
                BandQuantParams::LL,
                has_avx2(),
                &mut cmp_blk,
            );

            assert_eq!(cmp_blk.code_word, ref_blk.code_word, "case {idx} code_word");
            assert_eq!(cmp_blk.num_planes as u32, ref_blk.num_planes, "case {idx} num_planes");
            if ref_blk.code_word != 0 {
                assert_eq!(cmp_blk.signs, ref_blk.signs, "case {idx} signs");
                for k in 0..64 {
                    assert_eq!(cmp_blk.magnitude_at(k), ref_blk.magnitudes[k], "case {idx} mag[{k}]");
                }
                for q in 0..RD_POINTS {
                    assert_eq!(cmp_blk.cost_bits[q] as u32, ref_blk.cost_bits[q], "case {idx} cost[{q}]");
                    assert_eq!(
                        f16_bits_to_f32(cmp_blk.distortion_f16[q]).to_bits(),
                        ref_blk.distortion[q].to_bits(),
                        "case {idx} dist[{q}]"
                    );
                }
            }

            // 同时验证高频细节带（z = 0.875 缩窄死区 + 分档质心）下 AVX2 与标量逐位一致。
            let mut det_scalar = CompactQuantBlock::default();
            quantize_block_compact_scalar(coeffs, *qres, *rdo, BandQuantParams::DETAIL, &mut det_scalar);
            let mut det_avx2 = CompactQuantBlock::default();
            quantize_block_compact_into(
                coeffs,
                *qres,
                *rdo,
                BandQuantParams::DETAIL,
                has_avx2(),
                &mut det_avx2,
            );
            assert_eq!(det_avx2.code_word, det_scalar.code_word, "detail case {idx} code_word");
            assert_eq!(det_avx2.num_planes, det_scalar.num_planes, "detail case {idx} num_planes");
            if det_scalar.code_word != 0 {
                assert_eq!(det_avx2.signs, det_scalar.signs, "detail case {idx} signs");
                assert_eq!(det_avx2.promote_low, det_scalar.promote_low, "detail case {idx} promote_low");
                for k in 0..64 {
                    assert_eq!(det_avx2.magnitude_at(k), det_scalar.magnitude_at(k), "detail case {idx} mag[{k}]");
                }
                for q in 0..RD_POINTS {
                    assert_eq!(det_avx2.cost_bits[q], det_scalar.cost_bits[q], "detail case {idx} cost[{q}]");
                    assert_eq!(det_avx2.distortion_f16[q], det_scalar.distortion_f16[q], "detail case {idx} dist[{q}]");
                }
            }
        }

        // 专门覆盖 0.875 / 1.75 / 3.5 / 7.0 / 14.0 死区阈值边界
        let edge_coeffs: [f32; 64] = std::array::from_fn(|i| match i % 8 {
            0 => 0.87,
            1 => 0.875,
            2 => -1.74,
            3 => -1.75,
            4 => 3.49,
            5 => 3.50,
            6 => -6.99,
            _ => 7.00,
        });
        let mut s_blk = CompactQuantBlock::default();
        quantize_block_compact_scalar(&edge_coeffs, 1.0, 1.0, BandQuantParams::DETAIL, &mut s_blk);
        let mut a_blk = CompactQuantBlock::default();
        quantize_block_compact_into(&edge_coeffs, 1.0, 1.0, BandQuantParams::DETAIL, has_avx2(), &mut a_blk);
        assert_eq!(a_blk.code_word, s_blk.code_word);
        assert_eq!(a_blk.num_planes, s_blk.num_planes);
        assert_eq!(a_blk.promote_low, s_blk.promote_low);
        assert_eq!(a_blk.cost_bits, s_blk.cost_bits);
        assert_eq!(a_blk.distortion_f16, s_blk.distortion_f16);
    }

    /// 验证 HT-PyroPaCo v2 嵌套量化全档位统一 `z = 1.0` 死区与拉普拉斯 MMSE 质心 `(0.40, 0.45)`。
    #[test]
    fn nested_detail_uses_unit_deadzone_and_laplace_centroid() {
        // `[0.875, 1.0)` 在嵌套量化下应归零（不再触发 0.875 窄死区提升）。
        let mut sub_unit = [0.0f32; 64];
        sub_unit[0] = 0.95;
        sub_unit[1] = -0.875;
        let mut out = QuantizedBlock::default();
        quantize_block_nested_for_band_into(&sub_unit, 1.0, 1.0, 1, &mut out);
        assert_eq!(out.code_word, 0);
        assert_eq!(out.num_planes, 0);

        // 反量化质心：高频细节带 m == 1 用 1.40，m >= 2 用 m + 0.45；LL 带恒用 m + 0.50。
        let scale_code = crate::quant::scale::ENCODE_QUANT_IDENTITY;
        assert!((dequantize_coefficient_for_nested_band(1, false, 1.0, scale_code, 1) - 1.40).abs() < 1e-6);
        assert!((dequantize_coefficient_for_nested_band(1, true, 1.0, scale_code, 2) + 1.40).abs() < 1e-6);
        assert!((dequantize_coefficient_for_nested_band(2, false, 1.0, scale_code, 3) - 2.45).abs() < 1e-6);
        assert!((dequantize_coefficient_for_nested_band(1, false, 1.0, scale_code, 0) - 1.50).abs() < 1e-6);

        // 确认 PyroWave v1 的 `for_band(1)` 仍保持 `(0.875, 0.25, 0.45)` 不受影响。
        assert!((dequantize_coefficient_for_band(1, false, 1.0, scale_code, 1) - 1.25).abs() < 1e-6);
    }
}
