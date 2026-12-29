//! 量化步长编解码、5 级子带基础步长表、8x8 块自适应缩放与控制字位平面截断。
//!
//! PyroWave v1 采用两层量化缩放机制：
//! 1. **32x32 块头 8 位 `quant_code`**（[`encode_quant`] / [`decode_quant`]）：
//!    以自定义迷你浮点编码该频带的基础解码步长（低频细、高频粗）。
//!    位布局为 `[e_code: 5 bit | m: 3 bit]`，其中反向指数 `e = MAX_SCALE_EXP - e_code`，
//!    解码步长公式为 `step = ((8 + m) / 8) * 2^e`（等价代码中的 `(8 + m) * 2^(20 + e) / (8 * 2^20)`）。
//!    `e_code` 越大步长越小；RDO 截断 `q` 个位平面时只需将 `e_code` 减 `q`（[`modify_quant_code`]），
//!    即可精确地把解码步长放大 `2^q` 倍。
//! 2. **8x8 块头 4 位 `qscale`**（[`encode_quant_scale`] / [`decode_quant_scale`]）：
//!    线性映射 `0.25 + code / 8.0 ∈ [0.25, 2.125]`（步进 1/8），用于把每个 8x8 块的局部最大值
//!    精准“撑满”到 `2^e - 0.25` 的二进制位平面上界，充分利用位平面动态范围而不浪费额外平面。
//!
//! 注意：编码侧乘到系数上的是“量化分辨率”（步长的倒数 `1 / step`），解码侧乘回的是“步长 `step`”。
//! 本模块的所有公式必须逐位/逐浮点与参考实现一致，否则同一码流解码出的幅度会出现漂移。

use crate::accel::Precision;

/// 当 8x8 块缩放后最大值小于 1 时使用的“恒等”缩放码。
///
/// 对应 `decode_quant_scale(6) = 6 / 8.0 + 0.25 = 1.0`（位于 `0.25..=2.125` 区间内）。
pub const ENCODE_QUANT_IDENTITY: u8 = 6;
/// `decode_quant` / `encode_quant` 自定义 8 位迷你浮点格式的最大无偏指数（`e_max = 4`，对应最大步长接近 `2^5`）。
const MAX_SCALE_EXP: i32 = 4;

/// 把 8 位 32x32 块量化码解码成浮点“解码步长”（反量化时乘回系数的 scale）。
///
/// 位布局：
/// - `bit7..3`（5 位）：反向指数码 `e_code`，实际指数 `e = MAX_SCALE_EXP - e_code`；
/// - `bit2..0`（3 位）：尾数 `m ∈ 0..=7`，对应隐含首 1 的 4 位有效数字 `(8 + m) / 8 ∈ [1.0, 1.875]`。
///
/// 实现按参考式 `(1 / (8 * 2^20)) * (8 + m) * 2^(20 + e)` 求值，保证与参考实现逐浮点一致。
#[inline]
pub fn decode_quant(code: u8) -> f32 {
    // 高 5 位是反向指数（code 越小步长越大），低 3 位是 3-bit 尾数。
    let e = MAX_SCALE_EXP - (code >> 3) as i32;
    let m = (code & 0x7) as f32;
    // 先除以 8*2^20 做归一化，再乘回 (8+m)*2^(20+e)，避免小指数下中间量过早下溢。
    (1.0 / (8.0 * 1024.0 * 1024.0)) * (8.0 + m) * 2.0f32.powi(20 + e)
}

/// 把解码端浮点步长 `decoder_q_scale` 编码成 8 位 `quant_code`。
///
/// 直接截取 IEEE-754 `f32` 的 8 位指数域与尾数最高 3 位（向下截断尾数，与参考实现一致）；
/// 非有限值或非正数回退为 `0`（对应 `e_code = 0, m = 0`）。
#[inline]
pub fn encode_quant(decoder_q_scale: f32) -> u8 {
    // 非法值回退到 0，避免 NaN/inf 产生未定义位模式。
    if !decoder_q_scale.is_finite() || decoder_q_scale <= 0.0 {
        return 0;
    }
    let bits = decoder_q_scale.to_bits();
    // 去掉 IEEE bias（127）以及自定义格式的 MAX_SCALE_EXP（4）偏移，得到 `-e_code`。
    let exp = ((bits >> 23) & 0xff) as i32 - 127 - MAX_SCALE_EXP;
    // 取 23 位尾数的最高 3 位（bit22..20）作为 8 档尾数分辨率。
    let mantissa = ((bits >> 20) & 0x7) as u8;
    // 反向指数码限制在 0..=20，对应实际指数 e ∈ [-16, 4]，保证 2^(20+e) >= 2^4 合法且不溢出。
    let e = (-exp).clamp(0, 20) as u8;
    (e << 3) | mantissa
}

/// 解码每个 8x8 块的 4 位块缩放码，返回解码端乘回的局部步长系数（范围 `0.25..=2.125`，步进 `0.125`）。
#[inline]
pub fn decode_quant_scale(code: u8) -> f32 {
    (code & 0xf) as f32 / 8.0 + 0.25
}

/// 为指定解码端局部缩放值选择 4 位块缩放码（`0..=15`）。
///
/// 使用 `ceil` 向上取整编码（使解码步长 `>= scale`、编码侧乘上的量化缩放 `1 / decode_quant_scale <= 1 / scale`），
/// 保证缩放后块最大值严格不超过目标 `2^e - 0.25` 台阶，与参考编码器的舍入方向一致。
#[inline]
pub fn encode_quant_scale(scale: f32) -> u8 {
    if !scale.is_finite() {
        return 0;
    }
    // 0.25 是 4 位码的最小 scale，每档步进 1/8。
    let code = ((scale - 0.25) * 8.0).ceil();
    code.clamp(0.0, 15.0) as u8
}

/// 计算某 `(level, component, band)` 在指定精度档位下的基础量化分辨率（编码时乘到系数上的缩放，即基础步长倒数）。
///
/// 5 级子带步长映射：
/// - `Mixed` / `Fp32`（`precision >= 1`）：基准 8 位（256），上限 16384（14 位），与 `csf.rs`
///   逆 DWT 噪声功率归一化分辨率对齐，保留 `LL4`（14-bit）及 `HL4/LH4`/`CbCr LL4`（13-bit）精度；
/// - `Fp16`（`precision == 0`）：基准 6 位（64），上限 512（9 位，避免对 FP16 舍入底噪过度细化）；
/// - 频带增量：`band == 0`（LL）+2 位，`band == 1/2`（HL/LH）+1 位，`band == 3`（HH）+0 位；
/// - 层级增量：`+level` 位（每分解一级低频能量放大 2×）；
/// - 色度减量：`component != 0` 时 -1 位。
pub fn base_quant_resolution_for_precision(
    level: usize,
    component: usize,
    band: usize,
    precision: Precision,
) -> f32 {
    let (base_bits, max_res) = match precision {
        Precision::Fp16 => (6i32, 512.0f32),
        Precision::Mixed | Precision::Fp32 => (8i32, 16384.0f32),
    };
    let mut bits = base_bits;
    // 同层级频带增益：LL 再加 2 位，HL/LH 加 1 位，HH 不动。
    if band == 0 {
        bits += 2;
    } else if band < 3 {
        bits += 1;
    }
    // 每分解一级，低频能量放大一档（+1 位）。
    bits += level as i32;
    // 色度人眼敏感度低，基础分辨率粗一档（-1 位）。
    if component != 0 {
        bits -= 1;
    }
    let value = 1u32 << bits.clamp(0, 14);
    (value as f32).min(max_res)
}

/// 计算某 `(level, component, band)` 的基础量化分辨率（默认 `Precision::Fp32` / `Mixed` 档位）。
pub fn base_quant_resolution(level: usize, component: usize, band: usize) -> f32 {
    base_quant_resolution_for_precision(level, component, band, Precision::Fp32)
}

/// 返回该频带在指定精度档位下的 8 位基础步长头码（`encode_quant(1 / base_quant_resolution)`）。
pub fn base_quant_code_for_precision(
    level: usize,
    component: usize,
    band: usize,
    precision: Precision,
) -> u8 {
    encode_quant(1.0 / base_quant_resolution_for_precision(level, component, band, precision))
}

/// 返回该频带基础步长对应的 8 位头码（默认 `Precision::Fp32` / `Mixed` 档位）。
pub fn base_quant_code(level: usize, component: usize, band: usize) -> u8 {
    base_quant_code_for_precision(level, component, band, Precision::Fp32)
}

/// 返回指定精度档位下量化器实际乘到系数上的有效倒数缩放 `1 / decode_quant(base_quant_code)`。
///
/// 通过“先编码为 8 位头码再解码”而非直接使用理论分辨率，确保编码端与解码端
/// 使用完全一致的浮点基础步长，避免 3-bit 尾数舍入引入的编解码漂移。
pub fn effective_quant_resolution_for_precision(
    level: usize,
    component: usize,
    band: usize,
    precision: Precision,
) -> f32 {
    1.0 / decode_quant(base_quant_code_for_precision(
        level, component, band, precision,
    ))
}

/// 返回量化器实际乘到系数上的有效倒数缩放（默认 `Precision::Fp32` / `Mixed` 档位）。
///
/// 使用“编码后的基础码”再解码，而不是理论分辨率，保证编码器和解码器
/// 对同一基础步长得到完全相同的浮点值。
pub fn effective_quant_resolution(level: usize, component: usize, band: usize) -> f32 {
    effective_quant_resolution_for_precision(level, component, band, Precision::Fp32)
}

/// 等价于 C 标准库的 `frexp(x).1`：返回整数指数 `e`，满足 `|x| = m * 2^e` 且 `m ∈ [0.5, 1)`。
///
/// 若 `x == 0.0` 或非有限值则返回 `0`。编码器用它确定块最大值落在哪个 2 的幂次“台阶”上。
#[inline]
pub fn frexp_exponent(x: f32) -> i32 {
    if x == 0.0 || !x.is_finite() {
        return 0;
    }
    let mut value = x.abs();
    let mut extra = 0;
    // 次正规数先放大 2^24 转为正规数，避免 IEEE 指数域为 0 时直接减偏移失效。
    if value < f32::MIN_POSITIVE {
        value *= 16_777_216.0; // 2^24
        extra = -24;
    }
    let exp = ((value.to_bits() >> 23) & 0xff) as i32;
    // 正常数：IEEE bias 为 127（尾数 [1, 2)），frexp 约定尾数 [0.5, 1)，因此减 126。
    if exp == 0 {
        extra - 126
    } else {
        exp - 126 + extra
    }
}

/// 根据 8x8 块经基础分辨率缩放后的最大绝对值 `max_scaled`，选择 4 位自适应块缩放。
///
/// 返回 `(qscale_code, quant_scale)`，其中 `quant_scale = 1 / decode_quant_scale(qscale_code)`
/// 是编码侧额外乘到系数上的缩放因子：
/// - 若 `max_scaled < 1.0`（或非有限），整个块落在死区 `(-1, 1)` 内、截断后全 0，
///   直接返回恒等缩放 `(ENCODE_QUANT_IDENTITY, 1.0)`；
/// - 否则取 `e = frexp_exponent(max_scaled - 0.25)`，把目标最大值设为 `2^e - 0.25`
///   （预留 0.25 余量防止浮点舍入跨过 `2^e` 而多占一个位平面），求所需解码步长
///   `inv_scale = max_scaled / target_max` 并经 4 位 `encode_quant_scale` 向上量化。
pub fn block_adaptive_scale(max_scaled: f32) -> (u8, f32) {
    // 小于 1 的块不需要“撑满”，保持参考实现的恒等行为。
    if !max_scaled.is_finite() || max_scaled < 1.0 {
        return (ENCODE_QUANT_IDENTITY, 1.0);
    }
    // 找到 max-0.25 的二进制台阶，目标是把最大值压到 2^e - 0.25，紧贴 e 个位平面上限。
    let e = frexp_exponent(max_scaled - 0.25);
    let target_max = 2.0f32.powi(e) - 0.25;
    if !(target_max.is_finite() && target_max > 0.0) {
        return (ENCODE_QUANT_IDENTITY, 1.0);
    }
    // 所需的解码端局部缩放；经 4 位码 ceil 量化后再取倒数，保证编解码一致。
    let inv_scale = max_scaled / target_max;
    let code = encode_quant_scale(inv_scale);
    let scale = 1.0 / decode_quant_scale(code);
    (code, scale)
}

/// RDO 截断 `quant` 个低位平面后，更新 32x32 块头的 8 位 `quant_code`。
///
/// 将高 5 位反向指数码饱和减去 `quant`（低 3 位尾数不变），使解码步长精确放大 `2^quant` 倍。
#[inline]
pub fn modify_quant_code(code: u8, quant: u32) -> u8 {
    // 高 5 位是反向指数码，减去 quant 等价于实际指数 +quant；低 3 位尾数保持不变。
    let e = ((code >> 3) as i32 - quant as i32).max(0) as u8;
    (code & 0x7) | (e << 3)
}

/// 对一个 8x8 块控制字应用 `quant` 个位平面的 RDO 截断。
///
/// 控制字位布局：
/// - `bit0..15`：8 个 4x2 子块各自的 2 位额外平面数（每字段取值 `0..=3`）；
/// - `bit16..19`：所有子块共享的 4 位公共基础平面数 `q_bits`（`0..=15`）；
/// - `bit20..23`：4 位块自适应缩放码 `qscale`（本函数原样保留）。
///
/// 截断顺序：先从 `q_bits` 中扣除，若仍有剩余截断量 `rem`，则通过 SWAR 位平面移位
/// （把 8 个 2-bit 字段拆成 `plane0`/`plane1`/`plane2` 并行处理）对 8 个子块同时执行
/// 饱和减法（每轮 `3 → 2 → 1 → 0`，`0` 保持 `0`），无循环分支。
pub fn quantize_code_word(control_word: u32, quant: u32) -> u32 {
    if quant == 0 || control_word == 0 {
        return control_word;
    }

    // 先解析公共平面数 q_bits，并优先从中扣除截断量。
    let mut q_bits = (control_word >> 16) & 0xf;
    let mut quant = quant;
    let sub_quant = q_bits.min(quant);
    q_bits -= sub_quant;
    quant -= sub_quant;

    let mut word = control_word;
    if quant != 0 {
        // 子块额外平面数只有 2 位（最大 3），剩余截断量 >= 3 时全部归零。
        let quant = quant.min(3);
        // SWAR 位平面拆分（8 个 2-bit 槽并行）：
        // - plane0 存各槽的 bit0（值 1 或 3 时为 1）；
        // - plane1 存各槽的 bit1（值 2 或 3 时为 1）；
        // - plane2 = plane0 & plane1（仅值 == 3 时为 1）。
        // 表示关系：值为 0→(0,0,0), 1→(1,0,0), 2→(0,1,0), 3→(1,1,1)。
        let mut plane0 = control_word & 0x5555;
        let mut plane1 = (control_word & 0xaaaa) >> 1;
        let mut plane2 = plane0 & plane1;

        // 每轮右移一层阶梯（值 >= 2 的变为 >= 1，值 == 3 的变为 >= 2），实现 3→2→1→0 饱和递减。
        for _ in 0..quant {
            plane0 = plane1;
            plane1 = plane2;
            plane2 = 0;
        }
        // 循环后 plane1 为 1 仅对应结果 == 2（二进制 10），此时 bit0 必须清 0，
        // 用 `plane0 &= !plane1` 把 (1,1) 修正为 (0,1)，再拼回 16 位子块字段。
        plane0 &= !plane1;
        let new_control = plane0 | (plane1 << 1);
        word = (word & !0xffff) | (new_control & 0xffff);
    }

    // 写回扣减后的公共平面数，保留 bit20..23 的 qscale 缩放码不变。
    (word & !(0xf << 16)) | (q_bits << 16)
}

/// 返回无符号整数 `value` 的向下取整以 2 为底对数 `⌊log2(value)⌋`（即最高置位比特下标 `0..=31`）。
///
/// 前置条件：`value > 0`（debug 模式下由 `debug_assert!` 校验）。
#[inline]
pub fn floor_log2_u32(value: u32) -> u32 {
    debug_assert!(value > 0);
    // u32 共 32 位，31 减去前导零个数即为最高有效位位置。
    31 - value.leading_zeros()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 所有基础分辨率编码再解码后，相对误差应在自定义格式的 3 位尾数精度内。
    #[test]
    fn quant_codes_roundtrip() {
        use crate::geometry::DECOMPOSITION_LEVELS;
        for level in 0..DECOMPOSITION_LEVELS {
            for component in 0..3 {
                for band in 0..4 {
                    let step = base_quant_resolution(level, component, band);
                    let code = base_quant_code(level, component, band);
                    let decoded = 1.0 / decode_quant(code);
                    assert!(decoded > 0.0);
                    let relative = (decoded - step).abs() / step;
                    assert!(
                        relative < 0.08,
                        "level {level} band {band}: {decoded} vs {step}"
                    );
                }
            }
        }
    }

    /// 4 位块缩放码必须能无损失地往返。
    #[test]
    fn scale_roundtrip() {
        for code in 0..16u8 {
            let scale = decode_quant_scale(code);
            assert_eq!(encode_quant_scale(scale), code);
        }
    }

    /// 验证控制字截断的饱和行为：3→2→1→0。
    #[test]
    fn code_word_truncation_saturates() {
        // q_bits = 2, all eight sub-blocks = 3.
        let word = (2u32 << 16) | 0xffff;
        let q1 = quantize_code_word(word, 1);
        assert_eq!((q1 >> 16) & 0xf, 1);
        assert_eq!(q1 & 0xffff, 0xffff);
        let q3 = quantize_code_word(word, 3);
        assert_eq!((q3 >> 16) & 0xf, 0);
        assert_eq!(q3 & 0xffff, 0xaaaa);
        let q4 = quantize_code_word(word, 4);
        assert_eq!(q4 & 0xffff, 0x5555);
        let q5 = quantize_code_word(word, 5);
        assert_eq!(q5 & 0xffff, 0);
    }

    /// 验证各精度档位基础量化分辨率：
    /// - `Fp16` 起步 6 位、上限 512；
    /// - `Mixed`/`Fp32` 放宽上限至 16384（`Y LL4 = 16384`，`Y HL4/LH4 = 8192`，`Cb/Cr LL4 = 8192`），
    ///   且 8 位迷你浮点头码可逐位精确往返。
    #[test]
    fn fp16_quant_resolution_matches_reference() {
        assert_eq!(
            base_quant_resolution_for_precision(4, 0, 0, Precision::Fp16),
            512.0
        );
        assert_eq!(
            base_quant_resolution_for_precision(0, 0, 3, Precision::Fp16),
            64.0
        );
        assert_eq!(
            base_quant_resolution_for_precision(0, 1, 3, Precision::Fp16),
            32.0
        );
        assert_eq!(
            base_quant_resolution_for_precision(4, 0, 0, Precision::Mixed),
            16384.0
        );
        assert_eq!(
            base_quant_resolution_for_precision(4, 0, 0, Precision::Fp32),
            16384.0
        );
        assert_eq!(
            base_quant_resolution_for_precision(4, 0, 1, Precision::Fp32),
            8192.0
        );
        assert_eq!(
            base_quant_resolution_for_precision(4, 0, 2, Precision::Fp32),
            8192.0
        );
        assert_eq!(
            base_quant_resolution_for_precision(4, 1, 0, Precision::Fp32),
            8192.0
        );
        assert_eq!(
            base_quant_resolution_for_precision(4, 0, 3, Precision::Fp32),
            4096.0
        );
        // 1/16384 = 2^-14 对应 e_code = 18, m = 0 → code = 144，编解码逐位精确还原。
        let ll4_code = base_quant_code(4, 0, 0);
        assert_eq!(ll4_code, 144);
        assert_eq!(decode_quant(ll4_code), 1.0 / 16384.0);
        assert_eq!(effective_quant_resolution(4, 0, 0), 16384.0);
    }
}
