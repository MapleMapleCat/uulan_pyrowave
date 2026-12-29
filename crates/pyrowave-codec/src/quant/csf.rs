//! RDO 使用的感知加权：CSF（人眼对比度敏感度）与逆 DWT 噪声功率归一化。
//!
//! 同一个平方误差落在不同小波层级或频带时，经逆 DWT 合成回空域后的噪声放大倍数
//! 以及人眼对不同空间频率的敏感度差异巨大。本模块把“系数域平方误差”换算成统一的
//! “感知加权失真功率”，让全局 RDO 可以在所有分量、层级与子带之间直接比较码率-失真斜率：
//!
//! 1. **5 级子带噪声功率归一化**（[`noise_power_normalized_quant_resolution_for_precision`]）：
//!    每多分解一级，逆 DWT 对该层系数误差的空域幅度增益翻倍（+1 bit）；同层级内
//!    LL 频带增益最高（+2 bit）、HL/LH 次之（+1 bit）、HH 最低（+0 bit）；色度分量（Cb/Cr）
//!    再降 1 档（-1 bit）。
//! 2. **平滑追踪时空 Mannos–Sakrison CSF 频率感知权重**（[`rdo_distortion_scale_for_precision`]）：
//!    以 96 DPI、0.65 米桌面近距 + 平滑追踪工作点为基准，把子带中心归一化频率（低频 0.25、高频 0.75）
//!    与分解层级映射为视角空间频率 `cpd`（cycles per degree），代入 CSF 响应曲线并结合
//!    4:2:0 色度衰减因子，最后平方得到作用在 MSE 上的功率权重 `(csf * resolution)^2`。

use crate::accel::Precision;
use crate::format::ChromaSubsampling;
use crate::geometry::DECOMPOSITION_LEVELS;
use crate::quant::scale::QuantProfile;

/// 计算某子带在指定精度与自适应量化档位下的噪声功率归一化基础分辨率（幅度单位）。
///
/// - 始终以 8 位（`Mixed`/`Fp32`）或 6 位（`Fp16`）作为像素域物理锚点，不随 `base_bits_boost`
///   额外放大，确保不同 `base_bits` 档位下的 RDO 失真量纲一致且避免 `f16` 60000 饱和；
/// - `band`：`0 = LL`（+2 bit）、`1 = HL` / `2 = LH`（+1 bit）、`3 = HH`（+0 bit）；
/// - `level`：绝对分解层级 `0..DECOMPOSITION_LEVELS`，每升高一级（更低频）+1 bit；
/// - `component`：`0 = Y`（+0 bit），非 0 为色度 `Cb/Cr`（-1 bit）。
pub fn noise_power_normalized_quant_resolution_with_profile(
    level: usize,
    component: usize,
    band: usize,
    precision: Precision,
    _profile: QuantProfile,
) -> f32 {
    let mut bits = match precision {
        Precision::Fp16 => 6i32,
        Precision::Mixed | Precision::Fp32 => 8i32,
    };
    // 同层级内子带增益：LL 更精细（+2），HL/LH 次之（+1），HH 最粗（+0）。
    if band == 0 {
        bits += 2;
    } else if band < 3 {
        bits += 1;
    }
    // 每分解一级，低频能量与逆变换噪声幅度放大一倍（+1 bit）。
    bits += level as i32;
    // 色度分量人眼敏感度低一档（-1 bit）。
    if component != 0 {
        bits -= 1;
    }
    // 与量化器基础步长不同，这里保留完整 1 << bits 范围（参考实现只在实际量化步长处 clamp）。
    (1u32 << bits.clamp(0, 20)) as f32
}

/// 计算某子带在指定精度档位下的噪声功率归一化基础分辨率（幅度单位，默认基准 [`QuantProfile::LEGACY`]）。
pub fn noise_power_normalized_quant_resolution_for_precision(
    level: usize,
    component: usize,
    band: usize,
    precision: Precision,
) -> f32 {
    noise_power_normalized_quant_resolution_with_profile(
        level,
        component,
        band,
        precision,
        QuantProfile::LEGACY,
    )
}

/// 计算某子带的噪声功率归一化基础分辨率（默认 `Precision::Fp32` / `Mixed` 档位）。
///
/// 参数与返回值含义见 [`noise_power_normalized_quant_resolution_for_precision`]。
pub fn noise_power_normalized_quant_resolution(level: usize, component: usize, band: usize) -> f32 {
    noise_power_normalized_quant_resolution_for_precision(level, component, band, Precision::Fp32)
}

/// 计算指定精度与自适应量化档位下“逆 DWT 噪声增益 × 人眼 CSF”的综合感知权重。
///
/// 返回值直接乘在系数域**平方误差**上，因此已是功率单位：`(csf * resolution)^2`。
pub fn rdo_distortion_scale_with_profile(
    level: usize,
    component: usize,
    band: usize,
    chroma: ChromaSubsampling,
    precision: Precision,
    profile: QuantProfile,
) -> f32 {
    // 水平/垂直频带中心：低频区间 [0, 0.5] 取中点 0.25，高频区间 [0.5, 1.0] 取中点 0.75。
    let horiz_midpoint = if band & 1 != 0 { 0.75f32 } else { 0.25f32 };
    let vert_midpoint = if band & 2 != 0 { 0.75f32 } else { 0.25f32 };

    // 桌面近距 + 运动目标平滑追踪（Smooth-Pursuit）工作点：96 DPI 屏幕、0.65 米有效观看距离。
    // 相比 1.0 m 静态沙发观看，使 L0 HL/LH 与 L0 HH 的 RDO 失真权重分别提升约 5.05× 与 12.95×，
    // L1 适度提升（1.36×–2.10×），L2+ 因 8 cpd 下限基本不变，阻止 RDO 在中低频接近无损时削光高频运动纹理。
    /// 假设显示器像素密度（dots per inch）。
    const DPI: f32 = 96.0;
    /// 假设有效观看距离（米）。
    const VIEWING_DISTANCE: f32 = 0.65;
    /// 像素奈奎斯特频率对应的视角空间频率（cycles per degree，约 `0.5 * DPI * (VIEWING_DISTANCE / 0.0254) * (π / 180)`）。
    const CPD_NYQUIST: f32 = 0.34 * VIEWING_DISTANCE * DPI;

    // 按二维欧氏径向频率与分解层级衰减 2^(-level) 计算该子带中心空间频率（cpd）。
    let cpd = (horiz_midpoint * horiz_midpoint + vert_midpoint * vert_midpoint).sqrt()
        * CPD_NYQUIST
        * 2.0f32.powi(-(level as i32));
    // 低频下限钳制在 8 cpd，避免 Mannos–Sakrison 曲线在极低频回落导致 LL/粗层级权重偏低。
    let cpd = cpd.max(8.0);
    // Mannos–Sakrison 经典 CSF 响应曲线：CSF(f) = 2.6 * (0.0192 + 0.114*f) * exp(-(0.114*f)^1.1)。
    let mut csf = 2.6 * (0.0192 + 0.114 * cpd) * (-(0.114 * cpd).powf(1.1)).exp();

    // 4:2:0 色度已在输入前下采样 2×，在非最粗层级额外降权 0.6；最粗层级与 4:4:4 保持原权重。
    if component != 0 && level != DECOMPOSITION_LEVELS - 1 && chroma == ChromaSubsampling::Chroma420
    {
        csf *= 0.6;
    }

    // 逆 DWT 会按层级/子带放大低频误差，与 CSF 相乘后平方统一到功率（MSE）尺度。
    let resolution = noise_power_normalized_quant_resolution_with_profile(
        level, component, band, precision, profile,
    );
    let weighted = csf * resolution;
    weighted * weighted
}

/// 计算指定精度档位下“逆 DWT 噪声增益 × 人眼 CSF”的综合感知权重（默认基准 [`QuantProfile::LEGACY`]）。
pub fn rdo_distortion_scale_for_precision(
    level: usize,
    component: usize,
    band: usize,
    chroma: ChromaSubsampling,
    precision: Precision,
) -> f32 {
    rdo_distortion_scale_with_profile(
        level,
        component,
        band,
        chroma,
        precision,
        QuantProfile::LEGACY,
    )
}

/// 计算“逆 DWT 噪声增益 × 人眼 CSF”的综合感知权重（默认 `Precision::Fp32` / `Mixed` 档位）。
///
/// 参数与返回值含义见 [`rdo_distortion_scale_for_precision`]。
pub fn rdo_distortion_scale(
    level: usize,
    component: usize,
    band: usize,
    chroma: ChromaSubsampling,
) -> f32 {
    rdo_distortion_scale_for_precision(level, component, band, chroma, Precision::Fp32)
}

/// 孤立锐边消振铃提权的高对比峰值门槛（以 `Fp32` 基础量化步长为 1 单位）。
pub const SPATIAL_EDGE_PEAK_MIN: f32 = 12.0;
/// 孤立锐边消振铃提权的邻域/子块背景平坦门槛（截尾/最平子块归一化 L1 活动度）。
pub const SPATIAL_BG_FLAT_THRESH: f32 = 2.5;
/// 孤立锐边稀疏门控的波峰因数下限与平滑尺度。
pub const SPATIAL_CREST_MIN: f32 = 3.5;
pub const SPATIAL_CREST_SCALE: f32 = 4.0;
/// 综合空间感知乘子的夹紧区间 `[0.25, 4.0]`。
pub const SPATIAL_MULT_MIN: f32 = 0.25;
pub const SPATIAL_MULT_MAX: f32 = 4.0;

/// 单个子带的空间自适应感知加权参数（纯有理算术，CPU 与 GPU 共用）。
///
/// 在以下细节带（`HL/LH/HH`，即 `band != 0`）启用：
/// - **亮度 `Y` `L0`**：不做纹理降权（`mask_min = 1.0`），孤立锐边消振铃提权 `edge_boost = 2.5`；
/// - **亮度 `Y` `L1`**：抗自掩蔽强纹理降权（`mask_min = 0.35, mask_thresh = 8.0`），孤立锐边提权 `edge_boost = 1.5`；
/// - **亮度 `Y` `L2`**：适度强纹理降权（`mask_min = 0.55, mask_thresh = 8.0`），孤立大边缘提权 `edge_boost = 1.0`，
///   抑制运动大边缘周围 16–32 px 跨度的中频吉布斯振铃光晕（Mosquito Ringing）；
/// - **4:4:4 色度 `Cb/Cr` `L0/L1`**：不做纹理降权（`mask_min = 1.0`），孤立彩色锐边提权 `edge_boost = 1.5`。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerceptualBandParams {
    /// 源系数幅值归一化系数（恒取 `Fp32` 噪声功率归一化分辨率，跨精度一致；`0.0` 表示关闭）。
    pub norm_scale: f32,
    /// 强纹理对比度掩蔽下限（`1.0` 表示不做掩蔽降权）。
    pub mask_min: f32,
    /// 强纹理活动度半衰阈值（对应 `r_m = a_mask / mask_thresh`）。
    pub mask_thresh: f32,
    /// 孤立锐边最大额外提权系数（`m_edge = 1.0 + edge_boost * g_flat * g_peak * g_sparse`）。
    pub edge_boost: f32,
}

impl PerceptualBandParams {
    /// 返回指定 `(level, component, band, chroma)` 的空间自适应感知参数。
    pub fn for_band(
        level: usize,
        component: usize,
        band: usize,
        chroma: ChromaSubsampling,
    ) -> Self {
        if band == 0 {
            return Self {
                norm_scale: 0.0,
                mask_min: 1.0,
                mask_thresh: 8.0,
                edge_boost: 0.0,
            };
        }
        if component == 0 && level <= 2 {
            let norm_scale = noise_power_normalized_quant_resolution(level, component, band);
            let (mask_min, edge_boost) = match level {
                0 => (1.0, 2.5),
                1 => (0.35, 1.5),
                _ => (0.55, 1.0),
            };
            Self {
                norm_scale,
                mask_min,
                mask_thresh: 8.0,
                edge_boost,
            }
        } else if component != 0 && chroma == ChromaSubsampling::Chroma444 && level <= 1 {
            let norm_scale = noise_power_normalized_quant_resolution(level, component, band);
            Self {
                norm_scale,
                mask_min: 1.0,
                mask_thresh: 8.0,
                edge_boost: 1.5,
            }
        } else {
            Self {
                norm_scale: 0.0,
                mask_min: 1.0,
                mask_thresh: 8.0,
                edge_boost: 0.0,
            }
        }
    }

    /// 该子带是否启用空间自适应感知加权。
    #[inline]
    pub fn is_enabled(self) -> bool {
        self.norm_scale > 0.0
    }
}

/// 计算单个 32×32 宏块内最多 16 个 8×8 槽位的空间自适应感知乘子（与 GPU `quant.comp` / `ht_quant.comp` 逐 ULP 等价）。
///
/// 始终读取**当前帧源小波系数平面** `plane_data`（TDC 帧同样基于源系数 `w` 而非帧差 `w - r`），
/// 归约顺序严格对齐 GPU 的 4×2 子块二叉树累加与 8-lane `cluster_add8f`：
/// - 每 4×2 子块按 `(0,0),(0,1),(1,0),(1,1)` 与 `(2,0),(2,1),(3,0),(3,1)` 树状求和；
/// - 槽位总和按 `((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7))` 归约；
/// - 越界像素按 `0.0` 补齐（与 Vulkan `BORDER_COLOR_FLOAT_TRANSPARENT_BLACK` 一致），
///   越界 8×8 槽位在邻域统计中标记为 `-1.0` 跳过。
#[allow(clippy::too_many_arguments)]
pub fn compute_block32_spatial_multipliers(
    plane_data: &[f32],
    plane_width: usize,
    plane_height: usize,
    block_x: u32,
    block_y: u32,
    width_8: u32,
    height_8: u32,
    params: PerceptualBandParams,
) -> [f32; 16] {
    let mut mults = [1.0f32; 16];
    if !params.is_enabled() {
        return mults;
    }

    let norm_scale = params.norm_scale;
    let mut slot_act = [-1.0f32; 16];
    let mut slot_sub_min = [0.0f32; 16];
    let mut slot_max_w = [0.0f32; 16];

    let read_norm = |px: usize, py: usize| -> f32 {
        if px < plane_width && py < plane_height {
            plane_data[py * plane_width + px].abs() * norm_scale
        } else {
            0.0
        }
    };

    for sy in 0..height_8.min(4) {
        let y0 = (4 * block_y + sy) as usize * 8;
        let y_in_bounds = y0 + 8 <= plane_height;
        for sx in 0..width_8.min(4) {
            let x0 = (4 * block_x + sx) as usize * 8;
            let slot = (sy * 4 + sx) as usize;
            let in_bounds = y_in_bounds && x0 + 8 <= plane_width;

            let mut sub_l1 = [0.0f32; 8];
            let mut max_w = 0.0f32;
            for (sub, s_l1) in sub_l1.iter_mut().enumerate() {
                let sub_x = x0 + 4 * (sub >> 2);
                let sub_y = y0 + 2 * (sub & 3);
                let (nw0_x, nw0_y, nw0_z, nw0_w, nw1_x, nw1_y, nw1_z, nw1_w) = if in_bounds {
                    let r0 = sub_y * plane_width + sub_x;
                    let r1 = (sub_y + 1) * plane_width + sub_x;
                    (
                        plane_data[r0].abs() * norm_scale,
                        plane_data[r1].abs() * norm_scale,
                        plane_data[r0 + 1].abs() * norm_scale,
                        plane_data[r1 + 1].abs() * norm_scale,
                        plane_data[r0 + 2].abs() * norm_scale,
                        plane_data[r1 + 2].abs() * norm_scale,
                        plane_data[r0 + 3].abs() * norm_scale,
                        plane_data[r1 + 3].abs() * norm_scale,
                    )
                } else {
                    (
                        read_norm(sub_x, sub_y),
                        read_norm(sub_x, sub_y + 1),
                        read_norm(sub_x + 1, sub_y),
                        read_norm(sub_x + 1, sub_y + 1),
                        read_norm(sub_x + 2, sub_y),
                        read_norm(sub_x + 2, sub_y + 1),
                        read_norm(sub_x + 3, sub_y),
                        read_norm(sub_x + 3, sub_y + 1),
                    )
                };
                *s_l1 = ((nw0_x + nw0_y) + (nw0_z + nw0_w)) + ((nw1_x + nw1_y) + (nw1_z + nw1_w));
                let sub_max = nw0_x
                    .max(nw1_x)
                    .max(nw0_z.max(nw1_z))
                    .max(nw0_y.max(nw1_y).max(nw0_w.max(nw1_w)));
                max_w = max_w.max(sub_max);
            }

            let slot_l1 =
                ((sub_l1[0] + sub_l1[1]) + (sub_l1[2] + sub_l1[3]))
                    + ((sub_l1[4] + sub_l1[5]) + (sub_l1[6] + sub_l1[7]));
            let mut slot_max_sub_l1 = sub_l1[0];
            let mut slot_min_sub_l1 = sub_l1[0];
            for &s in &sub_l1[1..] {
                slot_max_sub_l1 = slot_max_sub_l1.max(s);
                slot_min_sub_l1 = slot_min_sub_l1.min(s);
            }

            slot_act[slot] = (slot_l1 - slot_max_sub_l1).max(0.0) * (1.0 / 56.0);
            slot_sub_min[slot] = slot_min_sub_l1 * 0.125;
            slot_max_w[slot] = max_w;
        }
    }

    for sy in 0..height_8.min(4) {
        for sx in 0..width_8.min(4) {
            let slot = (sy * 4 + sx) as usize;
            let a_trim = slot_act[slot];
            let a_sub_min = slot_sub_min[slot];
            let max_w = slot_max_w[slot];

            let mut nbr_sum = 0.0f32;
            let mut nbr_cnt = 0.0f32;
            let mut nbr_min = 1e20f32;
            if sx > 0 {
                let a = slot_act[slot - 1];
                if a >= 0.0 {
                    nbr_sum += a;
                    nbr_cnt += 1.0;
                    nbr_min = nbr_min.min(a);
                }
            }
            if sx < 3 {
                let a = slot_act[slot + 1];
                if a >= 0.0 {
                    nbr_sum += a;
                    nbr_cnt += 1.0;
                    nbr_min = nbr_min.min(a);
                }
            }
            if sy > 0 {
                let a = slot_act[slot - 4];
                if a >= 0.0 {
                    nbr_sum += a;
                    nbr_cnt += 1.0;
                    nbr_min = nbr_min.min(a);
                }
            }
            if sy < 3 {
                let a = slot_act[slot + 4];
                if a >= 0.0 {
                    nbr_sum += a;
                    nbr_cnt += 1.0;
                    nbr_min = nbr_min.min(a);
                }
            }
            let avg_nbr = if nbr_cnt > 0.0 {
                nbr_sum / nbr_cnt
            } else {
                a_trim
            };
            let min_nbr = if nbr_cnt > 0.0 { nbr_min } else { a_trim };

            let a_mask = a_trim.min(avg_nbr);
            let r_m = a_mask / params.mask_thresh;
            let m_mask = params.mask_min + (1.0 - params.mask_min) / (1.0 + r_m * r_m);

            let a_flat = a_sub_min.min(min_nbr);
            let r_bg = a_flat / SPATIAL_BG_FLAT_THRESH;
            let g_flat = 1.0 / (1.0 + r_bg * r_bg);
            let peak_excess = (max_w - SPATIAL_EDGE_PEAK_MIN).max(0.0);
            let g_peak = peak_excess / (peak_excess + SPATIAL_EDGE_PEAK_MIN);
            let crest = max_w / (a_trim + 1.0);
            let crest_excess = (crest - SPATIAL_CREST_MIN).max(0.0);
            let g_sparse = crest_excess / (crest_excess + SPATIAL_CREST_SCALE);
            let m_edge = 1.0 + params.edge_boost * g_flat * g_peak * g_sparse;

            mults[slot] = (m_mask * m_edge).clamp(SPATIAL_MULT_MIN, SPATIAL_MULT_MAX);
        }
    }

    mults
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 固定几个参考点，防止基础分辨率公式被无意改动。
    #[test]
    fn noise_power_matches_reference_steps() {
        assert_eq!(noise_power_normalized_quant_resolution(4, 0, 0), 16384.0);
        assert_eq!(noise_power_normalized_quant_resolution(4, 1, 0), 8192.0);
        assert_eq!(noise_power_normalized_quant_resolution(0, 0, 3), 256.0);
        assert_eq!(
            noise_power_normalized_quant_resolution_for_precision(4, 0, 0, Precision::Fp16),
            4096.0
        );
        assert_eq!(
            noise_power_normalized_quant_resolution_for_precision(0, 0, 3, Precision::Fp16),
            64.0
        );
    }

    #[test]
    fn quant_profile_boost_preserves_rdo_noise_anchor_and_chroma_weights() {
        let boosted = QuantProfile { base_bits_boost: 2 };
        // 亮度与色度噪声归一化始终锚定在基准 8-bit / 色度 -1 bit，不随 base_bits_boost 放大。
        assert_eq!(
            noise_power_normalized_quant_resolution_with_profile(
                4,
                0,
                0,
                Precision::Fp32,
                boosted
            ),
            16384.0
        );
        assert_eq!(
            noise_power_normalized_quant_resolution_with_profile(
                4,
                1,
                0,
                Precision::Fp32,
                boosted
            ),
            8192.0
        );
        // 4:2:0 非最粗层色度保持 0.6 CSF 衰减（相对 4:4:4 功率比为 0.36）。
        let l1_cb_420 = rdo_distortion_scale_with_profile(
            1,
            1,
            1,
            ChromaSubsampling::Chroma420,
            Precision::Fp32,
            boosted,
        );
        let l1_cb_444 = rdo_distortion_scale_with_profile(
            1,
            1,
            1,
            ChromaSubsampling::Chroma444,
            Precision::Fp32,
            boosted,
        );
        assert!(
            ((l1_cb_420 / l1_cb_444) - 0.36).abs() < 1e-5,
            "ratio = {}",
            l1_cb_420 / l1_cb_444
        );
    }

    #[test]
    fn smooth_pursuit_csf_boosts_l0_high_freq_weights() {
        // 0.65 m 工作点下，L0 HH 与 L0 HL 的纯 CSF 平方相对 L2 HL 应维持高灵敏度（避免 1.0 m 下的过度衰减）。
        let l0_hh = rdo_distortion_scale(0, 0, 3, ChromaSubsampling::Chroma444)
            / noise_power_normalized_quant_resolution(0, 0, 3).powi(2);
        let l0_hl = rdo_distortion_scale(0, 0, 1, ChromaSubsampling::Chroma444)
            / noise_power_normalized_quant_resolution(0, 0, 1).powi(2);
        let l2_hl = rdo_distortion_scale(2, 0, 1, ChromaSubsampling::Chroma444)
            / noise_power_normalized_quant_resolution(2, 0, 1).powi(2);
        // 0.65 m: csf(L0 HH) ≈ 0.401 -> csf^2 ≈ 0.161; csf(L0 HL) ≈ 0.653 -> csf^2 ≈ 0.426; csf(L2 HL) ≈ 0.981 -> csf^2 ≈ 0.962。
        assert!(l0_hh > 0.15 && l0_hh < 0.17, "l0_hh csf^2 = {l0_hh}");
        assert!(l0_hl > 0.41 && l0_hl < 0.44, "l0_hl csf^2 = {l0_hl}");
        assert!(l2_hl > 0.95 && l2_hl < 0.98, "l2_hl csf^2 = {l2_hl}");
    }

    #[test]
    fn spatial_perceptual_params_enable_luma_l0_l2_and_444_chroma_l0_l1() {
        let c420 = ChromaSubsampling::Chroma420;
        let c444 = ChromaSubsampling::Chroma444;

        // 亮度 L0/L1/L2 细节带
        let y0 = PerceptualBandParams::for_band(0, 0, 1, c420);
        assert!(y0.is_enabled());
        assert_eq!(y0.mask_min, 1.0);
        assert_eq!(y0.edge_boost, 2.5);

        let y1 = PerceptualBandParams::for_band(1, 0, 3, c420);
        assert!(y1.is_enabled());
        assert_eq!(y1.mask_min, 0.35);
        assert_eq!(y1.edge_boost, 1.5);

        let y2 = PerceptualBandParams::for_band(2, 0, 1, c420);
        assert!(y2.is_enabled());
        assert_eq!(y2.mask_min, 0.55);
        assert_eq!(y2.edge_boost, 1.0);
        assert_eq!(y2.norm_scale, 2048.0);

        // 亮度 L3+ 与 LL 关闭
        assert!(!PerceptualBandParams::for_band(3, 0, 1, c444).is_enabled());
        assert!(!PerceptualBandParams::for_band(0, 0, 0, c444).is_enabled());

        // 4:4:4 色度 L0/L1 细节带启用（不做纹理降权，锐边提权 1.5），L2+ 与 LL 关闭
        let cb0 = PerceptualBandParams::for_band(0, 1, 1, c444);
        assert!(cb0.is_enabled());
        assert_eq!(cb0.mask_min, 1.0);
        assert_eq!(cb0.edge_boost, 1.5);
        assert_eq!(cb0.norm_scale, 256.0);

        let cr1 = PerceptualBandParams::for_band(1, 2, 3, c444);
        assert!(cr1.is_enabled());
        assert_eq!(cr1.mask_min, 1.0);
        assert_eq!(cr1.edge_boost, 1.5);
        assert_eq!(cr1.norm_scale, 256.0);

        assert!(!PerceptualBandParams::for_band(2, 1, 1, c444).is_enabled());
        assert!(!PerceptualBandParams::for_band(0, 1, 0, c444).is_enabled());

        // 4:2:0 色度全层级关闭
        assert!(!PerceptualBandParams::for_band(0, 1, 1, c420).is_enabled());
        assert!(!PerceptualBandParams::for_band(1, 1, 1, c420).is_enabled());
    }

    #[test]
    fn spatial_multipliers_distinguish_texture_isolated_edge_and_cjk() {
        // L1 Y HL: norm_scale = 1024.0
        let l1 = PerceptualBandParams::for_band(1, 0, 1, ChromaSubsampling::Chroma444);
        let inv = 1.0 / l1.norm_scale;

        // 1) 全块均匀高幅杂乱强纹理：应显著降权（接近 0.35）。
        let dense_tex = vec![40.0 * inv; 32 * 32];
        let m_tex = compute_block32_spatial_multipliers(&dense_tex, 32, 32, 0, 0, 4, 4, l1);
        assert!(m_tex[5] < 0.45 && m_tex[5] >= 0.35, "dense tex mult = {}", m_tex[5]);

        // 2) 平坦背景上的孤立锐边（单 8x8 槽内一条强边缘）：应明显提权（> 1.5）。
        let mut edge = vec![0.0f32; 32 * 32];
        for y in 8..16 {
            edge[y * 32 + 10] = 80.0 * inv;
        }
        let m_edge = compute_block32_spatial_multipliers(&edge, 32, 32, 0, 0, 4, 4, l1);
        assert!(m_edge[5] > 1.5, "isolated edge mult = {}", m_edge[5]);

        // 3) 密集单槽笔画 + 平坦四邻（模拟白底 CJK 文字）：抗自掩蔽保护使乘子不被压低。
        let mut cjk = vec![0.0f32; 32 * 32];
        for y in 8..16 {
            for x in 8..16 {
                cjk[y * 32 + x] = 30.0 * inv;
            }
        }
        let m_cjk = compute_block32_spatial_multipliers(&cjk, 32, 32, 0, 0, 4, 4, l1);
        assert!(m_cjk[5] >= 0.99, "isolated dense glyph should not self-mask: {}", m_cjk[5]);

        // 4) L2 Y HL（mask_min = 0.55, edge_boost = 1.0）：杂乱纹理降权到 ~0.55，孤立大边缘提权 > 1.3。
        let l2 = PerceptualBandParams::for_band(2, 0, 1, ChromaSubsampling::Chroma420);
        let inv2 = 1.0 / l2.norm_scale;
        let dense_l2 = vec![40.0 * inv2; 32 * 32];
        let m_l2_tex = compute_block32_spatial_multipliers(&dense_l2, 32, 32, 0, 0, 4, 4, l2);
        assert!(m_l2_tex[5] < 0.62 && m_l2_tex[5] >= 0.55, "l2 dense tex mult = {}", m_l2_tex[5]);
        let mut edge_l2 = vec![0.0f32; 32 * 32];
        for y in 8..16 {
            edge_l2[y * 32 + 10] = 80.0 * inv2;
        }
        let m_l2_edge = compute_block32_spatial_multipliers(&edge_l2, 32, 32, 0, 0, 4, 4, l2);
        assert!(m_l2_edge[5] > 1.3 && m_l2_edge[5] <= 2.0, "l2 edge mult = {}", m_l2_edge[5]);

        // 5) 4:4:4 色度 L0 HL（mask_min = 1.0, edge_boost = 1.5）：杂乱纹理不降权，孤立彩色锐边提权 > 1.5。
        let cb0 = PerceptualBandParams::for_band(0, 1, 1, ChromaSubsampling::Chroma444);
        let inv_cb = 1.0 / cb0.norm_scale;
        let dense_cb = vec![40.0 * inv_cb; 32 * 32];
        let m_cb_tex = compute_block32_spatial_multipliers(&dense_cb, 32, 32, 0, 0, 4, 4, cb0);
        assert!((m_cb_tex[5] - 1.0).abs() < 1e-6, "4:4:4 chroma tex mult = {}", m_cb_tex[5]);
        let mut edge_cb = vec![0.0f32; 32 * 32];
        for y in 8..16 {
            edge_cb[y * 32 + 10] = 80.0 * inv_cb;
        }
        let m_cb_edge = compute_block32_spatial_multipliers(&edge_cb, 32, 32, 0, 0, 4, 4, cb0);
        assert!(m_cb_edge[5] > 1.5 && m_cb_edge[5] <= 2.5, "4:4:4 chroma edge mult = {}", m_cb_edge[5]);
    }
}
