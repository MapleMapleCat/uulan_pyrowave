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
//! 2. **Mannos–Sakrison CSF 频率感知权重**（[`rdo_distortion_scale_for_precision`]）：
//!    以 96 DPI、1 米观看距离为基准，把子带中心归一化频率（低频 0.25、高频 0.75）
//!    与分解层级映射为视角空间频率 `cpd`（cycles per degree），代入 CSF 响应曲线并结合
//!    4:2:0 色度衰减因子，最后平方得到作用在 MSE 上的功率权重 `(csf * resolution)^2`。

use crate::accel::Precision;
use crate::format::ChromaSubsampling;
use crate::geometry::DECOMPOSITION_LEVELS;

/// 计算某子带在指定精度档位下的噪声功率归一化基础分辨率（幅度单位）。
///
/// 对齐原版 `get_noise_power_normalized_quant_resolution`：
/// - `precision`：`Mixed`/`Fp32` 从 8 位起步，`Fp16` 从 6 位起步；
/// - `band`：`0 = LL`（+2 bit）、`1 = HL` / `2 = LH`（+1 bit）、`3 = HH`（+0 bit）；
/// - `level`：绝对分解层级 `0..DECOMPOSITION_LEVELS`，每升高一级（更低频）+1 bit；
/// - `component`：`0 = Y`（+0 bit）、非 0 为色度 `Cb/Cr`（-1 bit）。
///
/// 返回 `2^bits`（`bits` 钳制在 `0..=20`），不施加量化器步长的 16384/512 上限截断，
/// 以便最粗层级在 RDO 中保留真实的逆 DWT 噪声放大权重。
pub fn noise_power_normalized_quant_resolution_for_precision(
    level: usize,
    component: usize,
    band: usize,
    precision: Precision,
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

/// 计算某子带的噪声功率归一化基础分辨率（默认 `Precision::Fp32` / `Mixed` 档位）。
///
/// 参数与返回值含义见 [`noise_power_normalized_quant_resolution_for_precision`]。
pub fn noise_power_normalized_quant_resolution(level: usize, component: usize, band: usize) -> f32 {
    noise_power_normalized_quant_resolution_for_precision(level, component, band, Precision::Fp32)
}

/// 计算指定精度档位下“逆 DWT 噪声增益 × 人眼 CSF”的综合感知权重。
///
/// 返回值直接乘在系数域**平方误差**上，因此已是功率单位：`(csf * resolution)^2`。
///
/// 参数说明：
/// - `level`：绝对分解层级 `0..DECOMPOSITION_LEVELS`；
/// - `component`：`0 = Y`，`1/2 = Cb/Cr`；
/// - `band`：bit0 表示水平高频（HL）、bit1 表示垂直高频（LH），即 `0=LL, 1=HL, 2=LH, 3=HH`，
///   低频/高频轴分别取归一化频率中点 `0.25` / `0.75` 近似子带中心频率；
/// - `chroma`：色度采样格式（4:2:0 的非最粗色度层会额外乘 0.6 降权）；
/// - `precision`：编码精度档位，用于选择对应的噪声功率归一化基准。
pub fn rdo_distortion_scale_for_precision(
    level: usize,
    component: usize,
    band: usize,
    chroma: ChromaSubsampling,
    precision: Precision,
) -> f32 {
    // 水平/垂直频带中心：低频区间 [0, 0.5] 取中点 0.25，高频区间 [0.5, 1.0] 取中点 0.75。
    let horiz_midpoint = if band & 1 != 0 { 0.75f32 } else { 0.25f32 };
    let vert_midpoint = if band & 2 != 0 { 0.75f32 } else { 0.25f32 };

    // 参考实现的标准观看条件：96 DPI 屏幕、1 米观看距离。
    /// 假设显示器像素密度（dots per inch）。
    const DPI: f32 = 96.0;
    /// 假设观看距离（米）。
    const VIEWING_DISTANCE: f32 = 1.0;
    /// 像素奈奎斯特频率对应的视角空间频率（cycles per degree，约 `0.5 * DPI * (1m / 0.0254) * (π / 180)`）。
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
    let resolution =
        noise_power_normalized_quant_resolution_for_precision(level, component, band, precision);
    let weighted = csf * resolution;
    weighted * weighted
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
}
