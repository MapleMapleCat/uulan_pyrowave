//! 量化与感知率失真（RDO）相关子模块。
//!
//! PyroWave v1 的量化流水线分为三层协同工作：
//! - [`scale`]：32x32 块级 8 位自定义浮点 `quant_code`、8x8 块级 4 位自适应 `qscale`，
//!   以及 5 级小波子带基础步长表与控制字位平面截断；
//! - [`csf`]：基于人眼对比度敏感度函数（CSF）与逆 DWT 噪声功率增益的感知加权，
//!   将各层级/各频带的平方误差换算到统一的视觉失真尺度；
//! - [`block`]：8x8 系数块（8 个 4x2 子块）的死区量化、控制字编码、16 档位平面截断
//!   RD 曲线统计（含标量、紧凑工作区与 AVX2 加速实现）以及单系数反量化。
//!
//! 本模块同时重新导出最常用的公开类型与函数，方便调用方通过 `use crate::quant::*` 使用。

pub mod block;
pub mod csf;
pub mod scale;

// 重新导出高频调用的块级量化接口与步长换算工具。
pub use block::{dequantize_coefficient, quantize_block, quantize_block_into, QuantizedBlock, RdPoint};
pub use scale::{
    base_quant_code, base_quant_code_for_precision, base_quant_code_with_profile,
    base_quant_resolution, base_quant_resolution_for_precision, base_quant_resolution_with_profile,
    block_adaptive_scale, decode_quant, decode_quant_scale, effective_quant_resolution,
    effective_quant_resolution_for_precision, effective_quant_resolution_with_profile,
    encode_quant, encode_quant_scale, modify_quant_code, quantize_code_word, QuantProfile,
    BPP_BOOST_THRESHOLD, BPP_CHROMA_PARITY_THRESHOLD, MAX_BOOST_PYROPACO, MAX_BOOST_PYROWAVE_V1,
};
