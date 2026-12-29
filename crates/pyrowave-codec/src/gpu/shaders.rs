//! Vulkan compute 后端的着色器二进制。
//!
//! 着色器用 GLSL 编写（`shaders/*.comp`），由 `build.rs` 调用 Vulkan SDK 的
//! `glslc` 预编译成 SPIR-V，这里用 `include_bytes!` 内嵌。运行时不依赖任何
//! 着色器编译器，直接 `vkCreateShaderModule`；所有着色器入口点统一为 `main`。
//!
//! 硬件与扩展前提：
//! - 8/16 位存储与算术：`storageBuffer8BitAccess`、`storageBuffer16BitAccess`、
//!   `shaderInt8`、`shaderInt16`；
//! - 无格式存储图像写：`shaderStorageImageWriteWithoutFormat`（允许同一套内核
//!   同时写入 `R16_SFLOAT` 与 `R32_SFLOAT` 金字塔）；
//! - 子组操作：至少 16 lane 且支持 subgroup clustered/shuffle；
//! - `DWT_FP16_SPV` / `IDWT_FP16_SPV` 额外依赖 Vulkan 1.2 `shaderFloat16`。

/// 前向 DWT（全 FP16 算术与存储，对应 `Precision::Fp16`；需设备支持 `shaderFloat16`）。
///
/// 通过特化常量 `constant_id = 0` 区分中间层级（`0`）与首级输入（`1`，融合 `[0, 1]` 钳位与 `-0.5` DC 平移）。
pub(crate) const DWT_FP16_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dwt_fp16.spv"));
/// 前向 DWT（混合精度：配合高分辨率层 `R16_SFLOAT` + 低分辨率层 `R32_SFLOAT` 金字塔，FP32 算术与共享内存，对应 `Precision::Mixed`）。
pub(crate) const DWT_MIXED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dwt_mixed.spv"));
/// 前向 DWT（全 FP32 算术与存储，对应 `Precision::Fp32`）。
pub(crate) const DWT_FP32_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dwt_fp32.spv"));
/// 逆 DWT（全 FP16 算术与存储，对应 `Precision::Fp16`；需设备支持 `shaderFloat16`）。
///
/// 通过特化常量 `constant_id = 0` 区分中间层级（`0`，写回上一级 LL）与末级输出（`1`，融合 `+0.5` DC 恢复、`[0, 1]` 钳位与裁剪）。
pub(crate) const IDWT_FP16_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/idwt_fp16.spv"));
/// 逆 DWT（混合精度：配合混合金字塔纹理，FP32 算术与共享内存，对应 `Precision::Mixed`）。
pub(crate) const IDWT_MIXED_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/idwt_mixed.spv"));
/// 逆 DWT（全 FP32 算术与存储，对应 `Precision::Fp32`）。
pub(crate) const IDWT_FP32_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/idwt_fp32.spv"));
/// 8×8 自适应量化与各量化档位率失真（RD）统计内核。
pub(crate) const QUANT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quant.spv"));
/// GPU RDO 阶段 1：逐块扫描各量化步长的码率-失真斜率并累加到 2048 个 λ 直方图桶。
pub(crate) const RDO_ANALYZE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/rdo_analyze.spv"));
/// GPU RDO 阶段 2：对 2048 个 λ 桶执行前缀和，定位满足目标码率预算的全局阈值桶。
pub(crate) const RDO_FINALIZE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/rdo_finalize.spv"));
/// GPU RDO 阶段 3：按阶段 2 确定的全局 λ 阈值回填每个 8×8 块的最终量化索引 `q`。
pub(crate) const RDO_RESOLVE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/rdo_resolve.spv"));
/// GPU 熵打包内核：对量化后的 8×8 块执行位平面编码与前缀偏移打包，依赖 16-lane `subgroupClusteredAdd`。
pub(crate) const PACK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pack.spv"));
/// 诊断用：原版 PyroWave 的 `block_packing.comp`，仅在 `UULAN_PIPELINE_PROBE` 下编译用于静态指标对比，不参与派发。
pub(crate) const ORIG_PACK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/orig_pack.spv"));
/// GPU 解码端熵解包与反量化内核（`R16_SFLOAT` 存储图像变体，支持 TDC 原地累加/跳过）。
pub(crate) const DEQUANT_R16F_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/dequant_r16f.spv"));
/// GPU 解码端熵解包与反量化内核（`R32_SFLOAT` 存储图像变体，支持 TDC 原地累加/跳过）。
pub(crate) const DEQUANT_R32F_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/dequant_r32f.spv"));
/// GPU 编码端 TDC 闭环参考金字塔更新内核（`R16_SFLOAT`，与解码端 `dequant` 同源反量化）。
pub(crate) const UPDATE_REF_R16F_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/update_ref_r16f.spv"));
/// GPU 编码端 TDC 闭环参考金字塔更新内核（`R32_SFLOAT`，与解码端 `dequant` 同源反量化）。
pub(crate) const UPDATE_REF_R32F_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/update_ref_r32f.spv"));
/// 前置 GPU 缩放、传输函数（EOTF/OETF）变换与 RGB→YCbCr 预处理内核，通过 4 个特化常量按需实例化管线。
pub(crate) const SCALER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scaler.spv"));
/// 解码端 Cb/Cr → 交错 NV12 UV 平面打包内核（用于 D3D11/DXGI NV12 零拷贝输出）。
pub(crate) const NV12_UV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nv12_uv.spv"));
/// 解码端 Y/Cb/Cr (BT.709 Limited) → 单平面 RGBA8_UNORM 输出内核（全分辨率零拷贝渲染）。
pub(crate) const YCBCR_TO_RGBA_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ycbcr_to_rgba.spv"));

/// 把 SPIR-V 字节流按小端解码为 `Vec<u32>`。
///
/// `vk::ShaderModuleCreateInfo::code` 要求 4 字节对齐的 `&[u32]`，而
/// `include_bytes!` 只保证 1 字节对齐，直接按指针强转会触发未定义行为；
/// SPIR-V 规范保证字节码长度为 4 字节整数倍，此处用 `as_chunks::<4>` 安全转换。
pub(crate) fn to_words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect()
}
