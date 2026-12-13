//! 前置 GPU 缩放器与色彩空间转换（对齐原版 Granite `VideoScaler` + `pyrowave_encoder_encode_gpu_scaled`）。
//!
//! # 整体处理管线
//!
//! 本模块在 `encode.rs` 的前向 DWT 之前运行，将外部 GPU 纹理（BGRA/RGBA SDR/HDR 或已拆分好的
//! NV12/P010/YUV420P 三平面视图）零拷贝转换到编码器几何对应的三张内部 `R8_UNORM` 平面，全程无 CPU 回读：
//!
//! 1. **输入采样**：按缩放比与选项选择 `texelFetch`（精确整数坐标采样）或 `textureLod`（硬件双线性滤波，
//!    用于 >2× 降采样或显式 `force_linear_filtering`）；
//! 2. **EOTF 线性化**：将 sRGB / PQ (ST.2084) 解码到线性光域（若视图格式本身为 `*_SRGB` 已由硬件脱伽马，
//!    或直通模式下输入输出传递函数相同，则跳过）；
//! 3. **可分离重采样**：默认启用 8-tap 256-phase Hann 窗 Sinc 滤波器，在 `scaler.comp` 的共享内存（SLM）中
//!    以 8×8 输出块为单位先做垂直卷积再做水平卷积；
//! 4. **原色与亮度空间变换**：当输入/输出 [`ColorSpace`] 不同时，应用 `primary_col` 3×3 矩阵完成
//!    BT.709 ↔ BT.2020 色域映射及 SDR/HDR 亮度标定；
//! 5. **OETF 与 RGB→YCbCr**：重新编码到目标非线性空间（sRGB 或 PQ），经 `gamma_row` 矩阵输出 Y/Cb/Cr
//!    （支持 BT.709 / BT.2020 系数及 Full / Narrow 范围）；
//! 6. **色度下采样与抖动**：4:2:0 模式下利用 `subgroupQuadSwapHorizontal`/`Vertical` 在 2×2 quad 内平均 Cb/Cr
//!    并仅由 quad 首 lane 写出，同时按需叠加 4×4 Bayer 抖动抑制 8-bit 量化色带；
//! 7. **布局交接**：输出平面从 `GENERAL` 经 `COMPUTE_SHADER → COMPUTE_SHADER` 图像屏障转换为
//!    `SHADER_READ_ONLY_OPTIMAL`，供 `encode.rs` 的首级 DWT 直接采样。
//!
//! # 与 `scaler.comp` / `encode.rs` 的接口契约
//!
//! - **特化常量（Specialization Constants）**：`constant_id = 0` 为 `CONTROL` 位掩码，`1` 为 `EOTF`，
//!   `2` 为 `OETF`，`3` 为 `OUTPUT_PLANES`（`1` = 单平面缩放，`3` = RGB→3 平面 YCbCr）；
//! - **描述符集（Set 0）**：
//!   - `binding = 0`：`SAMPLED_IMAGE`（输入纹理视图 `uTexture`）；
//!   - `binding = 1`：`SAMPLER`（线性 clamp 采样器 `uLinearSampler`）；
//!   - `binding = 2`：`STORAGE_IMAGE`（输出平面 0 / Y `uOutput`）；
//!   - `binding = 3`：`STORAGE_BUFFER`（packed fp16 多相滤波器权重表 `Weights`）；
//!   - `binding = 4`：`UNIFORM_BUFFER`（96 B 色彩矩阵与原色矩阵 `ScalerUbo`）；
//!   - `binding = 5`：`STORAGE_IMAGE`（输出平面 1 / Cb `uChromaPlane2`）；
//!   - `binding = 6`：`STORAGE_IMAGE`（输出平面 2 / Cr `uChromaPlane3`）；
//! - **推送常量（Push Constants）**：60 B 的 `ScalerPush`，与 `scaler.comp` 的 `Registers` 严格一致；
//! - **工作组调度**：`scaler.comp` 固定 `local_size_x = 64` 经 `unswizzle8x8` 覆盖 8×8 输出块，
//!   dispatch 维度为 `(out_w.div_ceil(8), out_h.div_ceil(8), 1)`。

use std::sync::Arc;

use ash::vk;
use bytemuck::{Pod, Zeroable};

use super::buffer::GpuBuffer;
use super::context::GpuContext;
use super::image::{GpuImage, GpuImageView};
use super::interop::ExternalPlaneView;
use crate::error::{Error, Result};
use crate::format::YcbcrRange;
use crate::geometry::Geometry;

/// 多相 Sinc 滤波器的子像素相位细分数量（8-bit 相位索引，对应 `scaler.comp` 的 `PHASES = 256`）。
const PHASES: usize = 256;
/// 每个相位的滤波器抽头数（8-tap，`APRON = 4`）。
const TAPS: usize = 8;
/// 权重表占用的 `u32` 字数：水平 + 垂直两张表，每对 fp16 抽头打包为 1 个 `u32`（`2 * 256 * 4 = 2048`）。
const WEIGHT_WORDS: usize = 2 * PHASES * (TAPS / 2);

/// 特化标志（bit 0）：跳过 8-tap SLM 重采样（1:1 直通或由硬件双线性采样器直接缩放）。
const CONTROL_SKIP_RESCALE_BIT: u32 = 1 << 0;
/// 特化标志（bit 1）：启用降采样 SLM tile（输入窗口由 8×8 扩为 16×16，支持最高 2× Hann-Sinc 降采样）。
const CONTROL_DOWNSCALING_BIT: u32 = 1 << 1;
/// 特化标志（bit 2）：使用 `textureLod` + 线性采样器采样（用于 >2× 降采样或 `force_linear_filtering`）。
const CONTROL_SAMPLED_SCALING_BIT: u32 = 1 << 2;
/// 特化标志（bit 3）：`texelFetch` 时将整数坐标钳制到 `[0, resolution - 1]` 防止越界。
const CONTROL_CLAMP_COORD_BIT: u32 = 1 << 3;
/// 特化标志（bit 4）：通过 subgroup quad 2×2 均值将色度下采样为 4:2:0。
const CONTROL_CHROMA_SUBSAMPLE_BIT: u32 = 1 << 4;
/// 特化标志（bit 5）：在线性光域应用 `ubo.primary_col` 3×3 原色与亮度变换矩阵。
const CONTROL_PRIMARY_CONVERSION_BIT: u32 = 1 << 5;
/// 特化标志（bit 6）：写出 8-bit 平面前叠加 4×4 Bayer 有序抖动。
const CONTROL_DITHER_BIT: u32 = 1 << 6;

/// 传递函数枚举（`EOTF`/`OETF` 特化常量）：恒等（线性或已由硬件处理）。
const TRANSFER_IDENTITY: u32 = 0;
/// 传递函数枚举：IEC 61966-2-1 sRGB 非线性传递函数。
const TRANSFER_SRGB: u32 = 1;
/// 传递函数枚举：SMPTE ST.2084 PQ (Perceptual Quantizer，绝对亮度标尺 0..10000 nit)。
const TRANSFER_PQ: u32 = 2;

/// 前置 Scaler 支持的色彩空间（对齐 `pyrowave_scaled_encode_info`）。
///
/// 同时决定输入/输出的传递函数（EOTF/OETF）、RGB 原色色域（BT.709 或 BT.2020）以及跨空间转换时的
/// 绝对亮度映射（sRGB SDR 参考白 200 nit、Extended sRGB 80 nit、PQ 10000 nit）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorSpace {
    /// SDR sRGB 非线性 (`VK_COLOR_SPACE_SRGB_NONLINEAR_KHR`，BT.709 原色 + sRGB 传递函数)。
    #[default]
    SrgbNonlinear,
    /// 80-nit 归一化线性扩展 sRGB (`VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT`，BT.709 原色 + 线性光域；仅支持作输入)。
    ExtendedSrgbLinear,
    /// HDR10 BT.2020 PQ ST.2084 (`VK_COLOR_SPACE_HDR10_ST2084_EXT`，BT.2020 原色 + PQ 传递函数)。
    Hdr10St2084,
}

/// 前置缩放与色彩转换参数（对齐 `pyrowave_scaled_encode_info`）。
#[derive(Clone, Copy, Debug)]
pub struct ScaledEncodeInfo {
    /// 输入外部纹理的色彩空间（决定 EOTF 与源原色色域）。
    pub input_color_space: ColorSpace,
    /// 目标编码输出的色彩空间（决定 OETF、目标原色色域与 RGB→YCbCr 矩阵：PQ 用 BT.2020，sRGB 用 BT.709）。
    /// RGB→YCbCr 输出不可为 [`ColorSpace::ExtendedSrgbLinear`]。
    pub output_color_space: ColorSpace,
    /// 输出 YCbCr 量化范围（[`YcbcrRange::Full`] 或 [`YcbcrRange::Limited`]）。
    pub ycbcr_range: YcbcrRange,
    /// Narrow/Limited 范围计算使用的名义位深（`8..=16`；填 `0` 时按默认 `8` 处理）。
    pub ycbcr_range_bit_depth: u32,
    /// 色度零点偏移（Full 范围通常为 `0.5`，8-bit BT 规范狭范围常用 `128.0 / 255.0`）。
    pub ycbcr_chroma_midpoint: f32,
    /// 强制使用硬件双线性采样替代 8-tap Hann-Sinc 重采样（更低计算开销，略微损失锐度）。
    pub force_linear_filtering: bool,
    /// 禁用写出 8-bit 平面前的 4×4 Bayer 有序抖动。
    pub skip_dither: bool,
    /// 可选输入裁剪矩形（像素坐标）；在 4:2:0 平面缩放模式（`record_planar_rescale`）下，
    /// `offset` 与 `extent` 均须按 2 像素对齐。
    pub crop_rect: Option<vk::Rect2D>,
}

impl Default for ScaledEncodeInfo {
    fn default() -> Self {
        Self {
            input_color_space: ColorSpace::SrgbNonlinear,
            output_color_space: ColorSpace::SrgbNonlinear,
            ycbcr_range: YcbcrRange::Full,
            ycbcr_range_bit_depth: 8,
            ycbcr_chroma_midpoint: 0.5,
            force_linear_filtering: false,
            skip_dither: false,
            crop_rect: None,
        }
    }
}

/// 推送给 `scaler.comp` 的 60 字节 Push Constant 布局（严格对齐 `layout(push_constant) uniform Registers`）。
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct ScalerPush {
    /// 输入纹理完整分辨率 `[width, height]`（用于 `texelFetch` 边界 clamp）。
    resolution: [i32; 2],
    /// 输出像素到输入滤波格子的缩放步长 `[sx, sy]`（上限钳制为 `2.0`，超出 2× 时改由硬件采样器承担额外降采样）。
    scaling_to_input: [f32; 2],
    /// 虚拟滤波输入分辨率倒数 `[1 / (out_w * sx), 1 / (out_h * sy)]`（`SAMPLED_SCALING` 路径将格点映射为 `[0, 1]` UV）。
    inv_input_resolution: [f32; 2],
    /// 输出分辨率倒数 `[1 / out_w, 1 / out_h]`（`SKIP_RESCALE + SAMPLED_SCALING` 路径计算归一化 UV）。
    inv_output_resolution: [f32; 2],
    /// 整数像素裁剪起点 `[x, y]`（`texelFetch` 路径直接叠加）。
    crop_offset: [i32; 2],
    /// 归一化裁剪起点 `[offset.x / in_w, offset.y / in_h]`（`textureLod` 路径 UV 偏移）。
    crop_bias: [f32; 2],
    /// 归一化裁剪比例 `[extent.width / in_w, extent.height / in_h]`（`textureLod` 路径 UV 缩放）。
    crop_scale: [f32; 2],
    /// 4×4 Bayer 抖动幅度（启用抖动时为 8-bit 量化步长 `1.0 / 255.0`，禁用时为 `0.0`）。
    dither_strength: f32,
}

const _: () = assert!(std::mem::size_of::<ScalerPush>() == 60);

/// 绑定在 `scaler.comp` `set = 0, binding = 4` 的 96 字节 `std140` Uniform Buffer。
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct ScalerUbo {
    /// RGB→YCbCr 仿射变换三行（`vec4(coeff.r, coeff.g, coeff.b, offset)`）：
    /// 行 0 = Cr，行 1 = Y，行 2 = Cb（与 `scaler.comp` 中 `res = vec3(Cr, Y, Cb)` 对应）。
    gamma_row: [[f32; 4]; 3],
    /// 线性光域 3×3 原色色域与亮度标定矩阵的三列（列主序，每列按 `std140` 补齐 1 个 `f32` 至 `vec4`）。
    primary_col: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<ScalerUbo>() == 96);

/// 单个编码工作区持有的前置 GPU 缩放器与 3 路中间 `R8_UNORM` 平面。
///
/// 生命周期绑定于 `GpuEncoder`：每次外部缩放编码复用本结构内的描述符集、权重缓冲与输出平面，
/// 避免逐帧分配显存或重编译管线。
pub(crate) struct GpuScaler {
    /// 共享 Vulkan 上下文（提供 scaler 管线缓存、描述符布局及采样器）。
    ctx: Arc<GpuContext>,
    /// 专用于分配 `sets` 的描述符池（`Drop` 时整池销毁）。
    descriptor_pool: vk::DescriptorPool,
    /// 3 个独立描述符集：RGB→YCbCr 仅用 `sets[0]`；NV12/YUV 逐平面缩放时单条命令缓冲内需连续录制
    /// 3 次不同绑定的 dispatch，必须各自使用独立描述符集以免在执行前互相覆写。
    sets: [vk::DescriptorSet; 3],
    /// 宿主可见的滤波器权重 staging 缓冲（`WEIGHT_WORDS * 4` = 8 KiB）。
    weights_staging: GpuBuffer,
    /// 设备本地 SSBO 权重表（`binding = 3`，仅在输入/输出维度变化时经 `vkCmdCopyBuffer` 更新）。
    weights_device: GpuBuffer,
    /// 宿主可见 UBO（`binding = 4`，每 pass 写入 96 B 色彩矩阵与原色变换矩阵）。
    ubo: GpuBuffer,
    /// 3 路中间 `R8_UNORM` 输出平面（Y, Cb, Cr，尺寸与编码器 `Geometry` 严格一致）。
    /// `encode.rs` 在前置 Scaler 完成后直接将 `views` 绑定为首级 DWT 输入。
    pub(crate) planes: [GpuImage; 3],
    /// 对应 `planes[0..3]` 的 2D `R8_UNORM` 视图（兼具 `STORAGE` 写与 `SAMPLED` 读用途）。
    pub(crate) views: [GpuImageView; 3],
    /// 上一次上传滤波器权重对应的 `(in_w, in_h, out_w, out_h)` 缓存键，避免同尺寸重复计算与拷贝。
    last_dims: Option<(u32, u32, u32, u32)>,
}

// SAFETY: `GpuScaler` 持有的 Vulkan 句柄与 `GpuBuffer`/`GpuImage` 均为独占资源，
// `Arc<GpuContext>` 线程安全；跨线程转移由 Rust 借用规则保证无并发可变访问。
unsafe impl Send for GpuScaler {}

impl GpuScaler {
    /// 按编码器几何分配 3 路中间 `R8_UNORM` 平面、权重表缓冲、UBO 和 3 个描述符集。
    ///
    /// 描述符池容量按 3 套完整 `scaler_set_layout` 精算（共 3 `SAMPLED_IMAGE`、3 `SAMPLER`、
    /// 9 `STORAGE_IMAGE`、3 `STORAGE_BUFFER`、3 `UNIFORM_BUFFER`）；若集分配失败会立即回收池对象。
    pub(crate) fn new(ctx: Arc<GpuContext>, geometry: &Geometry) -> Result<Self> {
        let device = ctx.device();
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(3),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(3),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(9),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(3),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(3),
        ];
        // SAFETY: `device` 有效，池配置参数合法。
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(3)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| Error::Gpu(format!("vkCreateDescriptorPool(scaler): {e:?}")))?;

        let layouts = [ctx.scaler_set_layout(); 3];
        // SAFETY: `descriptor_pool` 刚创建且容量足够容纳 3 套 `scaler_set_layout`；失败路径立即销毁池防止泄漏。
        let allocated = match unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&layouts),
            )
        } {
            Ok(s) => s,
            Err(e) => {
                unsafe { device.destroy_descriptor_pool(descriptor_pool, None) };
                return Err(Error::Gpu(format!("vkAllocateDescriptorSets(scaler): {e:?}")));
            }
        };
        let sets: [vk::DescriptorSet; 3] = [allocated[0], allocated[1], allocated[2]];

        let weight_bytes = (WEIGHT_WORDS * 4) as u64;
        let weights_staging = GpuBuffer::new(
            ctx.clone(),
            weight_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            true,
        )?;
        let weights_device = GpuBuffer::new(
            ctx.clone(),
            weight_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let ubo = GpuBuffer::new(
            ctx.clone(),
            std::mem::size_of::<ScalerUbo>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            true,
        )?;

        // 中间平面同时需要 STORAGE（Scaler 写出）和 SAMPLED（encode.rs 首级 DWT 读取）。
        let img_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let planes = [
            GpuImage::new(
                ctx.clone(),
                geometry.components[0].width as u32,
                geometry.components[0].height as u32,
                1,
                1,
                vk::Format::R8_UNORM,
                img_usage,
            )?,
            GpuImage::new(
                ctx.clone(),
                geometry.components[1].width as u32,
                geometry.components[1].height as u32,
                1,
                1,
                vk::Format::R8_UNORM,
                img_usage,
            )?,
            GpuImage::new(
                ctx.clone(),
                geometry.components[2].width as u32,
                geometry.components[2].height as u32,
                1,
                1,
                vk::Format::R8_UNORM,
                img_usage,
            )?,
        ];
        let views = [
            planes[0].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
            planes[1].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
            planes[2].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
        ];

        Ok(Self {
            ctx,
            descriptor_pool,
            sets,
            weights_staging,
            weights_device,
            ubo,
            planes,
            views,
            last_dims: None,
        })
    }

    /// 录制单 pass 计算命令：把单平面 RGB(A)/BGRA 外部纹理缩放、色彩转换并写入内部 3 路 `R8_UNORM` Y/Cb/Cr 平面。
    ///
    /// - 根据 `planes[0]` 与 `planes[1]` 的宽度比较自动决定是否开启 4:2:0 色度下采样（`CHROMA_SUBSAMPLE`）；
    /// - 录制完成后，`self.planes[0..3]` 已通过图像屏障转为 `SHADER_READ_ONLY_OPTIMAL` 布局且对后续 DWT 可见。
    ///
    /// # 错误
    /// - `info.output_color_space` 为 [`ColorSpace::ExtendedSrgbLinear`]（YCbCr 编码输出必须为非线性空间）；
    /// - Narrow range 指定了不在 `8..=16` 范围内的位深；
    /// - 输入或裁剪尺寸为 0，或管线创建失败。
    pub(crate) fn record_rgb_to_ycbcr(
        &mut self,
        cmd: vk::CommandBuffer,
        input: &ExternalPlaneView,
        info: &ScaledEncodeInfo,
    ) -> Result<()> {
        if info.output_color_space == ColorSpace::ExtendedSrgbLinear {
            return Err(Error::InvalidConfig(
                "YCbCr scaler output requires a nonlinear color space (sRGB or PQ)".into(),
            ));
        }
        let bit_depth = if info.ycbcr_range_bit_depth == 0 {
            8
        } else {
            info.ycbcr_range_bit_depth
        };
        if info.ycbcr_range == YcbcrRange::Limited && !(8..=16).contains(&bit_depth) {
            return Err(Error::InvalidConfig(
                "narrow YCbCr range bit depth must be 8..=16".into(),
            ));
        }

        // 先将 3 张中间输出平面从 UNDEFINED 转为 GENERAL，准备供 imageStore 写入。
        self.transition_planes_to_general(cmd);
        let out_w = self.planes[0].width;
        let out_h = self.planes[0].height;
        // 亮度平面宽于色度平面即表示编码器配置为 4:2:0，启用 subgroup quad 2×2 下采样。
        let subsample = self.planes[0].width > self.planes[1].width;

        self.record_single_pass(
            cmd,
            0,
            input,
            [self.views[0].view, self.views[1].view, self.views[2].view],
            out_w,
            out_h,
            3,
            subsample,
            info,
            bit_depth,
            info.crop_rect,
        )?;
        // 写完后立即插入布局与内存屏障，确保紧随其后的首级 DWT 采样可见。
        self.transition_planes_to_read_only(cmd);
        Ok(())
    }

    /// 录制 3 pass 计算命令：把 3 路外部 Y/Cb/Cr 平面视图（如从 NV12/P010 拆出的 Y + Cb + Cr）
    /// 逐平面缩放到对应的内部 `R8_UNORM` 平面。
    ///
    /// - 平面输入已经处于 YCbCr 域，因此强制令 `input_color_space == output_color_space == SrgbNonlinear`，
    ///   以跳过原色转换与 RGB→YCbCr 矩阵（`num_output_planes = 1` 单通道写出）；
    /// - 若指定 `crop_rect`，为保证 4:2:0 色度边界对齐，其 `offset` 与 `extent` 必须为偶数，色度平面按右移 1 位缩放裁剪区；
    /// - 每个平面使用独立的描述符集 `self.sets[plane]`，避免单条命令缓冲内 3 次 dispatch 的描述符互相覆盖。
    pub(crate) fn record_planar_rescale(
        &mut self,
        cmd: vk::CommandBuffer,
        inputs: &[&ExternalPlaneView; 3],
        info: &ScaledEncodeInfo,
    ) -> Result<()> {
        if let Some(crop) = info.crop_rect {
            if crop.offset.x % 2 != 0
                || crop.offset.y % 2 != 0
                || crop.extent.width % 2 != 0
                || crop.extent.height % 2 != 0
            {
                return Err(Error::InvalidConfig(
                    "planar 4:2:0 crop_rect must be aligned to 2 pixels".into(),
                ));
            }
        }
        self.transition_planes_to_general(cmd);
        // 逐平面重采样不做色域/传递函数转换，统一置为相同空间以在后续消除冗余 EOTF/OETF。
        let planar_info = ScaledEncodeInfo {
            input_color_space: ColorSpace::SrgbNonlinear,
            output_color_space: ColorSpace::SrgbNonlinear,
            ..*info
        };
        for plane in 0..3 {
            // 4:2:0 下 Cb/Cr 平面分辨率为亮度一半，对应裁剪矩形坐标与宽高同步减半；4:4:4 保持原样。
            let crop = info.crop_rect.map(|c| {
                if plane == 0 || self.planes[0].width == self.planes[plane].width {
                    c
                } else {
                    vk::Rect2D {
                        offset: vk::Offset2D {
                            x: c.offset.x >> 1,
                            y: c.offset.y >> 1,
                        },
                        extent: vk::Extent2D {
                            width: c.extent.width >> 1,
                            height: c.extent.height >> 1,
                        },
                    }
                }
            });
            let out_w = self.planes[plane].width;
            let out_h = self.planes[plane].height;
            let v = self.views[plane].view;
            self.record_single_pass(
                cmd,
                plane,
                inputs[plane],
                // 单平面模式仅写入 binding 2 (`uOutput`)，binding 5/6 仍绑定有效视图以满足验证层要求。
                [v, v, v],
                out_w,
                out_h,
                1,
                false,
                &planar_info,
                8,
                crop,
            )?;
        }
        self.transition_planes_to_read_only(cmd);
        Ok(())
    }

    /// 组装特化常量、更新权重/UBO/描述符集并录制单次 `scaler.comp` dispatch。
    ///
    /// - `set_index`：本次 pass 使用的描述符集槽位（`0..3`）；
    /// - `out_views`：分别绑定到 `binding = 2, 5, 6` 的 3 个 `STORAGE_IMAGE` 视图；
    /// - `out_w` / `out_h`：当前 pass 的主输出平面分辨率，按 8×8 向上取整决定工作组数量；
    /// - `num_output_planes`：`1`（单平面缩放）或 `3`（RGB→3 路 YCbCr）。
    #[allow(clippy::too_many_arguments)]
    fn record_single_pass(
        &mut self,
        cmd: vk::CommandBuffer,
        set_index: usize,
        input: &ExternalPlaneView,
        out_views: [vk::ImageView; 3],
        out_w: u32,
        out_h: u32,
        num_output_planes: u32,
        chroma_subsample: bool,
        info: &ScaledEncodeInfo,
        bit_depth: u32,
        crop_rect: Option<vk::Rect2D>,
    ) -> Result<()> {
        let (crop_w, crop_h) = match crop_rect {
            Some(r) => (r.extent.width, r.extent.height),
            None => (input.width, input.height),
        };
        if crop_w == 0 || crop_h == 0 || input.width == 0 || input.height == 0 {
            return Err(Error::InvalidConfig(
                "scaler input/crop dimensions must be non-zero".into(),
            ));
        }

        // `scaler.comp` 降采样模式 SLM 窗口最大为 16×16（含 4 像素 apron 后为 24×24），
        // 对应 8×8 输出块最多支撑 2× 步长；当实际缩放比 >2× 时钳制步长至 2.0，并开启硬件
        // 双线性采样 (`SAMPLED_SCALING`) 承担剩余缩放比例。
        let raw_sx = crop_w as f32 / out_w as f32;
        let raw_sy = crop_h as f32 / out_h as f32;
        let sampled_downscaling = raw_sx > 2.0 || raw_sy > 2.0;
        let sx = raw_sx.min(2.0);
        let sy = raw_sy.min(2.0);

        let (crop_offset, crop_bias, crop_scale) = match crop_rect {
            Some(r) => (
                [r.offset.x, r.offset.y],
                [
                    r.offset.x as f32 / input.width as f32,
                    r.offset.y as f32 / input.height as f32,
                ],
                [
                    r.extent.width as f32 / input.width as f32,
                    r.extent.height as f32 / input.height as f32,
                ],
            ),
            None => ([0, 0], [0.0, 0.0], [1.0, 1.0]),
        };

        let mut flags = CONTROL_CLAMP_COORD_BIT;
        // 若输入视图格式本身为 *_SRGB，硬件采样时已自动完成 sRGB→Linear 脱伽马，此处 EOTF 置 IDENTITY。
        let mut eotf = match info.input_color_space {
            ColorSpace::SrgbNonlinear => {
                if is_srgb_format(input.view_format) {
                    TRANSFER_IDENTITY
                } else {
                    TRANSFER_SRGB
                }
            }
            ColorSpace::Hdr10St2084 => TRANSFER_PQ,
            ColorSpace::ExtendedSrgbLinear => TRANSFER_IDENTITY,
        };
        let mut oetf = match info.output_color_space {
            ColorSpace::SrgbNonlinear => TRANSFER_SRGB,
            ColorSpace::Hdr10St2084 => TRANSFER_PQ,
            ColorSpace::ExtendedSrgbLinear => TRANSFER_IDENTITY,
        };

        let identity_scaling = crop_w == out_w && crop_h == out_h;
        if identity_scaling || info.force_linear_filtering {
            flags |= CONTROL_SKIP_RESCALE_BIT;
        }
        // 首次使用或需要 8-tap 重采样时刷新设备端权重表（首次保证 SSBO 内容非未初始化）。
        if (flags & CONTROL_SKIP_RESCALE_BIT) == 0 || self.last_dims.is_none() {
            self.update_weights(cmd, input.width, input.height, out_w, out_h);
        }
        if sx > 1.0 || sy > 1.0 {
            flags |= CONTROL_DOWNSCALING_BIT;
        }
        if sampled_downscaling || (info.force_linear_filtering && !identity_scaling) {
            flags |= CONTROL_SAMPLED_SCALING_BIT;
        }
        if info.input_color_space != info.output_color_space {
            flags |= CONTROL_PRIMARY_CONVERSION_BIT;
        }
        if chroma_subsample {
            flags |= CONTROL_CHROMA_SUBSAMPLE_BIT;
        }
        let dither_strength = if !info.skip_dither {
            flags |= CONTROL_DITHER_BIT;
            1.0 / 255.0
        } else {
            0.0
        };
        // 无需线性光域滤波且输入/输出传递函数相同时，EOTF 与 OETF 互逆抵消，直接跳过省去幂运算。
        if oetf == eotf && (flags & CONTROL_SKIP_RESCALE_BIT) != 0 {
            eotf = TRANSFER_IDENTITY;
            oetf = TRANSFER_IDENTITY;
        }

        // 写 UBO（色彩矩阵 + 原色变换矩阵）。
        let ubo_data = build_ubo(info, bit_depth);
        self.ubo.write(0, bytemuck::bytes_of(&ubo_data));

        // 按特化常量组合从 `GpuContext` 缓存获取或懒编译专用 compute 管线。
        let pipeline = self
            .ctx
            .scaler_pipeline(flags, eotf, oetf, num_output_planes)?;

        // 更新描述符集（binding 0..=6 严格对齐 `scaler.comp` 声明）。
        let set = self.sets[set_index];
        let tex_info = [vk::DescriptorImageInfo::default()
            .image_view(input.view)
            .image_layout(input.layout)];
        let samp_info = [vk::DescriptorImageInfo::default()
            .sampler(self.ctx.linear_clamp_sampler())];
        let out0_info = [vk::DescriptorImageInfo::default()
            .image_view(out_views[0])
            .image_layout(vk::ImageLayout::GENERAL)];
        let out1_info = [vk::DescriptorImageInfo::default()
            .image_view(out_views[1])
            .image_layout(vk::ImageLayout::GENERAL)];
        let out2_info = [vk::DescriptorImageInfo::default()
            .image_view(out_views[2])
            .image_layout(vk::ImageLayout::GENERAL)];
        let weight_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.weights_device.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.ubo.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&tex_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&samp_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&out0_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&weight_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&out1_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&out2_info),
        ];
        let device = self.ctx.device();
        // SAFETY: `cmd` 处于录制态，所有绑定的视图/缓冲/管线在提交完成前保持存活，
        // 且 `ScalerPush` 尺寸（60 B）与 `scaler_pipeline_layout` 的 push constant 范围匹配。
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.ctx.scaler_pipeline_layout(),
                0,
                &[set],
                &[],
            );
            let push = ScalerPush {
                resolution: [input.width as i32, input.height as i32],
                scaling_to_input: [sx, sy],
                inv_input_resolution: [1.0 / (out_w as f32 * sx), 1.0 / (out_h as f32 * sy)],
                inv_output_resolution: [1.0 / out_w as f32, 1.0 / out_h as f32],
                crop_offset,
                crop_bias,
                crop_scale,
                dither_strength,
            };
            device.cmd_push_constants(
                cmd,
                self.ctx.scaler_pipeline_layout(),
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            // 每个工作组 64 线程经 `unswizzle8x8` 覆盖 8×8 输出像素，向上取整覆盖边界。
            device.cmd_dispatch(cmd, out_w.div_ceil(8), out_h.div_ceil(8), 1);
        }
        Ok(())
    }

    /// 按输入/输出分辨率重算 256-phase × 8-tap Hann 窗 Sinc 权重表，并同步拷贝到设备本地 SSBO。
    ///
    /// - 权重表布局：`[0..1024)` 为水平滤波器权重、`[1024..2048)` 为垂直滤波器权重；每个相位的 8 个抽头
    ///   按相邻一对打包为 4 个 `u32`（低 16 位偶数抽头、高 16 位奇数抽头，IEEE-754 `f16`），供着色器
    ///   以 `unpackHalf2x16` 无扩展解码；
    /// - 若 `(in_w, in_h, out_w, out_h)` 与上次一致则直接复用缓存跳过上传。
    fn update_weights(
        &mut self,
        cmd: vk::CommandBuffer,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
    ) {
        let dims = (in_w, in_h, out_w, out_h);
        if self.last_dims == Some(dims) {
            return;
        }
        self.last_dims = Some(dims);

        // 抗混叠低通截止带宽：上采样保持 1.0，下采样随缩比收窄，下限 0.5 对应 2× Hann-Sinc 上限。
        let bw = (out_w as f32 / in_w as f32).clamp(0.5, 1.0);
        let bh = (out_h as f32 / in_h as f32).clamp(0.5, 1.0);

        let mut packed = vec![0u32; WEIGHT_WORDS];
        let half_taps = (TAPS / 2) as f32;
        let tap_offset = (TAPS / 2 - 1) as i32;

        for phase in 0..PHASES {
            let mut wh = [0.0f32; TAPS];
            let mut wv = [0.0f32; TAPS];
            let mut sum_h = 0.0f32;
            let mut sum_v = 0.0f32;
            for tap in 0..TAPS {
                let l = (tap as i32 - tap_offset) as f32 - (phase as f32 / PHASES as f32);
                let win = hann(l / half_taps);
                wh[tap] = win * sinc(bw * l);
                wv[tap] = win * sinc(bh * l);
                sum_h += wh[tap];
                sum_v += wv[tap];
            }
            // 直流增益归一化，保证纯色区域无亮度漂移。
            for tap in 0..TAPS {
                wh[tap] /= sum_h;
                wv[tap] /= sum_v;
            }
            for pair in 0..(TAPS / 2) {
                let lo_h = f32_to_f16(wh[2 * pair]) as u32;
                let hi_h = f32_to_f16(wh[2 * pair + 1]) as u32;
                packed[phase * (TAPS / 2) + pair] = lo_h | (hi_h << 16);

                let lo_v = f32_to_f16(wv[2 * pair]) as u32;
                let hi_v = f32_to_f16(wv[2 * pair + 1]) as u32;
                packed[PHASES * (TAPS / 2) + phase * (TAPS / 2) + pair] = lo_v | (hi_v << 16);
            }
        }
        self.weights_staging.write_u32s(0, &packed);

        let device = self.ctx.device();
        // SAFETY: `cmd` 处于录制态，`weights_staging` 与 `weights_device` 字节长度均为 `WEIGHT_WORDS * 4`。
        unsafe {
            // 前置屏障：确保前序 compute 读完旧权重后再执行拷贝（消除 WAR 冒险）。
            let pre = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[pre],
                &[],
                &[],
            );
            device.cmd_copy_buffer(
                cmd,
                self.weights_staging.buffer,
                self.weights_device.buffer,
                &[vk::BufferCopy::default().size((WEIGHT_WORDS * 4) as u64)],
            );
            // 后置屏障：使新拷贝的权重表对紧随其后的 `scaler.comp` `SHADER_READ` 可见。
            let post = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[post],
                &[],
                &[],
            );
        }
    }

    /// 将 3 张内部 `R8_UNORM` 输出平面从 `UNDEFINED` 转换为 `GENERAL`（`COMPUTE_SHADER` / `SHADER_WRITE`）。
    ///
    /// 使用 `old_layout = UNDEFINED` 允许驱动丢弃上一帧残余内容与压缩 AUX 状态，避免不必要的回写带宽。
    fn transition_planes_to_general(&self, cmd: vk::CommandBuffer) {
        let barriers: [vk::ImageMemoryBarrier; 3] = std::array::from_fn(|i| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.planes[i].image)
                .subresource_range(self.planes[i].full_range())
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
        });
        // SAFETY: `cmd` 处于录制态，`self.planes` 存活且为当前设备所拥有。
        unsafe {
            self.ctx.device().cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
    }

    /// 将 3 张内部 `R8_UNORM` 平面从 `GENERAL` 转换为 `SHADER_READ_ONLY_OPTIMAL`，
    /// 并在 `COMPUTE_SHADER` 阶段之间同步 `SHADER_WRITE → SHADER_READ`，使 `encode.rs` 的首级 DWT 可安全采样。
    fn transition_planes_to_read_only(&self, cmd: vk::CommandBuffer) {
        let barriers: [vk::ImageMemoryBarrier; 3] = std::array::from_fn(|i| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.planes[i].image)
                .subresource_range(self.planes[i].full_range())
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
        });
        // SAFETY: `cmd` 处于录制态，`self.planes` 刚由 Scaler 以 `GENERAL` 写入完毕。
        unsafe {
            self.ctx.device().cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
    }
}

impl Drop for GpuScaler {
    fn drop(&mut self) {
        // SAFETY: `self` 独占 `descriptor_pool`，销毁池会同时释放从中分配的 3 个 `DescriptorSet`；
        // `Arc<GpuContext>` 保证逻辑设备有效，其余缓冲与图像由各自 `Drop` 自动回收。
        unsafe {
            self.ctx
                .device()
                .destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}

/// 归一化 Sinc 函数 `sinc(v) = sin(πv) / (πv)`，原点附近直接返回 `1.0` 避免除零。
fn sinc(v: f32) -> f32 {
    let x = v * std::f32::consts::PI;
    if x.abs() < 0.0001 {
        1.0
    } else {
        x.sin() / x
    }
}

/// Hann 窗函数 `cos²((π / 2) * clamp(v, -1, 1))`，在支撑半径外平滑衰减至 0。
fn hann(v: f32) -> f32 {
    let c = (0.5 * v.clamp(-1.0, 1.0) * std::f32::consts::PI).cos();
    c * c
}

/// 判断视图格式是否为采样时自动执行硬件 sRGB→Linear 脱伽马的 sRGB 格式。
fn is_srgb_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A8B8G8R8_SRGB_PACK32
    )
}

/// IEEE-754 `f32` → `f16`（round-to-nearest-even），用于将滤波器权重打包进无扩展依赖的 `u32` SSBO。
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    // Inf / NaN 保持符号并转为 fp16 无穷或 quiet NaN。
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    // 上溢饱和为 ±Inf，下溢清零为 ±0。
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    // 非规格化（subnormal）区间：补回隐含前导 1 后右移并做偶数舍入。
    if unbiased < -14 {
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = (mant >> shift) as u16;
        let rem = mant & ((1u32 << shift) - 1);
        let mid = 1u32 << (shift - 1);
        let round = u16::from(rem > mid || (rem == mid && (half & 1) != 0));
        return sign | (half + round);
    }
    // 规格化（normal）区间：偏移指数 + 截取 10-bit 尾数 + 偶数舍入。
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    let rem = frac & 0x1fff;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0));
    sign | (h_exp + h_frac + round)
}

/// 构建 `scaler.comp` 所需的 96 字节 UBO（RGB→YCbCr 矩阵 + 可选的原色/亮度域转换矩阵）。
///
/// - **YCbCr 系数**：`Hdr10St2084` 输出使用 BT.2020 NCL 系数（`K_R = 0.2627, K_B = 0.0593`），
///   其余输出使用 BT.709 系数（`K_R = 0.2126, K_B = 0.0722`）；行序为 `[Cr, Y, Cb]`；
/// - **范围缩放**：`YcbcrRange::Limited` 按 H.273 规则缩放到 8-bit 等效 `[16, 235]`（亮度跨度 219）
///   与 `[16, 240]`（色度跨度 224），并支持 `8..=16` 位深精确比例；
/// - **原色变换**：当输入输出色彩空间不同时，经 CIE XYZ 桥接计算 `M_out^-1 * M_in`，并乘以
///   SDR/HDR 亮度标定系数（sRGB 200 nit、ExtendedSrgbLinear 80 nit、PQ 1.0 = 1 nit 标尺）。
fn build_ubo(info: &ScaledEncodeInfo, bit_depth: u32) -> ScalerUbo {
    let (cr_row, y_row, cb_row) = if info.output_color_space == ColorSpace::Hdr10St2084 {
        // ITU-R BT.2020 NCL (Non-Constant Luminance) 矩阵行：[Cr, Y, Cb]
        (
            [0.5f32, -0.459_786, -0.040_214_3],
            [0.2627f32, 0.678, 0.0593],
            [-0.139_63f32, -0.360_37, 0.5],
        )
    } else {
        // ITU-R BT.709 矩阵行：[Cr, Y, Cb]
        (
            [0.5f32, -0.454_153, -0.045_847_1],
            [0.2126f32, 0.7152, 0.0722],
            [-0.114_572f32, -0.385_428, 0.5],
        )
    };

    let (luma_scale, luma_offset, chroma_scale) = if info.ycbcr_range == YcbcrRange::Limited {
        let code_unit = (1u32 << (bit_depth - 8)) as f32 / ((1u32 << bit_depth) - 1) as f32;
        (219.0 * code_unit, 16.0 * code_unit, 224.0 * code_unit)
    } else {
        (1.0, 0.0, 1.0)
    };

    let mut ubo = ScalerUbo::default();
    ubo.gamma_row[0] = [
        cr_row[0] * chroma_scale,
        cr_row[1] * chroma_scale,
        cr_row[2] * chroma_scale,
        info.ycbcr_chroma_midpoint,
    ];
    ubo.gamma_row[1] = [
        y_row[0] * luma_scale,
        y_row[1] * luma_scale,
        y_row[2] * luma_scale,
        luma_offset,
    ];
    ubo.gamma_row[2] = [
        cb_row[0] * chroma_scale,
        cb_row[1] * chroma_scale,
        cb_row[2] * chroma_scale,
        info.ycbcr_chroma_midpoint,
    ];

    if info.input_color_space != info.output_color_space {
        // CIE 1931 xy 原色与 D65 白点：[R, G, B, W]
        let bt709 = [[0.640f64, 0.330], [0.300, 0.600], [0.150, 0.060], [0.3127, 0.3290]];
        let bt2020 = [[0.708f64, 0.292], [0.170, 0.797], [0.131, 0.046], [0.3127, 0.3290]];
        let in_p = if info.input_color_space == ColorSpace::Hdr10St2084 {
            bt2020
        } else {
            bt709
        };
        let out_p = if info.output_color_space == ColorSpace::Hdr10St2084 {
            bt2020
        } else {
            bt709
        };
        let conv = mat3_mul(mat3_inv(xyz_matrix(out_p)), xyz_matrix(in_p));
        // 将不同色彩空间的线性参考白统一折算到目标空间的亮度单位（PQ 为绝对 nit，scRGB 为 80-nit 单位）。
        let mut sdr_scale = match info.input_color_space {
            ColorSpace::SrgbNonlinear => 200.0f64,
            ColorSpace::ExtendedSrgbLinear => 80.0f64,
            ColorSpace::Hdr10St2084 => 1.0f64,
        };
        if info.output_color_space == ColorSpace::ExtendedSrgbLinear {
            sdr_scale /= 80.0;
        }
        for col in 0..3 {
            ubo.primary_col[col] = [
                (sdr_scale * conv[col][0]) as f32,
                (sdr_scale * conv[col][1]) as f32,
                (sdr_scale * conv[col][2]) as f32,
                0.0,
            ];
        }
    }
    ubo
}

/// 按 CIE xy 色度坐标 `[R, G, B, White]` 计算 RGB → CIE XYZ 的 3×3 列主序变换矩阵。
fn xyz_matrix(p: [[f64; 2]; 4]) -> [[f64; 3]; 3] {
    let to_xyz = |xy: [f64; 2]| [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]];
    let r = to_xyz(p[0]);
    let g = to_xyz(p[1]);
    let b = to_xyz(p[2]);
    let w = to_xyz(p[3]);
    let m = [r, g, b];
    let inv = mat3_inv(m);
    let s = mat3_mul_vec(inv, w);
    [
        [r[0] * s[0], r[1] * s[0], r[2] * s[0]],
        [g[0] * s[1], g[1] * s[1], g[2] * s[1]],
        [b[0] * s[2], b[1] * s[2], b[2] * s[2]],
    ]
}

/// 3×3 列主序矩阵与三维列向量相乘。
fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// 两个 3×3 列主序矩阵相乘（`a * b`）。
fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        mat3_mul_vec(a, b[0]),
        mat3_mul_vec(a, b[1]),
        mat3_mul_vec(a, b[2]),
    ]
}

/// 通过伴随矩阵与行列式求 3×3 列主序矩阵的逆矩阵。
fn mat3_inv(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[2][1] * m[1][2];
    let c01 = -(m[1][0] * m[2][2] - m[2][0] * m[1][2]);
    let c02 = m[1][0] * m[2][1] - m[2][0] * m[1][1];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[2][1] * m[0][2]);
    let c11 = m[0][0] * m[2][2] - m[2][0] * m[0][2];
    let c12 = -(m[0][0] * m[2][1] - m[2][0] * m[0][1]);
    let c20 = m[0][1] * m[1][2] - m[1][1] * m[0][2];
    let c21 = -(m[0][0] * m[1][2] - m[1][0] * m[0][2]);
    let c22 = m[0][0] * m[1][1] - m[1][0] * m[0][1];
    [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]
}
