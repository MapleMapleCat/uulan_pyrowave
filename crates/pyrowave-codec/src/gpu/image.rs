//! 2D Tiled Vulkan 图像与小波金字塔的 RAII 封装。
//!
//! 小波金字塔使用 `VK_IMAGE_TYPE_2D` 2D 数组纹理（`OPTIMAL` tiling、
//! 12 layer = 3 分量 × 4 子带、5 mip level），按 [`Precision`] 分三档对齐原版 PyroWave：
//! - `Fp16`（0）：单张 5 级 `R16_SFLOAT`；
//! - `Mixed`（1，默认）：高分辨率前 2 级（`level 0..1`）为 `R16_SFLOAT`，
//!   低分辨率后 3 级（`level 2..4`）为独立的 `R32_SFLOAT`；
//! - `Fp32`（2）：单张 5 级 `R32_SFLOAT`。
//! - 硬件 2D tiling 消除高分辨率线性跨距的缓存冲突；
//! - `DWT`/`iDWT` 通过 `textureGather` + `MIRRORED_REPEAT` 采样器由硬件
//!   免费完成 2×2 采样和对称边界延拓；
//! - 解码端 `iDWT` 直接把重建的中间 LL 写回上一级 `ll_views[c][level-1]`，
//!   无需额外乒乓缓冲，且三路分量同级并发。

use std::sync::Arc;

use ash::vk;

use super::buffer::GpuBuffer;
use super::command::Workspace;
use super::context::GpuContext;
use crate::accel::Precision;
use crate::error::{Error, Result};
use crate::geometry::{ComponentGeometry, Geometry, DECOMPOSITION_LEVELS};

/// `Precision::Mixed` 模式下存为 `R16_SFLOAT` 的高分辨率层数（对齐原版 `WaveletFP16Levels = 2`）。
pub(crate) const WAVELET_FP16_LEVELS: usize = 2;

/// 一张绑定了独立 `DEVICE_LOCAL` 显存的 2D `OPTIMAL` tiling Vulkan 图像。
pub(crate) struct GpuImage {
    /// 保持共享逻辑设备存活至图像与显存释放之后。
    ctx: Arc<GpuContext>,
    /// Vulkan 图像句柄。
    pub(crate) image: vk::Image,
    /// 绑定的设备显存句柄。
    memory: vk::DeviceMemory,
    /// mip 0 像素宽度（创建时最小钳位为 1）。
    pub(crate) width: u32,
    /// mip 0 像素高度（创建时最小钳位为 1）。
    pub(crate) height: u32,
    /// mipmap 级数。
    pub(crate) mip_levels: u32,
    /// 图像数组层数（例如小波金字塔为 12 层 = 3 分量 × 4 子带）。
    pub(crate) array_layers: u32,
    /// 像素格式（如 `R16_SFLOAT`、`R32_SFLOAT`、`R8_UNORM`、`R8G8_UNORM`）。
    pub(crate) format: vk::Format,
}

// SAFETY: `vk::Image` / `vk::DeviceMemory` 为可跨线程传递的不透明句柄，本类型无内部可变性，
// 且所属工作区通过 `&mut self` 串行管理其 GPU 访问与释放。
unsafe impl Send for GpuImage {}

impl GpuImage {
    /// 创建 `OPTIMAL` tiling 的 2D 设备本地图像并绑定显存。
    pub(crate) fn new(
        ctx: Arc<GpuContext>,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_layers: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self> {
        Self::new_with_sharing(
            ctx,
            width,
            height,
            mip_levels,
            array_layers,
            format,
            usage,
            None,
        )
    }

    /// 创建可在多个队列族间并发访问的 2D 设备本地图像（如 Compute + AsyncTransfer）。
    ///
    /// 队列共享策略：
    /// - 当 `queue_families` 包含 2 个及以上队列族时启用 `SharingMode::CONCURRENT`，允许传输队列
    ///   与计算队列交错访问图像而无需显式插入队列族所有权转移（QFOT）屏障；
    /// - 当 `queue_families` 为 `None` 或只有一个队列族时退化为 `SharingMode::EXCLUSIVE`，
    ///   让驱动保留更激进的显存压缩优化。
    ///
    /// 显存优先选用 `DEVICE_LOCAL`，若设备无纯设备本地类型则回退为任意兼容内存类型；
    /// 中途任一步失败均会显式销毁已创建句柄，防止泄漏。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_sharing(
        ctx: Arc<GpuContext>,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_layers: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        queue_families: Option<&[u32]>,
    ) -> Result<Self> {
        // 新图像以 `UNDEFINED` 初始布局创建，后续首次使用前须经图像内存屏障转换到目标布局。
        let mut info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        info = match queue_families {
            Some(families) if families.len() > 1 => info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families),
            _ => info.sharing_mode(vk::SharingMode::EXCLUSIVE),
        };
        // SAFETY: `ctx.device` 有效，`info` 引用的 `queue_families` 切片在调用期间存活。
        let image = unsafe { ctx.device.create_image(&info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateImage({width}x{height}): {e:?}")))?;
        let req = unsafe { ctx.device.get_image_memory_requirements(image) };
        let memory_index = ctx
            .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| {
                ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty())
            })
            .ok_or_else(|| {
                unsafe { ctx.device.destroy_image(image, None) };
                Error::Gpu("no Vulkan memory type for device image".into())
            })?;
        // 按驱动上报的 `req.size` 分配显存以满足 2D tiling 块对齐和 mip 尾端填充要求。
        let memory = match unsafe {
            ctx.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(memory_index),
                None,
            )
        } {
            Ok(memory) => memory,
            Err(e) => {
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(Error::Gpu(format!(
                    "vkAllocateMemory(image {width}x{height}): {e:?}"
                )));
            }
        };
        // SAFETY: `memory` 大小和类型匹配 `req`，偏移 0 满足 `req.alignment`。
        if let Err(e) = unsafe { ctx.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_image(image, None);
            }
            return Err(Error::Gpu(format!("vkBindImageMemory: {e:?}")));
        }

        Ok(Self {
            ctx,
            image,
            memory,
            width,
            height,
            mip_levels,
            array_layers,
            format,
        })
    }

    /// 为本图像创建恒等通道映射（`IDENTITY`）的指定子资源 [`GpuImageView`]。
    ///
    /// 返回的视图不延长底层 [`GpuImage`] 的生命周期；调用方不得在底层图像销毁后
    /// 将该视图继续绑定到新的命令缓冲中。
    pub(crate) fn create_view(
        &self,
        view_type: vk::ImageViewType,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
    ) -> Result<GpuImageView> {
        self.create_swizzled_view(
            view_type,
            base_mip_level,
            level_count,
            base_array_layer,
            layer_count,
            vk::ComponentSwizzle::IDENTITY,
        )
    }

    /// 为本图像创建自定义 R 通道 swizzle 的 [`GpuImageView`]。
    ///
    /// 主要用于 NV12 的 `R8G8_UNORM` UV 交错平面：分别创建 `r_swizzle = R`（Cb）与
    /// `r_swizzle = G`（Cr）两个视图，使统一的 DWT 着色器始终采样 `.r` 分量而无需着色器分支。
    pub(crate) fn create_swizzled_view(
        &self,
        view_type: vk::ImageViewType,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
        r_swizzle: vk::ComponentSwizzle,
    ) -> Result<GpuImageView> {
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(base_mip_level)
            .level_count(level_count)
            .base_array_layer(base_array_layer)
            .layer_count(layer_count);
        let components = vk::ComponentMapping {
            r: r_swizzle,
            g: vk::ComponentSwizzle::IDENTITY,
            b: vk::ComponentSwizzle::IDENTITY,
            a: vk::ComponentSwizzle::IDENTITY,
        };
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(view_type)
            .format(self.format)
            .components(components)
            .subresource_range(range);
        // SAFETY: `self.image` 有效且与 `self.ctx.device` 归属同一逻辑设备。
        let view = unsafe { self.ctx.device.create_image_view(&info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateImageView: {e:?}")))?;
        Ok(GpuImageView {
            ctx: self.ctx.clone(),
            view,
        })
    }

    /// 返回覆盖本图像全部 mip 级与全部数组层的 `COLOR` 子资源范围（用于全图布局转换与丢弃屏障）。
    pub(crate) fn full_range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(0)
            .level_count(self.mip_levels)
            .base_array_layer(0)
            .layer_count(self.array_layers)
    }
}

impl Drop for GpuImage {
    /// 先销毁图像句柄再释放底层显存，最后由结构体字段自然释放 `Arc<GpuContext>`。
    ///
    /// 调用方所属工作区在释放前已通过 `Workspace::drop` 的 `wait_idle()` 排空在途提交。
    fn drop(&mut self) {
        // SAFETY: 无在途 GPU 命令引用该图像与显存，且 `self.ctx.device` 仍然存活。
        unsafe {
            self.ctx.device.destroy_image(self.image, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

/// `vk::ImageView` 的 RAII 包装。
///
/// 持有 `Arc<GpuContext>` 以保证析构时逻辑设备仍然有效，但不拥有底层 [`GpuImage`]。
pub(crate) struct GpuImageView {
    /// 保持共享逻辑设备存活至视图销毁完成。
    ctx: Arc<GpuContext>,
    /// Vulkan 图像视图句柄。
    pub(crate) view: vk::ImageView,
}

// SAFETY: `vk::ImageView` 句柄可跨线程转移所有权，本类型无内部可变性。
unsafe impl Send for GpuImageView {}

impl Drop for GpuImageView {
    /// 销毁图像视图句柄；调用方工作区在释放前已等待设备空闲。
    fn drop(&mut self) {
        // SAFETY: `self.view` 由 `self.ctx.device` 创建，且此时不再被在途命令缓冲或描述符集使用。
        unsafe {
            self.ctx.device.destroy_image_view(self.view, None);
        }
    }
}

/// 三分量 × 5 级 × 4 子带的完整小波金字塔 2D 数组纹理与视图集合。
///
/// 数组层编号规则固定为 `layer = 4 * component + band`：
/// - `component`：`0 = Y`、`1 = Cb`、`2 = Cr`；
/// - `band`：`0 = LL`、`1 = HL`、`2 = LH`、`3 = HH`。
///
/// mip 0 的分辨率为 `(aligned_width / 2, aligned_height / 2)`（对应首级 2D DWT 的 2×2 下采样输出），
/// 之后每升高一级宽高各右移 1 位。
pub(crate) struct WaveletPyramid {
    /// 实际生效的小波精度档位（经 `GpuContext::effective_precision` 解析）。
    pub(crate) precision: Precision,
    /// `Fp16`：5 级 `R16_SFLOAT`；`Mixed`：前 2 级（`level 0..1`）`R16_SFLOAT`；`Fp32`：5 级 `R32_SFLOAT`。
    pub(crate) high_res: GpuImage,
    /// 仅 `Mixed` 模式分配：后 3 级（`level 2..4`）`R32_SFLOAT`，避免低频大系数在 FP16 下饱和或丢精度。
    pub(crate) low_res: Option<GpuImage>,
    /// `layer_views[component][level]`：`TYPE_2D_ARRAY`（4 layers：LL/HL/LH/HH），供 DWT 写入与 iDWT 采样。
    pub(crate) layer_views: [[GpuImageView; DECOMPOSITION_LEVELS]; 3],
    /// `ll_views[component][level]`：`TYPE_2D`（单层 LL），供下一级前向 DWT 采样与上一级逆 DWT 原地写回。
    pub(crate) ll_views: [[GpuImageView; DECOMPOSITION_LEVELS]; 3],
    /// `band_views[component][level][band]`：`TYPE_2D`（单子带，供 quant 采样与 dequant 写入）。
    pub(crate) band_views: [[[GpuImageView; 4]; DECOMPOSITION_LEVELS]; 3],
}

impl WaveletPyramid {
    /// 按几何与精度档位分配 5 级 × 12 层金字塔及全部视图。
    pub(crate) fn new(
        ctx: Arc<GpuContext>,
        geometry: &Geometry,
        precision: Precision,
    ) -> Result<Self> {
        let base_w = geometry.aligned_width / 2;
        let base_h = geometry.aligned_height / 2;
        let usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let high_format = match precision {
            Precision::Fp32 => vk::Format::R32_SFLOAT,
            Precision::Mixed | Precision::Fp16 => vk::Format::R16_SFLOAT,
        };
        let high_levels = if precision == Precision::Mixed {
            WAVELET_FP16_LEVELS as u32
        } else {
            DECOMPOSITION_LEVELS as u32
        };
        let high_res = GpuImage::new(
            ctx.clone(),
            base_w,
            base_h,
            high_levels,
            12,
            high_format,
            usage,
        )?;
        let low_res = if precision == Precision::Mixed {
            Some(GpuImage::new(
                ctx,
                base_w >> WAVELET_FP16_LEVELS,
                base_h >> WAVELET_FP16_LEVELS,
                (DECOMPOSITION_LEVELS - WAVELET_FP16_LEVELS) as u32,
                12,
                vk::Format::R32_SFLOAT,
                usage,
            )?)
        } else {
            None
        };

        let mut layer_views: Vec<[GpuImageView; DECOMPOSITION_LEVELS]> = Vec::with_capacity(3);
        let mut ll_views: Vec<[GpuImageView; DECOMPOSITION_LEVELS]> = Vec::with_capacity(3);
        let mut band_views: Vec<[[GpuImageView; 4]; DECOMPOSITION_LEVELS]> = Vec::with_capacity(3);

        for component in 0..3u32 {
            let base_layer = 4 * component;
            let mut comp_layers = Vec::with_capacity(DECOMPOSITION_LEVELS);
            let mut comp_lls = Vec::with_capacity(DECOMPOSITION_LEVELS);
            let mut comp_bands = Vec::with_capacity(DECOMPOSITION_LEVELS);
            for level in 0..DECOMPOSITION_LEVELS {
                let (img, mip_level) =
                    if precision == Precision::Mixed && level >= WAVELET_FP16_LEVELS {
                        (
                            low_res.as_ref().expect("mixed low_res"),
                            (level - WAVELET_FP16_LEVELS) as u32,
                        )
                    } else {
                        (&high_res, level as u32)
                    };
                comp_layers.push(img.create_view(
                    vk::ImageViewType::TYPE_2D_ARRAY,
                    mip_level,
                    1,
                    base_layer,
                    4,
                )?);
                comp_lls.push(img.create_view(
                    vk::ImageViewType::TYPE_2D,
                    mip_level,
                    1,
                    base_layer,
                    1,
                )?);
                let mut lvl_bands = Vec::with_capacity(4);
                for band in 0..4u32 {
                    lvl_bands.push(img.create_view(
                        vk::ImageViewType::TYPE_2D,
                        mip_level,
                        1,
                        base_layer + band,
                        1,
                    )?);
                }
                comp_bands.push(lvl_bands.try_into().ok().expect("4 band views"));
            }
            layer_views.push(comp_layers.try_into().ok().expect("5 layer views"));
            ll_views.push(comp_lls.try_into().ok().expect("5 ll views"));
            band_views.push(comp_bands.try_into().ok().expect("5 level band views"));
        }

        Ok(Self {
            precision,
            high_res,
            low_res,
            layer_views: layer_views.try_into().ok().expect("3 components"),
            ll_views: ll_views.try_into().ok().expect("3 components"),
            band_views: band_views.try_into().ok().expect("3 components"),
        })
    }

    /// 一次性把金字塔包含的全部图像转入 `GENERAL` 布局。
    pub(crate) fn transition_to_general_once(&self, ws: &mut Workspace) -> Result<()> {
        ws.transition_image_to_general_once(self.high_res.image, self.high_res.full_range())?;
        if let Some(low) = self.low_res.as_ref() {
            ws.transition_image_to_general_once(low.image, low.full_range())?;
        }
        Ok(())
    }

    /// 返回指定分解层级在当前精度档位下是否存为 `R16_SFLOAT`（`false` 表示 `R32_SFLOAT`）。
    #[inline]
    pub(crate) fn level_is_f16(&self, level: usize) -> bool {
        self.precision == Precision::Fp16
            || (self.precision == Precision::Mixed && level < WAVELET_FP16_LEVELS)
    }

    /// 构造保留上一帧内容的 `GENERAL → GENERAL` 跨帧内存屏障（用于 TDC 参考金字塔与解码端原地累加）。
    pub(crate) fn preserve_barriers(&self) -> (usize, [vk::ImageMemoryBarrier<'static>; 2]) {
        let make = |img: &GpuImage| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(img.image)
                .subresource_range(img.full_range())
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
        };
        let b0 = make(&self.high_res);
        if let Some(low) = self.low_res.as_ref() {
            (2, [b0, make(low)])
        } else {
            (1, [b0, vk::ImageMemoryBarrier::default()])
        }
    }

    /// 构造每帧复写金字塔前的 `UNDEFINED → GENERAL` 丢弃屏障（返回有效条目数 `1` 或 `2` 与固定数组）。
    ///
    /// 设计意图：每帧会全量重写金字塔系数，将 `old_layout` 设为 `UNDEFINED` 可告知驱动
    /// 无需保留上一帧的像素内容与显存压缩元数据，降低带宽开销；同时保留
    /// `SHADER_READ | SHADER_WRITE → SHADER_WRITE` 访问掩码，确保与上一帧读写有序隔离。
    pub(crate) fn discard_barriers(&self) -> (usize, [vk::ImageMemoryBarrier<'static>; 2]) {
        let make = |img: &GpuImage| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(img.image)
                .subresource_range(img.full_range())
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
        };
        let b0 = make(&self.high_res);
        if let Some(low) = self.low_res.as_ref() {
            (2, [b0, make(low)])
        } else {
            (1, [b0, vk::ImageMemoryBarrier::default()])
        }
    }

    /// 调试/校验：按旧线性金字塔布局（每级 4 个子带连续存放）回读指定分量（FP16 层自动转 `f32`）。
    ///
    /// 仅从 `comp.first_level` 开始回读（4:2:0 色度分量跳过 `level 0`），并按 `Mixed` 拆分
    /// 分别拷贝 `high_res` 与 `low_res` 到临时 host-visible staging 缓冲后再合并为连续 `Vec<f32>`。
    pub(crate) fn debug_read_component(
        &self,
        ws: &Workspace,
        comp: &ComponentGeometry,
    ) -> Result<Vec<f32>> {
        let high_is_f16 = self.high_res.format == vk::Format::R16_SFLOAT;
        let high_elem_bytes: usize = if high_is_f16 { 2 } else { 4 };

        let mut total_elems = 0usize;
        let mut high_regions = Vec::new();
        let mut low_regions = Vec::new();
        let mut high_bytes = 0usize;
        let mut low_bytes = 0usize;
        // 元组字段：`(dst_start, count, in_low, byte_off)`——记录每级在输出 `Vec<f32>` 的起始元素索引、
        // 元素总数、是否位于 `low_res` 图像以及对应 staging 缓冲内的字节起点。
        let mut level_spans: Vec<(usize, usize, bool, usize)> = Vec::new();

        for level in comp.first_level..DECOMPOSITION_LEVELS {
            let bw = (self.high_res.width >> level) as usize;
            let bh = (self.high_res.height >> level) as usize;
            let area = bw * bh;
            let level_elems = 4 * area;
            let in_low = self.precision == Precision::Mixed && level >= WAVELET_FP16_LEVELS;
            if in_low {
                let mip = (level - WAVELET_FP16_LEVELS) as u32;
                let base_offset = low_bytes;
                for band in 0..4usize {
                    let offset_bytes = (base_offset + band * area * 4) as u64;
                    low_regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(offset_bytes)
                            .buffer_row_length(0)
                            .buffer_image_height(0)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: mip,
                                base_array_layer: (4 * comp.component + band) as u32,
                                layer_count: 1,
                            })
                            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                            .image_extent(vk::Extent3D {
                                width: bw as u32,
                                height: bh as u32,
                                depth: 1,
                            }),
                    );
                }
                level_spans.push((total_elems, level_elems, true, base_offset));
                low_bytes += level_elems * 4;
            } else {
                let mip = level as u32;
                let base_offset = high_bytes;
                for band in 0..4usize {
                    let offset_bytes = (base_offset + band * area * high_elem_bytes) as u64;
                    high_regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(offset_bytes)
                            .buffer_row_length(0)
                            .buffer_image_height(0)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: mip,
                                base_array_layer: (4 * comp.component + band) as u32,
                                layer_count: 1,
                            })
                            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                            .image_extent(vk::Extent3D {
                                width: bw as u32,
                                height: bh as u32,
                                depth: 1,
                            }),
                    );
                }
                level_spans.push((total_elems, level_elems, false, base_offset));
                high_bytes += level_elems * high_elem_bytes;
            }
            total_elems += level_elems;
        }

        let high_staging = if !high_regions.is_empty() {
            let buf = GpuBuffer::new(
                ws.ctx.clone(),
                high_bytes as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;
            ws.copy_image_to_buffer_once(
                self.high_res.image,
                vk::ImageLayout::GENERAL,
                buf.buffer,
                &high_regions,
            )?;
            Some(buf)
        } else {
            None
        };

        let low_staging = if !low_regions.is_empty() {
            let low = self.low_res.as_ref().expect("mixed low_res");
            let buf = GpuBuffer::new(
                ws.ctx.clone(),
                low_bytes as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;
            ws.copy_image_to_buffer_once(
                low.image,
                vk::ImageLayout::GENERAL,
                buf.buffer,
                &low_regions,
            )?;
            Some(buf)
        } else {
            None
        };

        let mut out = vec![0.0f32; total_elems];
        for (dst_start, count, in_low, byte_off) in level_spans {
            if in_low {
                let src = low_staging.as_ref().unwrap().cast_slice::<f32>();
                let start = byte_off / 4;
                out[dst_start..dst_start + count].copy_from_slice(&src[start..start + count]);
            } else if high_is_f16 {
                let src = high_staging.as_ref().unwrap().cast_slice::<u16>();
                let start = byte_off / 2;
                for (dst, &bits) in out[dst_start..dst_start + count]
                    .iter_mut()
                    .zip(&src[start..start + count])
                {
                    *dst = f16_bits_to_f32(bits);
                }
            } else {
                let src = high_staging.as_ref().unwrap().cast_slice::<f32>();
                let start = byte_off / 4;
                out[dst_start..dst_start + count].copy_from_slice(&src[start..start + count]);
            }
        }
        Ok(out)
    }
}

/// IEEE-754 binary16（FP16）位模式转 `f32`（用于调试回读 `R16_SFLOAT` 金字塔层）。
///
/// 完整处理 ±0、次正规数（指数 0 且尾数非零时左移规格化）、±Inf/NaN（指数 `0x1f`）以及正规数（偏置差 `127 - 15`）。
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}
