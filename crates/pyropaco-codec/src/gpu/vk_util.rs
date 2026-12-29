//! PyroPaCo Vulkan 共享基础设施：RAII 缓冲/图像/金字塔、着色器管线构建、采样器与安全队列提交。
//!
//! 直接复用 `uulan_pyrowave::gpu::GpuContext` 的逻辑设备、物理设备与队列提交锁（`queue_submit_compute`），
//! 与 `uulan-pyrowave` 共存共享同一块 GPU 而无队列竞争。

use std::ffi::CStr;
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use bytemuck::Pod;
use uulan_pyrowave::error::{Error, Result};
use uulan_pyrowave::geometry::{Geometry, DECOMPOSITION_LEVELS};
use uulan_pyrowave::gpu::{GpuContext, GpuSyncOp};
use uulan_pyrowave::Precision;

use crate::entropy::{HT_CODES, HT_DEC_U32};

/// `Precision::Mixed` 模式下存为 `R16_SFLOAT` 的高分辨率层数（level 0..1）。
pub(crate) const WAVELET_FP16_LEVELS: usize = 2;

// ---------------------------------------------------------------------------
// 内嵌预编译 SPIR-V 字节码
// ---------------------------------------------------------------------------

pub(crate) const SPV_HT_QUANT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ht_quant.spv"));
pub(crate) const SPV_HT_PACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ht_pack.spv"));
pub(crate) const SPV_HT_DEQUANT_R16F: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ht_dequant_r16f.spv"));
pub(crate) const SPV_HT_DEQUANT_R32F: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ht_dequant_r32f.spv"));
pub(crate) const SPV_HT_UPDATE_REF_R16F: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ht_update_ref_r16f.spv"));
pub(crate) const SPV_HT_UPDATE_REF_R32F: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ht_update_ref_r32f.spv"));

pub(crate) const SPV_DWT_FP16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dwt_fp16.spv"));
pub(crate) const SPV_DWT_MIXED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dwt_mixed.spv"));
pub(crate) const SPV_DWT_FP32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dwt_fp32.spv"));

pub(crate) const SPV_IDWT_FP16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/idwt_fp16.spv"));
pub(crate) const SPV_IDWT_MIXED: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/idwt_mixed.spv"));
pub(crate) const SPV_IDWT_FP32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/idwt_fp32.spv"));

pub(crate) const SPV_RDO_ANALYZE: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/rdo_analyze.spv"));
pub(crate) const SPV_RDO_FINALIZE: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/rdo_finalize.spv"));
pub(crate) const SPV_RDO_RESOLVE: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/rdo_resolve.spv"));
pub(crate) const SPV_NV12_UV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nv12_uv.spv"));
pub(crate) const SPV_YCBCR_TO_RGBA: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ycbcr_to_rgba.spv"));

pub(crate) fn dwt_spv(precision: Precision) -> &'static [u8] {
    match precision {
        Precision::Fp16 => SPV_DWT_FP16,
        Precision::Mixed => SPV_DWT_MIXED,
        Precision::Fp32 => SPV_DWT_FP32,
    }
}

pub(crate) fn idwt_spv(precision: Precision) -> &'static [u8] {
    match precision {
        Precision::Fp16 => SPV_IDWT_FP16,
        Precision::Mixed => SPV_IDWT_MIXED,
        Precision::Fp32 => SPV_IDWT_FP32,
    }
}

// ---------------------------------------------------------------------------
// 内存类型查找与 RAII 缓冲
// ---------------------------------------------------------------------------

pub(crate) fn find_memory_type(
    ctx: &GpuContext,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let props =
        unsafe { ctx.instance().get_physical_device_memory_properties(ctx.physical_device()) };
    (0..props.memory_type_count).find(|&i| {
        (type_bits & (1 << i)) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(flags)
    })
}

/// 查询设备的子组宽度控制能力与所需子组操作支持（严格校验，不掩盖非法的 subgroup size）。
#[derive(Clone, Copy, Debug)]
pub(crate) struct SubgroupCaps {
    pub(crate) default_size: u32,
    pub(crate) size_16: bool,
    pub(crate) size_32: bool,
    pub(crate) supported_stages: vk::ShaderStageFlags,
    pub(crate) supported_operations: vk::SubgroupFeatureFlags,
}

impl SubgroupCaps {
    /// 校验设备是否满足 HT-PyroPaCo v2 着色器对 subgroup size ∈ {16, 32, 64} 与子组指令的全部要求。
    pub(crate) fn validate_for_paco(&self) -> Result<()> {
        if !self.supported_stages.contains(vk::ShaderStageFlags::COMPUTE) {
            return Err(Error::Gpu(
                "Vulkan compute stage does not support subgroup operations".into(),
            ));
        }
        let req_ops = vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::ARITHMETIC
            | vk::SubgroupFeatureFlags::VOTE
            | vk::SubgroupFeatureFlags::BALLOT
            | vk::SubgroupFeatureFlags::SHUFFLE
            | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
            | vk::SubgroupFeatureFlags::CLUSTERED;
        if !self.supported_operations.contains(req_ops) {
            return Err(Error::Gpu(format!(
                "Vulkan device missing required subgroup operations: have {:?}, need {:?}",
                self.supported_operations, req_ops
            )));
        }
        let has_valid_size = self.size_16
            || self.size_32
            || matches!(self.default_size, 16 | 32 | 64);
        if !has_valid_size {
            return Err(Error::Gpu(format!(
                "unsupported Vulkan subgroup size {} (HT-PyroPaCo requires 16, 32, or 64)",
                self.default_size
            )));
        }
        Ok(())
    }
}

pub(crate) fn query_subgroup_caps(ctx: &GpuContext) -> SubgroupCaps {
    let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
    let mut ssc_props = vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut sg)
        .push_next(&mut ssc_props);
    let mut ssc_feat = vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default();
    let mut feat2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut ssc_feat);
    unsafe {
        ctx.instance()
            .get_physical_device_properties2(ctx.physical_device(), &mut props2);
        ctx.instance()
            .get_physical_device_features2(ctx.physical_device(), &mut feat2);
    }
    let has_ssc = ssc_feat.subgroup_size_control == vk::TRUE
        && ssc_props
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE);
    SubgroupCaps {
        default_size: sg.subgroup_size,
        size_16: has_ssc && ssc_props.min_subgroup_size <= 16 && ssc_props.max_subgroup_size >= 16,
        size_32: has_ssc && ssc_props.min_subgroup_size <= 32 && ssc_props.max_subgroup_size >= 32,
        supported_stages: sg.supported_stages,
        supported_operations: sg.supported_operations,
    }
}

/// RAII Vulkan 缓冲（支持设备本地与永久映射的宿主可见 staging，优先 `HOST_CACHED` 并自动处理非 coherent 刷新）。
pub(crate) struct VkBuf {
    ctx: Arc<GpuContext>,
    pub(crate) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub(crate) size: vk::DeviceSize,
    mapped: *mut u8,
    coherent: bool,
}

unsafe impl Send for VkBuf {}

impl VkBuf {
    pub(crate) fn new(
        ctx: Arc<GpuContext>,
        size: u64,
        usage: vk::BufferUsageFlags,
        host_visible: bool,
    ) -> Result<Self> {
        let size = size.max(16) as vk::DeviceSize;
        let device = ctx.device();
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&buf_info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateBuffer({size}): {e:?}")))?;
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };

        let (mem_type, coherent) = if host_visible {
            // 与 v1 `buffer.rs` 对齐：优先 HOST_VISIBLE | HOST_COHERENT | HOST_CACHED，
            // 避免大块回读落入 Write-Combined 非缓存内存导致 10x 性能暴跌。
            let cached = find_memory_type(
                &ctx,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
            );
            let coherent_only = find_memory_type(
                &ctx,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            );
            match (cached, coherent_only) {
                (Some(idx), _) => (idx, true),
                (None, Some(idx)) => (idx, true),
                (None, None) => {
                    let idx = find_memory_type(
                        &ctx,
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE,
                    )
                    .ok_or_else(|| {
                        unsafe { device.destroy_buffer(buffer, None) };
                        Error::Gpu("no host-visible Vulkan memory type for buffer".into())
                    })?;
                    (idx, false)
                }
            }
        } else {
            let idx = find_memory_type(
                &ctx,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|| {
                find_memory_type(&ctx, req.memory_type_bits, vk::MemoryPropertyFlags::empty())
            })
            .ok_or_else(|| {
                unsafe { device.destroy_buffer(buffer, None) };
                Error::Gpu("no suitable Vulkan memory type for device buffer".into())
            })?;
            (idx, true)
        };

        let memory = match unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(Error::Gpu(format!("vkAllocateMemory({size}): {e:?}")));
            }
        };

        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                device.free_memory(memory, None);
                device.destroy_buffer(buffer, None);
            }
            return Err(Error::Gpu(format!("vkBindBufferMemory: {e:?}")));
        }

        let mapped = if host_visible {
            match unsafe { device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) } {
                Ok(ptr) => ptr as *mut u8,
                Err(e) => {
                    unsafe {
                        device.free_memory(memory, None);
                        device.destroy_buffer(buffer, None);
                    }
                    return Err(Error::Gpu(format!("vkMapMemory: {e:?}")));
                }
            }
        } else {
            std::ptr::null_mut()
        };

        Ok(Self {
            ctx,
            buffer,
            memory,
            size,
            mapped,
            coherent,
        })
    }

    #[inline]
    fn flush(&self) {
        if !self.coherent && !self.mapped.is_null() {
            let range = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe {
                let _ = self.ctx.device().flush_mapped_memory_ranges(&range);
            }
        }
    }

    #[inline]
    fn invalidate(&self) {
        if !self.coherent && !self.mapped.is_null() {
            let range = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe {
                let _ = self.ctx.device().invalidate_mapped_memory_ranges(&range);
            }
        }
    }

    #[inline]
    pub(crate) fn flush_all(&self) {
        self.flush();
    }

    #[inline]
    pub(crate) fn write_slice<T: Pod>(&self, byte_offset: usize, data: &[T]) {
        assert!(!self.mapped.is_null());
        let bytes = bytemuck::cast_slice(data);
        assert!(byte_offset + bytes.len() <= self.size as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped.add(byte_offset), bytes.len());
        }
        self.flush();
    }

    #[inline]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        assert!(!self.mapped.is_null());
        self.invalidate();
        unsafe { std::slice::from_raw_parts(self.mapped, self.size as usize) }
    }

    #[inline]
    pub(crate) fn as_bytes_mut(&mut self) -> &mut [u8] {
        assert!(!self.mapped.is_null());
        unsafe { std::slice::from_raw_parts_mut(self.mapped, self.size as usize) }
    }

    #[inline]
    pub(crate) fn cast_slice<T: Pod>(&self) -> &[T] {
        bytemuck::cast_slice(self.as_bytes())
    }
}

impl Drop for VkBuf {
    fn drop(&mut self) {
        let device = self.ctx.device();
        unsafe {
            if !self.mapped.is_null() {
                device.unmap_memory(self.memory);
            }
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

// ---------------------------------------------------------------------------
// RAII 2D Tiled 图像与小波金字塔
// ---------------------------------------------------------------------------

pub(crate) struct VkImage {
    ctx: Arc<GpuContext>,
    pub(crate) image: vk::Image,
    memory: vk::DeviceMemory,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) mip_levels: u32,
    pub(crate) array_layers: u32,
    pub(crate) format: vk::Format,
}

unsafe impl Send for VkImage {}

impl VkImage {
    pub(crate) fn new(
        ctx: Arc<GpuContext>,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_layers: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self> {
        let device = ctx.device();
        let info = vk::ImageCreateInfo::default()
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
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.create_image(&info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateImage({width}x{height}): {e:?}")))?;
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mem_idx = find_memory_type(
            &ctx,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|| find_memory_type(&ctx, req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
        .ok_or_else(|| {
            unsafe { device.destroy_image(image, None) };
            Error::Gpu("no Vulkan memory type for image".into())
        })?;
        let memory = match unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_idx),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_image(image, None) };
                return Err(Error::Gpu(format!("vkAllocateMemory(image): {e:?}")));
            }
        };
        if let Err(e) = unsafe { device.bind_image_memory(image, memory, 0) } {
            unsafe {
                device.free_memory(memory, None);
                device.destroy_image(image, None);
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

    pub(crate) fn create_view(
        &self,
        view_type: vk::ImageViewType,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
    ) -> Result<VkImageView> {
        self.create_swizzled_view(
            view_type,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            vk::ComponentSwizzle::IDENTITY,
        )
    }

    pub(crate) fn create_swizzled_view(
        &self,
        view_type: vk::ImageViewType,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        r_swizzle: vk::ComponentSwizzle,
    ) -> Result<VkImageView> {
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(view_type)
            .format(self.format)
            .components(vk::ComponentMapping {
                r: r_swizzle,
                g: vk::ComponentSwizzle::IDENTITY,
                b: vk::ComponentSwizzle::IDENTITY,
                a: vk::ComponentSwizzle::IDENTITY,
            })
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: base_mip,
                level_count: mip_count,
                base_array_layer: base_layer,
                layer_count,
            });
        let view = unsafe { self.ctx.device().create_image_view(&info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateImageView: {e:?}")))?;
        Ok(VkImageView {
            ctx: self.ctx.clone(),
            view,
        })
    }

    pub(crate) fn full_range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: self.mip_levels,
            base_array_layer: 0,
            layer_count: self.array_layers,
        }
    }
}

impl Drop for VkImage {
    fn drop(&mut self) {
        let device = self.ctx.device();
        unsafe {
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

pub(crate) struct VkImageView {
    ctx: Arc<GpuContext>,
    pub(crate) view: vk::ImageView,
}

unsafe impl Send for VkImageView {}

impl Drop for VkImageView {
    fn drop(&mut self) {
        unsafe { self.ctx.device().destroy_image_view(self.view, None) };
    }
}

/// 5 级 × 12 层 2D Tiled 小波金字塔（对齐 `Precision::Fp16 / Mixed / Fp32`）。
pub(crate) struct WaveletPyramid {
    pub(crate) precision: Precision,
    pub(crate) high_res: VkImage,
    pub(crate) low_res: Option<VkImage>,
    pub(crate) layer_views: [[VkImageView; DECOMPOSITION_LEVELS]; 3],
    pub(crate) ll_views: [[VkImageView; DECOMPOSITION_LEVELS]; 3],
    pub(crate) band_views: [[[VkImageView; 4]; DECOMPOSITION_LEVELS]; 3],
}

impl WaveletPyramid {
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
        let high_res = VkImage::new(
            ctx.clone(),
            base_w,
            base_h,
            high_levels,
            12,
            high_format,
            usage,
        )?;
        let low_res = if precision == Precision::Mixed {
            Some(VkImage::new(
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

        let mut layer_views = Vec::with_capacity(3);
        let mut ll_views = Vec::with_capacity(3);
        let mut band_views = Vec::with_capacity(3);
        for c in 0..3u32 {
            let base_layer = 4 * c;
            let mut cl = Vec::with_capacity(DECOMPOSITION_LEVELS);
            let mut cll = Vec::with_capacity(DECOMPOSITION_LEVELS);
            let mut cb = Vec::with_capacity(DECOMPOSITION_LEVELS);
            for level in 0..DECOMPOSITION_LEVELS {
                let (img, mip) = if precision == Precision::Mixed && level >= WAVELET_FP16_LEVELS {
                    (
                        low_res.as_ref().expect("mixed low_res"),
                        (level - WAVELET_FP16_LEVELS) as u32,
                    )
                } else {
                    (&high_res, level as u32)
                };
                cl.push(img.create_view(
                    vk::ImageViewType::TYPE_2D_ARRAY,
                    mip,
                    1,
                    base_layer,
                    4,
                )?);
                cll.push(img.create_view(vk::ImageViewType::TYPE_2D, mip, 1, base_layer, 1)?);
                let mut lb = Vec::with_capacity(4);
                for band in 0..4u32 {
                    lb.push(img.create_view(
                        vk::ImageViewType::TYPE_2D,
                        mip,
                        1,
                        base_layer + band,
                        1,
                    )?);
                }
                cb.push(lb.try_into().ok().expect("4 bands"));
            }
            layer_views.push(cl.try_into().ok().expect("5 levels"));
            ll_views.push(cll.try_into().ok().expect("5 levels"));
            band_views.push(cb.try_into().ok().expect("5 levels"));
        }

        Ok(Self {
            precision,
            high_res,
            low_res,
            layer_views: layer_views.try_into().ok().expect("3 comps"),
            ll_views: ll_views.try_into().ok().expect("3 comps"),
            band_views: band_views.try_into().ok().expect("3 comps"),
        })
    }

    #[inline]
    pub(crate) fn level_is_f16(&self, level: usize) -> bool {
        self.precision == Precision::Fp16
            || (self.precision == Precision::Mixed && level < WAVELET_FP16_LEVELS)
    }

    pub(crate) fn discard_barriers(&self) -> (usize, [vk::ImageMemoryBarrier<'static>; 2]) {
        let make = |img: &VkImage| {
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

    pub(crate) fn preserve_barriers(&self) -> (usize, [vk::ImageMemoryBarrier<'static>; 2]) {
        let make = |img: &VkImage| {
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
}

// ---------------------------------------------------------------------------
// 采样器、描述符布局、管线创建与一次性辅助提交
// ---------------------------------------------------------------------------

pub(crate) fn create_mirror_sampler(device: &ash::Device) -> Result<vk::Sampler> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::MIRRORED_REPEAT)
        .address_mode_v(vk::SamplerAddressMode::MIRRORED_REPEAT)
        .address_mode_w(vk::SamplerAddressMode::MIRRORED_REPEAT);
    unsafe { device.create_sampler(&info, None) }
        .map_err(|e| Error::Gpu(format!("vkCreateSampler(mirror): {e:?}")))
}

pub(crate) fn create_border_sampler(device: &ash::Device) -> Result<vk::Sampler> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
        .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
    unsafe { device.create_sampler(&info, None) }
        .map_err(|e| Error::Gpu(format!("vkCreateSampler(border): {e:?}")))
}

pub(crate) fn create_set_layout(
    device: &ash::Device,
    types: &[vk::DescriptorType],
) -> Result<vk::DescriptorSetLayout> {
    let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = types
        .iter()
        .enumerate()
        .map(|(i, &ty)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    unsafe { device.create_descriptor_set_layout(&info, None) }
        .map_err(|e| Error::Gpu(format!("vkCreateDescriptorSetLayout: {e:?}")))
}

pub(crate) fn create_pipeline_layout(
    device: &ash::Device,
    ds_layout: vk::DescriptorSetLayout,
    push_bytes: u32,
) -> Result<vk::PipelineLayout> {
    let pc = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_bytes)];
    let mut info =
        vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&ds_layout));
    if push_bytes > 0 {
        info = info.push_constant_ranges(&pc);
    }
    unsafe { device.create_pipeline_layout(&info, None) }
        .map_err(|e| Error::Gpu(format!("vkCreatePipelineLayout: {e:?}")))
}

pub(crate) fn create_compute_pipeline(
    device: &ash::Device,
    spv: &[u8],
    layout: vk::PipelineLayout,
    caps: SubgroupCaps,
    required_subgroup_size: Option<u32>,
    spec_const0: Option<u32>,
) -> Result<vk::Pipeline> {
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .map_err(|e| Error::Gpu(format!("vkCreateShaderModule: {e:?}")))?;

    let entry = CStr::from_bytes_with_nul(b"main\0").unwrap();
    let spec_val = spec_const0.unwrap_or(0);
    let spec_bytes = spec_val.to_ne_bytes();
    let spec_entries = [vk::SpecializationMapEntry::default()
        .constant_id(0)
        .offset(0)
        .size(4)];
    let spec_info = vk::SpecializationInfo::default()
        .map_entries(&spec_entries)
        .data(&spec_bytes);
    let mut sg_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
        .required_subgroup_size(required_subgroup_size.unwrap_or(0));

    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    if spec_const0.is_some() {
        stage = stage.specialization_info(&spec_info);
    }
    if required_subgroup_size.is_some() {
        stage = stage.push_next(&mut sg_info);
    } else if caps.size_16 || caps.size_32 {
        stage = stage.flags(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE);
    }
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let res = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None) };
    unsafe { device.destroy_shader_module(module, None) };
    res.map(|v| v[0])
        .map_err(|(_, e)| Error::Gpu(format!("vkCreateComputePipelines: {e:?}")))
}

/// 在 `ctx` 共享计算队列锁下提交单批命令缓冲（支持二值/Timeline 信号量）。
pub(crate) fn submit_compute(
    ctx: &GpuContext,
    cmds: &[vk::CommandBuffer],
    acquire: Option<&GpuSyncOp>,
    release: Option<&GpuSyncOp>,
    wait_stage: vk::PipelineStageFlags,
    fence: vk::Fence,
) -> Result<()> {
    let mut wait_sems = [vk::Semaphore::null(); 1];
    let wait_stages = [wait_stage; 1];
    let mut wait_vals = [0u64; 1];
    let mut wait_n = 0usize;
    if let Some(op) = acquire {
        if let Some(sp) = op.sync {
            wait_sems[0] = sp.semaphore;
            wait_vals[0] = sp.value;
            wait_n = 1;
        }
    }

    let mut sig_sems = [vk::Semaphore::null(); 1];
    let mut sig_vals = [0u64; 1];
    let mut sig_n = 0usize;
    if let Some(op) = release {
        if let Some(sp) = op.sync {
            sig_sems[0] = sp.semaphore;
            sig_vals[0] = sp.value;
            sig_n = 1;
        }
    }

    let has_timeline =
        (wait_n > 0 && wait_vals[0] != 0) || (sig_n > 0 && sig_vals[0] != 0);
    let mut timeline = vk::TimelineSemaphoreSubmitInfo::default();
    if has_timeline {
        if wait_n > 0 {
            timeline = timeline.wait_semaphore_values(&wait_vals[..wait_n]);
        }
        if sig_n > 0 {
            timeline = timeline.signal_semaphore_values(&sig_vals[..sig_n]);
        }
    }
    let mut submit = vk::SubmitInfo::default().command_buffers(cmds);
    if wait_n > 0 {
        submit = submit
            .wait_semaphores(&wait_sems[..wait_n])
            .wait_dst_stage_mask(&wait_stages[..wait_n]);
    }
    if sig_n > 0 {
        submit = submit.signal_semaphores(&sig_sems[..sig_n]);
    }
    if has_timeline {
        submit = submit.push_next(&mut timeline);
    }
    unsafe { ctx.queue_submit_compute(&[submit], fence) }
}

pub(crate) fn wait_and_reset_fence(ctx: &GpuContext, fence: vk::Fence) -> Result<()> {
    const TIMEOUT_NS: u64 = 5_000_000_000;
    let device = ctx.device();
    unsafe { device.wait_for_fences(&[fence], true, TIMEOUT_NS) }
        .map_err(|e| Error::Gpu(format!("vkWaitForFences: {e:?}")))?;
    unsafe { device.reset_fences(&[fence]) }
        .map_err(|e| Error::Gpu(format!("vkResetFences: {e:?}")))?;
    Ok(())
}

/// 执行一次性辅助命令（用于初始化阶段图像布局转换、缓冲清零与常量表上传）。
pub(crate) fn run_one_shot<F>(ctx: &GpuContext, cmd_pool: vk::CommandPool, f: F) -> Result<()>
where
    F: FnOnce(&ash::Device, vk::CommandBuffer),
{
    let device = ctx.device();
    let cmd = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .map_err(|e| Error::Gpu(format!("alloc one-shot cmd: {e:?}")))?[0];
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
        .map_err(|e| Error::Gpu(format!("create one-shot fence: {e:?}")))?;

    let res = (|| -> Result<()> {
        unsafe {
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| Error::Gpu(format!("begin one-shot cmd: {e:?}")))?;
            f(device, cmd);
            device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Gpu(format!("end one-shot cmd: {e:?}")))?;
        }
        submit_compute(ctx, &[cmd], None, None, vk::PipelineStageFlags::TOP_OF_PIPE, fence)?;
        wait_and_reset_fence(ctx, fence)
    })();

    unsafe {
        device.destroy_fence(fence, None);
        device.free_command_buffers(cmd_pool, &[cmd]);
    }
    res
}

/// 记录外部纹理队列所有权获取与布局转换屏障。
pub(crate) fn record_external_acquire(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    our_family: u32,
    acquire: &GpuSyncOp,
    dst_layout: vk::ImageLayout,
    dst_stage: vk::PipelineStageFlags,
    dst_access: vk::AccessFlags,
) {
    if acquire.images.is_empty() {
        return;
    }
    let barriers: Vec<vk::ImageMemoryBarrier<'_>> = acquire
        .images
        .iter()
        .map(|r| {
            let need_qfot =
                r.queue_family_index != vk::QUEUE_FAMILY_IGNORED && r.queue_family_index != our_family;
            vk::ImageMemoryBarrier::default()
                .old_layout(r.layout)
                .new_layout(dst_layout)
                .src_queue_family_index(if need_qfot {
                    r.queue_family_index
                } else {
                    vk::QUEUE_FAMILY_IGNORED
                })
                .dst_queue_family_index(if need_qfot {
                    our_family
                } else {
                    vk::QUEUE_FAMILY_IGNORED
                })
                .image(r.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: vk::REMAINING_MIP_LEVELS,
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                })
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(dst_access)
        })
        .collect();
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
        );
    }
}

/// 记录外部纹理队列所有权释放与布局转换屏障。
pub(crate) fn record_external_release(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    our_family: u32,
    release: &GpuSyncOp,
    src_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
) {
    if release.images.is_empty() {
        return;
    }
    let barriers: Vec<vk::ImageMemoryBarrier<'_>> = release
        .images
        .iter()
        .map(|r| {
            let need_qfot =
                r.queue_family_index != vk::QUEUE_FAMILY_IGNORED && r.queue_family_index != our_family;
            vk::ImageMemoryBarrier::default()
                .old_layout(src_layout)
                .new_layout(r.layout)
                .src_queue_family_index(if need_qfot {
                    our_family
                } else {
                    vk::QUEUE_FAMILY_IGNORED
                })
                .dst_queue_family_index(if need_qfot {
                    r.queue_family_index
                } else {
                    vk::QUEUE_FAMILY_IGNORED
                })
                .image(r.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: vk::REMAINING_MIP_LEVELS,
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                })
                .src_access_mask(src_access)
                .dst_access_mask(vk::AccessFlags::empty())
        })
        .collect();
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
        );
    }
}

// ---------------------------------------------------------------------------
// 按逻辑设备共享的静态管线、采样器与 6-bit HT-v2 查找表（避免并发重复编译着色器）
// ---------------------------------------------------------------------------

pub(crate) struct PacoShared {
    pub(crate) ctx: Arc<GpuContext>,
    pub(crate) mirror_sampler: vk::Sampler,
    pub(crate) border_sampler: vk::Sampler,
    pub(crate) dwt_dsl: vk::DescriptorSetLayout,
    pub(crate) dwt_pl: vk::PipelineLayout,
    pub(crate) quant_dsl: vk::DescriptorSetLayout,
    pub(crate) quant_pl: vk::PipelineLayout,
    pub(crate) rdo_dsl: vk::DescriptorSetLayout,
    pub(crate) rdo_pl: vk::PipelineLayout,
    pub(crate) pack_dsl: vk::DescriptorSetLayout,
    pub(crate) pack_pl: vk::PipelineLayout,
    pub(crate) deq_dsl: vk::DescriptorSetLayout,
    pub(crate) deq_pl: vk::PipelineLayout,
    pub(crate) nv12_dsl: vk::DescriptorSetLayout,
    pub(crate) nv12_pl: vk::PipelineLayout,
    pub(crate) rgba_dsl: vk::DescriptorSetLayout,
    pub(crate) rgba_pl: vk::PipelineLayout,
    pub(crate) p_dwt_dc: [vk::Pipeline; 3],
    pub(crate) p_dwt: [vk::Pipeline; 3],
    pub(crate) p_idwt: [vk::Pipeline; 3],
    pub(crate) p_idwt_final: [vk::Pipeline; 3],
    pub(crate) p_quant: vk::Pipeline,
    pub(crate) p_rdo_analyze: vk::Pipeline,
    pub(crate) p_rdo_finalize: vk::Pipeline,
    pub(crate) p_rdo_resolve: vk::Pipeline,
    pub(crate) p_pack: vk::Pipeline,
    pub(crate) p_deq_r16f: vk::Pipeline,
    pub(crate) p_deq_r32f: vk::Pipeline,
    pub(crate) p_upd_r16f: vk::Pipeline,
    pub(crate) p_upd_r32f: vk::Pipeline,
    pub(crate) p_nv12_uv: vk::Pipeline,
    pub(crate) p_ycbcr_to_rgba: vk::Pipeline,
    pub(crate) enc_lut: VkBuf,
    pub(crate) dec_lut: VkBuf,
}

unsafe impl Send for PacoShared {}
unsafe impl Sync for PacoShared {}

impl Drop for PacoShared {
    fn drop(&mut self) {
        let device = self.ctx.device();
        unsafe {
            for p in self
                .p_dwt_dc
                .into_iter()
                .chain(self.p_dwt)
                .chain(self.p_idwt)
                .chain(self.p_idwt_final)
                .chain([
                    self.p_quant,
                    self.p_rdo_analyze,
                    self.p_rdo_finalize,
                    self.p_rdo_resolve,
                    self.p_pack,
                    self.p_deq_r16f,
                    self.p_deq_r32f,
                    self.p_upd_r16f,
                    self.p_upd_r32f,
                    self.p_nv12_uv,
                    self.p_ycbcr_to_rgba,
                ])
            {
                if p != vk::Pipeline::null() {
                    device.destroy_pipeline(p, None);
                }
            }
            for pl in [
                self.dwt_pl,
                self.quant_pl,
                self.rdo_pl,
                self.pack_pl,
                self.deq_pl,
                self.nv12_pl,
                self.rgba_pl,
            ] {
                device.destroy_pipeline_layout(pl, None);
            }
            for dsl in [
                self.dwt_dsl,
                self.quant_dsl,
                self.rdo_dsl,
                self.pack_dsl,
                self.deq_dsl,
                self.nv12_dsl,
                self.rgba_dsl,
            ] {
                device.destroy_descriptor_set_layout(dsl, None);
            }
            device.destroy_sampler(self.mirror_sampler, None);
            device.destroy_sampler(self.border_sampler, None);
        }
    }
}

static SHARED_CACHE: Mutex<Vec<(u64, Weak<PacoShared>)>> = Mutex::new(Vec::new());

impl PacoShared {
    pub(crate) fn get_or_init(ctx: Arc<GpuContext>) -> Result<Arc<Self>> {
        use ash::vk::Handle;
        let key = ctx.device().handle().as_raw();
        let mut cache = SHARED_CACHE
            .lock()
            .map_err(|_| Error::Gpu("PacoShared cache lock poisoned".into()))?;
        cache.retain(|(_, w)| w.strong_count() > 0);
        if let Some((_, weak)) = cache.iter().find(|(k, _)| *k == key) {
            if let Some(shared) = weak.upgrade() {
                return Ok(shared);
            }
        }
        let shared = Arc::new(Self::create(ctx)?);
        cache.push((key, Arc::downgrade(&shared)));
        Ok(shared)
    }

    pub(crate) fn dwt_dc(&self, p: Precision) -> vk::Pipeline {
        let h = self.p_dwt_dc[p.as_u8() as usize];
        if h != vk::Pipeline::null() {
            h
        } else {
            self.p_dwt_dc[Precision::Mixed.as_u8() as usize]
        }
    }

    pub(crate) fn dwt(&self, p: Precision) -> vk::Pipeline {
        let h = self.p_dwt[p.as_u8() as usize];
        if h != vk::Pipeline::null() {
            h
        } else {
            self.p_dwt[Precision::Mixed.as_u8() as usize]
        }
    }

    pub(crate) fn idwt(&self, p: Precision) -> vk::Pipeline {
        let h = self.p_idwt[p.as_u8() as usize];
        if h != vk::Pipeline::null() {
            h
        } else {
            self.p_idwt[Precision::Mixed.as_u8() as usize]
        }
    }

    pub(crate) fn idwt_final(&self, p: Precision) -> vk::Pipeline {
        let h = self.p_idwt_final[p.as_u8() as usize];
        if h != vk::Pipeline::null() {
            h
        } else {
            self.p_idwt_final[Precision::Mixed.as_u8() as usize]
        }
    }

    fn create(ctx: Arc<GpuContext>) -> Result<Self> {
        let caps = query_subgroup_caps(&ctx);
        caps.validate_for_paco()?;

        let device = ctx.device();
        let mirror_sampler = create_mirror_sampler(device)?;
        let border_sampler = create_border_sampler(device)?;

        let dwt_dsl = create_set_layout(
            device,
            &[
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::DescriptorType::STORAGE_IMAGE,
            ],
        )?;
        let dwt_pl = create_pipeline_layout(device, dwt_dsl, 32)?;

        let quant_dsl = create_set_layout(
            device,
            &[
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
            ],
        )?;
        let quant_pl = create_pipeline_layout(device, quant_dsl, 64)?;

        let rdo_dsl = create_set_layout(device, &[vk::DescriptorType::STORAGE_BUFFER; 10])?;
        let rdo_pl = create_pipeline_layout(device, rdo_dsl, 16)?;

        let pack_dsl = create_set_layout(device, &[vk::DescriptorType::STORAGE_BUFFER; 13])?;
        let pack_pl = create_pipeline_layout(device, pack_dsl, 0)?;

        let deq_dsl = create_set_layout(
            device,
            &[
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
            ],
        )?;
        let deq_pl = create_pipeline_layout(device, deq_dsl, 24)?;

        let nv12_dsl = create_set_layout(device, &[vk::DescriptorType::STORAGE_IMAGE; 3])?;
        let nv12_pl = create_pipeline_layout(device, nv12_dsl, 0)?;

        let rgba_dsl = create_set_layout(device, &[vk::DescriptorType::STORAGE_IMAGE; 4])?;
        let rgba_pl = create_pipeline_layout(device, rgba_dsl, 0)?;

        let req16 = if caps.size_16 {
            Some(16)
        } else if caps.size_32 {
            Some(32)
        } else {
            None
        };
        let req_fin = if caps.size_32 {
            Some(32)
        } else if caps.size_16 {
            Some(16)
        } else {
            None
        };
        let (req_res, res_wg) = if caps.size_32 {
            (Some(32), 32)
        } else if caps.size_16 {
            (Some(16), 16)
        } else {
            (None, caps.default_size)
        };

        let mut p_dwt_dc = [vk::Pipeline::null(); 3];
        let mut p_dwt = [vk::Pipeline::null(); 3];
        let mut p_idwt = [vk::Pipeline::null(); 3];
        let mut p_idwt_final = [vk::Pipeline::null(); 3];
        for prec in [Precision::Fp16, Precision::Mixed, Precision::Fp32] {
            if prec == Precision::Fp16 && ctx.effective_precision(Precision::Fp16) != Precision::Fp16 {
                continue;
            }
            let i = prec.as_u8() as usize;
            p_dwt_dc[i] = create_compute_pipeline(device, dwt_spv(prec), dwt_pl, caps, None, Some(1))?;
            p_dwt[i] = create_compute_pipeline(device, dwt_spv(prec), dwt_pl, caps, None, Some(0))?;
            p_idwt[i] = create_compute_pipeline(device, idwt_spv(prec), dwt_pl, caps, None, Some(0))?;
            p_idwt_final[i] =
                create_compute_pipeline(device, idwt_spv(prec), dwt_pl, caps, None, Some(1))?;
        }

        let p_quant = create_compute_pipeline(device, SPV_HT_QUANT, quant_pl, caps, None, None)?;
        let p_rdo_analyze =
            create_compute_pipeline(device, SPV_RDO_ANALYZE, rdo_pl, caps, req16, None)?;
        let p_rdo_finalize =
            create_compute_pipeline(device, SPV_RDO_FINALIZE, rdo_pl, caps, req_fin, None)?;
        let p_rdo_resolve = create_compute_pipeline(
            device,
            SPV_RDO_RESOLVE,
            rdo_pl,
            caps,
            req_res,
            Some(res_wg),
        )?;
        let p_pack = create_compute_pipeline(device, SPV_HT_PACK, pack_pl, caps, req16, None)?;
        let p_deq_r16f =
            create_compute_pipeline(device, SPV_HT_DEQUANT_R16F, deq_pl, caps, req16, None)?;
        let p_deq_r32f =
            create_compute_pipeline(device, SPV_HT_DEQUANT_R32F, deq_pl, caps, req16, None)?;
        let p_upd_r16f =
            create_compute_pipeline(device, SPV_HT_UPDATE_REF_R16F, deq_pl, caps, req16, None)?;
        let p_upd_r32f =
            create_compute_pipeline(device, SPV_HT_UPDATE_REF_R32F, deq_pl, caps, req16, None)?;
        let p_nv12_uv = create_compute_pipeline(device, SPV_NV12_UV, nv12_pl, caps, None, None)?;
        let p_ycbcr_to_rgba =
            create_compute_pipeline(device, SPV_YCBCR_TO_RGBA, rgba_pl, caps, None, None)?;

        let ssbo_dst = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let enc_lut_stg = VkBuf::new(
            ctx.clone(),
            (HT_CODES.len() * 2) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            true,
        )?;
        enc_lut_stg.write_slice(0, &HT_CODES);
        let enc_lut = VkBuf::new(ctx.clone(), (HT_CODES.len() * 2) as u64, ssbo_dst, false)?;

        let dec_lut_stg = VkBuf::new(
            ctx.clone(),
            (HT_DEC_U32.len() * 4) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            true,
        )?;
        dec_lut_stg.write_slice(0, &HT_DEC_U32);
        let dec_lut = VkBuf::new(ctx.clone(), (HT_DEC_U32.len() * 4) as u64, ssbo_dst, false)?;

        let tmp_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.queue_family())
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .map_err(|e| Error::Gpu(format!("vkCreateCommandPool(shared init): {e:?}")))?;
        let upload_res = run_one_shot(&ctx, tmp_pool, |dev, cmd| unsafe {
            dev.cmd_copy_buffer(
                cmd,
                enc_lut_stg.buffer,
                enc_lut.buffer,
                &[vk::BufferCopy::default().size(enc_lut.size)],
            );
            dev.cmd_copy_buffer(
                cmd,
                dec_lut_stg.buffer,
                dec_lut.buffer,
                &[vk::BufferCopy::default().size(dec_lut.size)],
            );
        });
        unsafe { device.destroy_command_pool(tmp_pool, None) };
        upload_res?;

        Ok(Self {
            ctx,
            mirror_sampler,
            border_sampler,
            dwt_dsl,
            dwt_pl,
            quant_dsl,
            quant_pl,
            rdo_dsl,
            rdo_pl,
            pack_dsl,
            pack_pl,
            deq_dsl,
            deq_pl,
            nv12_dsl,
            nv12_pl,
            rgba_dsl,
            rgba_pl,
            p_dwt_dc,
            p_dwt,
            p_idwt,
            p_idwt_final,
            p_quant,
            p_rdo_analyze,
            p_rdo_finalize,
            p_rdo_resolve,
            p_pack,
            p_deq_r16f,
            p_deq_r32f,
            p_upd_r16f,
            p_upd_r32f,
            p_nv12_uv,
            p_ycbcr_to_rgba,
            enc_lut,
            dec_lut,
        })
    }
}
