//! HT-PyroPaCo v2 端到端原生 Vulkan Compute 解码工作区。
//!
//! 完整 GPU 流水线（全过程零 CPU 熵解码）：
//! 连续 payload + offsets 上传 → 直写 2D Tiled 小波金字塔 HT-v2 解码反量化（`ht_dequant.comp`）→
//! 5 级逆 CDF 9/7 DWT 与融合裁剪（复用 `idwt.comp`）→ 宿主回读 / 外部 GPU 零拷贝输出（Planar / NV12 / RGBA8）。

use std::sync::Arc;

use ash::vk;
use uulan_pyrowave::error::{Error, Result};
use uulan_pyrowave::geometry::{ComponentGeometry, Geometry, DECOMPOSITION_LEVELS};
use uulan_pyrowave::gpu::{ExternalImage, ExternalPlaneView, GpuContext, GpuSyncOp};
use uulan_pyrowave::Precision;

use super::encode::FRAME_CONTEXTS;
use super::vk_util::{
    record_external_acquire, record_external_release, run_one_shot, submit_compute,
    wait_and_reset_fence, PacoShared, VkBuf, VkImage, VkImageView, WaveletPyramid,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum DecOpKind {
    DequantR16f,
    DequantR32f,
    Idwt(Precision),
    IdwtFinal(Precision),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DecOpSlot {
    Dequant(usize),
    SharedIdwt,
    FinalIdwt(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExtMode {
    HostReadback,
    Planar,
    Nv12 {
        dst_image: vk::Image,
        y_width: u32,
        y_height: u32,
        uv_width: u32,
        uv_height: u32,
    },
    Rgba {
        width: u32,
        height: u32,
    },
}

struct StaticDecOp {
    kind: DecOpKind,
    layout: vk::PipelineLayout,
    shared_set: vk::DescriptorSet,
    slot: DecOpSlot,
    groups: [u32; 3],
    push_constants: [u32; 12],
    push_bytes: u32,
    barrier_before: bool,
    timestamp: u32,
}

#[allow(dead_code)]
struct DecodeContext {
    payload_staging: VkBuf,
    payload_device: VkBuf,
    offsets_staging: VkBuf,
    offsets_device: VkBuf,
    frame_params_staging: VkBuf,
    frame_params_device: VkBuf,
    out_images: [VkImage; 3],
    out_views: [VkImageView; 3],
    uv_image: VkImage,
    uv_view: VkImageView,
    out_staging: VkBuf,
    dequant_sets: Vec<vk::DescriptorSet>,
    idwt_final_sets: [vk::DescriptorSet; 3],
    idwt_ext_sets: [vk::DescriptorSet; 3],
    nv12_uv_set: vk::DescriptorSet,
    ycbcr_to_rgba_set: vk::DescriptorSet,
    cmd_pool: vk::CommandPool,
    upload_cmd: vk::CommandBuffer,
    compute_cmd: vk::CommandBuffer,
    fence: vk::Fence,
    query_pool: Option<vk::QueryPool>,
    static_recorded: bool,
    in_flight: bool,
}

impl DecodeContext {
    fn destroy_vk(&self, device: &ash::Device) {
        unsafe {
            if let Some(qp) = self.query_pool {
                device.destroy_query_pool(qp, None);
            }
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.cmd_pool, None);
        }
    }
}

/// HT-PyroPaCo v2 端到端 GPU 解码器。
#[allow(dead_code)]
pub struct GpuDecoder {
    shared: Arc<PacoShared>,
    ctx: Arc<GpuContext>,
    precision: Precision,
    desc_pool: vk::DescriptorPool,
    pyramid: WaveletPyramid,
    contexts: [DecodeContext; FRAME_CONTEXTS],
    static_ops: Vec<StaticDecOp>,
    components: [ComponentGeometry; 3],
    plane_offsets: [usize; 3],
    plane_sizes: [usize; 3],
    payload_capacity: usize,
    block_count: usize,
    next_is_tdc: bool,
    last_gpu_time_us: f64,
    last_timestamps: [u64; 8],
}

impl Drop for GpuDecoder {
    fn drop(&mut self) {
        for i in 0..FRAME_CONTEXTS {
            let _ = self.ensure_context_idle(i);
        }
        let device = self.ctx.device();
        for c in &self.contexts {
            c.destroy_vk(device);
        }
        unsafe {
            device.destroy_descriptor_pool(self.desc_pool, None);
        }
    }
}

impl GpuDecoder {
    pub fn with_precision(geometry: &Geometry, precision: Precision) -> Result<Self> {
        let ctx = GpuContext::shared()?;
        Self::with_context_and_precision(ctx, geometry, precision)
    }

    #[allow(clippy::needless_range_loop)]
    pub fn with_context_and_precision(
        ctx: Arc<GpuContext>,
        geometry: &Geometry,
        precision: Precision,
    ) -> Result<Self> {
        let precision = ctx.effective_precision(precision);
        let shared = PacoShared::get_or_init(ctx.clone())?;
        let device = ctx.device();
        let mirror_sampler = shared.mirror_sampler;
        let dwt_dsl = shared.dwt_dsl;
        let dwt_pl = shared.dwt_pl;
        let deq_dsl = shared.deq_dsl;
        let deq_pl = shared.deq_pl;
        let nv12_dsl = shared.nv12_dsl;
        let rgba_dsl = shared.rgba_dsl;

        let mut plane_offsets = [0usize; 3];
        let mut plane_sizes = [0usize; 3];
        let mut cursor = 0usize;
        for (c, comp) in geometry.components.iter().enumerate() {
            cursor = (cursor + 3) & !3;
            plane_offsets[c] = cursor;
            plane_sizes[c] = comp.width * comp.height;
            cursor += plane_sizes[c];
        }
        let out_bytes = cursor;
        let block_count = geometry.block_count as usize;
        let payload_capacity = (block_count * 2560).max(1 << 20);
        let payload_alloc = payload_capacity + 16;
        let offsets_bytes = (block_count + 1) as u64 * 4;

        let pyramid = WaveletPyramid::new(ctx.clone(), geometry, precision)?;

        let mut shared_idwt_count = 0u32;
        for level in (0..DECOMPOSITION_LEVELS).rev() {
            for c in 0..3 {
                if level > geometry.components[c].first_level {
                    shared_idwt_count += 1;
                }
            }
        }
        let band_count = geometry.bands.len() as u32;
        let total_sets = shared_idwt_count + FRAME_CONTEXTS as u32 * (band_count + 8);
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(total_sets + 16),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(total_sets * 4 + 16),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(total_sets * 4 + 32),
        ];
        let desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(total_sets)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| Error::Gpu(format!("vkCreateDescriptorPool(dec): {e:?}")))?;

        let alloc_sets =
            |layout: vk::DescriptorSetLayout, count: u32| -> Result<Vec<vk::DescriptorSet>> {
                if count == 0 {
                    return Ok(Vec::new());
                }
                let layouts = vec![layout; count as usize];
                unsafe {
                    device.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(desc_pool)
                            .set_layouts(&layouts),
                    )
                }
                .map_err(|e| Error::Gpu(format!("vkAllocateDescriptorSets(dec): {e:?}")))
            };

        let mut shared_idwt_sets = alloc_sets(dwt_dsl, shared_idwt_count)?.into_iter();
        let mut static_ops = Vec::new();

        // 1) HT-v2 Dequant（31 子带大波段优先并发直写金字塔）
        for (band_idx, band) in geometry.bands.iter().enumerate().rev() {
            let bx32 = band.width.div_ceil(32).max(1) as u32;
            let by32 = band.height.div_ceil(32).max(1) as u32;
            let mut pc = [0u32; 12];
            pc[0] = band.width as u32;
            pc[1] = band.height as u32;
            pc[2] = band.block32_start;
            pc[3] = bx32;
            pc[4] = block_count as u32;
            pc[5] = band.band as u32;
            static_ops.push(StaticDecOp {
                kind: if pyramid.level_is_f16(band.level) {
                    DecOpKind::DequantR16f
                } else {
                    DecOpKind::DequantR32f
                },
                layout: deq_pl,
                shared_set: vk::DescriptorSet::null(),
                slot: DecOpSlot::Dequant(band_idx),
                groups: [bx32.div_ceil(4), by32, 1],
                push_constants: pc,
                push_bytes: 24,
                barrier_before: false,
                timestamp: 0,
            });
        }

        // 2) 5 级逆 CDF 9/7 DWT（复用 idwt.comp）
        for level in (0..DECOMPOSITION_LEVELS).rev() {
            let mut first_in_level = true;
            let bw = geometry.aligned_width >> (level + 1);
            let bh = geometry.aligned_height >> (level + 1);
            let mut pc = [0u32; 12];
            pc[0] = bh;
            pc[1] = bw;
            pc[2] = (1.0f32 / bh as f32).to_bits();
            pc[3] = (1.0f32 / bw as f32).to_bits();

            for c in 0..3 {
                let comp = &geometry.components[c];
                if level < comp.first_level {
                    continue;
                }
                let is_final = level == comp.first_level;
                let (kind, shared_set, slot) = if is_final {
                    let final_precision = if precision == Precision::Mixed {
                        Precision::Fp32
                    } else {
                        precision
                    };
                    (
                        DecOpKind::IdwtFinal(final_precision),
                        vk::DescriptorSet::null(),
                        DecOpSlot::FinalIdwt(c),
                    )
                } else {
                    let dst_precision =
                        if precision == Precision::Mixed && !pyramid.level_is_f16(level - 1) {
                            Precision::Fp32
                        } else {
                            precision
                        };
                    let set = shared_idwt_sets.next().expect("shared idwt set");
                    bind_dwt_set(
                        device,
                        set,
                        mirror_sampler,
                        pyramid.layer_views[c][level].view,
                        vk::ImageLayout::GENERAL,
                        pyramid.ll_views[c][level - 1].view,
                    );
                    (DecOpKind::Idwt(dst_precision), set, DecOpSlot::SharedIdwt)
                };
                static_ops.push(StaticDecOp {
                    kind,
                    layout: dwt_pl,
                    shared_set,
                    slot,
                    groups: [bh.div_ceil(16).max(1), bw.div_ceil(16).max(1), 1],
                    push_constants: pc,
                    push_bytes: 16,
                    barrier_before: first_in_level,
                    timestamp: 0,
                });
                first_in_level = false;
            }
        }

        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|o| matches!(o.kind, DecOpKind::DequantR16f | DecOpKind::DequantR32f))
        {
            op.timestamp = 1;
        }
        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|o| matches!(o.kind, DecOpKind::Idwt(_) | DecOpKind::IdwtFinal(_)))
        {
            op.timestamp = 2;
        }

        // 3) 创建双帧解码上下文
        let ssbo_rw = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let out_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC;
        let mut ctx_vec = Vec::with_capacity(FRAME_CONTEXTS);
        for _ in 0..FRAME_CONTEXTS {
            let payload_staging = VkBuf::new(
                ctx.clone(),
                payload_alloc as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )?;
            let payload_device = VkBuf::new(ctx.clone(), payload_alloc as u64, ssbo_rw, false)?;
            let offsets_staging = VkBuf::new(
                ctx.clone(),
                offsets_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )?;
            let offsets_device = VkBuf::new(ctx.clone(), offsets_bytes, ssbo_rw, false)?;
            let frame_params_staging =
                VkBuf::new(ctx.clone(), 16, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
            frame_params_staging.write_slice(0, &[0u32; 4]);
            let frame_params_device = VkBuf::new(ctx.clone(), 16, ssbo_rw, false)?;

            let out_images = [
                VkImage::new(
                    ctx.clone(),
                    geometry.components[0].width as u32,
                    geometry.components[0].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    out_usage,
                )?,
                VkImage::new(
                    ctx.clone(),
                    geometry.components[1].width as u32,
                    geometry.components[1].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    out_usage,
                )?,
                VkImage::new(
                    ctx.clone(),
                    geometry.components[2].width as u32,
                    geometry.components[2].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    out_usage,
                )?,
            ];
            let out_views = [
                out_images[0].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
                out_images[1].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
                out_images[2].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
            ];
            let uv_image = VkImage::new(
                ctx.clone(),
                geometry.components[1].width as u32,
                geometry.components[1].height as u32,
                1,
                1,
                vk::Format::R8G8_UNORM,
                out_usage,
            )?;
            let uv_view = uv_image.create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?;
            let out_staging = VkBuf::new(
                ctx.clone(),
                out_bytes as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;

            let dequant_sets = alloc_sets(deq_dsl, band_count)?;
            for (bi, band) in geometry.bands.iter().enumerate() {
                bind_dequant_set(
                    device,
                    dequant_sets[bi],
                    &payload_device,
                    &offsets_device,
                    pyramid.band_views[band.component][band.level][band.band].view,
                    &frame_params_device,
                    &shared.dec_lut,
                );
            }
            let f_alloc = alloc_sets(dwt_dsl, 3)?;
            let idwt_final_sets = [f_alloc[0], f_alloc[1], f_alloc[2]];
            for c in 0..3 {
                let fl = geometry.components[c].first_level;
                bind_dwt_set(
                    device,
                    idwt_final_sets[c],
                    mirror_sampler,
                    pyramid.layer_views[c][fl].view,
                    vk::ImageLayout::GENERAL,
                    out_views[c].view,
                );
            }
            let e_alloc = alloc_sets(dwt_dsl, 3)?;
            let idwt_ext_sets = [e_alloc[0], e_alloc[1], e_alloc[2]];
            let nv12_uv_set = alloc_sets(nv12_dsl, 1)?[0];
            bind_storage_images(
                device,
                nv12_uv_set,
                &[out_views[1].view, out_views[2].view, uv_view.view],
            );
            let ycbcr_to_rgba_set = alloc_sets(rgba_dsl, 1)?[0];

            let cmd_pool = unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(ctx.queue_family())
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .map_err(|e| Error::Gpu(format!("vkCreateCommandPool(dec): {e:?}")))?;
            let cbs = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(2),
                )
            }
            .map_err(|e| Error::Gpu(format!("vkAllocateCommandBuffers(dec): {e:?}")))?;
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(|e| Error::Gpu(format!("vkCreateFence(dec): {e:?}")))?;
            let query_pool = if ctx.info().timestamp_valid_bits > 0 {
                unsafe {
                    device
                        .create_query_pool(
                            &vk::QueryPoolCreateInfo::default()
                                .query_type(vk::QueryType::TIMESTAMP)
                                .query_count(8),
                            None,
                        )
                        .ok()
                }
            } else {
                None
            };

            ctx_vec.push(DecodeContext {
                payload_staging,
                payload_device,
                offsets_staging,
                offsets_device,
                frame_params_staging,
                frame_params_device,
                out_images,
                out_views,
                uv_image,
                uv_view,
                out_staging,
                dequant_sets,
                idwt_final_sets,
                idwt_ext_sets,
                nv12_uv_set,
                ycbcr_to_rgba_set,
                cmd_pool,
                upload_cmd: cbs[0],
                compute_cmd: cbs[1],
                fence,
                query_pool,
                static_recorded: false,
                in_flight: false,
            });
        }
        let contexts: [DecodeContext; FRAME_CONTEXTS] = ctx_vec.try_into().ok().expect("2 dec ctx");

        // 一次性转换金字塔到 GENERAL 并上传 dec_lut
        run_one_shot(&ctx, contexts[0].cmd_pool, |dev, cmd| {
            let mut img_barriers = Vec::new();
            let push_img = |list: &mut Vec<vk::ImageMemoryBarrier<'static>>, img: &VkImage| {
                list.push(
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(img.image)
                        .subresource_range(img.full_range())
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        ),
                );
            };
            push_img(&mut img_barriers, &pyramid.high_res);
            if let Some(low) = pyramid.low_res.as_ref() {
                push_img(&mut img_barriers, low);
            }
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &img_barriers,
                );
            }
        })?;

        let mut decoder = Self {
            shared,
            ctx,
            precision,
            desc_pool,
            pyramid,
            contexts,
            static_ops,
            components: geometry.components.clone(),
            plane_offsets,
            plane_sizes,
            payload_capacity,
            block_count,
            next_is_tdc: false,
            last_gpu_time_us: 0.0,
            last_timestamps: [0; 8],
        };
        for i in 0..FRAME_CONTEXTS {
            decoder.record_compute(i, ExtMode::HostReadback, None, None)?;
        }
        Ok(decoder)
    }

    pub fn context(&self) -> &Arc<GpuContext> {
        &self.ctx
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info().device_name
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn gpu_time_us(&self) -> f64 {
        self.last_gpu_time_us
    }

    /// 各阶段 GPU 耗时（微秒）：`[Dequant, iDWT, Readback, Other]`。
    pub fn stage_timings_us(&self) -> [f64; 4] {
        let p = self.ctx.info().timestamp_period as f64 / 1000.0;
        let ts = self.last_timestamps;
        let deq = ts[1].saturating_sub(ts[0]) as f64 * p;
        let idwt = ts[2].saturating_sub(ts[1]) as f64 * p;
        let rb = ts[3].saturating_sub(ts[2]) as f64 * p;
        [deq, idwt, rb, 0.0]
    }

    pub fn set_next_frame_tdc(&mut self, is_tdc: bool) {
        self.next_is_tdc = is_tdc;
    }

    fn pipeline_for(&self, kind: DecOpKind) -> vk::Pipeline {
        match kind {
            DecOpKind::DequantR16f => self.shared.p_deq_r16f,
            DecOpKind::DequantR32f => self.shared.p_deq_r32f,
            DecOpKind::Idwt(p) => self.shared.idwt(p),
            DecOpKind::IdwtFinal(p) => self.shared.idwt_final(p),
        }
    }

    fn ensure_context_idle(&mut self, idx: usize) -> Result<()> {
        if !self.contexts[idx].in_flight {
            return Ok(());
        }
        wait_and_reset_fence(&self.ctx, self.contexts[idx].fence)?;
        self.contexts[idx].in_flight = false;
        if let Some(qp) = self.contexts[idx].query_pool {
            let mut ts = [0u64; 8];
            if unsafe {
                self.ctx.device().get_query_pool_results(
                    qp,
                    0,
                    &mut ts[..4],
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .is_ok()
            {
                self.last_timestamps = ts;
                self.last_gpu_time_us = ts[3].saturating_sub(ts[0]) as f64
                    * (self.ctx.info().timestamp_period as f64)
                    / 1000.0;
            }
        }
        Ok(())
    }

    pub fn decode_packed_async(
        &mut self,
        ctx_idx: usize,
        payload: &[u8],
        offsets: &[u32],
    ) -> Result<()> {
        if ctx_idx >= FRAME_CONTEXTS {
            return Err(Error::InvalidConfig(format!(
                "decode context {ctx_idx} >= {FRAME_CONTEXTS}"
            )));
        }
        self.ensure_context_idle(ctx_idx)?;
        if !self.contexts[ctx_idx].static_recorded {
            self.record_compute(ctx_idx, ExtMode::HostReadback, None, None)?;
        }
        self.record_upload(ctx_idx, payload, offsets)?;
        let c = &self.contexts[ctx_idx];
        submit_compute(
            &self.ctx,
            &[c.upload_cmd, c.compute_cmd],
            None,
            None,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            c.fence,
        )?;
        self.contexts[ctx_idx].in_flight = true;
        Ok(())
    }

    pub fn decode_complete_into(
        &mut self,
        ctx_idx: usize,
        dst_planes: [&mut [u8]; 3],
    ) -> Result<()> {
        if ctx_idx >= FRAME_CONTEXTS {
            return Err(Error::InvalidConfig(format!(
                "decode context {ctx_idx} >= {FRAME_CONTEXTS}"
            )));
        }
        self.ensure_context_idle(ctx_idx)?;
        let src = self.contexts[ctx_idx].out_staging.as_bytes();
        for c in 0..3 {
            let len = self.plane_sizes[c];
            if dst_planes[c].len() < len {
                return Err(Error::InvalidFrame(
                    "decode destination plane too small".into(),
                ));
            }
            let off = self.plane_offsets[c];
            dst_planes[c][..len].copy_from_slice(&src[off..off + len]);
        }
        Ok(())
    }

    pub fn decode_packed_into(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
        dst_planes: [&mut [u8]; 3],
    ) -> Result<()> {
        self.decode_packed_async(0, payload, offsets)?;
        self.decode_complete_into(0, dst_planes)
    }

    pub fn decode_packed_with<F, E>(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
        f: F,
    ) -> std::result::Result<(), E>
    where
        F: FnOnce([&[u8]; 3]) -> std::result::Result<(), E>,
        E: From<Error>,
    {
        self.decode_packed_async(0, payload, offsets)?;
        self.ensure_context_idle(0)?;
        let src = self.contexts[0].out_staging.as_bytes();
        let y = &src[self.plane_offsets[0]..self.plane_offsets[0] + self.plane_sizes[0]];
        let cb = &src[self.plane_offsets[1]..self.plane_offsets[1] + self.plane_sizes[1]];
        let cr = &src[self.plane_offsets[2]..self.plane_offsets[2] + self.plane_sizes[2]];
        f([y, cb, cr])
    }

    pub fn decode_packed_gpu(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
        dst_views: &[&ExternalPlaneView; 3],
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        for c in 0..3 {
            if dst_views[c].width != self.components[c].width as u32
                || dst_views[c].height != self.components[c].height as u32
            {
                return Err(Error::InvalidFrame(format!(
                    "external decode target plane {c} is {}x{}, expected {}x{}",
                    dst_views[c].width,
                    dst_views[c].height,
                    self.components[c].width,
                    self.components[c].height
                )));
            }
        }
        self.ensure_context_idle(0)?;
        let device = self.ctx.device();
        for c in 0..3 {
            let fl = self.components[c].first_level;
            bind_dwt_set(
                device,
                self.contexts[0].idwt_ext_sets[c],
                self.shared.mirror_sampler,
                self.pyramid.layer_views[c][fl].view,
                vk::ImageLayout::GENERAL,
                dst_views[c].view,
            );
        }
        self.record_upload(0, payload, offsets)?;
        self.record_compute(0, ExtMode::Planar, acquire, release)?;
        let c = &self.contexts[0];
        submit_compute(
            &self.ctx,
            &[c.upload_cmd, c.compute_cmd],
            acquire,
            release,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            c.fence,
        )?;
        self.contexts[0].in_flight = true;
        self.ensure_context_idle(0)
    }

    pub fn decode_packed_gpu_nv12(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
        dst_image: &ExternalImage,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        let yw = self.components[0].width as u32;
        let yh = self.components[0].height as u32;
        let uvw = self.components[1].width as u32;
        let uvh = self.components[1].height as u32;
        if dst_image.width != yw || dst_image.height != yh {
            return Err(Error::InvalidFrame(format!(
                "external NV12 image is {}x{}, expected {yw}x{yh}",
                dst_image.width, dst_image.height
            )));
        }
        self.ensure_context_idle(0)?;
        self.record_upload(0, payload, offsets)?;
        self.record_compute(
            0,
            ExtMode::Nv12 {
                dst_image: dst_image.image,
                y_width: yw,
                y_height: yh,
                uv_width: uvw,
                uv_height: uvh,
            },
            acquire,
            release,
        )?;
        let c = &self.contexts[0];
        submit_compute(
            &self.ctx,
            &[c.upload_cmd, c.compute_cmd],
            acquire,
            release,
            vk::PipelineStageFlags::TRANSFER,
            c.fence,
        )?;
        self.contexts[0].in_flight = true;
        self.ensure_context_idle(0)
    }

    pub fn decode_packed_gpu_rgba(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
        dst_view: &ExternalPlaneView,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        let w = self.components[0].width as u32;
        let h = self.components[0].height as u32;
        if dst_view.width != w || dst_view.height != h {
            return Err(Error::InvalidFrame(format!(
                "external RGBA view is {}x{}, expected {w}x{h}",
                dst_view.width, dst_view.height
            )));
        }
        self.ensure_context_idle(0)?;
        bind_storage_images(
            self.ctx.device(),
            self.contexts[0].ycbcr_to_rgba_set,
            &[
                self.contexts[0].out_views[0].view,
                self.contexts[0].out_views[1].view,
                self.contexts[0].out_views[2].view,
                dst_view.view,
            ],
        );
        self.record_upload(0, payload, offsets)?;
        self.record_compute(0, ExtMode::Rgba { width: w, height: h }, acquire, release)?;
        let c = &self.contexts[0];
        submit_compute(
            &self.ctx,
            &[c.upload_cmd, c.compute_cmd],
            acquire,
            release,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            c.fence,
        )?;
        self.contexts[0].in_flight = true;
        self.ensure_context_idle(0)
    }

    fn record_upload(&mut self, idx: usize, payload: &[u8], offsets: &[u32]) -> Result<()> {
        if payload.len() > self.payload_capacity {
            return Err(Error::InvalidBitstream(
                "compressed frame exceeds GPU decode capacity",
            ));
        }
        if offsets.len() < self.block_count {
            return Err(Error::InvalidBitstream("block offsets table too small"));
        }

        let c = &mut self.contexts[idx];
        let plen = payload.len();
        {
            let dst = c.payload_staging.as_bytes_mut();
            dst[..plen].copy_from_slice(payload);
            dst[plen..plen + 16].fill(0);
        }
        c.payload_staging.flush_all();
        c.offsets_staging.write_slice(0, &offsets[..self.block_count]);
        c.offsets_staging
            .write_slice(self.block_count * 4, &[plen as u32]);
        c.frame_params_staging
            .write_slice(0, &[u32::from(self.next_is_tdc), 0u32, 0u32, 0u32]);

        let device = self.ctx.device();
        let copy_payload_bytes = ((plen + 16 + 3) & !3) as u64;
        let offsets_bytes = ((self.block_count + 1) * 4) as u64;
        unsafe {
            device
                .reset_command_buffer(c.upload_cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("reset dec upload_cmd: {e:?}")))?;
            device
                .begin_command_buffer(
                    c.upload_cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| Error::Gpu(format!("begin dec upload_cmd: {e:?}")))?;
            device.cmd_copy_buffer(
                c.upload_cmd,
                c.payload_staging.buffer,
                c.payload_device.buffer,
                &[vk::BufferCopy::default().size(copy_payload_bytes)],
            );
            device.cmd_copy_buffer(
                c.upload_cmd,
                c.offsets_staging.buffer,
                c.offsets_device.buffer,
                &[vk::BufferCopy::default().size(offsets_bytes)],
            );
            device.cmd_copy_buffer(
                c.upload_cmd,
                c.frame_params_staging.buffer,
                c.frame_params_device.buffer,
                &[vk::BufferCopy::default().size(16)],
            );
            let b = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            device.cmd_pipeline_barrier(
                c.upload_cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &b,
                &[],
                &[],
            );
            device
                .end_command_buffer(c.upload_cmd)
                .map_err(|e| Error::Gpu(format!("end dec upload_cmd: {e:?}")))?;
        }
        Ok(())
    }

    fn record_compute(
        &mut self,
        idx: usize,
        ext_mode: ExtMode,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        let device = self.ctx.device();
        let c = &self.contexts[idx];
        let cmd = c.compute_cmd;
        let is_static = ext_mode == ExtMode::HostReadback;

        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("reset dec compute_cmd: {e:?}")))?;
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(if is_static {
                        vk::CommandBufferUsageFlags::empty()
                    } else {
                        vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                    }),
                )
                .map_err(|e| Error::Gpu(format!("begin dec compute_cmd: {e:?}")))?;

            if let Some(op) = acquire {
                let (dst_layout, dst_stage, dst_access) = match ext_mode {
                    ExtMode::Nv12 { .. } => (
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                    _ => (
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_WRITE,
                    ),
                };
                record_external_acquire(
                    device,
                    cmd,
                    self.ctx.queue_family(),
                    op,
                    dst_layout,
                    dst_stage,
                    dst_access,
                );
            }

            if let Some(qp) = c.query_pool {
                device.cmd_reset_query_pool(cmd, qp, 0, 8);
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
            }

            // 保留金字塔 GENERAL 内容以支持 TDC 增量解码（关键帧由 ht_dequant.comp 自行覆盖清零）。
            let (nb, p_barriers) = self.pyramid.preserve_barriers();
            let mut img_barriers = Vec::with_capacity(6);
            img_barriers.extend_from_slice(&p_barriers[..nb]);
            if !matches!(ext_mode, ExtMode::Planar) {
                for i in 0..3 {
                    img_barriers.push(
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(c.out_images[i].image)
                            .subresource_range(c.out_images[i].full_range())
                            .src_access_mask(vk::AccessFlags::empty())
                            .dst_access_mask(vk::AccessFlags::SHADER_WRITE),
                    );
                }
            }
            if matches!(ext_mode, ExtMode::Nv12 { .. }) {
                img_barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(c.uv_image.image)
                        .subresource_range(c.uv_image.full_range())
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE),
                );
            }
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &img_barriers,
            );

            let compute_barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];

            let mut bound = vk::Pipeline::null();
            for op in &self.static_ops {
                if op.barrier_before {
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &compute_barrier,
                        &[],
                        &[],
                    );
                }
                let pipe = self.pipeline_for(op.kind);
                if pipe != bound {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                    bound = pipe;
                }
                let set = match op.slot {
                    DecOpSlot::Dequant(bi) => c.dequant_sets[bi],
                    DecOpSlot::SharedIdwt => op.shared_set,
                    DecOpSlot::FinalIdwt(comp) => {
                        if matches!(ext_mode, ExtMode::Planar) {
                            c.idwt_ext_sets[comp]
                        } else {
                            c.idwt_final_sets[comp]
                        }
                    }
                };
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    op.layout,
                    0,
                    &[set],
                    &[],
                );
                if op.push_bytes > 0 {
                    let bytes: &[u8] = bytemuck::cast_slice(&op.push_constants);
                    device.cmd_push_constants(
                        cmd,
                        op.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &bytes[..op.push_bytes as usize],
                    );
                }
                device.cmd_dispatch(cmd, op.groups[0], op.groups[1], op.groups[2]);
                if op.timestamp != 0 {
                    if let Some(qp) = c.query_pool {
                        device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            qp,
                            op.timestamp,
                        );
                    }
                }
            }

            // 输出后处理 / 宿主回读
            match ext_mode {
                ExtMode::HostReadback => {
                    let to_src: [vk::ImageMemoryBarrier<'_>; 3] = std::array::from_fn(|i| {
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(c.out_images[i].image)
                            .subresource_range(c.out_images[i].full_range())
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    });
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_src,
                    );
                    for i in 0..3 {
                        let region = vk::BufferImageCopy::default()
                            .buffer_offset(self.plane_offsets[i] as u64)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: self.components[i].width as u32,
                                height: self.components[i].height as u32,
                                depth: 1,
                            });
                        device.cmd_copy_image_to_buffer(
                            cmd,
                            c.out_images[i].image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            c.out_staging.buffer,
                            &[region],
                        );
                    }
                    let host_b = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &host_b,
                        &[],
                        &[],
                    );
                }
                ExtMode::Planar => {}
                ExtMode::Nv12 {
                    dst_image,
                    y_width,
                    y_height,
                    uv_width,
                    uv_height,
                } => {
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &compute_barrier,
                        &[],
                        &[],
                    );
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.shared.p_nv12_uv,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.shared.nv12_pl,
                        0,
                        &[c.nv12_uv_set],
                        &[],
                    );
                    device.cmd_dispatch(cmd, uv_width.div_ceil(16), uv_height.div_ceil(16), 1);

                    let to_src = [
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(c.out_images[0].image)
                            .subresource_range(c.out_images[0].full_range())
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(c.uv_image.image)
                            .subresource_range(c.uv_image.full_range())
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                    ];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_src,
                    );
                    let y_copy = vk::ImageCopy::default()
                        .src_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::PLANE_0,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .extent(vk::Extent3D {
                            width: y_width,
                            height: y_height,
                            depth: 1,
                        });
                    let uv_copy = vk::ImageCopy::default()
                        .src_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::PLANE_1,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .extent(vk::Extent3D {
                            width: uv_width,
                            height: uv_height,
                            depth: 1,
                        });
                    device.cmd_copy_image(
                        cmd,
                        c.out_images[0].image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[y_copy],
                    );
                    device.cmd_copy_image(
                        cmd,
                        c.uv_image.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[uv_copy],
                    );
                }
                ExtMode::Rgba { width, height } => {
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &compute_barrier,
                        &[],
                        &[],
                    );
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.shared.p_ycbcr_to_rgba,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.shared.rgba_pl,
                        0,
                        &[c.ycbcr_to_rgba_set],
                        &[],
                    );
                    device.cmd_dispatch(cmd, width.div_ceil(16), height.div_ceil(16), 1);
                }
            }

            if let Some(op) = release {
                let (src_layout, src_stage, src_access) = match ext_mode {
                    ExtMode::Nv12 { .. } => (
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                    _ => (
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_WRITE,
                    ),
                };
                record_external_release(
                    device,
                    cmd,
                    self.ctx.queue_family(),
                    op,
                    src_layout,
                    src_stage,
                    src_access,
                );
            }

            if let Some(qp) = c.query_pool {
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 3);
            }

            device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Gpu(format!("end dec compute_cmd: {e:?}")))?;
        }
        self.contexts[idx].static_recorded = is_static;
        Ok(())
    }
}

fn bind_dwt_set(
    device: &ash::Device,
    set: vk::DescriptorSet,
    sampler: vk::Sampler,
    src_view: vk::ImageView,
    src_layout: vk::ImageLayout,
    dst_view: vk::ImageView,
) {
    let img_src = [vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(src_view)
        .image_layout(src_layout)];
    let img_dst = [vk::DescriptorImageInfo::default()
        .image_view(dst_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&img_src),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&img_dst),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn bind_dequant_set(
    device: &ash::Device,
    set: vk::DescriptorSet,
    payload: &VkBuf,
    offsets: &VkBuf,
    coeff_view: vk::ImageView,
    frame_params: &VkBuf,
    dec_lut: &VkBuf,
) {
    let b0 = [vk::DescriptorBufferInfo::default()
        .buffer(payload.buffer)
        .range(payload.size)];
    let b1 = [vk::DescriptorBufferInfo::default()
        .buffer(offsets.buffer)
        .range(offsets.size)];
    let i2 = [vk::DescriptorImageInfo::default()
        .image_view(coeff_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let b3 = [vk::DescriptorBufferInfo::default()
        .buffer(frame_params.buffer)
        .range(frame_params.size)];
    let b4 = [vk::DescriptorBufferInfo::default()
        .buffer(dec_lut.buffer)
        .range(dec_lut.size)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b0),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b1),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&i2),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b3),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b4),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn bind_storage_images(
    device: &ash::Device,
    set: vk::DescriptorSet,
    views: &[vk::ImageView],
) {
    let infos: Vec<vk::DescriptorImageInfo> = views
        .iter()
        .map(|&v| {
            vk::DescriptorImageInfo::default()
                .image_view(v)
                .image_layout(vk::ImageLayout::GENERAL)
        })
        .collect();
    let writes: Vec<vk::WriteDescriptorSet<'_>> = infos
        .iter()
        .enumerate()
        .map(|(i, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(info))
        })
        .collect();
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}
