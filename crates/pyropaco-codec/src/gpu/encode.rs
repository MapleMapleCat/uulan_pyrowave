//! HT-PyroPaCo v2 端到端原生 Vulkan Compute 编码工作区。
//!
//! 完整 GPU 流水线（全过程零 CPU 介入）：
//! 输入上传 / 外部 GPU 零拷贝 → 5 级前向 CDF 9/7 DWT（复用 `dwt.comp`）→
//! 融合块自适应量化 + HT 与 Raw 精确计费 + 寄存器位平面转置（`ht_quant.comp`）→
//! 3 阶段 GPU RDO（复用 `rdo_analyze/finalize/resolve.comp`）→
//! 16-lane subgroup HT-PyroPaCo v2 熵打包（`ht_pack.comp`）→
//! 可选 TDC 闭环参考金字塔更新（`ht_dequant.comp` `UPDATE_REF=1`）→ 回读。

use std::sync::Arc;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use uulan_pyrowave::error::{Error, Result};
use uulan_pyrowave::format::{ChromaSubsampling, YcbcrFrame};
use uulan_pyrowave::geometry::{ComponentGeometry, Geometry, DECOMPOSITION_LEVELS};
use uulan_pyrowave::gpu::{ExternalPlaneView, GpuContext, GpuSyncOp, GpuTdcFrame};
use uulan_pyrowave::quant::csf;
use uulan_pyrowave::quant::scale::{
    base_quant_code_with_profile, effective_quant_resolution_with_profile, QuantProfile,
};
use uulan_pyrowave::Precision;

use super::vk_util::{
    record_external_acquire, record_external_release, run_one_shot, submit_compute,
    wait_and_reset_fence, PacoShared, VkBuf, VkImage, VkImageView, WaveletPyramid,
};

/// 并发帧上下文数量。
pub const FRAME_CONTEXTS: usize = 2;

/// GPU 打包输出的每块元数据（与 `ht_pack.comp` 的 `BlockMeta` 一致）。
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuBlockMeta {
    pub offset_words: u32,
    pub payload_words: u32,
}

/// 一帧 GPU 编码结果，借用本帧上下文的 host-visible staging。
pub struct GpuEncoded<'a> {
    pub bitstream: &'a [u8],
    pub meta: &'a [GpuBlockMeta],
    pub used_bytes: usize,
    pub ht_blocks: u32,
    pub v1_fallback_blocks: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputMode {
    Planar,
    Nv12,
    External,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpKind {
    DwtDc(Precision),
    Dwt(Precision),
    Quant,
    RdoAnalyze,
    RdoFinalize,
    RdoResolve,
    Pack,
    UpdateRefR16f,
    UpdateRefR32f,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpSlot {
    Shared,
    FirstLevelDwt(usize),
    Quant(usize),
    Rdo,
    Pack,
    UpdateRef(usize),
}

struct StaticOp {
    kind: OpKind,
    layout: vk::PipelineLayout,
    shared_set: vk::DescriptorSet,
    slot: OpSlot,
    groups: [u32; 3],
    push_constants: [u32; 16],
    push_bytes: u32,
    barrier_before: bool,
    wait_transfer_before: bool,
    timestamp: u32,
}

#[allow(dead_code)]
struct EncodeContext {
    input_staging: [VkBuf; 3],
    uv_staging: Option<VkBuf>,
    input_images: [VkImage; 3],
    input_views: [VkImageView; 3],
    uv_image: Option<VkImage>,
    uv_cb_view: Option<VkImageView>,
    uv_cr_view: Option<VkImageView>,
    bitstream: VkBuf,
    bitstream_staging: VkBuf,
    meta: VkBuf,
    meta_staging: VkBuf,
    counter: VkBuf,
    counter_staging: VkBuf,
    pack_params: VkBuf,
    pack_params_upload: VkBuf,
    rdo_params: VkBuf,
    rdo_params_upload: VkBuf,
    tdc_params: VkBuf,
    tdc_params_upload: VkBuf,
    dwt_planar_sets: [vk::DescriptorSet; 3],
    dwt_nv12_sets: Option<[vk::DescriptorSet; 3]>,
    dwt_ext_sets: [vk::DescriptorSet; 3],
    quant_sets: Vec<vk::DescriptorSet>,
    update_ref_sets: Vec<vk::DescriptorSet>,
    rdo_set: vk::DescriptorSet,
    pack_set: vk::DescriptorSet,
    cmd_pool: vk::CommandPool,
    upload_cmd: vk::CommandBuffer,
    compute_cmd: vk::CommandBuffer,
    copy_cmd: vk::CommandBuffer,
    fence: vk::Fence,
    query_pool: Option<vk::QueryPool>,
    recorded_mode: Option<(InputMode, bool)>,
    in_flight: bool,
    last_copy_bytes: u64,
    last_timestamps: [u64; 8],
    last_gpu_time_us: f64,
}

impl EncodeContext {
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

/// HT-PyroPaCo v2 端到端 GPU 编码器。
#[allow(dead_code)]
pub struct GpuEncoder {
    shared: Arc<PacoShared>,
    ctx: Arc<GpuContext>,
    precision: Precision,
    desc_pool: vk::DescriptorPool,
    pyramid: WaveletPyramid,
    ref_pyramid: WaveletPyramid,
    slot_cw: VkBuf,
    slot_off: VkBuf,
    planes_payload: VkBuf,
    slot_stats: VkBuf,
    block_info: VkBuf,
    block_info_stg: VkBuf,
    rdo_ops: VkBuf,
    bucket: VkBuf,
    consumed: VkBuf,
    quant: VkBuf,
    block_modes: VkBuf,
    prev_nonzero: VkBuf,
    prev_rdo_state: VkBuf,
    reset_hysteresis: bool,
    contexts: [EncodeContext; FRAME_CONTEXTS],
    active_context: usize,
    next_tdc: GpuTdcFrame,
    static_ops: Vec<StaticOp>,
    geometry: Geometry,
    quant_profile: QuantProfile,
    components: [ComponentGeometry; 3],
    block_count: usize,
    bitstream_capacity: usize,
    last_gpu_time_us: f64,
    last_timestamps: [u64; 8],
    last_ht_blocks: u32,
    last_v1_blocks: u32,
}

impl Drop for GpuEncoder {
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

impl GpuEncoder {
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
        let is_420 = geometry.info.chroma == ChromaSubsampling::Chroma420;
        let block_count = geometry.block_count as usize;
        let slot_count = block_count as u64 * 16;

        let mirror_sampler = shared.mirror_sampler;
        let border_sampler = shared.border_sampler;
        let dwt_dsl = shared.dwt_dsl;
        let dwt_pl = shared.dwt_pl;
        let quant_dsl = shared.quant_dsl;
        let quant_pl = shared.quant_pl;
        let rdo_dsl = shared.rdo_dsl;
        let rdo_pl = shared.rdo_pl;
        let pack_dsl = shared.pack_dsl;
        let pack_pl = shared.pack_pl;
        let deq_dsl = shared.deq_dsl;
        let deq_pl = shared.deq_pl;

        // 3) 共享显存缓冲与金字塔
        let ssbo_rw = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let pyramid = WaveletPyramid::new(ctx.clone(), geometry, precision)?;
        let ref_pyramid = WaveletPyramid::new(ctx.clone(), geometry, precision)?;

        let slot_cw = VkBuf::new(ctx.clone(), slot_count * 4, ssbo_rw, false)?;
        let slot_off = VkBuf::new(ctx.clone(), slot_count * 4, ssbo_rw, false)?;
        let planes_payload = VkBuf::new(ctx.clone(), slot_count * 17 * 8 + 8, ssbo_rw, false)?;
        let slot_stats = VkBuf::new(ctx.clone(), slot_count * 64, ssbo_rw, false)?;

        let initial_profile = QuantProfile::for_pyropaco(&geometry.info, 0);
        let mut binfo_cpu = Vec::with_capacity(block_count);
        for band in &geometry.bands {
            let code = base_quant_code_with_profile(
                band.level,
                band.component,
                band.band,
                precision,
                initial_profile,
            );
            let word = (band.band as u32) | ((code as u32) << 8);
            binfo_cpu.resize(binfo_cpu.len() + band.block32_count as usize, word);
        }
        let block_info_stg = VkBuf::new(
            ctx.clone(),
            block_count as u64 * 4,
            vk::BufferUsageFlags::TRANSFER_SRC,
            true,
        )?;
        block_info_stg.write_slice(0, &binfo_cpu);
        let block_info = VkBuf::new(ctx.clone(), block_count as u64 * 4, ssbo_rw, false)?;

        let rdo_ops = VkBuf::new(
            ctx.clone(),
            128u64 * geometry.blocks_aligned as u64 * 2,
            ssbo_rw,
            false,
        )?;
        let bucket = VkBuf::new(ctx.clone(), 128 * 16 * 4, ssbo_rw, false)?;
        let consumed = VkBuf::new(ctx.clone(), 16, ssbo_rw, false)?;
        let quant = VkBuf::new(ctx.clone(), block_count as u64 * 4, ssbo_rw, false)?;
        let block_modes = VkBuf::new(ctx.clone(), block_count as u64 * 4, ssbo_rw, false)?;
        let prev_nonzero = VkBuf::new(ctx.clone(), block_count as u64 * 4, ssbo_rw, false)?;
        let prev_rdo_state = VkBuf::new(ctx.clone(), block_count as u64 * 4, ssbo_rw, false)?;

        let bitstream_capacity = (block_count * 2560).max(1 << 20);
        let band_count = geometry.bands.len() as u32;

        // 4) 描述符池
        let mut shared_dwt_count = 0u32;
        for level in 0..DECOMPOSITION_LEVELS {
            for c in 0..3 {
                if level > geometry.components[c].first_level {
                    shared_dwt_count += 1;
                }
            }
        }
        let per_ctx_dwt = if is_420 { 9 } else { 6 };
        let total_sets =
            shared_dwt_count + FRAME_CONTEXTS as u32 * (per_ctx_dwt + 2 + 2 * band_count);
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(total_sets * 2 + 16),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(total_sets + 16),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(total_sets * 14 + 32),
        ];
        let desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(total_sets)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| Error::Gpu(format!("vkCreateDescriptorPool(enc): {e:?}")))?;

        let alloc_sets = |layout: vk::DescriptorSetLayout, count: u32| -> Result<Vec<vk::DescriptorSet>> {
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
            .map_err(|e| Error::Gpu(format!("vkAllocateDescriptorSets(enc): {e:?}")))
        };

        // 5) 静态 dispatch 模板
        let mut shared_dwt_sets = alloc_sets(dwt_dsl, shared_dwt_count)?.into_iter();
        let mut static_ops = Vec::new();

        for level in 0..DECOMPOSITION_LEVELS {
            let mut first_in_level = true;
            // Mixed 模式下：level 0..1 输出为 R16_SFLOAT（FP32 SLM + 出口 RNE），
            // level 2..4 输出为 R32_SFLOAT，直接切到纯 Fp32 管线，零 FP16 截断。
            let level_precision =
                if precision == Precision::Mixed && !pyramid.level_is_f16(level) {
                    Precision::Fp32
                } else {
                    precision
                };
            for c in 0..3 {
                let comp = &geometry.components[c];
                if level < comp.first_level {
                    continue;
                }
                let is_first = level == comp.first_level;
                let aligned_w = geometry.aligned_width >> level;
                let aligned_h = geometry.aligned_height >> level;
                let (shared_set, slot, res_w, res_h, kind) = if is_first {
                    (
                        vk::DescriptorSet::null(),
                        OpSlot::FirstLevelDwt(c),
                        comp.width as u32,
                        comp.height as u32,
                        OpKind::DwtDc(level_precision),
                    )
                } else {
                    let set = shared_dwt_sets.next().expect("shared dwt set");
                    bind_dwt_set(
                        device,
                        set,
                        mirror_sampler,
                        pyramid.ll_views[c][level - 1].view,
                        vk::ImageLayout::GENERAL,
                        pyramid.layer_views[c][level].view,
                    );
                    (
                        set,
                        OpSlot::Shared,
                        aligned_w,
                        aligned_h,
                        OpKind::Dwt(level_precision),
                    )
                };
                let mut pc = [0u32; 16];
                pc[0] = res_w;
                pc[1] = res_h;
                pc[2] = (1.0f32 / res_w as f32).to_bits();
                pc[3] = (1.0f32 / res_h as f32).to_bits();
                pc[4] = aligned_w;
                pc[5] = aligned_h;
                static_ops.push(StaticOp {
                    kind,
                    layout: dwt_pl,
                    shared_set,
                    slot,
                    groups: [
                        aligned_w.div_ceil(32).max(1),
                        aligned_h.div_ceil(32).max(1),
                        1,
                    ],
                    push_constants: pc,
                    push_bytes: 24,
                    barrier_before: level > 0 && first_in_level,
                    wait_transfer_before: false,
                    timestamp: 0,
                });
                first_in_level = false;
            }
        }

        // Quant（大波段优先）
        let mut first_quant = true;
        for (band_idx, band) in geometry.bands.iter().enumerate().rev() {
            let quant_resolution = effective_quant_resolution_with_profile(
                band.level,
                band.component,
                band.band,
                precision,
                initial_profile,
            );
            let rdo_scale = csf::rdo_distortion_scale_with_profile(
                band.level,
                band.component,
                band.band,
                geometry.info.chroma,
                precision,
                initial_profile,
            ) * (1.0 / 256.0);
            let perceptual = csf::PerceptualBandParams::for_band(
                band.level,
                band.component,
                band.band,
                geometry.info.chroma,
            );
            let bx32 = band.width.div_ceil(32);
            let by32 = band.height.div_ceil(32);
            let mut pc = [0u32; 16];
            pc[0] = band.width as u32;
            pc[1] = band.height as u32;
            pc[2] = band.blocks_x_8 as u32;
            pc[3] = band.blocks_y_8 as u32;
            pc[4] = bx32 as u32;
            pc[5] = band.block32_start;
            pc[6] = quant_resolution.to_bits();
            pc[7] = rdo_scale.to_bits();
            pc[8] = (1.0f32 / band.width as f32).to_bits();
            pc[9] = (1.0f32 / band.height as f32).to_bits();
            pc[10] = band.band as u32;
            pc[11] = perceptual.norm_scale.to_bits();
            pc[12] = perceptual.mask_min.to_bits();
            pc[13] = perceptual.mask_thresh.to_bits();
            pc[14] = perceptual.edge_boost.to_bits();
            static_ops.push(StaticOp {
                kind: OpKind::Quant,
                layout: quant_pl,
                shared_set: vk::DescriptorSet::null(),
                slot: OpSlot::Quant(band_idx),
                groups: [bx32 as u32, by32 as u32, 1],
                push_constants: pc,
                push_bytes: 60,
                barrier_before: first_quant,
                wait_transfer_before: first_quant,
                timestamp: 0,
            });
            first_quant = false;
        }

        // RDO 3 阶段（20 B push constants：含 L1–L4 时域滞回块上界 `level1_end`）
        let mut rdo_pc = [0u32; 16];
        rdo_pc[0] = block_count as u32;
        rdo_pc[1] = geometry.block_index_shamt;
        rdo_pc[2] = geometry.block_count_per_subdivision;
        rdo_pc[3] = geometry.blocks_aligned;
        rdo_pc[4] = geometry.level1_end;
        static_ops.push(StaticOp {
            kind: OpKind::RdoAnalyze,
            layout: rdo_pl,
            shared_set: vk::DescriptorSet::null(),
            slot: OpSlot::Rdo,
            groups: [block_count as u32, 1, 1],
            push_constants: rdo_pc,
            push_bytes: 20,
            barrier_before: true,
            wait_transfer_before: false,
            timestamp: 0,
        });
        static_ops.push(StaticOp {
            kind: OpKind::RdoFinalize,
            layout: rdo_pl,
            shared_set: vk::DescriptorSet::null(),
            slot: OpSlot::Rdo,
            groups: [1, 1, 1],
            push_constants: [0; 16],
            push_bytes: 0,
            barrier_before: true,
            wait_transfer_before: false,
            timestamp: 0,
        });
        static_ops.push(StaticOp {
            kind: OpKind::RdoResolve,
            layout: rdo_pl,
            shared_set: vk::DescriptorSet::null(),
            slot: OpSlot::Rdo,
            groups: [2048, 1, 1],
            push_constants: rdo_pc,
            push_bytes: 20,
            barrier_before: true,
            wait_transfer_before: false,
            timestamp: 0,
        });

        // HT-PyroPaCo v2 Pack
        static_ops.push(StaticOp {
            kind: OpKind::Pack,
            layout: pack_pl,
            shared_set: vk::DescriptorSet::null(),
            slot: OpSlot::Pack,
            groups: [block_count.div_ceil(4).max(1) as u32, 1, 1],
            push_constants: [0; 16],
            push_bytes: 0,
            barrier_before: true,
            wait_transfer_before: false,
            timestamp: 0,
        });

        // TDC 闭环参考金字塔更新（仅在 track_ref == true 时录制）
        let mut first_upd = true;
        for (band_idx, band) in geometry.bands.iter().enumerate().rev() {
            let bx32 = band.width.div_ceil(32).max(1) as u32;
            let by32 = band.height.div_ceil(32).max(1) as u32;
            let mut pc = [0u32; 16];
            pc[0] = band.width as u32;
            pc[1] = band.height as u32;
            pc[2] = band.block32_start;
            pc[3] = bx32;
            pc[4] = block_count as u32;
            pc[5] = band.band as u32;
            static_ops.push(StaticOp {
                kind: if ref_pyramid.level_is_f16(band.level) {
                    OpKind::UpdateRefR16f
                } else {
                    OpKind::UpdateRefR32f
                },
                layout: deq_pl,
                shared_set: vk::DescriptorSet::null(),
                slot: OpSlot::UpdateRef(band_idx),
                groups: [bx32.div_ceil(4), by32, 1],
                push_constants: pc,
                push_bytes: 24,
                barrier_before: first_upd,
                wait_transfer_before: false,
                timestamp: 0,
            });
            first_upd = false;
        }

        // 阶段时间戳：1=DWT, 2=Quant, 3=RDO, 4=Pack
        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|o| matches!(o.kind, OpKind::Dwt(_) | OpKind::DwtDc(_)))
        {
            op.timestamp = 1;
        }
        if let Some(op) = static_ops.iter_mut().rev().find(|o| o.kind == OpKind::Quant) {
            op.timestamp = 2;
        }
        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|o| o.kind == OpKind::RdoResolve)
        {
            op.timestamp = 3;
        }
        if let Some(op) = static_ops.iter_mut().rev().find(|o| o.kind == OpKind::Pack) {
            op.timestamp = 4;
        }

        // 6) 创建双帧上下文
        let mut ctx_vec = Vec::with_capacity(FRAME_CONTEXTS);
        for _ in 0..FRAME_CONTEXTS {
            let input_staging = [
                VkBuf::new(
                    ctx.clone(),
                    (geometry.components[0].width * geometry.components[0].height) as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )?,
                VkBuf::new(
                    ctx.clone(),
                    (geometry.components[1].width * geometry.components[1].height) as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )?,
                VkBuf::new(
                    ctx.clone(),
                    (geometry.components[2].width * geometry.components[2].height) as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )?,
            ];
            let img_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
            let input_images = [
                VkImage::new(
                    ctx.clone(),
                    geometry.components[0].width as u32,
                    geometry.components[0].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    img_usage,
                )?,
                VkImage::new(
                    ctx.clone(),
                    geometry.components[1].width as u32,
                    geometry.components[1].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    img_usage,
                )?,
                VkImage::new(
                    ctx.clone(),
                    geometry.components[2].width as u32,
                    geometry.components[2].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    img_usage,
                )?,
            ];
            let input_views = [
                input_images[0].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
                input_images[1].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
                input_images[2].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
            ];

            let (uv_staging, uv_image, uv_cb_view, uv_cr_view) = if is_420 {
                let cw = geometry.components[1].width as u32;
                let ch = geometry.components[1].height as u32;
                let stg = VkBuf::new(
                    ctx.clone(),
                    (cw * ch * 2) as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )?;
                let img = VkImage::new(
                    ctx.clone(),
                    cw,
                    ch,
                    1,
                    1,
                    vk::Format::R8G8_UNORM,
                    img_usage,
                )?;
                let cb_v = img.create_swizzled_view(
                    vk::ImageViewType::TYPE_2D,
                    0,
                    1,
                    0,
                    1,
                    vk::ComponentSwizzle::R,
                )?;
                let cr_v = img.create_swizzled_view(
                    vk::ImageViewType::TYPE_2D,
                    0,
                    1,
                    0,
                    1,
                    vk::ComponentSwizzle::G,
                )?;
                (Some(stg), Some(img), Some(cb_v), Some(cr_v))
            } else {
                (None, None, None, None)
            };

            // 末尾多留 16 B 零填充供 ht_update_ref 64-bit 预读不越界
            let bitstream = VkBuf::new(
                ctx.clone(),
                (bitstream_capacity + 16) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            let bitstream_staging = VkBuf::new(
                ctx.clone(),
                bitstream_capacity as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;
            let meta_bytes = (block_count * std::mem::size_of::<GpuBlockMeta>()) as u64;
            let meta = VkBuf::new(
                ctx.clone(),
                meta_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            )?;
            let meta_staging = VkBuf::new(
                ctx.clone(),
                meta_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;
            let counter = VkBuf::new(
                ctx.clone(),
                16,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            )?;
            let counter_staging = VkBuf::new(
                ctx.clone(),
                16,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;
            let pack_params = VkBuf::new(ctx.clone(), 16, ssbo_rw, false)?;
            let pack_params_upload = VkBuf::new(
                ctx.clone(),
                16,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )?;
            let rdo_params = VkBuf::new(ctx.clone(), 16, ssbo_rw, false)?;
            let rdo_params_upload = VkBuf::new(
                ctx.clone(),
                16,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )?;
            let tdc_params = VkBuf::new(ctx.clone(), 16, ssbo_rw, false)?;
            let tdc_params_upload = VkBuf::new(
                ctx.clone(),
                16,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )?;

            let p_alloc = alloc_sets(dwt_dsl, 3)?;
            let dwt_planar_sets = [p_alloc[0], p_alloc[1], p_alloc[2]];
            for c in 0..3 {
                let fl = geometry.components[c].first_level;
                bind_dwt_set(
                    device,
                    dwt_planar_sets[c],
                    mirror_sampler,
                    input_views[c].view,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    pyramid.layer_views[c][fl].view,
                );
            }
            let dwt_nv12_sets = if is_420 {
                let n_alloc = alloc_sets(dwt_dsl, 3)?;
                let sets = [n_alloc[0], n_alloc[1], n_alloc[2]];
                let views = [
                    input_views[0].view,
                    uv_cb_view.as_ref().unwrap().view,
                    uv_cr_view.as_ref().unwrap().view,
                ];
                for c in 0..3 {
                    let fl = geometry.components[c].first_level;
                    bind_dwt_set(
                        device,
                        sets[c],
                        mirror_sampler,
                        views[c],
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        pyramid.layer_views[c][fl].view,
                    );
                }
                Some(sets)
            } else {
                None
            };
            let e_alloc = alloc_sets(dwt_dsl, 3)?;
            let dwt_ext_sets = [e_alloc[0], e_alloc[1], e_alloc[2]];

            let quant_sets = alloc_sets(quant_dsl, band_count)?;
            for (bi, band) in geometry.bands.iter().enumerate() {
                bind_quant_set(
                    device,
                    quant_sets[bi],
                    border_sampler,
                    pyramid.band_views[band.component][band.level][band.band].view,
                    &slot_cw,
                    &slot_off,
                    &planes_payload,
                    &slot_stats,
                    ref_pyramid.band_views[band.component][band.level][band.band].view,
                    &block_modes,
                    &prev_nonzero,
                    &tdc_params,
                    &shared.enc_lut,
                );
            }

            let update_ref_sets = alloc_sets(deq_dsl, band_count)?;
            for (bi, band) in geometry.bands.iter().enumerate() {
                bind_dequant_set(
                    device,
                    update_ref_sets[bi],
                    &bitstream,
                    &meta,
                    ref_pyramid.band_views[band.component][band.level][band.band].view,
                    &tdc_params,
                    &shared.dec_lut,
                );
            }

            let rdo_set = alloc_sets(rdo_dsl, 1)?[0];
            bind_ssbos(
                device,
                rdo_set,
                &[
                    &slot_stats,
                    &rdo_ops,
                    &bucket,
                    &consumed,
                    &quant,
                    &rdo_params,
                    &consumed,
                    &consumed,
                    &consumed,
                    &block_modes,
                    &prev_nonzero,
                    &prev_rdo_state,
                ],
            );

            let pack_set = alloc_sets(pack_dsl, 1)?[0];
            bind_ssbos(
                device,
                pack_set,
                &[
                    &slot_cw,
                    &slot_off,
                    &planes_payload,
                    &quant,
                    &block_info,
                    &shared.enc_lut,
                    &bitstream,
                    &meta,
                    &counter,
                    &block_modes,
                    &prev_nonzero,
                    &pack_params,
                    &slot_stats,
                    &prev_rdo_state,
                ],
            );

            let cmd_pool = unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(ctx.queue_family())
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .map_err(|e| Error::Gpu(format!("vkCreateCommandPool(enc): {e:?}")))?;
            let cbs = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(3),
                )
            }
            .map_err(|e| Error::Gpu(format!("vkAllocateCommandBuffers(enc): {e:?}")))?;
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(|e| Error::Gpu(format!("vkCreateFence(enc): {e:?}")))?;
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

            ctx_vec.push(EncodeContext {
                input_staging,
                uv_staging,
                input_images,
                input_views,
                uv_image,
                uv_cb_view,
                uv_cr_view,
                bitstream,
                bitstream_staging,
                meta,
                meta_staging,
                counter,
                counter_staging,
                pack_params,
                pack_params_upload,
                rdo_params,
                rdo_params_upload,
                tdc_params,
                tdc_params_upload,
                dwt_planar_sets,
                dwt_nv12_sets,
                dwt_ext_sets,
                quant_sets,
                update_ref_sets,
                rdo_set,
                pack_set,
                cmd_pool,
                upload_cmd: cbs[0],
                compute_cmd: cbs[1],
                copy_cmd: cbs[2],
                fence,
                query_pool,
                recorded_mode: None,
                in_flight: false,
                last_copy_bytes: 0,
                last_timestamps: [0; 8],
                last_gpu_time_us: 0.0,
            });
        }
        let contexts: [EncodeContext; FRAME_CONTEXTS] = ctx_vec.try_into().ok().expect("2 ctx");

        // 7) 一次性初始化上传常量表、清零持久化缓冲、转换金字塔到 GENERAL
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
            push_img(&mut img_barriers, &ref_pyramid.high_res);
            if let Some(low) = ref_pyramid.low_res.as_ref() {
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
                dev.cmd_fill_buffer(cmd, slot_cw.buffer, 0, slot_cw.size, 0);
                dev.cmd_fill_buffer(cmd, slot_stats.buffer, 0, slot_stats.size, 0);
                dev.cmd_fill_buffer(cmd, block_modes.buffer, 0, block_modes.size, 0);
                dev.cmd_fill_buffer(cmd, prev_nonzero.buffer, 0, prev_nonzero.size, 0);
                dev.cmd_fill_buffer(cmd, prev_rdo_state.buffer, 0, prev_rdo_state.size, 0);
                for c in &contexts {
                    dev.cmd_fill_buffer(
                        cmd,
                        c.bitstream.buffer,
                        bitstream_capacity as u64,
                        16,
                        0,
                    );
                }
                dev.cmd_copy_buffer(
                    cmd,
                    block_info_stg.buffer,
                    block_info.buffer,
                    &[vk::BufferCopy::default().size(block_info.size)],
                );
            }
        })?;

        Ok(Self {
            shared,
            ctx,
            precision,
            desc_pool,
            pyramid,
            ref_pyramid,
            slot_cw,
            slot_off,
            planes_payload,
            slot_stats,
            block_info,
            block_info_stg,
            rdo_ops,
            bucket,
            consumed,
            quant,
            block_modes,
            prev_nonzero,
            prev_rdo_state,
            reset_hysteresis: true,
            contexts,
            active_context: 0,
            next_tdc: GpuTdcFrame::default(),
            static_ops,
            geometry: geometry.clone(),
            quant_profile: initial_profile,
            components: geometry.components.clone(),
            block_count,
            bitstream_capacity,
            last_gpu_time_us: 0.0,
            last_timestamps: [0; 8],
            last_ht_blocks: 0,
            last_v1_blocks: 0,
        })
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

    /// 各阶段 GPU 耗时（微秒）：`[DWT, Quant, RDO, Pack, Other]`。
    pub fn stage_timings_us(&self) -> [f64; 5] {
        let p = self.ctx.info().timestamp_period as f64 / 1000.0;
        let ts = self.last_timestamps;
        let dwt = ts[1].saturating_sub(ts[0]) as f64 * p;
        let quant = ts[2].saturating_sub(ts[1]) as f64 * p;
        let rdo = ts[3].saturating_sub(ts[2]) as f64 * p;
        let pack = ts[4].saturating_sub(ts[3]) as f64 * p;
        let other = ts[5].saturating_sub(ts[4]) as f64 * p;
        [dwt, quant, rdo, pack, other]
    }

    pub fn last_block_counts(&self) -> (u32, u32) {
        (self.last_ht_blocks, self.last_v1_blocks)
    }

    pub fn set_frame_context(&mut self, context: usize) -> Result<()> {
        if context >= FRAME_CONTEXTS {
            return Err(Error::InvalidConfig(format!(
                "frame context {context} >= {FRAME_CONTEXTS}"
            )));
        }
        self.active_context = context;
        Ok(())
    }

    pub fn set_next_tdc_frame(&mut self, tdc: GpuTdcFrame) {
        self.next_tdc = tdc;
    }

    fn pipeline_for(&self, kind: OpKind) -> vk::Pipeline {
        match kind {
            OpKind::DwtDc(p) => self.shared.dwt_dc(p),
            OpKind::Dwt(p) => self.shared.dwt(p),
            OpKind::Quant => self.shared.p_quant,
            OpKind::RdoAnalyze => self.shared.p_rdo_analyze,
            OpKind::RdoFinalize => self.shared.p_rdo_finalize,
            OpKind::RdoResolve => self.shared.p_rdo_resolve,
            OpKind::Pack => self.shared.p_pack,
            OpKind::UpdateRefR16f => self.shared.p_upd_r16f,
            OpKind::UpdateRefR32f => self.shared.p_upd_r32f,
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
                    &mut ts[..6],
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .is_ok()
            {
                self.contexts[idx].last_timestamps = ts;
                let us = ts[5].saturating_sub(ts[0]) as f64
                    * (self.ctx.info().timestamp_period as f64)
                    / 1000.0;
                self.contexts[idx].last_gpu_time_us = us;
                self.last_timestamps = ts;
                self.last_gpu_time_us = us;
            }
        }
        Ok(())
    }

    pub fn encode(
        &mut self,
        frame: &YcbcrFrame,
        target_words: u32,
        sequence: u8,
    ) -> Result<GpuEncoded<'_>> {
        let planes = [
            frame.planes[0].data.as_slice(),
            frame.planes[1].data.as_slice(),
            frame.planes[2].data.as_slice(),
        ];
        let strides = [
            frame.planes[0].width,
            frame.planes[1].width,
            frame.planes[2].width,
        ];
        self.encode_planes(planes, strides, target_words, sequence)
    }

    pub fn encode_planes(
        &mut self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        target_words: u32,
        sequence: u8,
    ) -> Result<GpuEncoded<'_>> {
        let idx = self.active_context;
        self.ensure_context_idle(idx)?;

        let layout = &self.components;
        let upload = |(c, buf): (usize, &mut VkBuf)| {
            let w = layout[c].width;
            let h = layout[c].height;
            let dst = buf.as_bytes_mut();
            if strides[c] == w {
                dst[..w * h].copy_from_slice(&planes[c][..w * h]);
            } else {
                for y in 0..h {
                    let s = y * strides[c];
                    let d = y * w;
                    dst[d..d + w].copy_from_slice(&planes[c][s..s + w]);
                }
            }
            buf.flush_all();
        };
        // 大帧的三个平面使用互不重叠的映射缓冲区，并行上传。小帧避免调度开销。
        let staging = &mut self.contexts[idx].input_staging;
        if layout[0].width * layout[0].height >= 4 * 1024 * 1024 {
            staging.par_iter_mut().enumerate().for_each(upload);
        } else {
            staging.iter_mut().enumerate().for_each(upload);
        }

        self.record_upload_planar(idx)?;
        self.prepare_and_submit(idx, InputMode::Planar, target_words, sequence, None, None)?;
        self.complete_encode(idx)
    }

    pub fn encode_nv12(
        &mut self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_words: u32,
        sequence: u8,
    ) -> Result<GpuEncoded<'_>> {
        let idx = self.active_context;
        if self.contexts[idx].uv_staging.is_none() {
            return Err(Error::InvalidConfig(
                "encode_nv12 requires Chroma420 encoder".into(),
            ));
        }
        self.ensure_context_idle(idx)?;

        let yw = self.components[0].width;
        let yh = self.components[0].height;
        {
            let dst = self.contexts[idx].input_staging[0].as_bytes_mut();
            if y_stride == yw {
                dst[..yw * yh].copy_from_slice(&y[..yw * yh]);
            } else {
                for row in 0..yh {
                    dst[row * yw..(row + 1) * yw]
                        .copy_from_slice(&y[row * y_stride..row * y_stride + yw]);
                }
            }
        }
        self.contexts[idx].input_staging[0].flush_all();
        let uv_row_bytes = self.components[1].width * 2;
        let uvh = self.components[1].height;
        {
            let dst = self.contexts[idx]
                .uv_staging
                .as_mut()
                .unwrap()
                .as_bytes_mut();
            if uv_stride == uv_row_bytes {
                dst[..uv_row_bytes * uvh].copy_from_slice(&uv[..uv_row_bytes * uvh]);
            } else {
                for row in 0..uvh {
                    dst[row * uv_row_bytes..(row + 1) * uv_row_bytes]
                        .copy_from_slice(&uv[row * uv_stride..row * uv_stride + uv_row_bytes]);
                }
            }
        }
        self.contexts[idx].uv_staging.as_ref().unwrap().flush_all();

        self.record_upload_nv12(idx)?;
        self.prepare_and_submit(idx, InputMode::Nv12, target_words, sequence, None, None)?;
        self.complete_encode(idx)
    }

    pub fn encode_gpu(
        &mut self,
        src_views: &[&ExternalPlaneView; 3],
        target_words: u32,
        sequence: u8,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<GpuEncoded<'_>> {
        let idx = self.active_context;
        self.ensure_context_idle(idx)?;
        let device = self.ctx.device();
        for c in 0..3 {
            let fl = self.components[c].first_level;
            bind_dwt_set(
                device,
                self.contexts[idx].dwt_ext_sets[c],
                self.shared.mirror_sampler,
                src_views[c].view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                self.pyramid.layer_views[c][fl].view,
            );
        }
        self.prepare_and_submit(
            idx,
            InputMode::External,
            target_words,
            sequence,
            acquire,
            release,
        )?;
        self.complete_encode(idx)
    }

    fn record_upload_planar(&mut self, idx: usize) -> Result<()> {
        let device = self.ctx.device();
        let c = &self.contexts[idx];
        unsafe {
            device
                .reset_command_buffer(c.upload_cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("reset upload_cmd: {e:?}")))?;
            device
                .begin_command_buffer(
                    c.upload_cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| Error::Gpu(format!("begin upload_cmd: {e:?}")))?;

            let to_dst: [vk::ImageMemoryBarrier<'_>; 3] = std::array::from_fn(|i| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(c.input_images[i].image)
                    .subresource_range(c.input_images[i].full_range())
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            });
            device.cmd_pipeline_barrier(
                c.upload_cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );

            for i in 0..3 {
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: c.input_images[i].width,
                        height: c.input_images[i].height,
                        depth: 1,
                    });
                device.cmd_copy_buffer_to_image(
                    c.upload_cmd,
                    c.input_staging[i].buffer,
                    c.input_images[i].image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }

            let to_read: [vk::ImageMemoryBarrier<'_>; 3] = std::array::from_fn(|i| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(c.input_images[i].image)
                    .subresource_range(c.input_images[i].full_range())
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
            });
            device.cmd_pipeline_barrier(
                c.upload_cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_read,
            );
            device
                .end_command_buffer(c.upload_cmd)
                .map_err(|e| Error::Gpu(format!("end upload_cmd: {e:?}")))?;
        }
        Ok(())
    }

    fn record_upload_nv12(&mut self, idx: usize) -> Result<()> {
        let device = self.ctx.device();
        let c = &self.contexts[idx];
        let uv_img = c.uv_image.as_ref().unwrap();
        let uv_stg = c.uv_staging.as_ref().unwrap();
        unsafe {
            device
                .reset_command_buffer(c.upload_cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("reset upload_cmd(nv12): {e:?}")))?;
            device
                .begin_command_buffer(
                    c.upload_cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| Error::Gpu(format!("begin upload_cmd(nv12): {e:?}")))?;

            let imgs = [&c.input_images[0], uv_img];
            let to_dst: [vk::ImageMemoryBarrier<'_>; 2] = std::array::from_fn(|i| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(imgs[i].image)
                    .subresource_range(imgs[i].full_range())
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            });
            device.cmd_pipeline_barrier(
                c.upload_cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );

            let bufs = [c.input_staging[0].buffer, uv_stg.buffer];
            for i in 0..2 {
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: imgs[i].width,
                        height: imgs[i].height,
                        depth: 1,
                    });
                device.cmd_copy_buffer_to_image(
                    c.upload_cmd,
                    bufs[i],
                    imgs[i].image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }

            let to_read: [vk::ImageMemoryBarrier<'_>; 2] = std::array::from_fn(|i| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(imgs[i].image)
                    .subresource_range(imgs[i].full_range())
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
            });
            device.cmd_pipeline_barrier(
                c.upload_cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_read,
            );
            device
                .end_command_buffer(c.upload_cmd)
                .map_err(|e| Error::Gpu(format!("end upload_cmd(nv12): {e:?}")))?;
        }
        Ok(())
    }

    fn record_compute_cmd(
        &mut self,
        idx: usize,
        mode: InputMode,
        track_ref: bool,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        let device = self.ctx.device();
        let c = &self.contexts[idx];
        let cmd = c.compute_cmd;
        let is_ext = mode == InputMode::External;

        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("reset compute_cmd: {e:?}")))?;
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(if is_ext {
                        vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                    } else {
                        vk::CommandBufferUsageFlags::empty()
                    }),
                )
                .map_err(|e| Error::Gpu(format!("begin compute_cmd: {e:?}")))?;

            if let Some(op) = acquire {
                record_external_acquire(
                    device,
                    cmd,
                    self.ctx.queue_family(),
                    op,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ,
                );
            }

            if let Some(qp) = c.query_pool {
                device.cmd_reset_query_pool(cmd, qp, 0, 8);
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
            }

            // 1) 与首级 DWT 并行发射清零与动态参数拷贝
            device.cmd_fill_buffer(cmd, self.planes_payload.buffer, 0, 4, 0);
            device.cmd_fill_buffer(cmd, self.rdo_ops.buffer, 0, self.rdo_ops.size, 0);
            device.cmd_fill_buffer(cmd, self.bucket.buffer, 0, self.bucket.size, 0);
            device.cmd_fill_buffer(cmd, self.consumed.buffer, 0, self.consumed.size, 0);
            device.cmd_fill_buffer(cmd, self.quant.buffer, 0, self.quant.size, 0);
            device.cmd_fill_buffer(cmd, c.counter.buffer, 0, 16, 0);
            device.cmd_copy_buffer(
                cmd,
                c.pack_params_upload.buffer,
                c.pack_params.buffer,
                &[vk::BufferCopy::default().size(16)],
            );
            device.cmd_copy_buffer(
                cmd,
                c.rdo_params_upload.buffer,
                c.rdo_params.buffer,
                &[vk::BufferCopy::default().size(16)],
            );
            device.cmd_copy_buffer(
                cmd,
                c.tdc_params_upload.buffer,
                c.tdc_params.buffer,
                &[vk::BufferCopy::default().size(16)],
            );

            // 金字塔 UNDEFINED -> GENERAL 丢弃屏障
            let (nb, barriers) = self.pyramid.discard_barriers();
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers[..nb],
            );

            // 2) 录制 DWT → Quant → RDO → Pack → (可选 UpdateRef)
            let compute_barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            let quant_barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];

            let mut bound_pipeline = vk::Pipeline::null();
            for op in &self.static_ops {
                if matches!(op.slot, OpSlot::UpdateRef(_)) && !track_ref {
                    continue;
                }
                if op.barrier_before {
                    if op.wait_transfer_before {
                        device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER
                                | vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &quant_barrier,
                            &[],
                            &[],
                        );
                    } else {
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
                }
                let pipe = self.pipeline_for(op.kind);
                if pipe != bound_pipeline {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                    bound_pipeline = pipe;
                }
                let set = match op.slot {
                    OpSlot::Shared => op.shared_set,
                    OpSlot::FirstLevelDwt(comp) => match mode {
                        InputMode::Planar => c.dwt_planar_sets[comp],
                        InputMode::Nv12 => c.dwt_nv12_sets.as_ref().unwrap()[comp],
                        InputMode::External => c.dwt_ext_sets[comp],
                    },
                    OpSlot::Quant(bi) => c.quant_sets[bi],
                    OpSlot::Rdo => c.rdo_set,
                    OpSlot::Pack => c.pack_set,
                    OpSlot::UpdateRef(bi) => c.update_ref_sets[bi],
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

            // 3) 回读 meta & counter 到 staging
            let to_copy = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &to_copy,
                &[],
                &[],
            );
            device.cmd_copy_buffer(
                cmd,
                c.meta.buffer,
                c.meta_staging.buffer,
                &[vk::BufferCopy::default().size(c.meta.size)],
            );
            device.cmd_copy_buffer(
                cmd,
                c.counter.buffer,
                c.counter_staging.buffer,
                &[vk::BufferCopy::default().size(16)],
            );

            if let Some(op) = release {
                record_external_release(
                    device,
                    cmd,
                    self.ctx.queue_family(),
                    op,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ,
                );
            }

            if let Some(qp) = c.query_pool {
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 5);
            }

            device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Gpu(format!("end compute_cmd: {e:?}")))?;
        }
        self.contexts[idx].recorded_mode = if is_ext { None } else { Some((mode, track_ref)) };
        Ok(())
    }

    /// 按本帧 `target_words` 推导并应用自适应量化档位（档位未变时零开销直接返回）。
    fn apply_quant_profile_for_budget(&mut self, target_words: u32) -> Result<()> {
        let approx_target_bytes = (target_words as usize).saturating_mul(4)
            + uulan_pyrowave::bitstream::SEQUENCE_HEADER_SIZE;
        let profile = QuantProfile::for_pyropaco(&self.geometry.info, approx_target_bytes);
        if profile == self.quant_profile {
            return Ok(());
        }
        for i in 0..FRAME_CONTEXTS {
            self.ensure_context_idle(i)?;
        }

        let mut binfo_cpu = Vec::with_capacity(self.block_count);
        for band in &self.geometry.bands {
            let code = base_quant_code_with_profile(
                band.level,
                band.component,
                band.band,
                self.precision,
                profile,
            );
            let word = (band.band as u32) | ((code as u32) << 8);
            binfo_cpu.resize(binfo_cpu.len() + band.block32_count as usize, word);
        }
        self.block_info_stg.write_slice(0, &binfo_cpu);
        let src_buf = self.block_info_stg.buffer;
        let dst_buf = self.block_info.buffer;
        let copy_size = self.block_info.size;
        run_one_shot(&self.ctx, self.contexts[0].cmd_pool, |dev, cmd| unsafe {
            dev.cmd_copy_buffer(
                cmd,
                src_buf,
                dst_buf,
                &[vk::BufferCopy::default().size(copy_size)],
            );
        })?;

        for op in &mut self.static_ops {
            if let OpSlot::Quant(band_idx) = op.slot {
                let band = &self.geometry.bands[band_idx];
                let quant_resolution = effective_quant_resolution_with_profile(
                    band.level,
                    band.component,
                    band.band,
                    self.precision,
                    profile,
                );
                let rdo_scale = csf::rdo_distortion_scale_with_profile(
                    band.level,
                    band.component,
                    band.band,
                    self.geometry.info.chroma,
                    self.precision,
                    profile,
                ) * (1.0 / 256.0);
                op.push_constants[6] = quant_resolution.to_bits();
                op.push_constants[7] = rdo_scale.to_bits();
            }
        }
        for c in &mut self.contexts {
            c.recorded_mode = None;
        }
        self.quant_profile = profile;
        self.reset_hysteresis = true;
        Ok(())
    }

    pub fn reset_rdo_hysteresis(&mut self) {
        self.reset_hysteresis = true;
    }

    fn prepare_and_submit(
        &mut self,
        idx: usize,
        mode: InputMode,
        target_words: u32,
        sequence: u8,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        self.apply_quant_profile_for_budget(target_words)?;
        let tdc = self.next_tdc;
        let hyst_flags = if !tdc.is_tdc {
            1u32 | if self.reset_hysteresis { 2u32 } else { 0u32 }
        } else {
            0u32
        };
        self.reset_hysteresis = false;
        let cap_words = (self.bitstream_capacity / 4) as u32;
        self.contexts[idx].pack_params_upload.write_slice(
            0,
            &[
                self.block_count as u32,
                cap_words,
                (sequence & 7) as u32,
                u32::from(tdc.is_tdc),
            ],
        );
        self.contexts[idx]
            .rdo_params_upload
            .write_slice(0, &[target_words, hyst_flags, 0, 0]);
        self.contexts[idx].tdc_params_upload.write_slice(
            0,
            &[
                u32::from(tdc.is_tdc),
                tdc.refresh_start,
                tdc.refresh_end,
                tdc.hysteresis.to_bits(),
            ],
        );

        let need_record = mode == InputMode::External
            || self.contexts[idx].recorded_mode != Some((mode, tdc.track_ref));
        if need_record {
            self.record_compute_cmd(idx, mode, tdc.track_ref, acquire, release)?;
        }

        // 只有帧头的极小预算也要给 Vulkan 一个非零的复制区间。
        let pre_copy = (u64::from(target_words.max(1)) * 4).min(self.bitstream_capacity as u64);
        let device = self.ctx.device();
        let c = &self.contexts[idx];
        // 固定预算下复用每个上下文已录制的传输命令。
        if c.last_copy_bytes != pre_copy {
            unsafe {
                device
                    .reset_command_buffer(c.copy_cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| Error::Gpu(format!("reset copy_cmd: {e:?}")))?;
                device
                    .begin_command_buffer(c.copy_cmd, &vk::CommandBufferBeginInfo::default())
                    .map_err(|e| Error::Gpu(format!("begin copy_cmd: {e:?}")))?;
                device.cmd_copy_buffer(
                    c.copy_cmd,
                    c.bitstream.buffer,
                    c.bitstream_staging.buffer,
                    &[vk::BufferCopy::default().size(pre_copy)],
                );
                let host_b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                device.cmd_pipeline_barrier(
                    c.copy_cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &host_b,
                    &[],
                    &[],
                );
                device
                    .end_command_buffer(c.copy_cmd)
                    .map_err(|e| Error::Gpu(format!("end copy_cmd: {e:?}")))?;
            }
            self.contexts[idx].last_copy_bytes = pre_copy;
        }

        let c = &self.contexts[idx];
        let cmds_storage: [vk::CommandBuffer; 3];
        let cmds: &[vk::CommandBuffer] = if mode == InputMode::External {
            cmds_storage = [c.compute_cmd, c.copy_cmd, vk::CommandBuffer::null()];
            &cmds_storage[..2]
        } else {
            cmds_storage = [c.upload_cmd, c.compute_cmd, c.copy_cmd];
            &cmds_storage[..3]
        };
        submit_compute(
            &self.ctx,
            cmds,
            acquire,
            release,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            c.fence,
        )?;
        self.contexts[idx].in_flight = true;
        Ok(())
    }

    fn complete_encode(&mut self, idx: usize) -> Result<GpuEncoded<'_>> {
        self.ensure_context_idle(idx)?;
        let counter: [u32; 4] = {
            let s = self.contexts[idx].counter_staging.cast_slice::<u32>();
            [s[0], s[1], s[2], s[3]]
        };
        if counter[1] != 0 {
            return Err(Error::Gpu("HT-PyroPaCo GPU bitstream buffer overflow".into()));
        }
        let used_bytes = (counter[0] as usize * 4).min(self.bitstream_capacity);
        self.last_ht_blocks = counter[2];
        self.last_v1_blocks = counter[3];

        // 预算小于必要的 CLEAR 等固定开销时，按原 API 返回完整码流。
        let copied = self.contexts[idx].last_copy_bytes as usize;
        if used_bytes > copied {
            let extra = (used_bytes - copied) as u64;
            let src = self.contexts[idx].bitstream.buffer;
            let dst = self.contexts[idx].bitstream_staging.buffer;
            let pool = self.contexts[idx].cmd_pool;
            run_one_shot(&self.ctx, pool, |dev, cmd| {
                let region = vk::BufferCopy::default()
                    .src_offset(copied as u64)
                    .dst_offset(copied as u64)
                    .size(extra);
                let host_b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                unsafe {
                    dev.cmd_copy_buffer(cmd, src, dst, &[region]);
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &host_b,
                        &[],
                        &[],
                    );
                }
            })?;
        }

        let c = &self.contexts[idx];
        Ok(GpuEncoded {
            bitstream: &c.bitstream_staging.as_bytes()[..used_bytes],
            meta: &c.meta_staging.cast_slice::<GpuBlockMeta>()[..self.block_count],
            used_bytes,
            ht_blocks: counter[2],
            v1_fallback_blocks: counter[3],
        })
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

#[allow(clippy::too_many_arguments)]
fn bind_quant_set(
    device: &ash::Device,
    set: vk::DescriptorSet,
    border_sampler: vk::Sampler,
    band_view: vk::ImageView,
    slot_cw: &VkBuf,
    slot_off: &VkBuf,
    planes_payload: &VkBuf,
    slot_stats: &VkBuf,
    ref_view: vk::ImageView,
    block_modes: &VkBuf,
    prev_nonzero: &VkBuf,
    tdc_params: &VkBuf,
    enc_lut: &VkBuf,
) {
    let i_band = [vk::DescriptorImageInfo::default()
        .sampler(border_sampler)
        .image_view(band_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let i_ref = [vk::DescriptorImageInfo::default()
        .sampler(border_sampler)
        .image_view(ref_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let b1 = [vk::DescriptorBufferInfo::default()
        .buffer(slot_cw.buffer)
        .range(slot_cw.size)];
    let b2 = [vk::DescriptorBufferInfo::default()
        .buffer(slot_off.buffer)
        .range(slot_off.size)];
    let b3 = [vk::DescriptorBufferInfo::default()
        .buffer(planes_payload.buffer)
        .range(planes_payload.size)];
    let b4 = [vk::DescriptorBufferInfo::default()
        .buffer(slot_stats.buffer)
        .range(slot_stats.size)];
    let b6 = [vk::DescriptorBufferInfo::default()
        .buffer(block_modes.buffer)
        .range(block_modes.size)];
    let b7 = [vk::DescriptorBufferInfo::default()
        .buffer(prev_nonzero.buffer)
        .range(prev_nonzero.size)];
    let b8 = [vk::DescriptorBufferInfo::default()
        .buffer(tdc_params.buffer)
        .range(tdc_params.size)];
    let b9 = [vk::DescriptorBufferInfo::default()
        .buffer(enc_lut.buffer)
        .range(enc_lut.size)];

    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i_band),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b1),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b2),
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
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(5)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&i_ref),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(6)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b6),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(7)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b7),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(8)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b8),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(9)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b9),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn bind_dequant_set(
    device: &ash::Device,
    set: vk::DescriptorSet,
    bs: &VkBuf,
    meta: &VkBuf,
    coeff_view: vk::ImageView,
    frame_params: &VkBuf,
    dec_lut: &VkBuf,
) {
    let b0 = [vk::DescriptorBufferInfo::default()
        .buffer(bs.buffer)
        .range(bs.size)];
    let b1 = [vk::DescriptorBufferInfo::default()
        .buffer(meta.buffer)
        .range(meta.size)];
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

fn bind_ssbos(device: &ash::Device, set: vk::DescriptorSet, bufs: &[&VkBuf]) {
    let infos: Vec<vk::DescriptorBufferInfo> = bufs
        .iter()
        .map(|b| {
            vk::DescriptorBufferInfo::default()
                .buffer(b.buffer)
                .offset(0)
                .range(b.size)
        })
        .collect();
    let writes: Vec<vk::WriteDescriptorSet<'_>> = infos
        .iter()
        .enumerate()
        .map(|(i, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(info))
        })
        .collect();
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}
