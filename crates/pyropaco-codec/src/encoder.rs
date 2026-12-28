//! HT-PyroPaCo v2 帧编码器（统一 CPU / Vulkan Compute 后端接口，零冗余模式参数）。
//!
//! - 默认 `Acceleration::Auto`：启用 `vulkan` 特性时优先初始化端到端 Vulkan Compute 编码器
//!   （DWT → 融合 Quant+O(1) HT 率估 → RDO → HT-PyroPaCo v2 Pack → 可选 TDC 闭环更新），
//!   初始化失败时记录 [`Encoder::gpu_error`] 并静默降级至 CPU 路径；
//! - CPU 与 GPU 路径使用完全相同的 HT-PyroPaCo v2 码流格式，支持交叉编解码（CPU 编 GPU 解 / GPU 编 CPU 解）。

use std::sync::Arc;
#[cfg(feature = "vulkan")]
use std::sync::Mutex;

use rayon::prelude::*;
use rayon::ThreadPool;
use uulan_pyrowave::accel::{Acceleration, Precision};
use uulan_pyrowave::bitstream::{SequenceHeader, SEQUENCE_HEADER_SIZE};
use uulan_pyrowave::dwt::{forward_component, Band, WaveletComponent};
use uulan_pyrowave::error::{Error, Result};
use uulan_pyrowave::format::{ChromaSubsampling, Plane, VideoInfo, YcbcrFrame};
use uulan_pyrowave::geometry::Geometry;
use uulan_pyrowave::quant::block::{quantize_block_into, QuantizedBlock};
use uulan_pyrowave::quant::csf;
use uulan_pyrowave::quant::scale::{base_quant_code, decode_quant};
use uulan_pyrowave::rdo::{self, Block32Rate};
use uulan_pyrowave::{EncodedBlock, EncodedFrame, FrameEncoder, TdcConfig};

use crate::block_codec::{
    analyze_block32_rate, decode_block32_into_plane, pack_block32, pack_clear_block32,
    FLAG_MODE_HT_V2,
};

const BLOCK_MODE_INTRA: u8 = 0;
const BLOCK_MODE_TDC: u8 = 1;
const BLOCK_MODE_SKIP: u8 = 2;
const BLOCK_MODE_CLEAR: u8 = 3;

/// HT-PyroPaCo 编码器配置（与 `uulan_pyrowave::EncoderOptions` 对齐）。
#[derive(Clone, Default)]
pub struct EncoderOptions {
    /// 自定义 Rayon 线程池；`None` 使用全局池。
    pub thread_pool: Option<Arc<ThreadPool>>,
    /// 计算后端；默认 `Auto`（优先 Vulkan，初始化失败时自动降级 CPU）。
    pub acceleration: Acceleration,
    /// Vulkan 小波金字塔与 DWT 精度档位；默认 `Mixed`，CPU 路径恒为 `Fp32`。
    pub precision: Precision,
    /// 小波域时域差分编码（TDC）配置；默认关闭。
    pub tdc: TdcConfig,
    /// 可选 Windows DXGI 适配器 LUID（零拷贝互操作同卡匹配）。
    #[cfg(feature = "vulkan")]
    pub device_luid: Option<[u8; 8]>,
}

/// 最近一帧的编码统计。
#[derive(Clone, Copy, Debug, Default)]
pub struct EncodeStats {
    /// 本帧总输出块数（含 CLEAR）。
    pub total_blocks: usize,
    /// 采用 HT-PyroPaCo v2 编码的 32×32 块数。
    pub ht_blocks: usize,
    /// 自动回退到 v1 Raw 的 32×32 块数。
    pub v1_fallback_blocks: usize,
}

/// HT-PyroPaCo v2 帧编码器（实现 [`uulan_pyrowave::FrameEncoder`]）。
pub struct Encoder {
    info: VideoInfo,
    geometry: Geometry,
    options: EncoderOptions,
    sequence: u8,
    tdc_frame_idx: u64,
    force_keyframe: bool,
    last_frame_tdc: bool,
    last_stats: EncodeStats,
    ref_waves: Option<[WaveletComponent; 3]>,
    prev_nonzero: Vec<bool>,
    #[cfg(feature = "vulkan")]
    gpu: Mutex<Option<crate::gpu::GpuEncoder>>,
    #[cfg(feature = "vulkan")]
    gpu_error: Option<String>,
}

impl Encoder {
    /// 使用默认配置（`Acceleration::Auto`、`Precision::Mixed`）创建编码器。
    pub fn new(info: VideoInfo) -> Result<Self> {
        Self::with_options(info, EncoderOptions::default())
    }

    /// 使用调用方提供的 Rayon 线程池创建编码器。
    pub fn with_thread_pool(info: VideoInfo, pool: Arc<ThreadPool>) -> Result<Self> {
        Self::with_options(
            info,
            EncoderOptions {
                thread_pool: Some(pool),
                ..Default::default()
            },
        )
    }

    /// 按完整配置创建编码器并初始化选定的计算后端。
    pub fn with_options(info: VideoInfo, options: EncoderOptions) -> Result<Self> {
        let geometry = Geometry::new(info)?;
        #[cfg(feature = "vulkan")]
        let mut gpu = None;
        #[cfg(feature = "vulkan")]
        let mut gpu_error = None;
        #[cfg(feature = "vulkan")]
        if options.acceleration.allows_vulkan() {
            let gpu_res = match options.device_luid {
                Some(luid) => crate::gpu::GpuContext::for_luid_or_shared(luid)
                    .or_else(|_| crate::gpu::GpuContext::shared())
                    .and_then(|ctx| {
                        crate::gpu::GpuEncoder::with_context_and_precision(
                            ctx,
                            &geometry,
                            options.precision,
                        )
                    }),
                None => crate::gpu::GpuEncoder::with_precision(&geometry, options.precision),
            };
            match gpu_res {
                Ok(enc) => gpu = Some(enc),
                Err(err) => {
                    if options.acceleration.requires_vulkan() {
                        return Err(err);
                    }
                    gpu_error = Some(err.to_string());
                }
            }
        }
        let block_count = geometry.block_count as usize;
        Ok(Self {
            info,
            geometry,
            options,
            sequence: 0,
            tdc_frame_idx: 0,
            force_keyframe: true,
            last_frame_tdc: false,
            last_stats: EncodeStats::default(),
            ref_waves: None,
            prev_nonzero: vec![false; block_count],
            #[cfg(feature = "vulkan")]
            gpu: Mutex::new(gpu),
            #[cfg(feature = "vulkan")]
            gpu_error,
        })
    }

    pub fn info(&self) -> &VideoInfo {
        &self.info
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    pub fn sequence(&self) -> u8 {
        self.sequence
    }

    pub fn last_stats(&self) -> EncodeStats {
        self.last_stats
    }

    pub fn backend_name(&self) -> &'static str {
        #[cfg(feature = "vulkan")]
        if self.gpu.lock().map(|g| g.is_some()).unwrap_or(false) {
            return "vulkan";
        }
        "cpu"
    }

    pub fn precision(&self) -> Precision {
        #[cfg(feature = "vulkan")]
        if let Ok(g) = self.gpu.lock() {
            if let Some(gpu) = g.as_ref() {
                return gpu.precision();
            }
        }
        Precision::Fp32
    }

    pub fn gpu_name(&self) -> Option<String> {
        #[cfg(feature = "vulkan")]
        {
            self.gpu
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(|gpu| gpu.device_name().to_string()))
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    #[cfg(feature = "vulkan")]
    pub fn gpu_context(&self) -> Option<Arc<crate::gpu::GpuContext>> {
        self.gpu
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|gpu| gpu.context().clone()))
    }

    pub fn gpu_time_us(&self) -> Option<f64> {
        #[cfg(feature = "vulkan")]
        {
            self.gpu
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(crate::gpu::GpuEncoder::gpu_time_us))
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    /// 最近一帧各 GPU 阶段耗时（微秒）：`[DWT, Quant, RDO, Pack, Other]`。
    pub fn stage_timings_us(&self) -> Option<[f64; 5]> {
        #[cfg(feature = "vulkan")]
        {
            self.gpu
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(crate::gpu::GpuEncoder::stage_timings_us))
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    pub fn gpu_error(&self) -> Option<&str> {
        #[cfg(feature = "vulkan")]
        {
            self.gpu_error.as_deref()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    pub fn set_frame_context(&mut self, context: usize) -> Result<()> {
        #[cfg(feature = "vulkan")]
        {
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                return gpu.set_frame_context(context);
            }
        }
        if context >= 2 {
            return Err(Error::InvalidConfig(format!("frame context {context} >= 2")));
        }
        Ok(())
    }

    pub fn reset_sequence(&mut self) {
        self.sequence = 0;
        self.tdc_frame_idx = 0;
        self.force_keyframe = true;
        self.last_frame_tdc = false;
    }

    pub fn force_keyframe(&mut self) {
        self.force_keyframe = true;
        self.tdc_frame_idx = 0;
    }

    pub fn set_tdc_enabled(&mut self, enabled: bool) {
        if self.options.tdc.enabled != enabled {
            self.options.tdc.enabled = enabled;
            self.force_keyframe = true;
            self.tdc_frame_idx = 0;
        }
    }

    pub fn tdc_config(&self) -> TdcConfig {
        self.options.tdc
    }

    pub fn last_frame_was_tdc(&self) -> bool {
        self.last_frame_tdc
    }

    fn current_tdc_plan(&self) -> (bool, usize, usize) {
        if !self.options.tdc.enabled || self.force_keyframe {
            return (false, 0, 0);
        }
        let period = self.options.tdc.refresh_period as usize;
        if period == 0 {
            return (true, 0, 0);
        }
        let block_count = self.geometry.block_count as usize;
        let step = (self.tdc_frame_idx as usize) % period;
        let start = (step * block_count) / period;
        let end = ((step + 1) * block_count) / period;
        (true, start, end)
    }

    #[cfg(feature = "vulkan")]
    fn gpu_tdc_frame(&self) -> crate::gpu::GpuTdcFrame {
        let (is_tdc, refresh_start, refresh_end) = self.current_tdc_plan();
        crate::gpu::GpuTdcFrame {
            track_ref: self.options.tdc.enabled,
            is_tdc,
            refresh_start: refresh_start as u32,
            refresh_end: refresh_end as u32,
            hysteresis: self.options.tdc.energy_hysteresis,
        }
    }

    fn commit_encoded(&mut self, is_tdc: bool, stats: EncodeStats) {
        self.sequence = (self.sequence + 1) & 0x7;
        self.last_frame_tdc = is_tdc;
        self.last_stats = stats;
        if self.options.tdc.enabled {
            self.force_keyframe = false;
            self.tdc_frame_idx = self.tdc_frame_idx.wrapping_add(1);
        } else {
            self.force_keyframe = true;
            self.tdc_frame_idx = 0;
        }
    }

    fn validate_budget(target_bytes: usize) -> Result<u32> {
        if target_bytes < SEQUENCE_HEADER_SIZE {
            return Err(Error::BudgetTooSmall {
                minimum: SEQUENCE_HEADER_SIZE,
                requested: target_bytes,
            });
        }
        let aligned = target_bytes & !3;
        Ok((aligned.saturating_sub(SEQUENCE_HEADER_SIZE) / 4) as u32)
    }

    fn validate_planes(&self, planes: [&[u8]; 3], strides: [usize; 3], target_bytes: usize) -> Result<u32> {
        let tw = Self::validate_budget(target_bytes)?;
        for c in 0..3 {
            let comp = &self.geometry.components[c];
            if strides[c] < comp.width {
                return Err(Error::InvalidFrame("plane stride smaller than width".into()));
            }
            let need = if comp.height == 0 {
                0
            } else {
                (comp.height - 1) * strides[c] + comp.width
            };
            if planes[c].len() < need {
                return Err(Error::InvalidFrame("plane buffer too small".into()));
            }
        }
        Ok(tw)
    }

    fn validate_nv12(
        &self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_bytes: usize,
    ) -> Result<u32> {
        if self.info.chroma != ChromaSubsampling::Chroma420 {
            return Err(Error::InvalidConfig(
                "encode_nv12 requires Chroma420 video info".into(),
            ));
        }
        let tw = Self::validate_budget(target_bytes)?;
        let yw = self.geometry.components[0].width;
        let yh = self.geometry.components[0].height;
        let uvw = self.geometry.components[1].width * 2;
        let uvh = self.geometry.components[1].height;
        if y_stride < yw || (yh > 0 && y.len() < (yh - 1) * y_stride + yw) {
            return Err(Error::InvalidFrame("NV12 Y plane buffer too small".into()));
        }
        if uv_stride < uvw || (uvh > 0 && uv.len() < (uvh - 1) * uv_stride + uvw) {
            return Err(Error::InvalidFrame("NV12 UV plane buffer too small".into()));
        }
        Ok(tw)
    }

    /// 在硬字节预算下编码一帧（返回结构化 [`EncodedFrame`]）。
    pub fn encode(&mut self, frame: &YcbcrFrame, target_bytes: usize) -> Result<EncodedFrame> {
        frame.validate()?;
        if frame.info != self.info {
            return Err(Error::InvalidFrame(
                "frame video info does not match encoder".into(),
            ));
        }
        #[cfg_attr(not(feature = "vulkan"), allow(unused_variables))]
        let target_words = Self::validate_budget(target_bytes)?;
        let sequence = self.sequence;

        #[cfg(feature = "vulkan")]
        {
            let tdc_frame = self.gpu_tdc_frame();
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_tdc_frame(tdc_frame);
                let encoded = gpu.encode(frame, target_words, sequence)?;
                let (ef, stats) = gpu_to_encoded_frame(
                    &self.info,
                    &encoded,
                    sequence,
                    tdc_frame.is_tdc,
                    target_bytes,
                );
                drop(guard);
                self.commit_encoded(ef.sequence_header.tdc, stats);
                return Ok(ef);
            }
        }

        let pool = self.options.thread_pool.clone();
        let (encoded, stats) = match pool {
            Some(pool) => pool.install(|| self.encode_cpu_frame(frame, target_bytes, sequence)),
            None => self.encode_cpu_frame(frame, target_bytes, sequence),
        }?;
        self.commit_encoded(encoded.sequence_header.tdc, stats);
        Ok(encoded)
    }

    /// 零每块堆分配编码：将完整码流直接写入调用方复用的 `out` 缓冲。
    pub fn encode_into(
        &mut self,
        frame: &YcbcrFrame,
        target_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        frame.validate()?;
        if frame.info != self.info {
            return Err(Error::InvalidFrame(
                "frame video info does not match encoder".into(),
            ));
        }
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
        self.encode_planes_into(planes, strides, target_bytes, out)
    }

    /// 直接编码借用的 3-plane Y/Cb/Cr 切片并写入复用缓冲 `out`。
    pub fn encode_planes_into(
        &mut self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        target_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        #[cfg_attr(not(feature = "vulkan"), allow(unused_variables))]
        let target_words = self.validate_planes(planes, strides, target_bytes)?;
        let sequence = self.sequence;

        #[cfg(feature = "vulkan")]
        {
            let tdc_frame = self.gpu_tdc_frame();
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_tdc_frame(tdc_frame);
                let encoded = gpu.encode_planes(planes, strides, target_words, sequence)?;
                let (hdr, stats) =
                    gpu_write_bitstream(&self.info, &encoded, sequence, tdc_frame.is_tdc, out);
                drop(guard);
                self.commit_encoded(hdr.tdc, stats);
                return Ok(hdr);
            }
        }

        let frame = planes_to_ycbcr(&self.info, &self.geometry, planes, strides)?;
        let pool = self.options.thread_pool.clone();
        let (encoded, stats) = match pool {
            Some(pool) => pool.install(|| self.encode_cpu_frame(&frame, target_bytes, sequence)),
            None => self.encode_cpu_frame(&frame, target_bytes, sequence),
        }?;
        out.clear();
        encoded.write_to(out);
        let hdr = encoded.sequence_header;
        self.commit_encoded(hdr.tdc, stats);
        Ok(hdr)
    }

    /// 直接编码 4:2:0 NV12 平面并返回 [`EncodedFrame`]。
    pub fn encode_nv12(
        &mut self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_bytes: usize,
    ) -> Result<EncodedFrame> {
        #[cfg_attr(not(feature = "vulkan"), allow(unused_variables))]
        let target_words = self.validate_nv12(y, y_stride, uv, uv_stride, target_bytes)?;
        let sequence = self.sequence;

        #[cfg(feature = "vulkan")]
        {
            let tdc_frame = self.gpu_tdc_frame();
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_tdc_frame(tdc_frame);
                let encoded =
                    gpu.encode_nv12(y, y_stride, uv, uv_stride, target_words, sequence)?;
                let (ef, stats) = gpu_to_encoded_frame(
                    &self.info,
                    &encoded,
                    sequence,
                    tdc_frame.is_tdc,
                    target_bytes,
                );
                drop(guard);
                self.commit_encoded(ef.sequence_header.tdc, stats);
                return Ok(ef);
            }
        }

        let frame = nv12_to_ycbcr(&self.info, &self.geometry, y, y_stride, uv, uv_stride)?;
        let pool = self.options.thread_pool.clone();
        let (encoded, stats) = match pool {
            Some(pool) => pool.install(|| self.encode_cpu_frame(&frame, target_bytes, sequence)),
            None => self.encode_cpu_frame(&frame, target_bytes, sequence),
        }?;
        self.commit_encoded(encoded.sequence_header.tdc, stats);
        Ok(encoded)
    }

    /// 直接编码 4:2:0 NV12 平面并写入复用缓冲 `out`（GPU 路径零 CPU 解交错）。
    pub fn encode_nv12_into(
        &mut self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        #[cfg_attr(not(feature = "vulkan"), allow(unused_variables))]
        let target_words = self.validate_nv12(y, y_stride, uv, uv_stride, target_bytes)?;
        let sequence = self.sequence;

        #[cfg(feature = "vulkan")]
        {
            let tdc_frame = self.gpu_tdc_frame();
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_tdc_frame(tdc_frame);
                let encoded =
                    gpu.encode_nv12(y, y_stride, uv, uv_stride, target_words, sequence)?;
                let (hdr, stats) =
                    gpu_write_bitstream(&self.info, &encoded, sequence, tdc_frame.is_tdc, out);
                drop(guard);
                self.commit_encoded(hdr.tdc, stats);
                return Ok(hdr);
            }
        }

        let frame = nv12_to_ycbcr(&self.info, &self.geometry, y, y_stride, uv, uv_stride)?;
        let pool = self.options.thread_pool.clone();
        let (encoded, stats) = match pool {
            Some(pool) => pool.install(|| self.encode_cpu_frame(&frame, target_bytes, sequence)),
            None => self.encode_cpu_frame(&frame, target_bytes, sequence),
        }?;
        out.clear();
        encoded.write_to(out);
        let hdr = encoded.sequence_header;
        self.commit_encoded(hdr.tdc, stats);
        Ok(hdr)
    }

    /// 零拷贝编码外部 GPU 纹理（3 路只读平面视图）并写入复用缓冲 `out`。
    #[cfg(feature = "vulkan")]
    pub fn encode_gpu_into(
        &mut self,
        src_views: &[&crate::gpu::ExternalPlaneView; 3],
        target_bytes: usize,
        acquire: Option<&crate::gpu::GpuSyncOp>,
        release: Option<&crate::gpu::GpuSyncOp>,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        #[cfg_attr(not(feature = "vulkan"), allow(unused_variables))]
        let target_words = Self::validate_budget(target_bytes)?;
        let sequence = self.sequence;
        let tdc_frame = self.gpu_tdc_frame();
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
        let gpu = guard
            .as_mut()
            .ok_or_else(|| Error::Gpu("encode_gpu_into requires Vulkan backend".into()))?;
        gpu.set_next_tdc_frame(tdc_frame);
        let encoded = gpu.encode_gpu(src_views, target_words, sequence, acquire, release)?;
        let (hdr, stats) =
            gpu_write_bitstream(&self.info, &encoded, sequence, tdc_frame.is_tdc, out);
        drop(guard);
        self.commit_encoded(hdr.tdc, stats);
        Ok(hdr)
    }

    fn encode_cpu_frame(
        &mut self,
        frame: &YcbcrFrame,
        target_bytes: usize,
        sequence: u8,
    ) -> Result<(EncodedFrame, EncodeStats)> {
        let geometry = &self.geometry;
        let (is_tdc_frame, refresh_start, refresh_end) = self.current_tdc_plan();
        let hysteresis = self.options.tdc.energy_hysteresis;

        // 1) 三路分量并行前向 CDF 9/7 DWT
        let waves: Vec<WaveletComponent> = (0..3)
            .into_par_iter()
            .map(|c| {
                let geo = geometry.component(c);
                let padded = pad_plane_to_band(&frame.planes[c], geo.aligned_width, geo.aligned_height);
                forward_component(&padded, geo)
            })
            .collect::<Result<Vec<_>>>()?;

        let block_count = geometry.block_count as usize;
        let mut qblocks = vec![QuantizedBlock::default(); block_count * 16];
        let mut modes = vec![BLOCK_MODE_INTRA; block_count];

        // 2) 并行块量化（含 TDC L2 能量门控）
        let ref_waves_opt = self.ref_waves.as_ref();
        let prev_nz = &self.prev_nonzero;
        qblocks
            .par_chunks_mut(16)
            .zip(modes.par_iter_mut())
            .enumerate()
            .for_each(|(bi, (slots, mode_out))| {
                let layout = &geometry.blocks32[bi];
                let band = &geometry.bands[layout.band as usize];
                let plane = band_plane(&waves[band.component], band.level, band.band);
                let base_code = base_quant_code(band.level, band.component, band.band);
                let quant_res = 1.0 / decode_quant(base_code);
                let rdo_scale = csf::rdo_distortion_scale(
                    band.level,
                    band.component,
                    band.band,
                    geometry.info.chroma,
                ) * (1.0 / 256.0);

                let use_tdc = if is_tdc_frame {
                    let in_refresh = bi >= refresh_start && bi < refresh_end;
                    if in_refresh {
                        false
                    } else if let Some(rw) = ref_waves_opt {
                        let rplane = band_plane(&rw[band.component], band.level, band.band);
                        let bx0 = layout.x as usize * 32;
                        let by0 = layout.y as usize * 32;
                        let x_end = (bx0 + layout.width_8 as usize * 8).min(plane.width);
                        let y_end = (by0 + layout.height_8 as usize * 8).min(plane.height);
                        let mut intra_e = 0.0f32;
                        let mut diff_e = 0.0f32;
                        for y in by0..y_end {
                            let row = y * plane.width;
                            for x in bx0..x_end {
                                let w = plane.data[row + x];
                                let d = w - rplane.data[row + x];
                                intra_e += w * w;
                                diff_e += d * d;
                            }
                        }
                        diff_e <= intra_e * hysteresis
                    } else {
                        false
                    }
                } else {
                    false
                };

                let rplane_opt = if use_tdc {
                    ref_waves_opt.map(|rw| band_plane(&rw[band.component], band.level, band.band))
                } else {
                    None
                };

                let mut any_active = false;
                for sy in 0..layout.height_8 {
                    let y0 = (4 * layout.y + sy) as usize * 8;
                    for sx in 0..layout.width_8 {
                        let x0 = (4 * layout.x + sx) as usize * 8;
                        let slot = (sy * 4 + sx) as usize;
                        let mut coeffs = [0.0f32; 64];
                        for ly in 0..8usize {
                            let py = y0 + ly;
                            if py >= plane.height {
                                break;
                            }
                            let max_lx = (plane.width - x0).min(8);
                            let row = py * plane.width + x0;
                            if let Some(rp) = rplane_opt {
                                for lx in 0..max_lx {
                                    coeffs[ly * 8 + lx] = plane.data[row + lx] - rp.data[row + lx];
                                }
                            } else {
                                coeffs[ly * 8..ly * 8 + max_lx]
                                    .copy_from_slice(&plane.data[row..row + max_lx]);
                            }
                        }
                        quantize_block_into(&coeffs, quant_res, rdo_scale, &mut slots[slot]);
                        if slots[slot].code_word != 0 {
                            any_active = true;
                        }
                    }
                }

                if use_tdc {
                    *mode_out = if any_active {
                        BLOCK_MODE_TDC
                    } else {
                        BLOCK_MODE_SKIP
                    };
                } else if is_tdc_frame {
                    *mode_out = if any_active {
                        BLOCK_MODE_INTRA
                    } else if prev_nz[bi] {
                        BLOCK_MODE_CLEAR
                    } else {
                        BLOCK_MODE_SKIP
                    };
                } else {
                    *mode_out = BLOCK_MODE_INTRA;
                }
            });

        // 3) 并行 O(1) `nz(q)` 率失真曲线构建
        let rates: Vec<Block32Rate> = qblocks
            .par_chunks_exact(16)
            .enumerate()
            .map(|(bi, slots)| {
                if is_tdc_frame && matches!(modes[bi], BLOCK_MODE_SKIP | BLOCK_MODE_CLEAR) {
                    Block32Rate::default()
                } else {
                    let band = &geometry.bands[geometry.blocks32[bi].band as usize];
                    analyze_block32_rate(slots, band.band)
                }
            })
            .collect();

        // 4) 整帧全局 RDO
        let aligned_target = target_bytes & !3;
        let payload_target_bytes = aligned_target.saturating_sub(SEQUENCE_HEADER_SIZE);
        let clear_words: u64 = if is_tdc_frame {
            modes.iter().filter(|&&m| m == BLOCK_MODE_CLEAR).count() as u64 * 2
        } else {
            0
        };
        let target_words = ((payload_target_bytes / 4) as u64).saturating_sub(clear_words);
        let mut quant = rdo::resolve(
            &rates,
            geometry.block_index_shamt,
            geometry.blocks_aligned,
            target_words,
        )
        .quant;

        // 5) 并行 HT-PyroPaCo v2 打包（自动块级 v1 Raw 回退）
        let packed: Vec<Option<(EncodedBlock, bool, bool)>> = (0..block_count)
            .into_par_iter()
            .map(|bi| {
                let mode = if is_tdc_frame {
                    modes[bi]
                } else {
                    BLOCK_MODE_INTRA
                };
                if mode == BLOCK_MODE_SKIP {
                    return None;
                }
                if mode == BLOCK_MODE_CLEAR {
                    return Some((pack_clear_block32(bi as u32, sequence), false, true));
                }
                let q = quant[bi] as u32;
                if rates[bi].words[q as usize] == 0 {
                    if is_tdc_frame && mode == BLOCK_MODE_INTRA && prev_nz[bi] {
                        return Some((pack_clear_block32(bi as u32, sequence), false, true));
                    }
                    return None;
                }
                let layout = &geometry.blocks32[bi];
                let band = &geometry.bands[layout.band as usize];
                let is_tdc = mode == BLOCK_MODE_TDC;
                match pack_block32(
                    &qblocks[bi * 16..(bi + 1) * 16],
                    band,
                    bi as u32,
                    q,
                    sequence,
                    is_tdc,
                ) {
                    Some((blk, used_ht)) => Some((blk, used_ht, false)),
                    None => {
                        if is_tdc_frame && mode == BLOCK_MODE_INTRA && prev_nz[bi] {
                            Some((pack_clear_block32(bi as u32, sequence), false, true))
                        } else {
                            None
                        }
                    }
                }
            })
            .collect();

        let mut blocks = Vec::new();
        let mut ht_blocks = 0usize;
        let mut v1_fallback_blocks = 0usize;
        for (blk, used_ht, is_clear) in packed.into_iter().flatten() {
            if !is_clear {
                if used_ht {
                    ht_blocks += 1;
                } else {
                    v1_fallback_blocks += 1;
                }
            }
            blocks.push(blk);
        }

        // 6) 硬预算保护收口（按高频块倒序逐块 +1 q 重打包直至落入预算）
        let total_bytes: usize =
            SEQUENCE_HEADER_SIZE + blocks.iter().map(|b| b.bytes.len()).sum::<usize>();
        if total_bytes > target_bytes {
            let mut excess = total_bytes - target_bytes;
            let mut i = blocks.len();
            while excess > 0 && i > 0 {
                i -= 1;
                let bi = blocks[i].block_index as usize;
                if bi < geometry.critical_block_count() || quant[bi] >= 15 {
                    continue;
                }
                let old_len = blocks[i].bytes.len();
                if old_len <= 8 {
                    continue;
                }
                let new_q = quant[bi] + 1;
                quant[bi] = new_q;
                let layout = &geometry.blocks32[bi];
                let band = &geometry.bands[layout.band as usize];
                let is_tdc = is_tdc_frame && modes[bi] == BLOCK_MODE_TDC;
                match pack_block32(
                    &qblocks[bi * 16..(bi + 1) * 16],
                    band,
                    bi as u32,
                    new_q as u32,
                    sequence,
                    is_tdc,
                ) {
                    Some((new_blk, _)) => {
                        let new_len = new_blk.bytes.len();
                        if new_len < old_len {
                            excess = excess.saturating_sub(old_len - new_len);
                            blocks[i] = new_blk;
                        }
                    }
                    None => {
                        if is_tdc_frame && modes[bi] == BLOCK_MODE_INTRA && prev_nz[bi] {
                            let clear_blk = pack_clear_block32(bi as u32, sequence);
                            excess = excess.saturating_sub(old_len.saturating_sub(clear_blk.bytes.len()));
                            blocks[i] = clear_blk;
                        } else {
                            excess = excess.saturating_sub(old_len);
                            blocks.remove(i);
                        }
                    }
                }
            }
            ht_blocks = 0;
            v1_fallback_blocks = 0;
            for blk in &blocks {
                if blk.bytes.len() > 8 {
                    if blk.bytes[8] == FLAG_MODE_HT_V2 {
                        ht_blocks += 1;
                    } else {
                        v1_fallback_blocks += 1;
                    }
                }
            }
        }

        // 7) TDC 闭环参考金字塔更新
        if self.options.tdc.enabled {
            let ref_waves = self.ref_waves.get_or_insert_with(|| {
                [
                    WaveletComponent::zero(geometry.component(0)),
                    WaveletComponent::zero(geometry.component(1)),
                    WaveletComponent::zero(geometry.component(2)),
                ]
            });
            if !is_tdc_frame {
                for comp in ref_waves.iter_mut() {
                    for lvl in comp.levels.iter_mut().flatten() {
                        if let Some(ll) = lvl.ll.as_mut() {
                            ll.data.fill(0.0);
                        }
                        lvl.hl.data.fill(0.0);
                        lvl.lh.data.fill(0.0);
                        lvl.hh.data.fill(0.0);
                    }
                }
                self.prev_nonzero.fill(false);
            }
            for blk in &blocks {
                let bi = blk.block_index as usize;
                let layout = &geometry.blocks32[bi];
                let band = &geometry.bands[layout.band as usize];
                let plane = band_plane_mut(&mut ref_waves[band.component], band.level, band.band);
                decode_block32_into_plane(&blk.bytes, layout, band, is_tdc_frame, plane)?;
                self.prev_nonzero[bi] = blk.bytes.len() > 8;
            }
        }

        let stats = EncodeStats {
            total_blocks: blocks.len(),
            ht_blocks,
            v1_fallback_blocks,
        };
        let sequence_header =
            SequenceHeader::with_tdc(&self.info, sequence, blocks.len() as u32, is_tdc_frame);
        Ok((
            EncodedFrame {
                sequence_header,
                blocks,
                target_bytes,
            },
            stats,
        ))
    }
}

impl FrameEncoder for Encoder {
    fn info(&self) -> &VideoInfo {
        Encoder::info(self)
    }

    fn encode(&mut self, frame: &YcbcrFrame, target_bytes: usize) -> Result<EncodedFrame> {
        Encoder::encode(self, frame, target_bytes)
    }
}

#[cfg(feature = "vulkan")]
fn gpu_to_encoded_frame(
    info: &VideoInfo,
    encoded: &crate::gpu::GpuEncoded<'_>,
    sequence: u8,
    is_tdc: bool,
    target_bytes: usize,
) -> (EncodedFrame, EncodeStats) {
    let mut blocks = Vec::new();
    for (bi, m) in encoded.meta.iter().enumerate() {
        if m.payload_words < 2 {
            continue;
        }
        let s = m.offset_words as usize * 4;
        let len = m.payload_words as usize * 4;
        if s + len <= encoded.bitstream.len() {
            blocks.push(EncodedBlock {
                block_index: bi as u32,
                bytes: encoded.bitstream[s..s + len].to_vec(),
            });
        }
    }
    let stats = EncodeStats {
        total_blocks: blocks.len(),
        ht_blocks: encoded.ht_blocks as usize,
        v1_fallback_blocks: encoded.v1_fallback_blocks as usize,
    };
    let sequence_header = SequenceHeader::with_tdc(info, sequence, blocks.len() as u32, is_tdc);
    (
        EncodedFrame {
            sequence_header,
            blocks,
            target_bytes,
        },
        stats,
    )
}

#[cfg(feature = "vulkan")]
fn gpu_write_bitstream(
    info: &VideoInfo,
    encoded: &crate::gpu::GpuEncoded<'_>,
    sequence: u8,
    is_tdc: bool,
    out: &mut Vec<u8>,
) -> (SequenceHeader, EncodeStats) {
    let active_blocks = encoded
        .meta
        .iter()
        .filter(|m| m.payload_words >= 2)
        .count();
    let hdr = SequenceHeader::with_tdc(info, sequence, active_blocks as u32, is_tdc);
    out.clear();
    out.reserve(SEQUENCE_HEADER_SIZE + encoded.used_bytes);
    out.extend_from_slice(&hdr.to_bytes());
    for m in encoded.meta {
        if m.payload_words < 2 {
            continue;
        }
        let s = m.offset_words as usize * 4;
        let len = m.payload_words as usize * 4;
        if s + len <= encoded.bitstream.len() {
            out.extend_from_slice(&encoded.bitstream[s..s + len]);
        }
    }
    let stats = EncodeStats {
        total_blocks: active_blocks,
        ht_blocks: encoded.ht_blocks as usize,
        v1_fallback_blocks: encoded.v1_fallback_blocks as usize,
    };
    (hdr, stats)
}

fn planes_to_ycbcr(
    info: &VideoInfo,
    geometry: &Geometry,
    planes: [&[u8]; 3],
    strides: [usize; 3],
) -> Result<YcbcrFrame> {
    let mut out = Vec::with_capacity(3);
    for c in 0..3 {
        let w = geometry.components[c].width;
        let h = geometry.components[c].height;
        let mut data = vec![0u8; w * h];
        if strides[c] == w {
            data.copy_from_slice(&planes[c][..w * h]);
        } else {
            for y in 0..h {
                data[y * w..(y + 1) * w]
                    .copy_from_slice(&planes[c][y * strides[c]..y * strides[c] + w]);
            }
        }
        out.push(Plane::with_data(w, h, data)?);
    }
    YcbcrFrame::new(*info, out.try_into().unwrap())
}

fn nv12_to_ycbcr(
    info: &VideoInfo,
    geometry: &Geometry,
    y: &[u8],
    y_stride: usize,
    uv: &[u8],
    uv_stride: usize,
) -> Result<YcbcrFrame> {
    let yw = geometry.components[0].width;
    let yh = geometry.components[0].height;
    let mut y_data = vec![0u8; yw * yh];
    if y_stride == yw {
        y_data.copy_from_slice(&y[..yw * yh]);
    } else {
        for r in 0..yh {
            y_data[r * yw..(r + 1) * yw].copy_from_slice(&y[r * y_stride..r * y_stride + yw]);
        }
    }
    let cw = geometry.components[1].width;
    let ch = geometry.components[1].height;
    let mut cb_data = vec![0u8; cw * ch];
    let mut cr_data = vec![0u8; cw * ch];
    for r in 0..ch {
        let row = &uv[r * uv_stride..r * uv_stride + cw * 2];
        for x in 0..cw {
            cb_data[r * cw + x] = row[x * 2];
            cr_data[r * cw + x] = row[x * 2 + 1];
        }
    }
    YcbcrFrame::new(
        *info,
        [
            Plane::with_data(yw, yh, y_data)?,
            Plane::with_data(cw, ch, cb_data)?,
            Plane::with_data(cw, ch, cr_data)?,
        ],
    )
}

fn pad_plane_to_band(plane: &Plane, aligned_w: usize, aligned_h: usize) -> Band {
    let mut data = vec![0.0f32; aligned_w * aligned_h];
    data.par_chunks_mut(aligned_w)
        .enumerate()
        .for_each(|(y, dst)| {
            let sy = y.min(plane.height - 1);
            let src_row = sy * plane.width;
            for (x, out) in dst.iter_mut().enumerate() {
                let sx = x.min(plane.width - 1);
                *out = plane.data[src_row + sx] as f32 / 255.0 - 0.5;
            }
        });
    Band {
        width: aligned_w,
        height: aligned_h,
        data,
    }
}

fn band_plane<'a>(wave: &'a WaveletComponent, level: usize, band: usize) -> &'a Band {
    let lvl = wave.level(level);
    match band {
        0 => lvl.ll.as_ref().expect("LL missing"),
        1 => &lvl.hl,
        2 => &lvl.lh,
        3 => &lvl.hh,
        _ => unreachable!(),
    }
}

fn band_plane_mut<'a>(wave: &'a mut WaveletComponent, level: usize, band: usize) -> &'a mut Band {
    let lvl = wave.level_mut(level);
    match band {
        0 => lvl.ll.as_mut().expect("LL missing"),
        1 => &mut lvl.hl,
        2 => &mut lvl.lh,
        3 => &mut lvl.hh,
        _ => unreachable!(),
    }
}
