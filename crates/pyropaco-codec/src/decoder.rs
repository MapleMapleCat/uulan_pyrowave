//! HT-PyroPaCo v2 帧解码器与抗丢包收包聚合器（统一 CPU / Vulkan Compute 后端接口）。
//!
//! - 默认 `Acceleration::Auto`：启用 `vulkan` 特性时优先走端到端 Vulkan Compute 解码
//!   （直写 2D Tiled 金字塔 `ht_dequant.comp` → 5 级 `idwt.comp` → 宿主回读 / 外部零拷贝输出），
//!   初始化失败时自动降级 CPU；
//! - 完整支持双帧异步上下文（`take_frame_async` / `complete_frame_into`）、零分配（`take_frame_into` /
//!   `take_frame_with`）、外部 GPU 纹理零拷贝（`take_frame_gpu` / `take_frame_gpu_nv12` / `take_frame_gpu_rgba`）、
//!   乱序/重复包/3-bit sequence 回绕、`allow_partial` 与 TDC 增量重建。

use std::sync::Arc;
#[cfg(feature = "vulkan")]
use std::sync::Mutex;

use rayon::prelude::*;
use rayon::ThreadPool;
use uulan_pyrowave::accel::{Acceleration, Precision};
use uulan_pyrowave::bitstream::{
    is_extended_header, BlockHeader, SequenceHeader, BLOCK_HEADER_SIZE, BLOCK_OFFSET_EMPTY,
    SEQUENCE_HEADER_SIZE,
};
use uulan_pyrowave::dwt::{inverse_component, Band, WaveletComponent};
use uulan_pyrowave::error::{Error, Result};
use uulan_pyrowave::format::{Plane, VideoInfo};
use uulan_pyrowave::geometry::Geometry;
use uulan_pyrowave::{DecodedFrame, FrameDecoder, PushStatus};

use crate::block_codec::{decode_block32_into_plane, FLAG_MODE_HT_V2};

/// HT-PyroPaCo 解码器配置（与 `uulan_pyrowave::DecoderOptions` 对齐）。
#[derive(Clone, Debug, Default)]
pub struct DecoderOptions {
    /// 自定义 Rayon 线程池；`None` 使用全局池。
    pub thread_pool: Option<Arc<ThreadPool>>,
    /// 严格模式：结构损坏的块直接报错；默认 `false`（损坏块按缺失/全零容错处理）。
    pub strict: bool,
    /// 计算后端；默认 `Auto`（优先 Vulkan，失败自动降级 CPU）。
    pub acceleration: Acceleration,
    /// Vulkan 小波金字塔与 iDWT 精度档位；默认 `Mixed`，CPU 路径恒为 `Fp32`。
    pub precision: Precision,
    /// 可选 Windows DXGI 适配器 LUID（零拷贝互操作同卡匹配）。
    #[cfg(feature = "vulkan")]
    pub device_luid: Option<[u8; 8]>,
}

/// HT-PyroPaCo v2 帧解码器（实现 [`uulan_pyrowave::FrameDecoder`]）。
pub struct Decoder {
    info: VideoInfo,
    geometry: Geometry,
    options: DecoderOptions,
    active_sequence: Option<u8>,
    expected_blocks: Option<u32>,
    is_tdc_frame: bool,
    received_blocks: u32,
    received_critical: u32,
    payload_buf: Vec<u8>,
    block_offsets: Vec<u32>,
    block_lens: Vec<u32>,
    waves: Option<[WaveletComponent; 3]>,
    has_reference: bool,
    cpu_async_slots: [Option<[Plane; 3]>; 2],
    #[cfg(feature = "vulkan")]
    gpu: Mutex<Option<crate::gpu::GpuDecoder>>,
    #[cfg(feature = "vulkan")]
    gpu_error: Option<String>,
}

impl Decoder {
    /// 创建默认配置解码器（`Acceleration::Auto`、`Precision::Mixed`）。
    pub fn new(info: VideoInfo) -> Result<Self> {
        Self::with_options(info, DecoderOptions::default())
    }

    /// 按完整配置创建解码器并初始化计算后端。
    pub fn with_options(info: VideoInfo, options: DecoderOptions) -> Result<Self> {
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
                        crate::gpu::GpuDecoder::with_context_and_precision(
                            ctx,
                            &geometry,
                            options.precision,
                        )
                    }),
                None => crate::gpu::GpuDecoder::with_precision(&geometry, options.precision),
            };
            match gpu_res {
                Ok(dec) => gpu = Some(dec),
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
            active_sequence: None,
            expected_blocks: None,
            is_tdc_frame: false,
            received_blocks: 0,
            received_critical: 0,
            payload_buf: Vec::with_capacity(256 * 1024),
            block_offsets: vec![BLOCK_OFFSET_EMPTY; block_count],
            block_lens: vec![0; block_count],
            waves: None,
            has_reference: false,
            cpu_async_slots: [None, None],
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

    pub fn sequence(&self) -> Option<u8> {
        self.active_sequence
    }

    pub fn received_blocks(&self) -> usize {
        self.received_blocks as usize
    }

    pub fn total_blocks(&self) -> u32 {
        self.expected_blocks.unwrap_or(0)
    }

    pub fn current_frame_is_tdc(&self) -> bool {
        self.is_tdc_frame
    }

    pub fn has_valid_reference(&self) -> bool {
        self.has_reference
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
                .and_then(|g| g.as_ref().map(crate::gpu::GpuDecoder::gpu_time_us))
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    /// 最近一帧各 GPU 阶段耗时（微秒）：`[Dequant, iDWT, Readback, Other]`。
    pub fn stage_timings_us(&self) -> Option<[f64; 4]> {
        #[cfg(feature = "vulkan")]
        {
            self.gpu
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(crate::gpu::GpuDecoder::stage_timings_us))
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

    /// 清空当前帧收包状态与 TDC 参考缓存。
    pub fn reset(&mut self) {
        self.clear_frame_state();
        self.active_sequence = None;
        self.has_reference = false;
        self.cpu_async_slots = [None, None];
        if let Some(waves) = self.waves.as_mut() {
            for comp in waves.iter_mut() {
                for lvl in comp.levels.iter_mut().flatten() {
                    if let Some(ll) = lvl.ll.as_mut() {
                        ll.data.fill(0.0);
                    }
                    lvl.hl.data.fill(0.0);
                    lvl.lh.data.fill(0.0);
                    lvl.hh.data.fill(0.0);
                }
            }
        }
    }

    fn clear_frame_state(&mut self) {
        self.expected_blocks = None;
        self.is_tdc_frame = false;
        self.received_blocks = 0;
        self.received_critical = 0;
        self.payload_buf.clear();
        self.block_offsets.fill(BLOCK_OFFSET_EMPTY);
        self.block_lens.fill(0);
    }

    fn classify_sequence(&mut self, seq: u8, status: &mut PushStatus) -> SeqOrder {
        match self.active_sequence {
            None => {
                self.active_sequence = Some(seq);
                status.sequence_restart = true;
                SeqOrder::Current
            }
            Some(cur) => {
                let diff = seq.wrapping_sub(cur) & 0x7;
                if diff == 0 {
                    SeqOrder::Current
                } else if diff <= 3 {
                    self.clear_frame_state();
                    self.active_sequence = Some(seq);
                    status.sequence_restart = true;
                    SeqOrder::Current
                } else {
                    status.stale = true;
                    SeqOrder::Stale
                }
            }
        }
    }

    /// 喂入单个或多个顺序拼接的包（`SequenceHeader` 与 32×32 块包可任意交错/乱序）。
    pub fn push_packet(&mut self, data: &[u8]) -> Result<PushStatus> {
        let mut status = PushStatus::default();
        let mut offset = 0usize;
        let critical_count = self.geometry.critical_block_count() as u32;
        let total_block_slots = self.geometry.block_count;

        while offset + 4 <= data.len() {
            let slice = &data[offset..];
            if is_extended_header(slice) {
                if slice.len() < SEQUENCE_HEADER_SIZE {
                    if self.options.strict {
                        return Err(Error::InvalidBitstream("truncated sequence header"));
                    }
                    break;
                }
                let seq_hdr = match SequenceHeader::from_bytes(slice) {
                    Ok(h) => h,
                    Err(e) => {
                        if self.options.strict {
                            return Err(e);
                        }
                        break;
                    }
                };
                if seq_hdr.info() != self.info {
                    if self.options.strict {
                        return Err(Error::InvalidBitstream(
                            "sequence header video info mismatch",
                        ));
                    }
                    offset += SEQUENCE_HEADER_SIZE;
                    status.bytes_consumed = offset;
                    continue;
                }
                if self.classify_sequence(seq_hdr.sequence, &mut status) == SeqOrder::Current {
                    self.expected_blocks = Some(seq_hdr.total_blocks);
                    self.is_tdc_frame = seq_hdr.tdc;
                }
                offset += SEQUENCE_HEADER_SIZE;
                status.bytes_consumed = offset;
            } else {
                if slice.len() < BLOCK_HEADER_SIZE {
                    if self.options.strict {
                        return Err(Error::InvalidBitstream("truncated block header"));
                    }
                    break;
                }
                let hdr = BlockHeader::from_bytes(slice)?;
                let pkt_bytes = hdr.payload_words as usize * 4;
                if pkt_bytes < BLOCK_HEADER_SIZE || offset + pkt_bytes > data.len() {
                    if self.options.strict {
                        return Err(Error::InvalidBitstream("truncated block payload"));
                    }
                    break;
                }
                if hdr.block_index >= total_block_slots {
                    if self.options.strict {
                        return Err(Error::InvalidBitstream("block_index out of range"));
                    }
                    offset += pkt_bytes;
                    status.bytes_consumed = offset;
                    continue;
                }

                if self.classify_sequence(hdr.sequence, &mut status) == SeqOrder::Current {
                    let bi = hdr.block_index as usize;
                    if self.block_offsets[bi] != BLOCK_OFFSET_EMPTY {
                        status.duplicate_blocks += 1;
                    } else {
                        let start = self.payload_buf.len() as u32;
                        self.payload_buf.extend_from_slice(&slice[..pkt_bytes]);
                        self.block_offsets[bi] = start;
                        self.block_lens[bi] = pkt_bytes as u32;
                        self.received_blocks += 1;
                        if hdr.block_index < critical_count {
                            self.received_critical += 1;
                        }
                        status.new_blocks += 1;
                    }
                }

                offset += pkt_bytes;
                status.bytes_consumed = offset;
            }
        }

        if self.options.strict && offset != data.len() {
            return Err(Error::InvalidBitstream("trailing bytes in packet"));
        }
        Ok(status)
    }

    /// 判断当前帧是否满足出帧条件。
    pub fn frame_ready(&self, allow_partial: bool) -> bool {
        if self.active_sequence.is_none() {
            return false;
        }
        let Some(expected) = self.expected_blocks else {
            return false;
        };
        if self.is_tdc_frame && !self.has_reference {
            return false;
        }
        if self.received_blocks >= expected {
            return true;
        }
        if !allow_partial {
            return false;
        }
        if !self.is_tdc_frame {
            let crit = self.geometry.critical_block_count() as u32;
            let crit_expected = crit.min(expected);
            if self.received_critical < crit_expected {
                return false;
            }
        }
        expected == 0 || (self.received_blocks as u64) * 10 > (expected as u64) * 9
    }

    fn validate_strict_headers(&self) -> Result<()> {
        if !self.options.strict {
            return Ok(());
        }
        for (bi, &off) in self.block_offsets.iter().enumerate() {
            if off == BLOCK_OFFSET_EMPTY {
                continue;
            }
            let s = off as usize;
            let len = self.block_lens[bi] as usize;
            let pkt = &self.payload_buf[s..s + len];
            let hdr = BlockHeader::from_bytes(pkt)?;
            if hdr.ballot != 0 {
                if pkt.len() < BLOCK_HEADER_SIZE + 1 {
                    return Err(Error::InvalidBitstream("missing pyropaco block_flags"));
                }
                if pkt[BLOCK_HEADER_SIZE] > FLAG_MODE_HT_V2 {
                    return Err(Error::InvalidBitstream("invalid pyropaco block_flags"));
                }
            }
        }
        Ok(())
    }

    /// 如果可出帧则执行同步解码并返回新分配的 [`DecodedFrame`]。
    pub fn take_frame(&mut self, allow_partial: bool) -> Result<Option<DecodedFrame>> {
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        self.validate_strict_headers()?;
        let sequence = self.active_sequence.unwrap();

        #[cfg(feature = "vulkan")]
        {
            let use_tdc = self.is_tdc_frame && self.has_reference;
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                let mut y = vec![0u8; self.geometry.components[0].width * self.geometry.components[0].height];
                let mut cb = vec![0u8; self.geometry.components[1].width * self.geometry.components[1].height];
                let mut cr = vec![0u8; self.geometry.components[2].width * self.geometry.components[2].height];
                gpu.set_next_frame_tdc(use_tdc);
                let res = gpu.decode_packed_into(
                    &self.payload_buf,
                    &self.block_offsets,
                    [&mut y, &mut cb, &mut cr],
                );
                drop(guard);
                self.clear_frame_state();
                res?;
                self.has_reference = true;
                let planes = [
                    Plane::with_data(self.geometry.components[0].width, self.geometry.components[0].height, y)?,
                    Plane::with_data(self.geometry.components[1].width, self.geometry.components[1].height, cb)?,
                    Plane::with_data(self.geometry.components[2].width, self.geometry.components[2].height, cr)?,
                ];
                return Ok(Some(DecodedFrame {
                    info: self.info,
                    sequence,
                    planes,
                }));
            }
        }

        let pool = self.options.thread_pool.clone();
        let result = match pool {
            Some(pool) => pool.install(|| self.decode_current_cpu(sequence)),
            None => self.decode_current_cpu(sequence),
        };
        self.clear_frame_state();
        result.map(Some)
    }

    /// 零分配同步解码：直接写入调用方预分配的 3 个 `u8` 平面切片，返回本帧 `sequence`。
    pub fn take_frame_into(
        &mut self,
        allow_partial: bool,
        dst_planes: [&mut [u8]; 3],
    ) -> Result<Option<u8>> {
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        self.validate_strict_headers()?;
        let sequence = self.active_sequence.unwrap();

        #[cfg(feature = "vulkan")]
        {
            let use_tdc = self.is_tdc_frame && self.has_reference;
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_frame_tdc(use_tdc);
                let res = gpu.decode_packed_into(&self.payload_buf, &self.block_offsets, dst_planes);
                drop(guard);
                self.clear_frame_state();
                res?;
                self.has_reference = true;
                return Ok(Some(sequence));
            }
        }

        for c in 0..3 {
            let need = self.geometry.components[c].width * self.geometry.components[c].height;
            if dst_planes[c].len() < need {
                return Err(Error::InvalidFrame(
                    "decode destination plane too small".into(),
                ));
            }
        }
        let pool = self.options.thread_pool.clone();
        let frame = match pool {
            Some(pool) => pool.install(|| self.decode_current_cpu(sequence)),
            None => self.decode_current_cpu(sequence),
        };
        self.clear_frame_state();
        let frame = frame?;
        for c in 0..3 {
            let len = frame.planes[c].data.len();
            dst_planes[c][..len].copy_from_slice(&frame.planes[c].data);
        }
        Ok(Some(sequence))
    }

    /// 零中转拷贝解码：Vulkan 路径直接借用 GPU staging 的 Y/Cb/Cr 切片传给回调 `f`。
    pub fn take_frame_with<F, E>(
        &mut self,
        allow_partial: bool,
        f: F,
    ) -> std::result::Result<Option<u8>, E>
    where
        F: FnOnce([&[u8]; 3]) -> std::result::Result<(), E>,
        E: From<Error>,
    {
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        self.validate_strict_headers()?;
        let sequence = self.active_sequence.unwrap();

        #[cfg(feature = "vulkan")]
        {
            let use_tdc = self.is_tdc_frame && self.has_reference;
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_frame_tdc(use_tdc);
                let res = gpu.decode_packed_with(&self.payload_buf, &self.block_offsets, f);
                drop(guard);
                self.clear_frame_state();
                res?;
                self.has_reference = true;
                return Ok(Some(sequence));
            }
        }

        let pool = self.options.thread_pool.clone();
        let frame = match pool {
            Some(pool) => pool.install(|| self.decode_current_cpu(sequence)),
            None => self.decode_current_cpu(sequence),
        };
        self.clear_frame_state();
        let frame = frame?;
        f([
            &frame.planes[0].data,
            &frame.planes[1].data,
            &frame.planes[2].data,
        ])?;
        Ok(Some(sequence))
    }

    /// 双帧上下文异步提交解码（`context` 取 `0` 或 `1`）。
    pub fn take_frame_async(&mut self, allow_partial: bool, context: usize) -> Result<Option<u8>> {
        if context >= 2 {
            return Err(Error::InvalidConfig(format!("decode context {context} >= 2")));
        }
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        self.validate_strict_headers()?;
        let sequence = self.active_sequence.unwrap();

        #[cfg(feature = "vulkan")]
        {
            let use_tdc = self.is_tdc_frame && self.has_reference;
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_frame_tdc(use_tdc);
                let res = gpu.decode_packed_async(context, &self.payload_buf, &self.block_offsets);
                drop(guard);
                self.clear_frame_state();
                res?;
                self.has_reference = true;
                return Ok(Some(sequence));
            }
        }

        let pool = self.options.thread_pool.clone();
        let frame = match pool {
            Some(pool) => pool.install(|| self.decode_current_cpu(sequence)),
            None => self.decode_current_cpu(sequence),
        };
        self.clear_frame_state();
        let frame = frame?;
        self.cpu_async_slots[context] = Some(frame.planes);
        Ok(Some(sequence))
    }

    /// 等待 [`Self::take_frame_async`] 对应的上下文完成并拷出到预分配平面切片。
    pub fn complete_frame_into(
        &mut self,
        context: usize,
        dst_planes: [&mut [u8]; 3],
    ) -> Result<()> {
        if context >= 2 {
            return Err(Error::InvalidConfig(format!("decode context {context} >= 2")));
        }
        #[cfg(feature = "vulkan")]
        {
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                return gpu.decode_complete_into(context, dst_planes);
            }
        }
        let planes = self.cpu_async_slots[context]
            .take()
            .ok_or_else(|| Error::InvalidConfig("no pending async decode in context".into()))?;
        for c in 0..3 {
            let len = planes[c].data.len();
            if dst_planes[c].len() < len {
                return Err(Error::InvalidFrame(
                    "decode destination plane too small".into(),
                ));
            }
            dst_planes[c][..len].copy_from_slice(&planes[c].data);
        }
        Ok(())
    }

    /// 零拷贝解码直接写入外部 3-plane GPU 纹理视图。
    #[cfg(feature = "vulkan")]
    pub fn take_frame_gpu(
        &mut self,
        allow_partial: bool,
        dst_views: &[&crate::gpu::ExternalPlaneView; 3],
        acquire: Option<&crate::gpu::GpuSyncOp>,
        release: Option<&crate::gpu::GpuSyncOp>,
    ) -> Result<Option<u8>> {
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        self.validate_strict_headers()?;
        let sequence = self.active_sequence.unwrap();
        let use_tdc = self.is_tdc_frame && self.has_reference;
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
        let gpu = guard
            .as_mut()
            .ok_or_else(|| Error::Gpu("take_frame_gpu requires Vulkan backend".into()))?;
        gpu.set_next_frame_tdc(use_tdc);
        let res = gpu.decode_packed_gpu(
            &self.payload_buf,
            &self.block_offsets,
            dst_views,
            acquire,
            release,
        );
        drop(guard);
        self.clear_frame_state();
        res?;
        self.has_reference = true;
        Ok(Some(sequence))
    }

    /// 零拷贝解码直接写入外部 2-plane NV12 图像。
    #[cfg(feature = "vulkan")]
    pub fn take_frame_gpu_nv12(
        &mut self,
        allow_partial: bool,
        dst_image: &crate::gpu::ExternalImage,
        acquire: Option<&crate::gpu::GpuSyncOp>,
        release: Option<&crate::gpu::GpuSyncOp>,
    ) -> Result<Option<u8>> {
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        self.validate_strict_headers()?;
        let sequence = self.active_sequence.unwrap();
        let use_tdc = self.is_tdc_frame && self.has_reference;
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
        let gpu = guard
            .as_mut()
            .ok_or_else(|| Error::Gpu("take_frame_gpu_nv12 requires Vulkan backend".into()))?;
        gpu.set_next_frame_tdc(use_tdc);
        let res = gpu.decode_packed_gpu_nv12(
            &self.payload_buf,
            &self.block_offsets,
            dst_image,
            acquire,
            release,
        );
        drop(guard);
        self.clear_frame_state();
        res?;
        self.has_reference = true;
        Ok(Some(sequence))
    }

    /// 零拷贝解码并转换为 Full-Range RGBA8 写入外部共享纹理视图。
    #[cfg(feature = "vulkan")]
    pub fn take_frame_gpu_rgba(
        &mut self,
        allow_partial: bool,
        dst_view: &crate::gpu::ExternalPlaneView,
        acquire: Option<&crate::gpu::GpuSyncOp>,
        release: Option<&crate::gpu::GpuSyncOp>,
    ) -> Result<Option<u8>> {
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        self.validate_strict_headers()?;
        let sequence = self.active_sequence.unwrap();
        let use_tdc = self.is_tdc_frame && self.has_reference;
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
        let gpu = guard
            .as_mut()
            .ok_or_else(|| Error::Gpu("take_frame_gpu_rgba requires Vulkan backend".into()))?;
        gpu.set_next_frame_tdc(use_tdc);
        let res = gpu.decode_packed_gpu_rgba(
            &self.payload_buf,
            &self.block_offsets,
            dst_view,
            acquire,
            release,
        );
        drop(guard);
        self.clear_frame_state();
        res?;
        self.has_reference = true;
        Ok(Some(sequence))
    }

    fn decode_current_cpu(&mut self, sequence: u8) -> Result<DecodedFrame> {
        let geometry = &self.geometry;
        let is_tdc_frame = self.is_tdc_frame && self.has_reference;
        let strict = self.options.strict;

        let waves = self.waves.get_or_insert_with(|| {
            [
                WaveletComponent::zero(geometry.component(0)),
                WaveletComponent::zero(geometry.component(1)),
                WaveletComponent::zero(geometry.component(2)),
            ]
        });

        if !is_tdc_frame {
            waves.par_iter_mut().for_each(|comp| {
                for lvl in comp.levels.iter_mut().flatten() {
                    if let Some(ll) = lvl.ll.as_mut() {
                        ll.data.fill(0.0);
                    }
                    lvl.hl.data.fill(0.0);
                    lvl.lh.data.fill(0.0);
                    lvl.hh.data.fill(0.0);
                }
            });
        }

        let payload_buf = &self.payload_buf;
        let block_offsets = &self.block_offsets;
        let block_lens = &self.block_lens;

        waves
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(comp_idx, wave)| -> Result<()> {
                for band in &geometry.bands {
                    if band.component != comp_idx {
                        continue;
                    }
                    let plane = band_plane_mut(wave, band.level, band.band);
                    let pw = plane.width;
                    let ph = plane.height;
                    let blocks_x_32 = pw.div_ceil(32);
                    let start = band.block32_start as usize;

                    plane
                        .data
                        .par_chunks_mut(32 * pw)
                        .enumerate()
                        .try_for_each(|(by, strip_data)| -> Result<()> {
                            let row_start = start + by * blocks_x_32;
                            let mut any_in_strip = false;
                            for bx in 0..blocks_x_32 {
                                if block_offsets[row_start + bx] != BLOCK_OFFSET_EMPTY {
                                    any_in_strip = true;
                                    break;
                                }
                            }
                            if !any_in_strip {
                                return Ok(());
                            }
                            let strip_h = (ph - by * 32).min(32);
                            let mut strip_band = Band {
                                width: pw,
                                height: strip_h,
                                data: strip_data.to_vec(),
                            };
                            for bx in 0..blocks_x_32 {
                                let bi = row_start + bx;
                                let off = block_offsets[bi];
                                if off == BLOCK_OFFSET_EMPTY {
                                    continue;
                                }
                                let s = off as usize;
                                let e = s + block_lens[bi] as usize;
                                let mut local_layout = geometry.blocks32[bi].clone();
                                local_layout.y = 0;
                                if let Err(err) = decode_block32_into_plane(
                                    &payload_buf[s..e],
                                    &local_layout,
                                    band,
                                    is_tdc_frame,
                                    &mut strip_band,
                                ) {
                                    if strict {
                                        return Err(err);
                                    }
                                }
                            }
                            strip_data.copy_from_slice(&strip_band.data);
                            Ok(())
                        })?;
                }
                Ok(())
            })?;

        self.has_reference = true;

        let planes: Vec<Plane> = (0..3)
            .into_par_iter()
            .map(|c| {
                let geo = geometry.component(c);
                let rec = inverse_component(&waves[c], geo)?;
                let mut out = vec![0u8; geo.width * geo.height];
                out.par_chunks_mut(geo.width)
                    .enumerate()
                    .for_each(|(y, row_out)| {
                        let src_row = y * rec.width;
                        for (x, dst) in row_out.iter_mut().enumerate() {
                            let v = (rec.data[src_row + x] + 0.5).clamp(0.0, 1.0) * 255.0;
                            *dst = (v + 0.5).floor().clamp(0.0, 255.0) as u8;
                        }
                    });
                Plane::with_data(geo.width, geo.height, out)
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(DecodedFrame {
            info: self.info,
            sequence,
            planes: planes.try_into().unwrap(),
        })
    }
}

impl FrameDecoder for Decoder {
    fn info(&self) -> &VideoInfo {
        Decoder::info(self)
    }

    fn push_packet(&mut self, data: &[u8]) -> Result<PushStatus> {
        Decoder::push_packet(self, data)
    }

    fn take_frame(&mut self, allow_partial: bool) -> Result<Option<DecodedFrame>> {
        Decoder::take_frame(self, allow_partial)
    }

    fn reset(&mut self) {
        Decoder::reset(self)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SeqOrder {
    Current,
    Stale,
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
