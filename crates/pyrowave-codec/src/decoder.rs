//! 帧解码器与抗丢包收包聚合。
//!
//! # 收包状态机（[`Decoder::push_packet`] / [`PushStatus`]）
//!
//! 网络层可一次喂入单个或多个拼接的 v1 包（`SequenceHeader` 与 32x32 块包可任意交错或乱序到达）：
//! - **3 位回绕 `sequence` 切换**：按 `diff = new.wrapping_sub(old) & 0x7` 判定帧序：
//!   - 首次收包或 `diff ∈ 1..=3`：前进到新帧，清空旧帧块池并置 `sequence_restart = true`；
//!   - `diff == 0`：归属当前帧；
//!   - `diff ∈ 4..=7`（落后半圈以上）：视为迟到的旧帧包，直接丢弃并置 `stale = true`。
//! - **乱序与重复包**：32x32 块包可先于 `SequenceHeader` 到达并触发换帧；同一 `block_index`
//!   重复到达时仅保留首份并递增 `duplicate_blocks`（天然兼容发送端重传/前向冗余）。
//! - **丢包检测与 `allow_partial` 缺块清零**：
//!   - `block_offsets` 中 `u32::MAX` 标记缺失块；完整出帧要求 `received >= total_blocks`；
//!   - 开启 `allow_partial` 时，强制要求最粗层（level 4，`0..critical_block_count()`）完整，
//!     且到达比例严格大于 `90%`（与参考实现一致）；
//!   - 缺失块（以及非严格模式下结构损坏的块）在解码时保持全零系数，仅使画面局部高频变糊，
//!     不会导致整屏花屏或同步丢失。
//!
//! # CPU / GPU 解码流水线与缓冲区复用
//!
//! - **后端选择与自动降级**：`Acceleration::Auto` 优先初始化 Vulkan compute 后端，失败时记录
//!   `gpu_error` 并静默降级至 CPU；`Acceleration::Vulkan` 失败则直接返回错误。
//! - **收包零每块堆分配**：所有有效块按 4 字节对齐顺序追加到复用连续字节池 `payload_buf`，
//!   由 `block_offsets` / `block_lens` 索引，GPU 路径直接整段上传 `payload_buf + block_offsets`。
//! - **流水线阶段**：
//!   1. **块解包与反量化**：解析块头、`ballot`、控制字、`qscale`、幅值位平面与符号位，
//!      按中点公式 `±(magnitude + 0.5) * scale` 写回各小波子带（CPU 经 Dirty-Strip 跳过全零条带清零）；
//!   2. **5 级逆 DWT**：三路分量并行执行 5 级（4:2:0 色度 4 级）CDF 9/7 逆小波变换；
//!   3. **偏置恢复、裁剪与 `u8` 饱和写回**：加回 `+0.5` DC 偏置、裁剪至 `[0, 1]`、
//!      裁掉 32 像素对齐补边并量化饱和写回 8-bit `u8` 平面。
//! - **跨帧工作区复用**：CPU 路径延迟分配 [`Decoder`] 内部的 `CpuDecodeWorkspace`，
//!   跨帧复用三路小波金字塔、DWT 临时行缓冲与 32 行条带脏标记 `band_strip_dirty`。

use std::sync::Arc;

use rayon::prelude::*;
use rayon::ThreadPool;

use crate::accel::{Acceleration, Precision};
use crate::bitstream::{
    BlockHeader, SequenceHeader, BLOCK_HEADER_SIZE, BLOCK_OFFSET_EMPTY, BLOCK_OFFSET_SKIP,
};
use crate::dwt::{inverse_component_to_plane_into, Band, DwtScratch, WaveletComponent};
use crate::error::{Error, Result};
use crate::format::{Plane, VideoInfo, YcbcrFrame};
use crate::geometry::{BandLayout, Geometry};
use crate::quant::scale::{decode_quant, decode_quant_scale};

/// 一次 [`Decoder::push_packet`] 调用的解析与收包状态统计。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PushStatus {
    /// 本次成功解析并消费的输入字节数（正常结束时等于 `data.len()`）。
    pub bytes_consumed: usize,
    /// 新写入当前帧块池的唯一 32x32 块数。
    pub new_blocks: usize,
    /// 同一 `block_index` 重复到达的块数（已忽略，可用于监控重传/粗纠错冗余）。
    pub duplicate_blocks: usize,
    /// 本次输入中是否触发了新 sequence 的初始化或换帧清空。
    pub sequence_restart: bool,
    /// 本次输入中是否包含因 `sequence` 落后超过半圈而被丢弃的过期包/包头。
    pub stale: bool,
}

/// 解码完成的一帧（三个 8-bit `u8` 平面，已裁剪到显示尺寸）。
#[derive(Clone, Debug)]
pub struct DecodedFrame {
    /// 视频描述。
    pub info: VideoInfo,
    /// 本帧 sequence 号。
    pub sequence: u8,
    /// Y/Cb/Cr 平面。
    pub planes: [Plane; 3],
}

impl DecodedFrame {
    /// 克隆成编码器/颜色转换使用的 [`YcbcrFrame`]。
    pub fn to_ycbcr_frame(&self) -> YcbcrFrame {
        YcbcrFrame {
            info: self.info,
            planes: self.planes.clone(),
        }
    }

    /// 只取亮度 8 位平面。
    pub fn luma_u8(&self) -> Vec<u8> {
        self.planes[0].data.clone()
    }

    /// 取两个色度 8 位平面。
    pub fn chroma_u8(&self) -> (Vec<u8>, Vec<u8>) {
        (self.planes[1].data.clone(), self.planes[2].data.clone())
    }
}

/// 解码器配置。
#[derive(Clone, Debug, Default)]
pub struct DecoderOptions {
    /// 自定义 Rayon 线程池；`None` 使用全局池。
    pub thread_pool: Option<Arc<ThreadPool>>,
    /// 严格模式：结构损坏的块直接报错。
    /// 默认为 false，损坏块按缺失（全零系数）处理，适合有损网络。
    pub strict: bool,
    /// 计算后端；默认 `Auto`（有 Vulkan 就用，否则 CPU）。
    pub acceleration: Acceleration,
    /// Vulkan 小波金字塔与 iDWT 精度档位；默认 `Mixed`（对齐原版 `PYROWAVE_PRECISION=1`）。
    pub precision: Precision,
    /// 可选 Windows DXGI 适配器 LUID：指定时优先匹配与 D3D11/D3D12 同一块 GPU（用于零拷贝互操作）。
    #[cfg(feature = "vulkan")]
    pub device_luid: Option<[u8; 8]>,
}

/// CPU 解码路径跨帧复用工作区，消除每帧双份金字塔分配与中间整图缓冲分配。
///
/// 额外按子带、按 32 行条带记录 `band_strip_dirty`：初始全 0（与 `WaveletComponent::zero` 一致），
/// 本帧与上一帧均无块的条带直接跳过 `memset`，大幅削减高频稀疏子带的清零带宽。
struct CpuDecodeWorkspace {
    /// 三路分量（Y/Cb/Cr）的小波金字塔系数缓冲，跨帧原地覆写复用。
    components: [WaveletComponent; 3],
    /// 三路分量逆 DWT 使用的临时行/列工作缓冲，消除每帧中间大数组分配。
    dwt_scratch: [DwtScratch; 3],
    /// 与 `geometry.bands` 一一对应，每个子带包含 `height.div_ceil(32)` 个条带脏标记（0=全零，1=可能非零）。
    band_strip_dirty: Vec<Vec<u8>>,
}

impl CpuDecodeWorkspace {
    /// 按给定几何预分配全零小波金字塔、DWT 临时工作区与初始全干净（0）的条带脏标记。
    fn new(geometry: &Geometry) -> Self {
        let components = [
            WaveletComponent::zero(geometry.component(0)),
            WaveletComponent::zero(geometry.component(1)),
            WaveletComponent::zero(geometry.component(2)),
        ];
        let band_strip_dirty = geometry
            .bands
            .iter()
            .map(|b| {
                let level = components[b.component].level(b.level);
                let plane = match b.band {
                    0 => level.ll.as_ref().expect("LL band missing"),
                    1 => &level.hl,
                    2 => &level.lh,
                    3 => &level.hh,
                    _ => unreachable!(),
                };
                vec![0u8; plane.height.div_ceil(32)]
            })
            .collect();
        Self {
            components,
            dwt_scratch: [
                DwtScratch::default(),
                DwtScratch::default(),
                DwtScratch::default(),
            ],
            band_strip_dirty,
        }
    }
}

/// PyroWave 帧解码器/收包聚合器。
pub struct Decoder {
    /// 期望的视频描述。
    info: VideoInfo,
    /// 不可变几何。
    geometry: Geometry,
    /// 配置。
    options: DecoderOptions,
    /// 当前 sequence；还没收到任何包时为 None。
    sequence: Option<u8>,
    /// 当前 sequence 预期的非空块数。
    total_blocks: u32,
    /// 当前 sequence 已收到包的连续字节池（按 4 字节对齐拼接，复用容量、零每块堆分配）。
    payload_buf: Vec<u8>,
    /// 全局 32x32 块在 `payload_buf` 中的起始字节偏移；`BLOCK_OFFSET_EMPTY` 清零，`BLOCK_OFFSET_SKIP` 保留上一帧。
    block_offsets: Vec<u32>,
    /// 全局 32x32 块的字节长度（供 CPU 路径切片）。
    block_lens: Vec<u32>,
    /// 当前 sequence 每个 32x32 块的接收状态：`0 = 未收到`，`1 = UPDATE`，`2 = CLEAR`。
    block_seen: Vec<u8>,
    /// 已收到的唯一块数（含 `UPDATE` 与 `CLEAR`）。
    received: usize,
    /// 当前 sequence 是否为 32×32 块级增量帧（`code = 1`）。
    current_is_delta: bool,
    /// 是否已经成功解码过至少一帧全量帧（建立有效的小波金字塔参考基线）。
    has_reference: bool,
    /// 当前 sequence 是否已经解码过，防止重复出帧。
    decoded_for_sequence: bool,
    /// CPU 路径在 `take_frame_async` 中暂存的已解码结果（最多 2 个上下文）。
    cpu_async_slots: [Option<[Plane; 3]>; 2],
    /// CPU 解码复用工作区（延迟初始化，仅在走 CPU 路径时分配）。
    cpu: Option<CpuDecodeWorkspace>,
    /// Vulkan 工作区；`None` 表示走 CPU。
    #[cfg(feature = "vulkan")]
    gpu: std::sync::Mutex<Option<crate::gpu::GpuDecoder>>,
    /// Auto 模式下 GPU 初始化失败的原因（诊断用）。
    #[cfg(feature = "vulkan")]
    gpu_error: Option<String>,
}

impl Decoder {
    /// 使用默认配置创建解码器。
    pub fn new(info: VideoInfo) -> Result<Self> {
        Self::with_options(info, DecoderOptions::default())
    }

    /// 按完整配置创建解码器，并预分配块索引表与初始 256 KiB 连续包缓冲池。
    ///
    /// 当 `options.acceleration` 为 `Auto` 且 Vulkan 初始化失败时，记录错误到
    /// [`Self::gpu_error`] 并静默降级至 CPU；若为 `Vulkan` 则直接返回错误。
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
                Ok(decoder) => gpu = Some(decoder),
                Err(error) => {
                    if options.acceleration.requires_vulkan() {
                        return Err(error);
                    }
                    gpu_error = Some(error.to_string());
                }
            }
        }
        let block_count = geometry.block_count as usize;
        Ok(Self {
            info,
            geometry,
            options,
            sequence: None,
            total_blocks: 0,
            payload_buf: Vec::with_capacity(256 * 1024),
            block_offsets: vec![BLOCK_OFFSET_EMPTY; block_count],
            block_lens: vec![0u32; block_count],
            block_seen: vec![0u8; block_count],
            received: 0,
            current_is_delta: false,
            has_reference: false,
            decoded_for_sequence: false,
            cpu_async_slots: [None, None],
            cpu: None,
            #[cfg(feature = "vulkan")]
            gpu: std::sync::Mutex::new(gpu),
            #[cfg(feature = "vulkan")]
            gpu_error,
        })
    }

    /// 返回视频描述。
    pub fn info(&self) -> &VideoInfo {
        &self.info
    }

    /// 返回不可变几何。
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// 当前 sequence，未开始接收时为 None。
    pub fn sequence(&self) -> Option<u8> {
        self.sequence
    }

    /// 当前 sequence 已收到的唯一块数。
    pub fn received_blocks(&self) -> usize {
        self.received
    }

    /// 实际使用的计算后端：`"vulkan"` 或 `"cpu"`。
    pub fn backend_name(&self) -> &'static str {
        #[cfg(feature = "vulkan")]
        if self.gpu.lock().map(|gpu| gpu.is_some()).unwrap_or(false) {
            return "vulkan";
        }
        "cpu"
    }

    /// 实际生效的小波精度档位（CPU 路径恒为 [`Precision::Fp32`]）。
    pub fn precision(&self) -> Precision {
        #[cfg(feature = "vulkan")]
        if let Ok(guard) = self.gpu.lock() {
            if let Some(gpu) = guard.as_ref() {
                return gpu.precision();
            }
        }
        Precision::Fp32
    }

    /// Vulkan 设备名；CPU 路径返回 `None`。
    pub fn gpu_name(&self) -> Option<String> {
        #[cfg(feature = "vulkan")]
        {
            self.gpu.lock().ok().and_then(|gpu| {
                gpu.as_ref()
                    .map(|gpu| crate::gpu::GpuDecoder::device_name(gpu).to_string())
            })
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    /// 返回解码器持有的 [`crate::gpu::GpuContext`]（供外部零拷贝纹理与信号量导入）；CPU 路径返回 `None`。
    #[cfg(feature = "vulkan")]
    pub fn gpu_context(&self) -> Option<Arc<crate::gpu::GpuContext>> {
        self.gpu
            .lock()
            .ok()
            .and_then(|gpu| gpu.as_ref().map(|g| g.context().clone()))
    }

    /// 最近一帧 GPU 执行时间（微秒）；CPU 路径或时间戳不可用时返回 `None`。
    pub fn gpu_time_us(&self) -> Option<f64> {
        #[cfg(feature = "vulkan")]
        {
            self.gpu
                .lock()
                .ok()
                .and_then(|gpu| gpu.as_ref().map(crate::gpu::GpuDecoder::gpu_time_us))
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    /// 最近一帧各 GPU 阶段耗时（微秒）：反量化、逆 DWT、收尾、其他。
    ///
    /// CPU 路径或时间戳不可用时返回 `None`；数组含义与
    /// `crate::gpu::GpuDecoder::stage_timings_us` 一致。
    pub fn stage_timings_us(&self) -> Option<[f64; 4]> {
        #[cfg(feature = "vulkan")]
        {
            self.gpu
                .lock()
                .ok()
                .and_then(|gpu| gpu.as_ref().map(crate::gpu::GpuDecoder::stage_timings_us))
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    /// Auto 模式回退到 CPU 时保存的 Vulkan 初始化错误。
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

    /// 当前 sequence 头声明的总块数。
    pub fn total_blocks(&self) -> u32 {
        self.total_blocks
    }

    /// 当前 sequence 是否为 32×32 块级增量帧。
    pub fn is_delta(&self) -> bool {
        self.current_is_delta
    }

    /// 是否已建立全量参考帧基线。
    pub fn has_reference(&self) -> bool {
        self.has_reference
    }

    /// 清空所有收包数据与 sequence 状态（保留底层缓冲容量，零每帧重分配）。
    pub fn reset(&mut self) {
        self.sequence = None;
        self.total_blocks = 0;
        self.payload_buf.clear();
        self.block_offsets.fill(BLOCK_OFFSET_EMPTY);
        self.block_lens.fill(0);
        self.block_seen.fill(0);
        self.received = 0;
        self.current_is_delta = false;
        self.has_reference = false;
        self.decoded_for_sequence = false;
    }

    #[inline]
    fn mark_decoded(&mut self) {
        self.decoded_for_sequence = true;
        if !self.current_is_delta {
            self.has_reference = true;
        }
    }

    /// 输入一个或多个拼接的 v1 包，并推进收包状态机。
    ///
    /// 缓冲区可以混合 `SequenceHeader`（`extended = 1`）和任意数量的 32x32 块包；
    /// 逐包校验长度、边界与 `block_index` 范围，并按 3 位回绕 `sequence` 完成同帧聚合、
    /// 换帧清空、重复块去重或旧包丢弃。若缓冲区末尾残留不足一个完整头的字节，返回
    /// `Error::InvalidBitstream`。
    pub fn push_packet(&mut self, data: &[u8]) -> Result<PushStatus> {
        let mut status = PushStatus::default();
        let mut offset = 0usize;

        // 至少要有 8 字节才能读一个头；不足则在末尾报错。
        while offset + BLOCK_HEADER_SIZE <= data.len() {
            let header = BlockHeader::from_bytes(&data[offset..])?;
            if header.extended {
                // extended=1：sequence/start-of-frame 头。
                let sequence_header = SequenceHeader::from_bytes(&data[offset..])?;
                offset += crate::bitstream::SEQUENCE_HEADER_SIZE;
                status.bytes_consumed = offset;
                self.apply_sequence_header(&sequence_header, &mut status)?;
            } else {
                // 普通 32x32 块包：payload_words 包含 8 字节头。
                if header.payload_words < 2 {
                    return Err(Error::InvalidBitstream("payload_words is too small"));
                }
                let packet_size = header.payload_words as usize * 4;
                if packet_size > data.len() - offset {
                    return Err(Error::InvalidBitstream("truncated 32x32 packet"));
                }
                if header.block_index >= self.geometry.block_count {
                    return Err(Error::InvalidBitstream("block index out of range"));
                }
                self.apply_block_packet(&data[offset..offset + packet_size], &header, &mut status);
                offset += packet_size;
                status.bytes_consumed = offset;
            }
        }

        // 不允许末尾残留半个头。
        if offset != data.len() {
            return Err(Error::InvalidBitstream("trailing bytes in packet buffer"));
        }
        Ok(status)
    }

    /// 判断当前是否可以出帧。
    ///
    /// 完整帧：收到的唯一块数达到 `total_blocks`。
    /// partial：`allow_partial` 为真，最粗层（level 4）完整，且收到比例
    /// 严格大于 90%（与参考实现一致）。
    pub fn frame_ready(&self, allow_partial: bool) -> bool {
        // 同一 sequence 只解码一次；没有 sequence 也不能出帧。
        if self.decoded_for_sequence || self.sequence.is_none() {
            return false;
        }
        // 增量帧必须在已有全量帧参考基线的前提下才能解码。
        if self.current_is_delta && !self.has_reference {
            return false;
        }
        // 已收齐（total_blocks 为 0 时表示空帧/静止增量帧，也视为到齐）。
        if self.received >= self.total_blocks as usize {
            return true;
        }
        // 增量帧不允许 partial decode（必须收齐所有增量块以避免金字塔状态漂移）。
        if !allow_partial || self.current_is_delta {
            return false;
        }
        // 最粗层的块在全局索引最前面；缺一个都不允许 partial。
        let critical = self.geometry.critical_block_count();
        if self.block_offsets[..critical]
            .iter()
            .any(|&off| off == BLOCK_OFFSET_EMPTY || off == BLOCK_OFFSET_SKIP)
        {
            return false;
        }
        // 必须严格超过 90%，避免刚收到一两个包就出糊帧。
        (self.received as f32) > self.total_blocks as f32 * 0.9
    }

    /// 如果当前可出帧则执行同步解码并返回新分配的 [`DecodedFrame`]；
    /// 成功后标记 `decoded_for_sequence = true`，防止同一 sequence 重复出帧。
    pub fn take_frame(&mut self, allow_partial: bool) -> Result<Option<DecodedFrame>> {
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        let sequence = self.sequence.expect("ready frame has a sequence");
        let pool = self.options.thread_pool.clone();
        let result = match pool {
            Some(pool) => pool.install(|| self.decode_current(sequence)),
            None => self.decode_current(sequence),
        };
        let frame = result?;
        self.mark_decoded();
        Ok(Some(frame))
    }

    /// 零分配同步解码：直接把结果写入调用方预分配的 3 个 `u8` 平面切片，返回本帧 sequence。
    ///
    /// Vulkan 可用时走 GPU 直接回读到 `dst_planes`；否则在 CPU 路径校验各平面容量后原地解码写入。
    pub fn take_frame_into(
        &mut self,
        allow_partial: bool,
        dst_planes: [&mut [u8]; 3],
    ) -> Result<Option<u8>> {
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        let sequence = self.sequence.expect("ready frame has a sequence");
        #[cfg(feature = "vulkan")]
        {
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.decode_packed_into(&self.payload_buf, &self.block_offsets, dst_planes)?;
                drop(guard);
                self.mark_decoded();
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
        match pool {
            Some(pool) => pool.install(|| self.decode_current_cpu_into(dst_planes)),
            None => self.decode_current_cpu_into(dst_planes),
        }?;
        self.mark_decoded();
        Ok(Some(sequence))
    }

    /// 零中转拷贝解码：Vulkan 路径直接借用 GPU 回读 staging 的 Y/Cb/Cr 切片传给回调 `f`，
    /// 避免调用方再分配中间平面缓冲并多做一次整帧 `memcpy`；CPU 路径复用临时缓冲后回调。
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
        let sequence = self.sequence.expect("ready frame has a sequence");
        #[cfg(feature = "vulkan")]
        {
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.decode_packed_with(&self.payload_buf, &self.block_offsets, f)?;
                drop(guard);
                self.mark_decoded();
                return Ok(Some(sequence));
            }
        }
        let mut y = vec![0u8; self.geometry.components[0].width * self.geometry.components[0].height];
        let mut cb = vec![0u8; self.geometry.components[1].width * self.geometry.components[1].height];
        let mut cr = vec![0u8; self.geometry.components[2].width * self.geometry.components[2].height];
        let pool = self.options.thread_pool.clone();
        match pool {
            Some(pool) => pool.install(|| self.decode_current_cpu_into([&mut y, &mut cb, &mut cr])),
            None => self.decode_current_cpu_into([&mut y, &mut cb, &mut cr]),
        }?;
        f([&y, &cb, &cr])?;
        self.mark_decoded();
        Ok(Some(sequence))
    }

    /// 双帧上下文异步提交解码（`context` 取 `0` 或 `1`，对齐原版 `pyrowave_decoder_decode_cpu_buffer_async`）。
    ///
    /// - GPU 路径：将本帧 `payload_buf + block_offsets` 提交到指定上下文的命令缓冲后立即返回，
    ///   由调用方在合适时机调用 [`Self::complete_frame_into`] 等待完成并拷出像素，实现收包与解码流水线重叠；
    /// - CPU 路径：当前即刻完成解码并暂存在 `cpu_async_slots[context]`，待 [`Self::complete_frame_into`] 取走。
    pub fn take_frame_async(
        &mut self,
        allow_partial: bool,
        context: usize,
    ) -> Result<Option<u8>> {
        if context >= 2 {
            return Err(Error::InvalidConfig(format!("decode context {context} >= 2")));
        }
        if !self.frame_ready(allow_partial) {
            return Ok(None);
        }
        let sequence = self.sequence.expect("ready frame has a sequence");
        #[cfg(feature = "vulkan")]
        {
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.decode_packed_async(context, &self.payload_buf, &self.block_offsets)?;
                drop(guard);
                self.mark_decoded();
                return Ok(Some(sequence));
            }
        }
        let pool = self.options.thread_pool.clone();
        let frame = match pool {
            Some(pool) => pool.install(|| self.decode_current_cpu(sequence)),
            None => self.decode_current_cpu(sequence),
        }?;
        self.cpu_async_slots[context] = Some(frame.planes);
        self.mark_decoded();
        Ok(Some(sequence))
    }

    /// 等待 [`Self::take_frame_async`] 对应的上下文完成并直接写入预分配缓冲（对齐 `pyrowave_decoder_decode_cpu_buffer_complete`）。
    ///
    /// 若该 `context` 没有挂起的异步解码（CPU 路径）或 `dst_planes` 容量不足，返回错误。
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
                return Err(Error::InvalidFrame("decode destination plane too small".into()));
            }
            dst_planes[c][..len].copy_from_slice(&planes[c].data);
        }
        Ok(())
    }

    /// 零拷贝解码直接写入外部 GPU 纹理（3 路 `STORAGE` 视图，对齐 `pyrowave_decoder_decode_gpu_buffer`）。
    ///
    /// 可选通过 `acquire` / `release` 与调用方外部队列做信号量同步；要求解码器运行在 Vulkan 后端。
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
        let sequence = self.sequence.expect("ready frame has a sequence");
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
        let gpu = guard
            .as_mut()
            .ok_or_else(|| Error::Gpu("take_frame_gpu requires Vulkan backend".into()))?;
        gpu.decode_packed_gpu(
            &self.payload_buf,
            &self.block_offsets,
            dst_views,
            acquire,
            release,
        )?;
        drop(guard);
        self.mark_decoded();
        Ok(Some(sequence))
    }

    /// 零拷贝解码直接写入外部 2-plane NV12 图像（显存内直拷，用于 D3D11/DXGI 零拷贝渲染）。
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
        let sequence = self.sequence.expect("ready frame has a sequence");
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
        let gpu = guard
            .as_mut()
            .ok_or_else(|| Error::Gpu("take_frame_gpu_nv12 requires Vulkan backend".into()))?;
        gpu.decode_packed_gpu_nv12(
            &self.payload_buf,
            &self.block_offsets,
            dst_image,
            acquire,
            release,
        )?;
        drop(guard);
        self.mark_decoded();
        Ok(Some(sequence))
    }

    /// 零拷贝解码并经 BT.709 Limited → Full-Range RGBA8 直接写入外部单平面共享 `STORAGE_IMAGE` 视图。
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
        let sequence = self.sequence.expect("ready frame has a sequence");
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
        let gpu = guard
            .as_mut()
            .ok_or_else(|| Error::Gpu("take_frame_gpu_rgba requires Vulkan backend".into()))?;
        gpu.decode_packed_gpu_rgba(
            &self.payload_buf,
            &self.block_offsets,
            dst_view,
            acquire,
            release,
        )?;
        drop(guard);
        self.mark_decoded();
        Ok(Some(sequence))
    }

    /// 处理 sequence 头：校验尺寸/色度，并更新 total_blocks。
    fn apply_sequence_header(
        &mut self,
        header: &SequenceHeader,
        status: &mut PushStatus,
    ) -> Result<()> {
        // 尺寸/色度在一个视频序列内必须不变。
        if header.width != self.info.width
            || header.height != self.info.height
            || header.chroma != self.info.chroma
        {
            return Err(Error::InvalidBitstream(
                "sequence dimensions/chroma mismatch",
            ));
        }
        // 旧 sequence 的包头直接忽略。
        if self.transition_sequence(header.sequence, status) {
            status.stale = true;
            return Ok(());
        }
        // 同一个 sequence 的重复头只更新预期块数与增量标记。
        self.total_blocks = header.total_blocks;
        if header.delta && !self.current_is_delta {
            self.current_is_delta = true;
            if self.received == 0 {
                self.block_offsets.fill(BLOCK_OFFSET_SKIP);
            } else {
                for (off, &seen) in self.block_offsets.iter_mut().zip(self.block_seen.iter()) {
                    if seen == 0 {
                        *off = BLOCK_OFFSET_SKIP;
                    }
                }
            }
        }
        Ok(())
    }

    /// 处理一个 32x32 块包；重复 block_index 只保留第一份。
    fn apply_block_packet(&mut self, packet: &[u8], header: &BlockHeader, status: &mut PushStatus) {
        // 包里的 sequence 可能先于 sequence 头到达。
        if self.transition_sequence(header.sequence, status) {
            status.stale = true;
            return;
        }
        let index = header.block_index as usize;
        // 重复块直接丢弃；发送端可以用重复包做粗纠错。
        if self.block_seen[index] != 0 {
            status.duplicate_blocks += 1;
            return;
        }
        // 增量帧显式清零块（ballot == 0, payload_words == 2，仅 8 B 块头，无系数载荷）。
        if header.ballot == 0 && header.payload_words == 2 {
            self.block_seen[index] = 2;
            self.block_offsets[index] = BLOCK_OFFSET_EMPTY;
            self.block_lens[index] = 0;
            self.received += 1;
            status.new_blocks += 1;
            return;
        }
        // 按 4 字节对齐直接追加进连续字节池，零每块堆分配。
        let aligned = (self.payload_buf.len() + 3) & !3;
        if aligned > self.payload_buf.len() {
            self.payload_buf.resize(aligned, 0);
        }
        self.payload_buf.extend_from_slice(packet);
        self.block_seen[index] = 1;
        self.block_offsets[index] = aligned as u32;
        self.block_lens[index] = packet.len() as u32;
        self.received += 1;
        status.new_blocks += 1;
    }

    /// 处理 3 位回绕 sequence 的切换。
    ///
    /// 返回 true 表示这是旧/过期的 sequence，应忽略。差值 <= 3 视为新帧，
    /// 差值 > 3 视为迟到的旧帧；0 表示同一帧。
    fn transition_sequence(&mut self, new_sequence: u8, status: &mut PushStatus) -> bool {
        let new_sequence = new_sequence & 0x7;
        match self.sequence {
            None => {
                // 第一次看到 sequence：初始化并清空槽位。
                self.sequence = Some(new_sequence);
                self.clear_blocks();
                status.sequence_restart = true;
                false
            }
            Some(old) => {
                // 3 位回绕差值。
                let diff = new_sequence.wrapping_sub(old) & 0x7;
                if diff == 0 {
                    // 同一帧的后续包。
                    false
                } else if diff <= 3 {
                    // 正常前进：开始新帧。
                    self.sequence = Some(new_sequence);
                    self.clear_blocks();
                    status.sequence_restart = true;
                    false
                } else {
                    // 落后超过半圈，视为旧包。
                    true
                }
            }
        }
    }

    /// 清空当前 sequence 的所有块槽位和计数。
    fn clear_blocks(&mut self) {
        self.payload_buf.clear();
        self.block_offsets.fill(BLOCK_OFFSET_EMPTY);
        self.block_lens.fill(0);
        self.block_seen.fill(0);
        self.received = 0;
        self.current_is_delta = false;
        self.decoded_for_sequence = false;
        self.total_blocks = 0;
    }

    /// 解码当前 sequence：GPU 直接解析/反量化并逆 DWT，或回落至 CPU 路径。
    fn decode_current(&mut self, sequence: u8) -> Result<DecodedFrame> {
        #[cfg(feature = "vulkan")]
        {
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                let mut y = vec![0u8; self.geometry.components[0].width * self.geometry.components[0].height];
                let mut cb = vec![0u8; self.geometry.components[1].width * self.geometry.components[1].height];
                let mut cr = vec![0u8; self.geometry.components[2].width * self.geometry.components[2].height];
                gpu.decode_packed_into(
                    &self.payload_buf,
                    &self.block_offsets,
                    [&mut y, &mut cb, &mut cr],
                )?;
                let planes = [
                    Plane::with_data(
                        self.geometry.components[0].width,
                        self.geometry.components[0].height,
                        y,
                    )?,
                    Plane::with_data(
                        self.geometry.components[1].width,
                        self.geometry.components[1].height,
                        cb,
                    )?,
                    Plane::with_data(
                        self.geometry.components[2].width,
                        self.geometry.components[2].height,
                        cr,
                    )?,
                ];
                return Ok(DecodedFrame {
                    info: self.info,
                    sequence,
                    planes,
                });
            }
        }
        self.decode_current_cpu(sequence)
    }

    /// CPU 路径解码当前 sequence 并分配三路 `u8` 输出平面封装为 [`DecodedFrame`]。
    fn decode_current_cpu(&mut self, sequence: u8) -> Result<DecodedFrame> {
        let mut y = vec![0u8; self.geometry.components[0].width * self.geometry.components[0].height];
        let mut cb = vec![0u8; self.geometry.components[1].width * self.geometry.components[1].height];
        let mut cr = vec![0u8; self.geometry.components[2].width * self.geometry.components[2].height];
        self.decode_current_cpu_into([&mut y, &mut cb, &mut cr])?;
        let planes = [
            Plane::with_data(
                self.geometry.components[0].width,
                self.geometry.components[0].height,
                y,
            )?,
            Plane::with_data(
                self.geometry.components[1].width,
                self.geometry.components[1].height,
                cb,
            )?,
            Plane::with_data(
                self.geometry.components[2].width,
                self.geometry.components[2].height,
                cr,
            )?,
        ];
        Ok(DecodedFrame {
            info: self.info,
            sequence,
            planes,
        })
    }

    /// CPU 解码主流水线：复用 `CpuDecodeWorkspace`，原地解包反量化全部子带后，
    /// 三路分量并行执行 5 级（4:2:0 色度 4 级）逆 DWT、加回 +0.5 偏置、裁边并 `u8` 饱和写回 `dst_planes`。
    fn decode_current_cpu_into(&mut self, dst_planes: [&mut [u8]; 3]) -> Result<()> {
        // 延迟初始化 CPU 复用工作区：仅在首次走 CPU 解码时分配金字塔与条带脏标记。
        let ws = self
            .cpu
            .get_or_insert_with(|| CpuDecodeWorkspace::new(&self.geometry));
        // 阶段 1：所有子带并行解包位平面与符号位，中点反量化写入 `ws.components`（缺块自动清零）。
        decode_all_bands_into(
            &self.geometry,
            &self.payload_buf,
            &self.block_offsets,
            &self.block_lens,
            self.options.strict,
            &mut ws.components,
            &mut ws.band_strip_dirty,
        )?;

        // 阶段 2：三路 Y/Cb/Cr 分量互不依赖，并行做逆 DWT + 裁剪补边 + `+0.5` / `[0,1]` / `u8` 饱和写出。
        let [dst0, dst1, dst2] = dst_planes;
        let mut outs = [dst0, dst1, dst2];
        ws.components
            .par_iter()
            .zip(ws.dwt_scratch.par_iter_mut())
            .zip(outs.par_iter_mut())
            .enumerate()
            .try_for_each(|(component, ((wave, scratch), out))| {
                let component_geo = self.geometry.component(component);
                inverse_component_to_plane_into(wave, component_geo, out, scratch)
            })
    }

    /// 调试/校验：返回当前 sequence 的 CPU 解析子带（不做逆 DWT）。
    #[doc(hidden)]
    pub fn debug_decode_bands(&self) -> Result<Vec<WaveletComponent>> {
        let mut components = [
            WaveletComponent::zero(self.geometry.component(0)),
            WaveletComponent::zero(self.geometry.component(1)),
            WaveletComponent::zero(self.geometry.component(2)),
        ];
        let mut strip_dirty: Vec<Vec<u8>> = self
            .geometry
            .bands
            .iter()
            .map(|b| {
                let level = components[b.component].level(b.level);
                let plane = match b.band {
                    0 => level.ll.as_ref().expect("LL band missing"),
                    1 => &level.hl,
                    2 => &level.lh,
                    3 => &level.hh,
                    _ => unreachable!(),
                };
                vec![0u8; plane.height.div_ceil(32)]
            })
            .collect();
        decode_all_bands_into(
            &self.geometry,
            &self.payload_buf,
            &self.block_offsets,
            &self.block_lens,
            self.options.strict,
            &mut components,
            &mut strip_dirty,
        )?;
        Ok(components.into_iter().collect())
    }

    /// 调试/校验：把 GPU 反量化后的某个分量金字塔回读到 CPU。
    #[doc(hidden)]
    #[cfg(feature = "vulkan")]
    pub fn debug_gpu_pyramid(&mut self, component: usize) -> Result<Option<Vec<f32>>> {
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU decoder lock poisoned".into()))?;
        match guard.as_mut() {
            Some(gpu) => Ok(Some(gpu.debug_read_pyramid(component)?)),
            None => Ok(None),
        }
    }
}

/// 并行把所有子带原地解码写入复用的 `components` 金字塔（零双份金字塔分配 + Dirty-Strip 跳过全零清零）。
///
/// 先将三路分量的全部子带（`LL`/`HL`/`LH`/`HH`）与其专属的 `band_strip_dirty` 切片打包为互不重叠的
/// 目标列表 `targets`，再交由 Rayon 在子带粒度并行调用 [`decode_band_into`]（大子带内部会进一步按 32 行条带并行）。
fn decode_all_bands_into(
    geometry: &Geometry,
    payload_buf: &[u8],
    block_offsets: &[u32],
    block_lens: &[u32],
    strict: bool,
    components: &mut [WaveletComponent; 3],
    band_strip_dirty: &mut [Vec<u8>],
) -> Result<()> {
    // 把 band_strip_dirty 拆成与 geometry.bands 一一对应的可变引用切片表。
    let mut dirty_refs: Vec<Option<&mut [u8]>> =
        band_strip_dirty.iter_mut().map(|v| Some(v.as_mut_slice())).collect();
    let mut targets: Vec<(&BandLayout, &mut Band, &mut [u8])> =
        Vec::with_capacity(geometry.bands.len());
    for (comp_idx, comp) in components.iter_mut().enumerate() {
        for (level_idx, level_opt) in comp.levels.iter_mut().enumerate() {
            let Some(level) = level_opt.as_mut() else {
                continue;
            };
            if let Some(ll) = level.ll.as_mut() {
                if let Some(pos) = geometry
                    .bands
                    .iter()
                    .position(|b| b.component == comp_idx && b.level == level_idx && b.band == 0)
                {
                    targets.push((
                        &geometry.bands[pos],
                        ll,
                        dirty_refs[pos].take().expect("unique band dirty slice"),
                    ));
                }
            }
            for (band_idx, band_ref) in [(1usize, &mut level.hl), (2, &mut level.lh), (3, &mut level.hh)] {
                if let Some(pos) = geometry
                    .bands
                    .iter()
                    .position(|b| b.component == comp_idx && b.level == level_idx && b.band == band_idx)
                {
                    targets.push((
                        &geometry.bands[pos],
                        band_ref,
                        dirty_refs[pos].take().expect("unique band dirty slice"),
                    ));
                }
            }
        }
    }

    targets.into_par_iter().try_for_each(|(band_layout, band, dirty)| {
        decode_band_into(
            geometry,
            payload_buf,
            block_offsets,
            block_lens,
            strict,
            band_layout,
            band,
            dirty,
        )
    })
}

/// 解码一个子带的所有已到达 32x32 块：按 32 行条带并行融合 Dirty-Strip 跳过与反量化。
///
/// Dirty-Strip 四态转换（保证上一帧系数绝不泄漏，同时避免高频空条带无谓 `memset`）：
/// - `dirty == 0` 且本条带无块：保持 0，零内存触碰直接返回；
/// - `dirty == 1` 且本条带无块：整条带填 `0.0` 并清标记为 `0`；
/// - `dirty == 1` 且本条带有块：先填 `0.0` 清除上一帧残留（含本帧缺失的块），再散写已到达块；
/// - `dirty == 0` 且本条带有块：条带原本全零，置 `dirty = 1` 后直接散写非零系数即可。
///
/// 当子带元素数 `>= 16384` 且行数超过 32 时，启用 Rayon 按条带并行；否则串行避免调度开销。
#[allow(clippy::too_many_arguments)]
fn decode_band_into(
    geometry: &Geometry,
    payload_buf: &[u8],
    block_offsets: &[u32],
    block_lens: &[u32],
    strict: bool,
    band_layout: &BandLayout,
    band: &mut Band,
    strip_dirty: &mut [u8],
) -> Result<()> {
    let start = band_layout.block32_start as usize;
    let band_width = band.width;
    let band_height = band.height;
    let blocks_x_32 = band_width.div_ceil(32);
    let strip_elems = band_width * 32;

    let decode_strip = |by: usize, strip: &mut [f32], dirty: &mut u8| -> Result<()> {
        let row_block_base = start + by * blocks_x_32;
        let row_offsets = &block_offsets[row_block_base..row_block_base + blocks_x_32];
        let strip_h = (band_height - by * 32).min(32);

        if row_offsets.contains(&BLOCK_OFFSET_SKIP) {
            // 增量帧路径：不可整条带清零，逐块决定保留上一帧 / 块级清零 / 块级覆写。
            for (bx, &off) in row_offsets.iter().enumerate() {
                if off == BLOCK_OFFSET_SKIP {
                    continue;
                }
                let origin_x = bx * 32;
                let block_w = (band_width - origin_x).min(32);
                for y in 0..strip_h {
                    let row = y * band_width + origin_x;
                    strip[row..row + block_w].fill(0.0);
                }
                if off == BLOCK_OFFSET_EMPTY {
                    continue;
                }
                *dirty = 1;
                let global_index = row_block_base + bx;
                let len = block_lens[global_index] as usize;
                let packet = &payload_buf[off as usize..off as usize + len];
                if let Err(err) = decode_block32_into_strip(
                    geometry,
                    packet,
                    global_index,
                    strip,
                    band_width,
                    strip_h,
                    origin_x,
                ) {
                    if strict {
                        return Err(err);
                    }
                }
            }
            return Ok(());
        }

        let has_any = row_offsets.iter().any(|&off| off != BLOCK_OFFSET_EMPTY);

        if !has_any {
            // 上一帧本条带本来就全零 → 直接零内存触碰跳过；否则清零并标干净。
            if *dirty != 0 {
                strip.fill(0.0);
                *dirty = 0;
            }
            return Ok(());
        }

        // 仅当上一帧脏过时才清零；若本来就是干净全零条带，直接反量化覆盖非零系数即可。
        if *dirty != 0 {
            strip.fill(0.0);
        }
        *dirty = 1;

        for (bx, &off) in row_offsets.iter().enumerate() {
            if off == BLOCK_OFFSET_EMPTY {
                continue;
            }
            let global_index = row_block_base + bx;
            let len = block_lens[global_index] as usize;
            let packet = &payload_buf[off as usize..off as usize + len];
            match decode_block32_into_strip(
                geometry,
                packet,
                global_index,
                strip,
                band_width,
                strip_h,
                bx * 32,
            ) {
                Ok(()) => {}
                Err(err) => {
                    // 严格模式立即中止；非严格模式下损坏块等价于丢包（条带中保持全零系数）。
                    if strict {
                        return Err(err);
                    }
                }
            }
        }
        Ok(())
    };

    if band.data.len() >= 16384 && band_height > 32 {
        band.data
            .par_chunks_mut(strip_elems)
            .zip(strip_dirty.par_iter_mut())
            .enumerate()
            .try_for_each(|(by, (strip, dirty))| decode_strip(by, strip, dirty))
    } else {
        for (by, (strip, dirty)) in band
            .data
            .chunks_mut(strip_elems)
            .zip(strip_dirty.iter_mut())
            .enumerate()
        {
            decode_strip(by, strip, dirty)?;
        }
        Ok(())
    }
}

/// 单个活动 8x8 子块的头描述符（栈上暂存，避免解包循环重复查表与字节拼装）。
#[derive(Clone, Copy, Default)]
struct BlockDescriptor {
    /// 该 8x8 块在 32x32 块内的 4x4 槽位号（`0..16`，`slot_x = slot & 3`，`slot_y = slot >> 2`）。
    slot: u8,
    /// 8 位打包字段：低 4 位为基础位平面数 `q_bits`，高 4 位为 8x8 局部量化微调索引（供 `decode_quant_scale` 使用）。
    qscale: u8,
    /// 16 位控制字：8 个 2-bit 槽位，分别编码 8 个 4x2 子块相对 `q_bits` 的附加位平面数（`0..=3`）。
    control: u16,
}

/// 拆一个 32x32 包并直接反量化写入 32 行条带（零堆分配、寄存器位平面解包、跳过零子块）。
///
/// 采用三遍扫描结构以兼顾边界安全校验与热路径吞吐：
/// 1. **第一遍（元数据与长度校验）**：按 `ballot` 置位顺序读取各活动 8x8 块的 `control` 与 `qscale`，
///    统计位平面总字节数并校验不越界；
/// 2. **第二遍（位平面幅值重建）**：在未初始化的 4 KiB 栈数组 `MaybeUninit<[[u32; 64]; 16]>` 中，
///    仅对 `planes > 0` 的 4x2 子块逐位 MSB-first 重建 8 个整数幅值并统计非零符号总数，校验符号区边界；
/// 3. **第三遍（符号读取与中点反量化写回）**：按 LSB-first 紧密位流取出每个非零系数的符号位，
///    计算 `±(magnitude + 0.5) * block_scale * decode_quant_scale(qscale >> 4)` 并按 4x2 布局散写至 `strip`；
///    完全位于子带内部的 32x32 块走无每像素越界检查的快路径，边缘块逐系数裁剪写回。
fn decode_block32_into_strip(
    geometry: &Geometry,
    packet: &[u8],
    global_index: usize,
    strip: &mut [f32],
    band_width: usize,
    strip_height: usize,
    origin_x: usize,
) -> Result<()> {
    let header = BlockHeader::from_bytes(packet)?;
    if header.extended {
        return Err(Error::InvalidBitstream(
            "extended packet inside coefficient block",
        ));
    }
    if header.block_index as usize != global_index {
        return Err(Error::InvalidBitstream("block index mismatch"));
    }
    let payload_words = header.payload_words as usize;
    if payload_words < 2 || payload_words * 4 > packet.len() {
        return Err(Error::InvalidBitstream("invalid payload size"));
    }
    let data = &packet[..payload_words * 4];
    let ballot = header.ballot;
    let num_active = ballot.count_ones() as usize;
    let control_start = BLOCK_HEADER_SIZE;
    let qscale_start = control_start + 2 * num_active;
    let plane_start = qscale_start + num_active;
    if plane_start > data.len() {
        return Err(Error::InvalidBitstream("truncated block header arrays"));
    }

    // 第一遍：栈上读取活动 8x8 控制字/qscale，计算位平面总字节数。
    let mut descriptors = [BlockDescriptor::default(); 16];
    let mut plane_bytes = 0usize;
    let mut mask = ballot;
    let mut idx = 0usize;
    while mask != 0 {
        let slot = mask.trailing_zeros() as u8;
        mask &= mask - 1;
        let control = u16::from_le_bytes([
            data[control_start + 2 * idx],
            data[control_start + 2 * idx + 1],
        ]);
        let qscale = data[qscale_start + idx];
        let q_bits = (qscale & 0xf) as usize;
        let mut planes = q_bits * 8;
        let mut c = control;
        for _ in 0..8 {
            planes += (c & 0x3) as usize;
            c >>= 2;
        }
        plane_bytes += planes;
        descriptors[idx] = BlockDescriptor {
            slot,
            qscale,
            control,
        };
        idx += 1;
    }

    let sign_start = plane_start + plane_bytes;
    if sign_start > data.len() {
        return Err(Error::InvalidBitstream("truncated magnitude planes"));
    }

    // 第二遍：寄存器内重建每个 8x8 的整数幅值并统计符号总数（零堆分配、免 4 KB 栈清零：
    // 第三遍仅访问此处 `planes > 0` 已完整写入的子块）。
    let mut magnitudes = std::mem::MaybeUninit::<[[u32; 64]; 16]>::uninit();
    let mag_ptr = magnitudes.as_mut_ptr() as *mut [u32; 64];
    let mut offset = plane_start;
    let mut sign_count = 0usize;
    for i in 0..num_active {
        let desc = descriptors[i];
        let q_bits = (desc.qscale & 0xf) as usize;
        // SAFETY: i < num_active <= 16，仅向已初始化子块写入 8 个 u32。
        let block_ptr = unsafe { (*mag_ptr.add(i)).as_mut_ptr() };
        let mut c = desc.control;
        for subblock in 0..8usize {
            let planes = q_bits + (c & 0x3) as usize;
            c >>= 2;
            if planes == 0 {
                continue;
            }
            let mut m0 = 0u32;
            let mut m1 = 0u32;
            let mut m2 = 0u32;
            let mut m3 = 0u32;
            let mut m4 = 0u32;
            let mut m5 = 0u32;
            let mut m6 = 0u32;
            let mut m7 = 0u32;
            for _ in 0..planes {
                let byte = data[offset] as u32;
                offset += 1;
                m0 = (m0 << 1) | (byte & 1);
                m1 = (m1 << 1) | ((byte >> 1) & 1);
                m2 = (m2 << 1) | ((byte >> 2) & 1);
                m3 = (m3 << 1) | ((byte >> 3) & 1);
                m4 = (m4 << 1) | ((byte >> 4) & 1);
                m5 = (m5 << 1) | ((byte >> 5) & 1);
                m6 = (m6 << 1) | ((byte >> 6) & 1);
                m7 = (m7 << 1) | ((byte >> 7) & 1);
            }
            let base = subblock * 8;
            // SAFETY: block_ptr 指向第 i 个活动块的 64 元素数组，subblock ∈ 0..8 故 base..base+8 在界内。
            unsafe {
                *block_ptr.add(base) = m0;
                *block_ptr.add(base + 1) = m1;
                *block_ptr.add(base + 2) = m2;
                *block_ptr.add(base + 3) = m3;
                *block_ptr.add(base + 4) = m4;
                *block_ptr.add(base + 5) = m5;
                *block_ptr.add(base + 6) = m6;
                *block_ptr.add(base + 7) = m7;
            }
            sign_count += usize::from(m0 != 0)
                + usize::from(m1 != 0)
                + usize::from(m2 != 0)
                + usize::from(m3 != 0)
                + usize::from(m4 != 0)
                + usize::from(m5 != 0)
                + usize::from(m6 != 0)
                + usize::from(m7 != 0);
        }
    }
    debug_assert_eq!(offset, sign_start);
    if sign_start + sign_count.div_ceil(8) > data.len() {
        return Err(Error::InvalidBitstream("truncated sign payload"));
    }

    // 第三遍：反量化并写入条带（零系数跳过写回；内部块免每像素越界检查）。
    let layout = &geometry.blocks32[global_index];
    let block_scale = decode_quant(header.quant_code);
    let sign_data = &data[sign_start..];
    let mut sign_bit = 0usize;
    let block_interior =
        origin_x + 32 <= band_width && strip_height == 32 && layout.width_8 == 4 && layout.height_8 == 4;

    for i in 0..num_active {
        let desc = descriptors[i];
        let slot = desc.slot as usize;
        let slot_x = slot & 3;
        let slot_y = slot >> 2;
        let scale = block_scale * decode_quant_scale(desc.qscale >> 4);
        let q_bits = (desc.qscale & 0xf) as usize;
        // SAFETY: i < num_active <= 16，此处仅取只读指针，实际读取限定在第二遍已写入的 planes > 0 子块内。
        let block_ptr = unsafe { (*mag_ptr.add(i)).as_ptr() };
        let mut c = desc.control;

        if block_interior {
            let slot_origin_x = origin_x + slot_x * 8;
            let slot_origin_y = slot_y * 8;
            for subblock in 0..8usize {
                let planes = q_bits + (c & 0x3) as usize;
                c >>= 2;
                if planes == 0 {
                    continue;
                }
                // 8x8 块内部按 2 列 × 4 行共 8 个 4x2 子块排列：
                // bit2 决定左/右半块（+0 或 +4 列），低 2 位决定竖直 2 行条带（0/2/4/6 行）。
                let base_x = slot_origin_x + 4 * (subblock >> 2);
                let row0 = (slot_origin_y + 2 * (subblock & 3)) * band_width + base_x;
                let row1 = row0 + band_width;
                // SAFETY: 第二遍对每个 planes > 0 的 subblock 已完整初始化 8 个 u32。
                let mags = unsafe { std::slice::from_raw_parts(block_ptr.add(subblock * 8), 8) };
                for k in 0..8usize {
                    let magnitude = mags[k];
                    if magnitude == 0 {
                        continue;
                    }
                    // 仅非零系数消费 1 bit 符号位（LSB-first）。
                    let negative = ((sign_data[sign_bit >> 3] >> (sign_bit & 7)) & 1) != 0;
                    sign_bit += 1;
                    // 量化区间的中心点重建：(magnitude + 0.5) * scale，降低均匀量化偏置误差。
                    let signed = (magnitude as f32 + 0.5) * scale;
                    let val = if negative { -signed } else { signed };
                    // 4x2 子块内按列优先偶/奇行交织：k >> 1 为列偏移 (0..4)，k & 1 为行偏移 (0/1)。
                    let dst = if (k & 1) == 0 {
                        row0 + (k >> 1)
                    } else {
                        row1 + (k >> 1)
                    };
                    strip[dst] = val;
                }
            }
        } else {
            // 频带边缘块路径：先消费完所有符号位以维持跨子块位流同步，再过滤越界坐标。
            let in_range = (slot_x as u32) < layout.width_8 && (slot_y as u32) < layout.height_8;
            let slot_origin_x = origin_x + slot_x * 8;
            let slot_origin_y = slot_y * 8;
            for subblock in 0..8usize {
                let planes = q_bits + (c & 0x3) as usize;
                c >>= 2;
                if planes == 0 {
                    continue;
                }
                let base_x = slot_origin_x + 4 * (subblock >> 2);
                let base_y = slot_origin_y + 2 * (subblock & 3);
                // SAFETY: 第二遍对每个 planes > 0 的 subblock 已完整初始化 8 个 u32。
                let mags = unsafe { std::slice::from_raw_parts(block_ptr.add(subblock * 8), 8) };
                for k in 0..8usize {
                    let magnitude = mags[k];
                    if magnitude == 0 {
                        continue;
                    }
                    let negative = ((sign_data[sign_bit >> 3] >> (sign_bit & 7)) & 1) != 0;
                    sign_bit += 1;
                    if !in_range {
                        continue;
                    }
                    let x = base_x + (k >> 1);
                    let y = base_y + (k & 1);
                    if x >= band_width || y >= strip_height {
                        continue;
                    }
                    let signed = (magnitude as f32 + 0.5) * scale;
                    strip[y * band_width + x] = if negative { -signed } else { signed };
                }
            }
        }
    }

    Ok(())
}

/// 测试/调试辅助：解码完整码流中的第一帧并返回平面。
#[doc(hidden)]
pub fn debug_decode_frame(info: &VideoInfo, data: &[u8]) -> Result<Vec<Plane>> {
    let frames = crate::decode_bitstream(*info, data, false)?;
    frames
        .into_iter()
        .next()
        .map(|frame| frame.planes.to_vec())
        .ok_or(Error::InvalidBitstream("no complete frame in bitstream"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::Encoder;
    use crate::format::ChromaSubsampling;

    /// 生成用于回环测试的 8-bit 简单帧。
    fn test_frame(info: VideoInfo) -> YcbcrFrame {
        let width = info.width as usize;
        let height = info.height as usize;
        let mut y = Plane::new(width, height);
        for yy in 0..height {
            for xx in 0..width {
                let v = (0.5 + 0.2 * (xx as f32 * 0.05).sin() + 0.2 * (yy as f32 * 0.04).cos())
                    .clamp(0.0, 1.0);
                y.data[yy * width + xx] = (v * 255.0 + 0.5).floor() as u8;
            }
        }
        let (cw, ch) = info.chroma_dimensions();
        let cw = cw as usize;
        let ch = ch as usize;
        let mut cb = Plane::new(cw, ch);
        let mut cr = Plane::new(cw, ch);
        cb.data.fill(128);
        cr.data.fill(128);
        YcbcrFrame::new(info, [y, cb, cr]).unwrap()
    }

    /// 编码 → 收包 → 解码应产生正确尺寸的帧。
    #[test]
    fn roundtrip_produces_frame() {
        let info = VideoInfo::new(128, 128, ChromaSubsampling::Chroma420);
        let frame = test_frame(info);
        let mut encoder = Encoder::new(info).unwrap();
        let encoded = encoder.encode(&frame, 1 << 20).unwrap();
        let mut decoder = Decoder::new(info).unwrap();
        decoder.push_packet(&encoded.to_bitstream()).unwrap();
        let decoded = decoder.take_frame(false).unwrap().unwrap();
        assert_eq!(decoded.planes[0].width, 128);
        assert_eq!(decoded.planes[0].height, 128);
        assert_eq!(decoded.planes[1].width, 64);
    }

    /// 验证 Dirty-Strip 跨帧复用：稠密帧 → 空帧/低码率帧 → 稠密帧不得残留上一帧系数。
    #[test]
    fn dirty_strip_reuse_never_leaks_previous_frame() {
        let info = VideoInfo::new(256, 256, ChromaSubsampling::Chroma420);
        let dense = test_frame(info);
        let mut flat = YcbcrFrame::new(
            info,
            [
                Plane::with_data(256, 256, vec![128u8; 256 * 256]).unwrap(),
                Plane::with_data(128, 128, vec![128u8; 128 * 128]).unwrap(),
                Plane::with_data(128, 128, vec![128u8; 128 * 128]).unwrap(),
            ],
        )
        .unwrap();
        let mut enc = Encoder::with_options(
            info,
            crate::encoder::EncoderOptions {
                acceleration: Acceleration::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Cpu,
                ..Default::default()
            },
        )
        .unwrap();

        let b0 = enc.encode(&dense, 1 << 18).unwrap().to_bitstream();
        let b1 = enc.encode(&flat, 1 << 14).unwrap().to_bitstream();
        // 改变一点亮区再编一次
        flat.planes[0].data[0] = 240;
        let b2 = enc.encode(&flat, 1 << 18).unwrap().to_bitstream();

        for bs in [&b0, &b1, &b2] {
            dec.push_packet(bs).unwrap();
            let got = dec.take_frame(false).unwrap().unwrap();
            let mut fresh = Decoder::with_options(
                info,
                DecoderOptions {
                    acceleration: Acceleration::Cpu,
                    ..Default::default()
                },
            )
            .unwrap();
            fresh.push_packet(bs).unwrap();
            let expected = fresh.take_frame(false).unwrap().unwrap();
            assert_eq!(got.planes[0].data, expected.planes[0].data);
            assert_eq!(got.planes[1].data, expected.planes[1].data);
            assert_eq!(got.planes[2].data, expected.planes[2].data);
        }
    }

    /// 构造带高对比度棋盘格（左上角）与局部纹理块（右下角）的测试帧，用于检验局部增量与 CLEAR 防残影。
    fn patterned_frame(info: VideoInfo, checker_tl: bool, patch_br: bool) -> YcbcrFrame {
        let w = info.width as usize;
        let h = info.height as usize;
        let mut y = Plane::new(w, h);
        for yy in 0..h {
            for xx in 0..w {
                let mut v = 128u8;
                if checker_tl && xx >= 16 && xx < 112 && yy >= 16 && yy < 112 {
                    v = if ((xx / 4) ^ (yy / 4)) & 1 == 0 { 235 } else { 20 };
                } else if patch_br && xx >= w - 112 && xx < w - 16 && yy >= h - 112 && yy < h - 16 {
                    v = (((xx * 7 + yy * 13) % 200) + 28) as u8;
                }
                y.data[yy * w + xx] = v;
            }
        }
        let (cw, ch) = info.chroma_dimensions();
        let mut cb = Plane::new(cw as usize, ch as usize);
        let mut cr = Plane::new(cw as usize, ch as usize);
        cb.data.fill(128);
        cr.data.fill(128);
        YcbcrFrame::new(info, [y, cb, cr]).unwrap()
    }

    fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mse: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x as f64 - y as f64;
                d * d
            })
            .sum::<f64>()
            / a.len() as f64;
        if mse <= 1e-12 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    fn run_delta_sequence_check(accel: Acceleration) {
        let info = VideoInfo::new(640, 384, ChromaSubsampling::Chroma420);
        let f0 = patterned_frame(info, true, false);
        let f1 = f0.clone(); // 完全静止
        let f2 = patterned_frame(info, true, true); // 仅右下角局部变化
        let f3 = patterned_frame(info, false, true); // 左上角高对比度棋盘格被擦成纯灰 -> 触发 CLEAR

        let mut enc = Encoder::with_options(
            info,
            crate::encoder::EncoderOptions {
                acceleration: accel,
                delta_blocks: true,
                intra_refresh_frames: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();

        let budget = 1 << 18; // 256 KiB
        let mut bs0 = Vec::new();
        let mut bs1 = Vec::new();
        let mut bs2 = Vec::new();
        let mut bs3 = Vec::new();
        let mut bs4 = Vec::new();

        let h0 = enc.encode_into(&f0, budget, &mut bs0).unwrap();
        let h1 = enc.encode_into(&f1, budget, &mut bs1).unwrap();
        let h2 = enc.encode_into(&f2, budget, &mut bs2).unwrap();
        let h3 = enc.encode_into(&f3, budget, &mut bs3).unwrap();
        enc.force_keyframe();
        let h4 = enc.encode_into(&f3, budget, &mut bs4).unwrap();

        eprintln!(
            "[{:?}] full0={}B({} blk) static1={}B({} blk) partial2={}B({} blk) clear3={}B({} blk) key4={}B({} blk)",
            accel,
            bs0.len(),
            h0.total_blocks,
            bs1.len(),
            h1.total_blocks,
            bs2.len(),
            h2.total_blocks,
            bs3.len(),
            h3.total_blocks,
            bs4.len(),
            h4.total_blocks
        );

        assert!(!h0.delta, "首帧必须是全量关键帧");
        assert!(
            h1.delta && h1.total_blocks == 0 && bs1.len() == 8,
            "静止帧应仅占 8 B，实际 {} B (blocks={})",
            bs1.len(),
            h1.total_blocks
        );
        assert!(h2.delta, "局部变化帧应为增量帧");
        assert!(h3.delta, "擦除棋盘格帧应为增量帧");
        assert!(!h4.delta, "force_keyframe 后应发全量关键帧");

        // 无参考帧时收到增量帧必须拒绝出帧。
        let mut no_ref_dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();
        no_ref_dec.push_packet(&bs2).unwrap();
        assert!(!no_ref_dec.frame_ready(true), "无参考帧基线时增量帧不得就绪");

        // 依次解码 F0 -> F1 -> F2 -> F3 并校验重建质量与无残影。
        dec.push_packet(&bs0).unwrap();
        let d0 = dec.take_frame(false).unwrap().unwrap();
        assert!(psnr_u8(&d0.planes[0].data, &f0.planes[0].data) > 40.0);

        dec.push_packet(&bs1).unwrap();
        let d1 = dec.take_frame(false).unwrap().unwrap();
        assert_eq!(d1.planes[0].data, d0.planes[0].data, "静止空增量帧应与上一帧逐像素一致");

        dec.push_packet(&bs2).unwrap();
        let d2 = dec.take_frame(false).unwrap().unwrap();
        let p2 = psnr_u8(&d2.planes[0].data, &f2.planes[0].data);
        assert!(p2 > 40.0, "局部增量帧 PSNR 过低: {p2:.2} dB");

        dec.push_packet(&bs3).unwrap();
        let d3 = dec.take_frame(false).unwrap().unwrap();
        let p3 = psnr_u8(&d3.planes[0].data, &f3.planes[0].data);
        assert!(p3 > 42.0, "CLEAR 擦除棋盘格后 PSNR 过低（可能存在残影）: {p3:.2} dB");
        // 严格检查左上角原棋盘格区域内部无残影（均接近 128）。
        let w = info.width as usize;
        let mut max_ghost_err = 0i32;
        for yy in 24..104 {
            for xx in 24..104 {
                let err = (d3.planes[0].data[yy * w + xx] as i32 - 128).abs();
                max_ghost_err = max_ghost_err.max(err);
            }
        }
        assert!(max_ghost_err <= 4, "左上角擦除区存在棋盘格残影，最大误差={max_ghost_err}");

        // force_keyframe 后新解码器可直接解码。
        no_ref_dec.push_packet(&bs4).unwrap();
        let d4 = no_ref_dec.take_frame(false).unwrap().unwrap();
        assert!(psnr_u8(&d4.planes[0].data, &f3.planes[0].data) > 42.0);
    }

    #[test]
    fn delta_blocks_roundtrip_cpu() {
        run_delta_sequence_check(Acceleration::Cpu);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn delta_blocks_roundtrip_vulkan() {
        let info = VideoInfo::new(128, 128, ChromaSubsampling::Chroma420);
        if Encoder::with_options(
            info,
            crate::encoder::EncoderOptions {
                acceleration: Acceleration::Vulkan,
                ..Default::default()
            },
        )
        .is_err()
        {
            return; // 无 Vulkan 设备环境跳过
        }
        run_delta_sequence_check(Acceleration::Vulkan);
    }
}
