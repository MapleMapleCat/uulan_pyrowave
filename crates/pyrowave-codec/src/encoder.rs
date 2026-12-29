//! 帧编码器：预处理、前向 DWT、块量化、全局 RDO 与 v1 码流打包。
//!
//! # 整帧编码流水线
//!
//! 1. **补边与前向 DWT**：将 `u8` 输入按 32 像素对齐镜像补边并平移 `-0.5` 直流偏置，
//!    三路分量并行执行 5 级（4:2:0 色度 4 级）CDF 9/7 不可逆前向 DWT；
//! 2. **分区量化与 RD 统计**：按子带与 32x32 块划分，对每个 8x8 块做自适应量化，
//!    记录压缩幅值/符号以及 `q = 0..=15` 的码率-失真曲线，再聚合为 `Block32Rate`；
//! 3. **全局 RDO 码率分配**：以单帧硬字节预算为约束运行 128 桶 × 16 子区 RDO，
//!    求出每个 32x32 块的统一截断档位 `q`；
//! 4. **熵打包与传输层分包**：按 `q` 顺序打包 8 字节块头、控制字、`qscale`、幅值位平面与
//!    非零符号位并做 4 字节对齐，生成按 `block_index` 升序排列的 32x32 块包；调用方随后可通过
//!    [`EncodedFrame::packetize`] 按 MTU 上限切分为 UDP 传输包（首包携带 `SequenceHeader`，单块不拆分）。
//!
//! # CPU / GPU 混合路径与自动降级
//!
//! - `Acceleration::Auto`（默认）：在启用 `vulkan` 特性时优先初始化 Vulkan compute 编码器；
//!   若无可用设备或初始化失败，将错误保存在 [`Encoder::gpu_error`] 并静默降级至 CPU 路径；
//! - `Acceleration::Vulkan`：初始化失败时直接返回错误，不降级；
//! - `Acceleration::Cpu`：跳过 Vulkan，始终走 CPU 路径；
//! - **GPU 数据接口衔接**：GPU 路径在 compute 管线内完成步骤 1–4 并输出 `GpuEncoded`
//!   （扁平压缩码流 + 每块 8 字节 `GpuBlockMeta` 偏移/字长表），CPU 仅负责按 `meta` 切片
//!   组装 [`EncodedFrame`] 或直接连续拷贝到复用输出缓冲，不做任何位平面运算；
//!   `encode_gpu_into` / `encode_gpu_scaled_into` 进一步支持外部 GPU 纹理零拷贝直编。
//!
//! # 工作区复用、并行划分与码率控制边界
//!
//! - **跨帧复用**：CPU 路径通过延迟分配的 `CpuEncodeWorkspace` 跨帧复用小波金字塔、DWT 行缓冲、
//!   紧凑量化块、32x32 率表、RDO 缓冲与打包元数据；`encode_into` / `encode_nv12_into` 复用调用方 `out` 缓冲，
//!   消除每帧每块 `Vec<u8>` 堆分配。
//! - **多线程并行粒度**：各分量、子带、32x32 块与最终打包均无跨块依赖：
//!   DWT 按 3 路分量并行，量化按子带 + 32x32 块并行，率点聚合按 32x32 块并行，
//!   熵打包在非空块数 `>= 16` 时按块并行直写互不重叠的字节区间。
//! - **码率控制边界**：`target_bytes` 包含 8 字节 `SequenceHeader`，小于 8 字节直接返回
//!   `Error::BudgetTooSmall`；实际 payload 预算先向下对齐到 4 字节（`target_bytes & !3`）再扣除 8 字节并换算为
//!   32 位 `target_words`。若即使最大截断仍超预算，仍正常返回码流并由 [`EncodedFrame::is_within_budget`]
//!   反映超支状态；单块若超出 12 位 `payload_words` 上限（`0x0fff` 字）则被跳过以保证包头合法。

use std::sync::Arc;
#[cfg(feature = "vulkan")]
use std::sync::Mutex;

use rayon::prelude::*;
use rayon::ThreadPool;

use crate::accel::{Acceleration, Precision};
use crate::bitstream::{BlockHeader, SequenceHeader, BLOCK_HEADER_SIZE};
use crate::dwt::{
    forward_component_from_u8_into, DwtScratch, StridedPlane, WaveletComponent,
};
use crate::error::{Error, Result};
use crate::format::{VideoInfo, YcbcrFrame};
use crate::geometry::{BandLayout, Geometry};
use crate::quant::block::{
    code_word_from_subblock_max, has_avx2, quantize_block_compact_into,
    quantize_block_strided_compact_into, BandQuantParams, CompactQuantBlock, QuantizedBlock,
};
use crate::quant::csf;
use crate::quant::scale::{
    base_quant_code_with_profile, decode_quant, decode_quant_scale, modify_quant_code,
    quantize_code_word, QuantProfile,
};
use crate::rdo::{self, Block32Rate, RdoScratch, RdoTemporalState};

/// 完整帧字节预算扣除 sequence 头后，向下取整到 32 位字。
#[inline]
fn payload_budget_words(target_bytes: usize) -> usize {
    target_bytes.saturating_sub(crate::bitstream::SEQUENCE_HEADER_SIZE) / 4
}

/// 一个已经完整打包的 32x32 块包（含 8 字节头）。
#[derive(Clone, Debug)]
pub struct EncodedBlock {
    /// 全局 32x32 块索引，也是码流头里的 `block_index`。
    pub block_index: u32,
    /// 完整包字节，长度是 4 的倍数。
    pub bytes: Vec<u8>,
}

/// 一帧的编码结果。
///
/// sequence 头单独保存，方便调用方自己决定如何分片、加重传标记等。
#[derive(Clone, Debug)]
pub struct EncodedFrame {
    /// 本帧 sequence 头。
    pub sequence_header: SequenceHeader,
    /// 非空 32x32 块，按 block_index 升序。
    pub blocks: Vec<EncodedBlock>,
    /// 调用方给本帧的预算，用于 `is_within_budget`。
    pub target_bytes: usize,
}

impl EncodedFrame {
    /// 返回完整码流字节数（sequence 头 + 所有块）。
    pub fn size_bytes(&self) -> usize {
        crate::bitstream::SEQUENCE_HEADER_SIZE
            + self.blocks.iter().map(|b| b.bytes.len()).sum::<usize>()
    }

    /// 是否满足本帧的硬预算。
    pub fn is_within_budget(&self) -> bool {
        self.size_bytes() <= self.target_bytes
    }

    /// 把 sequence 头和所有块追加到输出缓冲区。
    pub fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.sequence_header.to_bytes());
        for block in &self.blocks {
            out.extend_from_slice(&block.bytes);
        }
    }

    /// 构造完整码流字节。
    pub fn to_bitstream(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size_bytes());
        self.write_to(&mut out);
        out
    }

    /// 按传输层（如 UDP / MTU）上限切包，保持 32x32 块升序与原子边界。
    ///
    /// - 首个输出包总是以 8 字节 `SequenceHeader` 开头；
    /// - 单个 32x32 块是解码最小恢复单位，绝不会跨包拆分；
    /// - 若当前包已有内容且追加下一块会超过 `max_packet_bytes`，先封包再另起新包；
    /// - 若某单个块本身（或首包仅含 `SequenceHeader` + 第一块）超过 `max_packet_bytes`，
    ///   该包会超出上限以维持块边界完整。
    pub fn packetize(&self, max_packet_bytes: usize) -> Vec<Vec<u8>> {
        let mut packets = Vec::new();
        let mut current = Vec::new();
        // sequence 头必须出现在首个包的最前面。
        current.extend_from_slice(&self.sequence_header.to_bytes());

        for block in &self.blocks {
            // 当前包已非空且放不下下一块时，先封包。
            if !current.is_empty() && current.len() + block.bytes.len() > max_packet_bytes {
                packets.push(std::mem::take(&mut current));
            }
            // 块是原子单位，直接追加。
            current.extend_from_slice(&block.bytes);
        }
        // 收尾包。
        if !current.is_empty() {
            packets.push(current);
        }
        packets
    }
}

/// 小波域时域差分编码（Temporal Differential Coding, TDC）配置。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TdcConfig {
    /// 是否启用 TDC（默认 `false`，保持纯帧内 v1 行为）。
    pub enabled: bool,
    /// 循环滚动 Intra 刷新周期（帧数；`0` 表示关闭滚动刷新，默认 `60`，60fps 下约 1 秒滚完一轮）。
    pub refresh_period: u32,
    /// L2 能量门控滞回系数（默认 `0.95`：`diff_energy <= intra_energy * hysteresis` 时选 TDC）。
    pub energy_hysteresis: f32,
}

impl Default for TdcConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            refresh_period: 60,
            energy_hysteresis: 0.95,
        }
    }
}

impl TdcConfig {
    /// 返回启用 TDC 的推荐默认配置（60 帧滚动刷新，0.95 能量滞回）。
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }
}

/// 32×32 块在 TDC 编码阶段选定的模式。
pub(crate) const BLOCK_MODE_INTRA: u8 = 0;
pub(crate) const BLOCK_MODE_TDC: u8 = 1;
pub(crate) const BLOCK_MODE_SKIP: u8 = 2;
pub(crate) const BLOCK_MODE_CLEAR: u8 = 3;

/// 与帧内容无关的编码器配置。
#[derive(Clone, Default)]
pub struct EncoderOptions {
    /// 自定义 Rayon 线程池；`None` 使用全局池。
    pub thread_pool: Option<Arc<ThreadPool>>,
    /// 计算后端；默认 `Auto`（优先 Vulkan，初始化失败时记录 `gpu_error` 并自动降级至 CPU）。
    pub acceleration: Acceleration,
    /// Vulkan 小波金字塔与 DWT 精度档位；默认 `Mixed`（对齐原版 `PYROWAVE_PRECISION=1`）；CPU 路径忽略该项并恒用 FP32。
    pub precision: Precision,
    /// 小波域时域差分编码（TDC）配置；默认关闭以兼容纯帧内 v1。
    pub tdc: TdcConfig,
    /// 可选 Windows DXGI 适配器 LUID：指定时优先匹配与 D3D11/D3D12 同一块 GPU（用于零拷贝互操作）。
    #[cfg(feature = "vulkan")]
    pub device_luid: Option<[u8; 8]>,
}

/// 单个非空 32x32 块的打包元数据（跨帧复用于扁平零分配并行直写）。
///
/// 由 `prepare_pack_metas_with_ws` 在 RDO 完成后串行预计算，使后续熵打包阶段能够
/// 精确获知每块输出区间 `[out_offset, out_offset + padded_size)` 并无锁并行写入。
#[derive(Clone, Copy)]
struct BlockPackMeta {
    /// 全局 32x32 块索引（与码流头 `BlockHeader::block_index` 一致）。
    block_index: u32,
    /// RDO 为本块选定的位平面截断档位（`0..=15`）。
    q: u32,
    /// 16 位活动掩码：第 `slot` 位为 1 表示该 8x8 块在截断 `q` 后仍非空。
    ballot: u16,
    /// 本 32x32 块内活动 8x8 块的数量（等于 `ballot.count_ones()`，`1..=16`）。
    num_active: u8,
    /// 含 8 字节块头、控制字、`qscale`、位平面与符号字节在内的未对齐精确字节数。
    raw_size: u16,
    /// 向上 4 字节对齐后的最终块包字节数（`(raw_size + 3) & !3`）。
    padded_size: u16,
    /// 包总长对应的 32 位字数（`padded_size / 4`，受 12 位包头字段约束 `<= 0x0fff`）。
    payload_words: u16,
    /// 本块所有活动 8x8 块在截断 `q` 后的非零系数总个数（即需要写入的符号位总比特数）。
    total_sign_bits: u16,
    /// 本块是否为 TDC 残差块（写入 `BlockHeader::is_tdc`）。
    is_tdc: bool,
    /// 本块在完整扁平码流缓冲 `out` 中的起始字节偏移（已越过前 8 字节 `SequenceHeader`）。
    out_offset: usize,
    /// 紧凑排列的活动 8x8 块槽位索引表（前 `num_active` 项有效，升序对应 `ballot` 置位）。
    active_slots: [u8; 16],
    /// 紧凑排列的活动 8x8 块截断后控制字 + `qscale`（低 16 位控制字，高 8 位 `qscale`）。
    active_codes: [u32; 16],
}

/// 跨线程写入互不重叠输出切片的字节裸指针包装。
///
/// # 安全性约定
/// 仅用于 `pack_bitstream_with_ws` 的 Rayon 并行写入阶段：调用方必须保证
/// 底层 `Vec<u8>` 在并行期间不再重分配/释放，且每个工作项仅访问各自独占且互不重叠的
/// `[meta.out_offset, meta.out_offset + meta.padded_size)` 子区间。
#[derive(Clone, Copy)]
struct SendMutU8Ptr(*mut u8);
// SAFETY: 仅在受控并行作用域内向互不重叠的字节切片写入，无共享可变别名。
unsafe impl Send for SendMutU8Ptr {}
// SAFETY: 同上；每个并行任务通过互斥偏移区间访问各自独占的内存范围。
unsafe impl Sync for SendMutU8Ptr {}
impl SendMutU8Ptr {
    /// 取回底层可变字节基址指针。
    #[inline(always)]
    fn ptr(self) -> *mut u8 {
        self.0
    }
}

/// 运行期检测当前 x86_64 CPU 是否支持 BMI2 指令集（用于 `_pext_u64` 符号位紧缩打包）。
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_bmi2() -> bool {
    std::arch::is_x86_feature_detected!("bmi2")
}

/// 非 x86_64 平台无 BMI2 指令集，恒返回 `false` 并走标量符号位打包路径。
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn has_bmi2() -> bool {
    false
}

/// CPU 编码路径跨帧复用工作区，消除每帧数十 MB 的临时金字塔/块/RDO/打包堆分配。
struct CpuEncodeWorkspace {
    /// 三路分量（Y/Cb/Cr）的前向 DWT 小波金字塔，跨帧原地覆写。
    waves: [WaveletComponent; 3],
    /// 三路分量前向 DWT 使用的临时行/列工作缓冲。
    dwt_scratch: [DwtScratch; 3],
    /// 全部 8x8 紧凑量化块扁平数组，按 `block32_index * 16 + slot` 排列。
    blocks: Vec<CompactQuantBlock>,
    /// 全部 32x32 块的 16 档率失真曲线表，与全局 `block_index` 一一对应。
    rates: Vec<Block32Rate>,
    /// RDO 求解跨帧复用缓冲（扁平操作表与输出截断档位数组）。
    rdo: RdoScratch,
    /// RDO 时域滞回跨帧持久化状态（每 32x32 块 1 个 `u32`，与 GPU `prev_rdo_state` 逐位一致）。
    rdo_temporal: RdoTemporalState,
    /// 上一帧 CPU 路径使用的自适应 `QuantProfile`（跨档切换时重置时域滞回状态）。
    last_quant_profile: Option<QuantProfile>,
    /// 本帧非空 32x32 块的打包元数据与扁平输出偏移列表（保留容量跨帧复用）。
    pack_metas: Vec<BlockPackMeta>,
    /// TDC 闭环参考小波金字塔（仅在启用 TDC 时更新，保存上一帧重建系数 `Ŵ_{t-1}`）。
    ref_waves: [WaveletComponent; 3],
    /// 每 32x32 块本帧选定的 TDC 模式（`BLOCK_MODE_*`）。
    block_modes: Vec<u8>,
    /// 每 32x32 块在上一帧参考金字塔中是否非零（用于决定空 Intra 块是否需要发 8B CLEAR 头）。
    prev_nonzero: Vec<u8>,
}

impl CpuEncodeWorkspace {
    /// 按给定几何一次性预分配 CPU 编码全流水线所需的复用缓冲。
    fn new(geometry: &Geometry) -> Self {
        let waves = [
            WaveletComponent::zero(geometry.component(0)),
            WaveletComponent::zero(geometry.component(1)),
            WaveletComponent::zero(geometry.component(2)),
        ];
        let ref_waves = [
            WaveletComponent::zero(geometry.component(0)),
            WaveletComponent::zero(geometry.component(1)),
            WaveletComponent::zero(geometry.component(2)),
        ];
        let dwt_scratch = [
            DwtScratch::default(),
            DwtScratch::default(),
            DwtScratch::default(),
        ];
        let block_count = geometry.block_count as usize;
        Self {
            waves,
            dwt_scratch,
            blocks: vec![CompactQuantBlock::default(); block_count * 16],
            rates: vec![Block32Rate::default(); block_count],
            rdo: RdoScratch::default(),
            rdo_temporal: RdoTemporalState::new(block_count),
            last_quant_profile: None,
            pack_metas: Vec::with_capacity(block_count),
            ref_waves,
            block_modes: vec![BLOCK_MODE_INTRA; block_count],
            prev_nonzero: vec![0u8; block_count],
        }
    }
}

/// PyroWave 帧编码器。
///
/// 持有不可变几何、配置和 3 位回绕 sequence 计数器。所有编码入口都需要
/// `&mut self`，用于推进 `sequence` 以及复用 CPU/GPU 帧工作区。
pub struct Encoder {
    /// 本路视频流的分辨率与色度采样格式描述（创建后不可变）。
    info: VideoInfo,
    /// 从 `info` 预计算得到的对齐尺寸、子带布局、全局块索引与 RDO 分区几何。
    geometry: Geometry,
    /// 编码器配置（线程池、加速后端策略与小波精度档位）。
    options: EncoderOptions,
    /// 3 位回绕帧序号计数器（`0..=7`），仅在编码成功后递增。
    sequence: u8,
    /// TDC 帧序号（自上次关键帧以来的递增计数，用于推进滚动 Intra 刷新窗口）。
    tdc_frame_idx: u64,
    /// 为 `true` 时下一帧强制编码为全量关键帧（`code = 0`）并重置参考金字塔。
    force_keyframe: bool,
    /// 最近一帧是否编码为 TDC 帧（`code = 1`）。
    last_frame_tdc: bool,
    /// CPU 编码复用工作区（延迟初始化，仅在首次实际走 CPU 路径时分配，GPU 路径零 CPU 内存占用）。
    cpu: Option<CpuEncodeWorkspace>,
    /// Vulkan 工作区；`None` 表示走 CPU。
    ///
    /// 用 `Mutex` 而不是直接字段，是因为 `GpuBuffer` 持有映射指针、只保证
    /// `Send` 不保证 `Sync`；而打包阶段的 Rayon 并行段要求 `Encoder`
    /// 整体 `Sync`。锁只在本路编码器自己的 `encode` 调用里使用。
    #[cfg(feature = "vulkan")]
    gpu: Mutex<Option<crate::gpu::GpuEncoder>>,
    /// Auto 模式下 GPU 初始化失败后静默降级至 CPU 时保留的错误原因（诊断用）。
    #[cfg(feature = "vulkan")]
    gpu_error: Option<String>,
}

impl Encoder {
    /// 使用全局 Rayon 池创建编码器。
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

    /// 按完整配置创建编码器，并预先计算几何与初始化选定计算后端。
    ///
    /// 当 `options.acceleration` 为 `Auto` 且 Vulkan 初始化失败时，记录错误到
    /// [`Self::gpu_error`] 并自动降级至 CPU；若为 `Vulkan` 则直接返回错误。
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
                Ok(encoder) => {
                    gpu = Some(encoder);
                }
                Err(error) => {
                    // 显式要求 Vulkan 时把初始化错误原样返回；Auto 静默回退。
                    if options.acceleration.requires_vulkan() {
                        return Err(error);
                    }
                    gpu_error = Some(error.to_string());
                }
            }
        }
        Ok(Self {
            info,
            geometry,
            options,
            sequence: 0,
            tdc_frame_idx: 0,
            force_keyframe: true,
            last_frame_tdc: false,
            cpu: None,
            #[cfg(feature = "vulkan")]
            gpu: Mutex::new(gpu),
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

    /// 返回当前 sequence 计数（0..7）。
    pub fn sequence(&self) -> u8 {
        self.sequence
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
                    .map(|gpu| crate::gpu::GpuEncoder::device_name(gpu).to_string())
            })
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    /// 返回编码器持有的 [`crate::gpu::GpuContext`]（供外部零拷贝纹理与信号量导入）；CPU 路径返回 `None`。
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
                .and_then(|gpu| gpu.as_ref().map(crate::gpu::GpuEncoder::gpu_time_us))
        }
        #[cfg(not(feature = "vulkan"))]
        {
            None
        }
    }

    /// 最近一帧各 GPU 阶段耗时（微秒）：DWT、量化、RDO、打包、收尾。
    ///
    /// CPU 路径或时间戳不可用时返回 `None`；数组含义与
    /// `crate::gpu::GpuEncoder::stage_timings_us` 一致。
    pub fn stage_timings_us(&self) -> Option<[f64; 5]> {
        #[cfg(feature = "vulkan")]
        {
            self.gpu
                .lock()
                .ok()
                .and_then(|gpu| gpu.as_ref().map(crate::gpu::GpuEncoder::stage_timings_us))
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

    /// 切换 GPU 编码器的活跃帧上下文（`0` 或 `1`，对齐原版 `pyrowave_encoder_set_frame_context`）。
    ///
    /// CPU 路径下校验范围后静默返回。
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
            return Err(Error::InvalidConfig(format!(
                "frame context {context} >= 2"
            )));
        }
        Ok(())
    }

    /// 把 sequence 计数器重置为 0（例如重新开始一路流），同时强制下一帧为全量关键帧并清零 RDO 时域滞回状态。
    pub fn reset_sequence(&mut self) {
        self.sequence = 0;
        self.tdc_frame_idx = 0;
        self.force_keyframe = true;
        self.last_frame_tdc = false;
        self.reset_rdo_temporal_state();
    }

    /// 强制下一帧编码为全量关键帧（`code = 0`）并重置 TDC 参考缓存与 RDO 时域滞回状态。
    pub fn force_keyframe(&mut self) {
        self.force_keyframe = true;
        self.tdc_frame_idx = 0;
        self.reset_rdo_temporal_state();
    }

    /// 重置 CPU 与 GPU 侧跨帧 RDO 时域滞回状态。
    fn reset_rdo_temporal_state(&mut self) {
        if let Some(ws) = self.cpu.as_mut() {
            ws.rdo_temporal.reset();
            ws.last_quant_profile = None;
        }
        #[cfg(feature = "vulkan")]
        if let Ok(mut guard) = self.gpu.lock() {
            if let Some(gpu) = guard.as_mut() {
                gpu.reset_rdo_hysteresis();
            }
        }
    }

    /// 动态开关 TDC；状态变化时自动在下一帧插入全量关键帧。
    pub fn set_tdc_enabled(&mut self, enabled: bool) {
        if self.options.tdc.enabled != enabled {
            self.options.tdc.enabled = enabled;
            self.force_keyframe = true;
            self.tdc_frame_idx = 0;
        }
    }

    /// 返回当前生效的 TDC 配置。
    pub fn tdc_config(&self) -> TdcConfig {
        self.options.tdc
    }

    /// 最近一帧是否编码为 TDC 帧（`code = 1`）。
    pub fn last_frame_was_tdc(&self) -> bool {
        self.last_frame_tdc
    }

    /// 计算当前帧是否为 TDC 帧及滚动刷新块区间 `[refresh_start, refresh_end)`。
    fn current_tdc_frame_plan(&self) -> (bool, usize, usize) {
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

    /// 构造本帧提交给 `GpuEncoder` 的 TDC 控制参数。
    #[cfg(feature = "vulkan")]
    fn gpu_tdc_frame(&self) -> crate::gpu::GpuTdcFrame {
        let (is_tdc, refresh_start, refresh_end) = self.current_tdc_frame_plan();
        crate::gpu::GpuTdcFrame {
            track_ref: self.options.tdc.enabled,
            is_tdc,
            refresh_start: refresh_start as u32,
            refresh_end: refresh_end as u32,
            hysteresis: self.options.tdc.energy_hysteresis,
        }
    }

    /// 一帧编码成功后推进 sequence 与 TDC 状态。
    fn commit_encoded_frame(&mut self, is_tdc: bool) {
        self.sequence = (self.sequence + 1) & 0x7;
        self.last_frame_tdc = is_tdc;
        if self.options.tdc.enabled {
            self.force_keyframe = false;
            self.tdc_frame_idx = self.tdc_frame_idx.wrapping_add(1);
        }
    }

    /// 在硬字节预算下直接编码 4:2:0 NV12 平面（零 CPU 解交错）。
    ///
    /// 要求编码器配置为 4:2:0；`target_bytes` 含 8 字节 `SequenceHeader`（小于 8 字节报错），
    /// 编码成功后将 3 位 `sequence` 计数器递增 1。
    pub fn encode_nv12(
        &mut self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_bytes: usize,
    ) -> Result<EncodedFrame> {
        self.validate_nv12(y, y_stride, uv, uv_stride, target_bytes)?;
        let sequence = self.sequence;
        let pool = self.options.thread_pool.clone();
        let result = match pool {
            Some(pool) => {
                pool.install(|| self.encode_nv12_impl(y, y_stride, uv, uv_stride, target_bytes, sequence))
            }
            None => self.encode_nv12_impl(y, y_stride, uv, uv_stride, target_bytes, sequence),
        }?;
        self.commit_encoded_frame(result.sequence_header.tdc);
        Ok(result)
    }

    /// 在硬字节预算下直接编码 4:2:0 NV12 并把完整码流写入调用方复用的 `out` 缓冲
    /// （零 CPU 解交错、零每块 `Vec<u8>` 堆分配）。
    ///
    /// GPU 可用时直接提交 NV12 平面到 Vulkan 并将 `GpuEncoded` 连续写回 `out`；
    /// 否则在（可选自定义）Rayon 线程池内执行 CPU 扁平直写路径。返回写入 `out` 头部的 [`SequenceHeader`]。
    pub fn encode_nv12_into(
        &mut self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        self.validate_nv12(y, y_stride, uv, uv_stride, target_bytes)?;
        let sequence = self.sequence;
        #[cfg(feature = "vulkan")]
        {
            let target_words = payload_budget_words(target_bytes) as u32;
            let tdc_frame = self.gpu_tdc_frame();
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_tdc_frame(tdc_frame);
                let encoded =
                    gpu.encode_nv12(y, y_stride, uv, uv_stride, target_words, sequence)?;
                let hdr = gpu_write_bitstream(
                    &self.geometry,
                    &self.info,
                    &encoded,
                    sequence,
                    tdc_frame.is_tdc,
                    out,
                )?;
                drop(guard);
                self.commit_encoded_frame(hdr.tdc);
                return Ok(hdr);
            }
        }

        let pool = self.options.thread_pool.clone();
        let header = match pool {
            Some(pool) => pool.install(|| {
                self.encode_cpu_nv12_into(y, y_stride, uv, uv_stride, target_bytes, sequence, out)
            }),
            None => {
                self.encode_cpu_nv12_into(y, y_stride, uv, uv_stride, target_bytes, sequence, out)
            }
        }?;
        self.commit_encoded_frame(header.tdc);
        Ok(header)
    }

    /// 编码借用的 3-plane Y/Cb/Cr 切片（支持 4:2:0 I420 与 4:4:4 I444）并直接写入复用缓冲 `out`。
    ///
    /// 无需构造临时 `YcbcrFrame` / `Vec<u8>`，GPU 与 CPU 路径均零每帧堆分配；仅在编码成功后推进
    /// 3 位 `sequence` 计数器。
    pub fn encode_planes_into(
        &mut self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        target_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        self.validate_planes(planes, strides, target_bytes)?;
        let sequence = self.sequence;
        #[cfg(feature = "vulkan")]
        {
            let target_words = payload_budget_words(target_bytes) as u32;
            let tdc_frame = self.gpu_tdc_frame();
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_tdc_frame(tdc_frame);
                let encoded = gpu.encode_planes(planes, strides, target_words, sequence)?;
                let hdr = gpu_write_bitstream(
                    &self.geometry,
                    &self.info,
                    &encoded,
                    sequence,
                    tdc_frame.is_tdc,
                    out,
                )?;
                drop(guard);
                self.commit_encoded_frame(hdr.tdc);
                return Ok(hdr);
            }
        }

        let pool = self.options.thread_pool.clone();
        let header = match pool {
            Some(pool) => pool.install(|| {
                self.encode_cpu_planes_into(planes, strides, target_bytes, sequence, out)
            }),
            None => self.encode_cpu_planes_into(planes, strides, target_bytes, sequence, out),
        }?;
        self.commit_encoded_frame(header.tdc);
        Ok(header)
    }

    /// 编码 3-plane `YcbcrFrame` 并直接写入调用方复用的 `out` 缓冲（零每块堆分配）。
    ///
    /// 校验输入平面尺寸与 `target_bytes >= SEQUENCE_HEADER_SIZE` 后，按后端派发到 GPU 或 CPU
    /// 扁平打包路径；仅在编码成功后推进 3 位 `sequence` 计数器。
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
        if target_bytes < crate::bitstream::SEQUENCE_HEADER_SIZE {
            return Err(Error::BudgetTooSmall {
                minimum: crate::bitstream::SEQUENCE_HEADER_SIZE,
                requested: target_bytes,
            });
        }
        let sequence = self.sequence;
        #[cfg(feature = "vulkan")]
        {
            let target_words = payload_budget_words(target_bytes) as u32;
            let tdc_frame = self.gpu_tdc_frame();
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_tdc_frame(tdc_frame);
                let encoded = gpu.encode(frame, target_words, sequence)?;
                let hdr = gpu_write_bitstream(
                    &self.geometry,
                    &self.info,
                    &encoded,
                    sequence,
                    tdc_frame.is_tdc,
                    out,
                )?;
                drop(guard);
                self.commit_encoded_frame(hdr.tdc);
                return Ok(hdr);
            }
        }

        let pool = self.options.thread_pool.clone();
        let header = match pool {
            Some(pool) => pool.install(|| {
                self.encode_cpu_frame_into(frame, target_bytes, sequence, out)
            }),
            None => self.encode_cpu_frame_into(frame, target_bytes, sequence, out),
        }?;
        self.commit_encoded_frame(header.tdc);
        Ok(header)
    }

    /// 零拷贝编码外部 GPU 纹理（3 路 Y/Cb/Cr 视图）并把码流写入 `out`。
    ///
    /// 仅在 Vulkan 后端可用；通过可选 `acquire` / `release` 与调用方渲染/采集队列做信号量同步，
    /// 避免像素回读到主机内存。
    #[cfg(feature = "vulkan")]
    pub fn encode_gpu_into(
        &mut self,
        planes: &[&crate::gpu::ExternalPlaneView; 3],
        acquire: Option<&crate::gpu::GpuSyncOp>,
        release: Option<&crate::gpu::GpuSyncOp>,
        target_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        if target_bytes < crate::bitstream::SEQUENCE_HEADER_SIZE {
            return Err(Error::BudgetTooSmall {
                minimum: crate::bitstream::SEQUENCE_HEADER_SIZE,
                requested: target_bytes,
            });
        }
        let sequence = self.sequence;
        let target_words = payload_budget_words(target_bytes) as u32;
        let tdc_frame = self.gpu_tdc_frame();
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
        let gpu = guard
            .as_mut()
            .ok_or_else(|| Error::Gpu("encode_gpu requires Vulkan backend".into()))?;
        gpu.set_next_tdc_frame(tdc_frame);
        let encoded = gpu.encode_gpu(planes, acquire, release, target_words, sequence)?;
        let hdr = gpu_write_bitstream(
            &self.geometry,
            &self.info,
            &encoded,
            sequence,
            tdc_frame.is_tdc,
            out,
        )?;
        drop(guard);
        self.commit_encoded_frame(hdr.tdc);
        Ok(hdr)
    }

    /// 零拷贝前置 GPU Scaler 编码单平面 RGB(A)/BGRA 外部纹理并把码流写入 `out`。
    ///
    /// 在单次 Vulkan 提交内依次完成缩放/色彩空间转换（RGB → YCbCr）与 PyroWave 编码，
    /// 仅在 Vulkan 后端可用。
    #[cfg(feature = "vulkan")]
    pub fn encode_gpu_scaled_into(
        &mut self,
        input: &crate::gpu::ExternalPlaneView,
        scale_info: &crate::gpu::ScaledEncodeInfo,
        acquire: Option<&crate::gpu::GpuSyncOp>,
        release: Option<&crate::gpu::GpuSyncOp>,
        target_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        if target_bytes < crate::bitstream::SEQUENCE_HEADER_SIZE {
            return Err(Error::BudgetTooSmall {
                minimum: crate::bitstream::SEQUENCE_HEADER_SIZE,
                requested: target_bytes,
            });
        }
        let sequence = self.sequence;
        let target_words = payload_budget_words(target_bytes) as u32;
        let tdc_frame = self.gpu_tdc_frame();
        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
        let gpu = guard
            .as_mut()
            .ok_or_else(|| Error::Gpu("encode_gpu_scaled requires Vulkan backend".into()))?;
        gpu.set_next_tdc_frame(tdc_frame);
        let encoded =
            gpu.encode_gpu_scaled(input, scale_info, acquire, release, target_words, sequence)?;
        let hdr = gpu_write_bitstream(
            &self.geometry,
            &self.info,
            &encoded,
            sequence,
            tdc_frame.is_tdc,
            out,
        )?;
        drop(guard);
        self.commit_encoded_frame(hdr.tdc);
        Ok(hdr)
    }

    /// 校验 3-plane Y/Cb/Cr 切片尺寸、步距与预算。
    fn validate_planes(
        &self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        target_bytes: usize,
    ) -> Result<()> {
        for (c, comp) in self.geometry.components.iter().enumerate() {
            let min_len = if comp.height == 0 {
                0
            } else {
                strides[c]
                    .saturating_mul(comp.height - 1)
                    .saturating_add(comp.width)
            };
            if strides[c] < comp.width || planes[c].len() < min_len {
                return Err(Error::InvalidFrame(format!(
                    "invalid plane {c} buffer: stride={}, len={}, need {}x{}",
                    strides[c],
                    planes[c].len(),
                    comp.width,
                    comp.height
                )));
            }
        }
        if target_bytes < crate::bitstream::SEQUENCE_HEADER_SIZE {
            return Err(Error::BudgetTooSmall {
                minimum: crate::bitstream::SEQUENCE_HEADER_SIZE,
                requested: target_bytes,
            });
        }
        Ok(())
    }

    /// 校验 NV12 平面尺寸与预算。
    fn validate_nv12(
        &self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_bytes: usize,
    ) -> Result<()> {
        if !self.info.chroma.is_420() {
            return Err(Error::InvalidFrame(
                "NV12 input requires a 4:2:0 encoder".into(),
            ));
        }
        let w = self.info.width as usize;
        let h = self.info.height as usize;
        let (cw, ch) = self.info.chroma_dimensions();
        let (cw, ch) = (cw as usize, ch as usize);
        if y_stride < w || y.len() < y_stride * h {
            return Err(Error::InvalidFrame("invalid NV12 Y plane buffer".into()));
        }
        if uv_stride < cw * 2 || uv.len() < uv_stride * ch {
            return Err(Error::InvalidFrame("invalid NV12 UV plane buffer".into()));
        }
        if target_bytes < crate::bitstream::SEQUENCE_HEADER_SIZE {
            return Err(Error::BudgetTooSmall {
                minimum: crate::bitstream::SEQUENCE_HEADER_SIZE,
                requested: target_bytes,
            });
        }
        Ok(())
    }

    /// NV12 编码主体（可运行在自定义线程池内）：按后端派发至 GPU 切片打包或 CPU 工作区路径。
    fn encode_nv12_impl(
        &mut self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_bytes: usize,
        sequence: u8,
    ) -> Result<EncodedFrame> {
        // 预算先向下 4 字节对齐，再扣除 8 字节 sequence 头换算为 payload 32 位字预算。
        #[cfg(feature = "vulkan")]
        {
            let target_words = payload_budget_words(target_bytes) as u32;
            let tdc_frame = self.gpu_tdc_frame();
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_tdc_frame(tdc_frame);
                let encoded =
                    gpu.encode_nv12(y, y_stride, uv, uv_stride, target_words, sequence)?;
                return gpu_pack_frame(
                    &self.geometry,
                    &self.info,
                    &encoded,
                    sequence,
                    tdc_frame.is_tdc,
                    target_bytes,
                );
            }
        }

        self.encode_cpu_nv12_frame(y, y_stride, uv, uv_stride, target_bytes, sequence)
    }

    /// 把 4:2:0 NV12 的 Y 与交错 UV 平面包装为三路零拷贝 `StridedPlane` 视图（Cb 步长 2 偏 0，Cr 步长 2 偏 1）。
    fn nv12_strided_planes<'a>(
        &self,
        y: &'a [u8],
        y_stride: usize,
        uv: &'a [u8],
        uv_stride: usize,
    ) -> [StridedPlane<'a>; 3] {
        let g0 = self.geometry.component(0);
        let g1 = self.geometry.component(1);
        let g2 = self.geometry.component(2);
        [
            StridedPlane {
                data: y,
                width: g0.width,
                height: g0.height,
                row_stride: y_stride,
                elem_stride: 1,
                elem_offset: 0,
            },
            StridedPlane {
                data: uv,
                width: g1.width,
                height: g1.height,
                row_stride: uv_stride,
                elem_stride: 2,
                elem_offset: 0,
            },
            StridedPlane {
                data: uv,
                width: g2.width,
                height: g2.height,
                row_stride: uv_stride,
                elem_stride: 2,
                elem_offset: 1,
            },
        ]
    }

    /// CPU 路径编码 NV12 输入并返回按块组织的 [`EncodedFrame`]（延迟初始化并复用 `CpuEncodeWorkspace`）。
    fn encode_cpu_nv12_frame(
        &mut self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_bytes: usize,
        sequence: u8,
    ) -> Result<EncodedFrame> {
        let tdc_enabled = self.options.tdc.enabled;
        let hysteresis = self.options.tdc.energy_hysteresis;
        let (is_tdc_frame, refresh_start, refresh_end) = self.current_tdc_frame_plan();
        let quant_profile = QuantProfile::for_pyrowave_v1(&self.info, target_bytes);
        let planes = self.nv12_strided_planes(y, y_stride, uv, uv_stride);
        let ws = self
            .cpu
            .get_or_insert_with(|| CpuEncodeWorkspace::new(&self.geometry));
        encode_cpu_strided_blocks(
            &self.geometry,
            planes,
            ws,
            is_tdc_frame,
            refresh_start,
            refresh_end,
            hysteresis,
            quant_profile,
        )?;
        let encoded = pack_frame_with_ws(
            &self.geometry,
            &self.info,
            ws,
            target_bytes,
            sequence,
            is_tdc_frame,
            quant_profile,
        )?;
        if tdc_enabled {
            update_cpu_ref_with_ws(&self.geometry, ws, is_tdc_frame, quant_profile);
        }
        Ok(encoded)
    }

    /// CPU 路径编码 NV12 输入并扁平直写进复用码流缓冲 `out`。
    fn encode_cpu_nv12_into(
        &mut self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_bytes: usize,
        sequence: u8,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        let tdc_enabled = self.options.tdc.enabled;
        let hysteresis = self.options.tdc.energy_hysteresis;
        let (is_tdc_frame, refresh_start, refresh_end) = self.current_tdc_frame_plan();
        let quant_profile = QuantProfile::for_pyrowave_v1(&self.info, target_bytes);
        let planes = self.nv12_strided_planes(y, y_stride, uv, uv_stride);
        let ws = self
            .cpu
            .get_or_insert_with(|| CpuEncodeWorkspace::new(&self.geometry));
        encode_cpu_strided_blocks(
            &self.geometry,
            planes,
            ws,
            is_tdc_frame,
            refresh_start,
            refresh_end,
            hysteresis,
            quant_profile,
        )?;
        let header = pack_bitstream_with_ws(
            &self.geometry,
            &self.info,
            ws,
            target_bytes,
            sequence,
            is_tdc_frame,
            quant_profile,
            out,
        )?;
        if tdc_enabled {
            update_cpu_ref_with_ws(&self.geometry, ws, is_tdc_frame, quant_profile);
        }
        Ok(header)
    }

    /// CPU 路径编码借用的 3-plane Y/Cb/Cr 切片并扁平直写进复用码流缓冲 `out`。
    fn encode_cpu_planes_into(
        &mut self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        target_bytes: usize,
        sequence: u8,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        let tdc_enabled = self.options.tdc.enabled;
        let hysteresis = self.options.tdc.energy_hysteresis;
        let (is_tdc_frame, refresh_start, refresh_end) = self.current_tdc_frame_plan();
        let quant_profile = QuantProfile::for_pyrowave_v1(&self.info, target_bytes);
        let strided = [
            StridedPlane {
                data: planes[0],
                width: self.geometry.components[0].width,
                height: self.geometry.components[0].height,
                row_stride: strides[0],
                elem_stride: 1,
                elem_offset: 0,
            },
            StridedPlane {
                data: planes[1],
                width: self.geometry.components[1].width,
                height: self.geometry.components[1].height,
                row_stride: strides[1],
                elem_stride: 1,
                elem_offset: 0,
            },
            StridedPlane {
                data: planes[2],
                width: self.geometry.components[2].width,
                height: self.geometry.components[2].height,
                row_stride: strides[2],
                elem_stride: 1,
                elem_offset: 0,
            },
        ];
        let ws = self
            .cpu
            .get_or_insert_with(|| CpuEncodeWorkspace::new(&self.geometry));
        encode_cpu_strided_blocks(
            &self.geometry,
            strided,
            ws,
            is_tdc_frame,
            refresh_start,
            refresh_end,
            hysteresis,
            quant_profile,
        )?;
        let header = pack_bitstream_with_ws(
            &self.geometry,
            &self.info,
            ws,
            target_bytes,
            sequence,
            is_tdc_frame,
            quant_profile,
            out,
        )?;
        if tdc_enabled {
            update_cpu_ref_with_ws(&self.geometry, ws, is_tdc_frame, quant_profile);
        }
        Ok(header)
    }

    /// CPU 路径编码 3-plane `YcbcrFrame` 并扁平直写进复用码流缓冲 `out`。
    fn encode_cpu_frame_into(
        &mut self,
        frame: &YcbcrFrame,
        target_bytes: usize,
        sequence: u8,
        out: &mut Vec<u8>,
    ) -> Result<SequenceHeader> {
        let tdc_enabled = self.options.tdc.enabled;
        let hysteresis = self.options.tdc.energy_hysteresis;
        let (is_tdc_frame, refresh_start, refresh_end) = self.current_tdc_frame_plan();
        let quant_profile = QuantProfile::for_pyrowave_v1(&self.info, target_bytes);
        let planes = frame_strided_planes(frame);
        let ws = self
            .cpu
            .get_or_insert_with(|| CpuEncodeWorkspace::new(&self.geometry));
        encode_cpu_strided_blocks(
            &self.geometry,
            planes,
            ws,
            is_tdc_frame,
            refresh_start,
            refresh_end,
            hysteresis,
            quant_profile,
        )?;
        let header = pack_bitstream_with_ws(
            &self.geometry,
            &self.info,
            ws,
            target_bytes,
            sequence,
            is_tdc_frame,
            quant_profile,
            out,
        )?;
        if tdc_enabled {
            update_cpu_ref_with_ws(&self.geometry, ws, is_tdc_frame, quant_profile);
        }
        Ok(header)
    }

    /// 在硬字节预算下编码一帧。
    ///
    /// `target_bytes` 包含 8 字节 sequence 头。如果即使最大截断也装不下，
    /// 仍会返回结果，只是 `is_within_budget()` 为 false。
    pub fn encode(&mut self, frame: &YcbcrFrame, target_bytes: usize) -> Result<EncodedFrame> {
        // 先校验输入平面尺寸和格式。
        frame.validate()?;
        if frame.info != self.info {
            return Err(Error::InvalidFrame(
                "frame video info does not match encoder".into(),
            ));
        }
        // 预算连 sequence 头都放不下，直接拒绝。
        if target_bytes < crate::bitstream::SEQUENCE_HEADER_SIZE {
            return Err(Error::BudgetTooSmall {
                minimum: crate::bitstream::SEQUENCE_HEADER_SIZE,
                requested: target_bytes,
            });
        }

        // 固定本帧的 sequence 号，编码成功后才推进计数器。
        let sequence = self.sequence;
        // 克隆 Arc，避免借用 self.options 的同时把 &mut self 交给线程池闭包。
        let pool = self.options.thread_pool.clone();
        let result = match pool {
            Some(pool) => pool.install(|| self.encode_impl(frame, target_bytes, sequence)),
            None => self.encode_impl(frame, target_bytes, sequence),
        }?;
        self.commit_encoded_frame(result.sequence_header.tdc);
        Ok(result)
    }

    /// 编码流水线主体（可运行在自定义线程池中）。
    fn encode_impl(
        &mut self,
        frame: &YcbcrFrame,
        target_bytes: usize,
        sequence: u8,
    ) -> Result<EncodedFrame> {
        // sequence 头在 payload 预算之外；payload 按 32 位字对齐。
        #[cfg(feature = "vulkan")]
        {
            let target_words = payload_budget_words(target_bytes) as u32;
            let tdc_frame = self.gpu_tdc_frame();
            // GPU 路径：锁一直持有到读取压缩码流/meta 结束。
            let mut guard = self
                .gpu
                .lock()
                .map_err(|_| Error::Gpu("GPU encoder lock poisoned".into()))?;
            if let Some(gpu) = guard.as_mut() {
                gpu.set_next_tdc_frame(tdc_frame);
                let encoded = gpu.encode(frame, target_words, sequence)?;
                return gpu_pack_frame(
                    &self.geometry,
                    &self.info,
                    &encoded,
                    sequence,
                    tdc_frame.is_tdc,
                    target_bytes,
                );
            }
        }

        // CPU 路径：融合补边的前向 DWT + 逐子带量化（全部复用 CpuEncodeWorkspace）。
        let tdc_enabled = self.options.tdc.enabled;
        let hysteresis = self.options.tdc.energy_hysteresis;
        let (is_tdc_frame, refresh_start, refresh_end) = self.current_tdc_frame_plan();
        let quant_profile = QuantProfile::for_pyrowave_v1(&self.info, target_bytes);
        let planes = frame_strided_planes(frame);
        let ws = self
            .cpu
            .get_or_insert_with(|| CpuEncodeWorkspace::new(&self.geometry));
        encode_cpu_strided_blocks(
            &self.geometry,
            planes,
            ws,
            is_tdc_frame,
            refresh_start,
            refresh_end,
            hysteresis,
            quant_profile,
        )?;
        let encoded = pack_frame_with_ws(
            &self.geometry,
            &self.info,
            ws,
            target_bytes,
            sequence,
            is_tdc_frame,
            quant_profile,
        )?;
        if tdc_enabled {
            update_cpu_ref_with_ws(&self.geometry, ws, is_tdc_frame, quant_profile);
        }
        Ok(encoded)
    }
}

/// 把紧密排列的 3-plane `YcbcrFrame` 包装为三路 `StridedPlane` 视图，供统一 CPU DWT 入口消费。
fn frame_strided_planes(frame: &YcbcrFrame) -> [StridedPlane<'_>; 3] {
    [
        StridedPlane {
            data: &frame.planes[0].data,
            width: frame.planes[0].width,
            height: frame.planes[0].height,
            row_stride: frame.planes[0].width,
            elem_stride: 1,
            elem_offset: 0,
        },
        StridedPlane {
            data: &frame.planes[1].data,
            width: frame.planes[1].width,
            height: frame.planes[1].height,
            row_stride: frame.planes[1].width,
            elem_stride: 1,
            elem_offset: 0,
        },
        StridedPlane {
            data: &frame.planes[2].data,
            width: frame.planes[2].width,
            height: frame.planes[2].height,
            row_stride: frame.planes[2].width,
            elem_stride: 1,
            elem_offset: 0,
        },
    ]
}

/// CPU 路径前两阶段：
/// 1. 三路分量并行执行融合 `u8` 镜像补边与 `-0.5` DC 平移的 5 级（4:2:0 色度 4 级）前向 DWT；
/// 2. 将 `ws.blocks` 按各子带的 32x32 块数切分为互不重叠的可变切片，随后按子带与 32x32 块两级并行量化。
#[allow(clippy::too_many_arguments)]
fn encode_cpu_strided_blocks(
    geometry: &Geometry,
    planes: [StridedPlane<'_>; 3],
    ws: &mut CpuEncodeWorkspace,
    is_tdc_frame: bool,
    refresh_start: usize,
    refresh_end: usize,
    hysteresis: f32,
    quant_profile: QuantProfile,
) -> Result<()> {
    // 阶段 1：Y/Cb/Cr 三路分量独立并行做前向 DWT，复用各自的 WaveletComponent 与 DwtScratch。
    ws.waves
        .par_iter_mut()
        .zip(ws.dwt_scratch.par_iter_mut())
        .enumerate()
        .try_for_each(|(component, (wave, scratch))| {
            let geo = geometry.component(component);
            forward_component_from_u8_into(planes[component], geo, wave, scratch)
        })?;

    // 按 `geometry.bands` 顺序把扁平量化块数组与模式数组切成与每个子带一一对应的独占切片。
    let mut rest_blocks = ws.blocks.as_mut_slice();
    let mut rest_modes = ws.block_modes.as_mut_slice();
    let mut band_slices = Vec::with_capacity(geometry.bands.len());
    for band in &geometry.bands {
        let bcount = band.block32_count as usize;
        let (b_head, b_tail) = rest_blocks.split_at_mut(bcount * 16);
        let (m_head, m_tail) = rest_modes.split_at_mut(bcount);
        band_slices.push((b_head, m_head));
        rest_blocks = b_tail;
        rest_modes = m_tail;
    }

    // 阶段 2：所有子带并行量化（子带内部进一步按 32x32 块并行）。
    let waves = &ws.waves;
    let ref_waves = &ws.ref_waves;
    let prev_nonzero = ws.prev_nonzero.as_slice();
    band_slices
        .into_par_iter()
        .zip(geometry.bands.par_iter())
        .for_each(|((out, modes), band)| {
            if is_tdc_frame {
                quantize_band_tdc_into(
                    geometry,
                    &waves[band.component],
                    &ref_waves[band.component],
                    band,
                    prev_nonzero,
                    refresh_start,
                    refresh_end,
                    hysteresis,
                    quant_profile,
                    out,
                    modes,
                );
            } else {
                modes.fill(BLOCK_MODE_INTRA);
                quantize_band_into(geometry, &waves[band.component], band, quant_profile, out);
            }
        });
    Ok(())
}

/// TDC 帧单子带量化：对每个 32x32 块先做单遍 L2 能量门控（Intra vs TDC），再仅量化一次。
#[allow(clippy::too_many_arguments)]
fn quantize_band_tdc_into(
    geometry: &Geometry,
    wave: &WaveletComponent,
    ref_wave: &WaveletComponent,
    band: &BandLayout,
    prev_nonzero: &[u8],
    refresh_start: usize,
    refresh_end: usize,
    hysteresis: f32,
    quant_profile: QuantProfile,
    out: &mut [CompactQuantBlock],
    modes: &mut [u8],
) {
    let level = wave.level(band.level);
    let plane = match band.band {
        0 => level.ll.as_ref().expect("LL band missing"),
        1 => &level.hl,
        2 => &level.lh,
        3 => &level.hh,
        _ => unreachable!(),
    };
    let ref_level = ref_wave.level(band.level);
    let ref_plane = match band.band {
        0 => ref_level.ll.as_ref().expect("ref LL band missing"),
        1 => &ref_level.hl,
        2 => &ref_level.lh,
        3 => &ref_level.hh,
        _ => unreachable!(),
    };

    let base_code = base_quant_code_with_profile(
        band.level,
        band.component,
        band.band,
        Precision::Fp32,
        quant_profile,
    );
    let quant_resolution = 1.0 / decode_quant(base_code);
    let rdo_scale = csf::rdo_distortion_scale_with_profile(
        band.level,
        band.component,
        band.band,
        geometry.info.chroma,
        Precision::Fp32,
        quant_profile,
    ) * (1.0 / 256.0);
    let perceptual = csf::PerceptualBandParams::for_band(
        band.level,
        band.component,
        band.band,
        geometry.info.chroma,
    );
    let qparams = BandQuantParams::for_band(band.band);

    let start = band.block32_start as usize;
    let count = band.block32_count as usize;
    let layouts = &geometry.blocks32[start..start + count];

    let pw = plane.width;
    let ph = plane.height;
    let pdata = plane.data.as_slice();
    let rdata = ref_plane.data.as_slice();
    let use_avx2 = has_avx2();

    out.par_chunks_mut(16)
        .zip(modes.par_iter_mut())
        .zip(layouts.par_iter())
        .for_each(|((slots, mode_out), layout)| {
            let bi = layout.index as usize;
            let in_refresh = bi >= refresh_start && bi < refresh_end;
            let bx0 = layout.x as usize * 32;
            let by0 = layout.y as usize * 32;

            // 基于当前帧源小波系数 w（而非帧差 d = w - r）计算空间自适应感知乘子。
            let spatial_mults = csf::compute_block32_spatial_multipliers(
                pdata,
                pw,
                ph,
                layout.x,
                layout.y,
                layout.width_8,
                layout.height_8,
                perceptual,
            );

            // 1) 单遍 L2 能量门控：比较块内 Σ W² 与 Σ (W - Ref)²，决定本块走 TDC 还是 Intra。
            let use_tdc = if in_refresh {
                false
            } else {
                let x_end = (bx0 + layout.width_8 as usize * 8).min(pw);
                let y_end = (by0 + layout.height_8 as usize * 8).min(ph);
                let mut intra_e = 0.0f32;
                let mut diff_e = 0.0f32;
                for y in by0..y_end {
                    let row = y * pw;
                    for x in bx0..x_end {
                        let w = pdata[row + x];
                        let d = w - rdata[row + x];
                        intra_e += w * w;
                        diff_e += d * d;
                    }
                }
                diff_e <= intra_e * hysteresis
            };

            // 2) 按选定模式仅执行一次 8x8 量化。
            let mut any_active = false;
            if use_tdc {
                for sy in 0..layout.height_8 {
                    let y0 = (4 * layout.y + sy) as usize * 8;
                    for sx in 0..layout.width_8 {
                        let x0 = (4 * layout.x + sx) as usize * 8;
                        let slot = (sy * 4 + sx) as usize;
                        let slot_rdo_scale = rdo_scale * spatial_mults[slot];
                        let mut coeffs = [0.0f32; 64];
                        let max_ly = ph.saturating_sub(y0).min(8);
                        let max_lx = pw.saturating_sub(x0).min(8);
                        for ly in 0..max_ly {
                            let row = (y0 + ly) * pw + x0;
                            let dst = &mut coeffs[ly * 8..ly * 8 + max_lx];
                            for lx in 0..max_lx {
                                dst[lx] = pdata[row + lx] - rdata[row + lx];
                            }
                        }
                        quantize_block_compact_into(
                            &coeffs,
                            quant_resolution,
                            slot_rdo_scale,
                            qparams,
                            use_avx2,
                            &mut slots[slot],
                        );
                        if slots[slot].code_word != 0 {
                            any_active = true;
                        }
                    }
                }
                *mode_out = if any_active {
                    BLOCK_MODE_TDC
                } else {
                    BLOCK_MODE_SKIP
                };
            } else {
                for sy in 0..layout.height_8 {
                    let y0 = (4 * layout.y + sy) as usize * 8;
                    let y_in_bounds = y0 + 8 <= ph;
                    for sx in 0..layout.width_8 {
                        let x0 = (4 * layout.x + sx) as usize * 8;
                        let slot = (sy * 4 + sx) as usize;
                        let slot_rdo_scale = rdo_scale * spatial_mults[slot];
                        if y_in_bounds && x0 + 8 <= pw {
                            // SAFETY: y0 + 8 <= ph 且 x0 + 8 <= pw，连续 8 行每行 8 个 f32 均在界内。
                            unsafe {
                                quantize_block_strided_compact_into(
                                    pdata.as_ptr().add(y0 * pw + x0),
                                    pw,
                                    quant_resolution,
                                    slot_rdo_scale,
                                    qparams,
                                    use_avx2,
                                    &mut slots[slot],
                                );
                            }
                        } else {
                            let mut coeffs = [0.0f32; 64];
                            for ly in 0..8usize {
                                let py = y0 + ly;
                                if py >= ph {
                                    break;
                                }
                                let max_lx = (pw - x0).min(8);
                                let row = py * pw + x0;
                                coeffs[ly * 8..ly * 8 + max_lx]
                                    .copy_from_slice(&pdata[row..row + max_lx]);
                            }
                            quantize_block_compact_into(
                                &coeffs,
                                quant_resolution,
                                slot_rdo_scale,
                                qparams,
                                use_avx2,
                                &mut slots[slot],
                            );
                        }
                        if slots[slot].code_word != 0 {
                            any_active = true;
                        }
                    }
                }
                *mode_out = if any_active {
                    BLOCK_MODE_INTRA
                } else if prev_nonzero[bi] != 0 {
                    BLOCK_MODE_CLEAR
                } else {
                    BLOCK_MODE_SKIP
                };
            }
        });
}

/// 量化单个子带内的全部 32x32 块，写入 `global*16 + slot` 扁平切片。
///
/// 并行粒度为 32x32 块（`par_chunks_mut(16)`）；块内完全在界内的 8x8 子块走零拷贝跨步加载快路径，
/// 频带右侧/底侧不足 8 像素的边缘子块先拷贝到零填充的 64 元素栈缓冲再量化。
fn quantize_band_into(
    geometry: &Geometry,
    wave: &WaveletComponent,
    band: &BandLayout,
    quant_profile: QuantProfile,
    out: &mut [CompactQuantBlock],
) {
    // 取出该层级对应频带的 DWT 系数。
    let level = wave.level(band.level);
    let plane = match band.band {
        0 => level.ll.as_ref().expect("LL band missing"),
        1 => &level.hl,
        2 => &level.lh,
        3 => &level.hh,
        _ => unreachable!(),
    };

    // 该频带的基础量化步长倒数（量化分辨率）和 CSF 视觉加权失真缩放因子（含 1/256 归一化）。
    let base_code = base_quant_code_with_profile(
        band.level,
        band.component,
        band.band,
        Precision::Fp32,
        quant_profile,
    );
    let quant_resolution = 1.0 / decode_quant(base_code);
    let rdo_scale = csf::rdo_distortion_scale_with_profile(
        band.level,
        band.component,
        band.band,
        geometry.info.chroma,
        Precision::Fp32,
        quant_profile,
    ) * (1.0 / 256.0);
    let perceptual = csf::PerceptualBandParams::for_band(
        band.level,
        band.component,
        band.band,
        geometry.info.chroma,
    );
    let qparams = BandQuantParams::for_band(band.band);

    // 该子带在全局 blocks32 数组中的切片。
    let start = band.block32_start as usize;
    let count = band.block32_count as usize;
    let layouts = &geometry.blocks32[start..start + count];

    // 每个 32x32 块对应 16 个连续槽位；并行写自己的块。
    let pw = plane.width;
    let ph = plane.height;
    let pdata = plane.data.as_slice();
    let use_avx2 = has_avx2();
    out.par_chunks_mut(16)
        .zip(layouts.par_iter())
        .for_each(|(slots, layout)| {
            let spatial_mults = csf::compute_block32_spatial_multipliers(
                pdata,
                pw,
                ph,
                layout.x,
                layout.y,
                layout.width_8,
                layout.height_8,
                perceptual,
            );
            for sy in 0..layout.height_8 {
                let y0 = (4 * layout.y + sy) as usize * 8;
                let y_in_bounds = y0 + 8 <= ph;
                for sx in 0..layout.width_8 {
                    let x0 = (4 * layout.x + sx) as usize * 8;
                    let slot = (sy * 4 + sx) as usize;
                    let slot_rdo_scale = rdo_scale * spatial_mults[slot];
                    if y_in_bounds && x0 + 8 <= pw {
                        // 内部块零拷贝路径：直接从源平面加载 8 行到寄存器，空块零写回早退。
                        // SAFETY: y0 + 8 <= ph 且 x0 + 8 <= pw，连续 8 行每行 8 个 f32 均在界内。
                        unsafe {
                            quantize_block_strided_compact_into(
                                pdata.as_ptr().add(y0 * pw + x0),
                                pw,
                                quant_resolution,
                                slot_rdo_scale,
                                qparams,
                                use_avx2,
                                &mut slots[slot],
                            );
                        }
                    } else {
                        // 频带边缘块慢路径：不足 8x8 的区域自动补零，确保量化与控制字布局一致。
                        let mut coeffs = [0.0f32; 64];
                        for ly in 0..8usize {
                            let py = y0 + ly;
                            if py >= ph {
                                break;
                            }
                            let max_lx = (pw - x0).min(8);
                            let row = py * pw + x0;
                            coeffs[ly * 8..ly * 8 + max_lx]
                                .copy_from_slice(&pdata[row..row + max_lx]);
                        }
                        quantize_block_compact_into(
                            &coeffs,
                            quant_resolution,
                            slot_rdo_scale,
                            qparams,
                            use_avx2,
                            &mut slots[slot],
                        );
                    }
                }
            }
        });
}

/// 把 GPU 打包好的码流与块元数据 `GpuEncoded` 切片封装为 [`EncodedFrame`]。
///
/// GPU 侧已完成整帧 DWT/量化/RDO/熵打包，并按全局 `block_index` 输出每块 8 字节的
/// `(offset_words, payload_words)` 索引表；CPU 仅过滤 `payload_words == 0` 的空块、
/// 校验字节边界并按块复制，总复制量约等于输出码流大小（1080p 8 Mbps 约 33 KB/帧）。
#[cfg(feature = "vulkan")]
fn gpu_pack_frame(
    geometry: &Geometry,
    info: &VideoInfo,
    encoded: &crate::gpu::GpuEncoded<'_>,
    sequence: u8,
    is_tdc_frame: bool,
    target_bytes: usize,
) -> Result<EncodedFrame> {
    let mut blocks = Vec::new();
    for index in 0..geometry.block_count as usize {
        let meta = &encoded.meta[index];
        if meta.payload_words == 0 {
            continue;
        }
        let start = meta.offset_words as usize * 4;
        let end = start + meta.payload_words as usize * 4;
        if end > encoded.bitstream.len() {
            return Err(Error::Gpu("GPU block meta points past bitstream".into()));
        }
        blocks.push(EncodedBlock {
            block_index: index as u32,
            bytes: encoded.bitstream[start..end].to_vec(),
        });
    }
    let sequence_header = SequenceHeader::with_tdc(info, sequence, blocks.len() as u32, is_tdc_frame);
    Ok(EncodedFrame {
        sequence_header,
        blocks,
        target_bytes,
    })
}

/// 把 GPU 打包好的 `GpuEncoded` 直接拼写进单个复用字节缓冲（零每块 `Vec<u8>` 分配）。
///
/// 先预留 8 字节 `SequenceHeader` 槽位，再按 `block_index` 升序跳过空块并连续拷贝每个非空块，
/// 最后统计实际写入的 `total_blocks` 并回填头部字节。
#[cfg(feature = "vulkan")]
fn gpu_write_bitstream(
    geometry: &Geometry,
    info: &VideoInfo,
    encoded: &crate::gpu::GpuEncoded<'_>,
    sequence: u8,
    is_tdc_frame: bool,
    out: &mut Vec<u8>,
) -> Result<SequenceHeader> {
    out.clear();
    out.reserve(crate::bitstream::SEQUENCE_HEADER_SIZE + encoded.used_bytes);
    // 先占位 sequence 头，写完所有非空块后再回填 total_blocks。
    out.extend_from_slice(&[0u8; crate::bitstream::SEQUENCE_HEADER_SIZE]);
    let mut total_blocks = 0u32;
    for index in 0..geometry.block_count as usize {
        let meta = &encoded.meta[index];
        if meta.payload_words == 0 {
            continue;
        }
        let start = meta.offset_words as usize * 4;
        let end = start + meta.payload_words as usize * 4;
        if end > encoded.bitstream.len() {
            return Err(Error::Gpu("GPU block meta points past bitstream".into()));
        }
        out.extend_from_slice(&encoded.bitstream[start..end]);
        total_blocks += 1;
    }
    let sequence_header = SequenceHeader::with_tdc(info, sequence, total_blocks, is_tdc_frame);
    out[..crate::bitstream::SEQUENCE_HEADER_SIZE].copy_from_slice(&sequence_header.to_bytes());
    Ok(sequence_header)
}

/// 运行率点聚合与全局 RDO，并把所有非空 32x32 块的打包元数据与扁平偏移收集到 `ws.pack_metas`。
///
/// 返回所有非空块的 payload 总字节数（不含 8 字节 sequence 头）。
fn prepare_pack_metas_with_ws(
    geometry: &Geometry,
    ws: &mut CpuEncodeWorkspace,
    target_bytes: usize,
    is_tdc_frame: bool,
    quant_profile: QuantProfile,
) -> usize {
    let block_count = geometry.block_count as usize;
    debug_assert_eq!(ws.blocks.len(), block_count * 16);

    if ws.last_quant_profile != Some(quant_profile) {
        ws.rdo_temporal.reset();
        ws.last_quant_profile = Some(quant_profile);
    }

    // 按 32x32 块粒度并行聚合 16 个 8x8 子块的 RD 率点；TDC 帧的 SKIP/CLEAR 块不参与 RDO。
    let modes = ws.block_modes.as_slice();
    let prev_nonzero = ws.prev_nonzero.as_slice();
    ws.rates
        .par_iter_mut()
        .zip(ws.blocks.par_chunks_exact(16))
        .enumerate()
        .for_each(|(bi, (rate, chunk))| {
            if is_tdc_frame && matches!(modes[bi], BLOCK_MODE_SKIP | BLOCK_MODE_CLEAR) {
                *rate = Block32Rate::default();
            } else {
                let clear_if_empty =
                    is_tdc_frame && modes[bi] == BLOCK_MODE_INTRA && prev_nonzero[bi] != 0;
                *rate = Block32Rate::analyze_compact(chunk, clear_if_empty);
            }
        });

    // 预算边界对齐：向下取整到 4 字节，扣除 sequence 头与显式 CLEAR 块的固定 2 字/块。
    let clear_words: u64 = if is_tdc_frame {
        modes.iter().filter(|&&m| m == BLOCK_MODE_CLEAR).count() as u64 * 2
    } else {
        0
    };
    let target_words = (payload_budget_words(target_bytes) as u64).saturating_sub(clear_words);
    let (quant, _, _, _) = rdo::resolve_with_scratch_temporal(
        &ws.rates,
        geometry.block_index_shamt,
        target_words,
        geometry.level1_end,
        Some(&mut ws.rdo_temporal),
        !is_tdc_frame,
        &mut ws.rdo,
    );

    ws.pack_metas.clear();
    // 扁平输出偏移从 sequence 头之后开始严格单调递增。
    let mut running_offset = crate::bitstream::SEQUENCE_HEADER_SIZE;
    let blocks = ws.blocks.as_slice();
    let rates = ws.rates.as_slice();

    for block_index in 0..block_count {
        let mode = if is_tdc_frame {
            modes[block_index]
        } else {
            BLOCK_MODE_INTRA
        };
        if mode == BLOCK_MODE_SKIP {
            continue;
        }
        let q = quant[block_index] as u32;
        let words = rates[block_index].words[q as usize];
        // 显式 CLEAR 的开销已预扣；RDO 截空的 Intra 块按仅含块头的率点计费。
        if mode == BLOCK_MODE_CLEAR || words == (BLOCK_HEADER_SIZE / 4) as u32 {
            ws.pack_metas.push(BlockPackMeta {
                block_index: block_index as u32,
                q: 0,
                ballot: 0,
                num_active: 0,
                raw_size: BLOCK_HEADER_SIZE as u16,
                padded_size: BLOCK_HEADER_SIZE as u16,
                payload_words: 2,
                total_sign_bits: 0,
                is_tdc: false,
                out_offset: running_offset,
                active_slots: [0; 16],
                active_codes: [0; 16],
            });
            running_offset += BLOCK_HEADER_SIZE;
            continue;
        }

        if words == 0 {
            continue;
        }
        let base = block_index * 16;
        let bl = &geometry.bands[geometry.blocks32[block_index].band as usize];
        let qparams = BandQuantParams::for_band(bl.band);
        let mut ballot = 0u16;
        let mut active_codes = [0u32; 16];
        let mut active_slots = [0u8; 16];
        let mut num_active = 0usize;
        let mut total_plane_bytes = 0usize;
        let mut total_sign_bits = 0usize;

        for slot in 0..16usize {
            let block = &blocks[base + slot];
            if block.code_word == 0 {
                continue;
            }
            let code_word = if !qparams.narrow_deadzone || q == 0 {
                quantize_code_word(block.code_word, q)
            } else {
                let mut sub_max = [0u32; 8];
                for s in 0..8usize {
                    let sb = s * 8;
                    let mut sm = 0u32;
                    for k in 0..8usize {
                        let promo = ((block.promote_low >> (sb + k)) & 1) != 0;
                        sm = sm.max(qparams.quantize_mag(block.magnitude_at(sb + k), promo, q));
                    }
                    sub_max[s] = sm;
                }
                let scale_code = ((block.code_word >> 20) & 0xf) as u8;
                code_word_from_subblock_max(&sub_max, scale_code)
            };
            // 低 16 位控制字归零表示截断后所有 4x2 子块均无剩余位平面。
            if code_word & 0xffff == 0 {
                continue;
            }
            ballot |= 1u16 << slot;
            active_codes[num_active] = code_word;
            active_slots[num_active] = slot as u8;
            num_active += 1;

            let plane_bytes = QuantizedBlock::plane_bytes_for_code(code_word);
            total_plane_bytes += plane_bytes;
            let cost_bits = block.payload_bits_at(q) as usize;
            debug_assert!(cost_bits >= plane_bytes * 8);
            // 总负载比特减去位平面比特即精确等于非零系数个数（符号位比特数）。
            total_sign_bits += cost_bits - plane_bytes * 8;
        }

        if ballot == 0 {
            if is_tdc_frame && mode == BLOCK_MODE_INTRA && prev_nonzero[block_index] != 0 {
                ws.pack_metas.push(BlockPackMeta {
                    block_index: block_index as u32,
                    q: 0,
                    ballot: 0,
                    num_active: 0,
                    raw_size: BLOCK_HEADER_SIZE as u16,
                    padded_size: BLOCK_HEADER_SIZE as u16,
                    payload_words: 2,
                    total_sign_bits: 0,
                    is_tdc: false,
                    out_offset: running_offset,
                    active_slots: [0; 16],
                    active_codes: [0; 16],
                });
                running_offset += BLOCK_HEADER_SIZE;
            }
            continue;
        }

        let sign_bytes = total_sign_bits.div_ceil(8);
        // v1 块包总长 = 8B 头 + 2B*N 控制字 + 1B*N qscale + 位平面 + 符号位，再向上 4 字节对齐。
        let raw_size = BLOCK_HEADER_SIZE + 3 * num_active + total_plane_bytes + sign_bytes;
        let padded_size = (raw_size + 3) & !3;
        let payload_words = padded_size / 4;
        // BlockHeader 中 payload_words 仅占 12 bit（最大 4095 字），超限块直接跳过保护码流合法性。
        if payload_words > 0x0fff {
            continue;
        }

        ws.pack_metas.push(BlockPackMeta {
            block_index: block_index as u32,
            q,
            ballot,
            num_active: num_active as u8,
            raw_size: raw_size as u16,
            padded_size: padded_size as u16,
            payload_words: payload_words as u16,
            total_sign_bits: total_sign_bits as u16,
            is_tdc: mode == BLOCK_MODE_TDC,
            out_offset: running_offset,
            active_slots,
            active_codes,
        });
        running_offset += padded_size;
    }

    running_offset - crate::bitstream::SEQUENCE_HEADER_SIZE
}

/// CPU 闭环参考金字塔更新：按本帧最终打包的 `ws.pack_metas` 与解码端同构反量化重建 `ws.ref_waves`。
fn update_cpu_ref_with_ws(
    geometry: &Geometry,
    ws: &mut CpuEncodeWorkspace,
    is_tdc_frame: bool,
    quant_profile: QuantProfile,
) {
    if !is_tdc_frame {
        // 关键帧：先整图清零参考金字塔与非零表，再写入所有发送出的 Intra 块。
        for comp in &mut ws.ref_waves {
            for lvl in comp.levels.iter_mut().flatten() {
                if let Some(ll) = lvl.ll.as_mut() {
                    ll.data.fill(0.0);
                }
                lvl.hl.data.fill(0.0);
                lvl.lh.data.fill(0.0);
                lvl.hh.data.fill(0.0);
            }
        }
        ws.prev_nonzero.fill(0);
    }

    let blocks_slice = ws.blocks.as_slice();
    let metas = ws.pack_metas.as_slice();
    let ref_waves = &mut ws.ref_waves;
    let prev_nonzero = &mut ws.prev_nonzero;

    for meta in metas {
        let bi = meta.block_index as usize;
        let layout = &geometry.blocks32[bi];
        let band_layout = &geometry.bands[layout.band as usize];
        let level = ref_waves[band_layout.component].level_mut(band_layout.level);
        let plane = match band_layout.band {
            0 => level.ll.as_mut().expect("ref LL band missing"),
            1 => &mut level.hl,
            2 => &mut level.lh,
            3 => &mut level.hh,
            _ => unreachable!(),
        };
        let bw = plane.width;
        let bh = plane.height;
        let bx0 = layout.x as usize * 32;
        let by0 = layout.y as usize * 32;
        let x_end = (bx0 + 32).min(bw);
        let y_end = (by0 + 32).min(bh);

        // 非 TDC 块（Intra 覆写或 CLEAR）在 TDC 帧中必须先清掉该 32×32 区域的旧系数。
        if !meta.is_tdc && is_tdc_frame {
            for y in by0..y_end {
                plane.data[y * bw + bx0..y * bw + x_end].fill(0.0);
            }
        }

        if meta.ballot == 0 {
            prev_nonzero[bi] = 0;
            continue;
        }

        let base_code = base_quant_code_with_profile(
            band_layout.level,
            band_layout.component,
            band_layout.band,
            Precision::Fp32,
            quant_profile,
        );
        let qparams = BandQuantParams::for_band(band_layout.band);
        let block_scale = decode_quant(modify_quant_code(base_code, meta.q));
        let base_slot = bi * 16;
        let q = meta.q;

        for i in 0..meta.num_active as usize {
            let slot = meta.active_slots[i] as usize;
            let slot_x = slot & 3;
            let slot_y = slot >> 2;
            let code_word = meta.active_codes[i];
            let block = &blocks_slice[base_slot + slot];
            let qscale_code = ((code_word >> 20) & 0xf) as u8;
            let scale = block_scale * decode_quant_scale(qscale_code);
            let q_bits = (code_word >> 16) & 0xf;
            let sx0 = bx0 + slot_x * 8;
            let sy0 = by0 + slot_y * 8;

            for subblock in 0..8usize {
                let planes = q_bits + ((code_word >> (2 * subblock)) & 0x3);
                if planes == 0 {
                    continue;
                }
                let sub_x = sx0 + 4 * (subblock >> 2);
                let sub_y = sy0 + 2 * (subblock & 3);
                let sb_off = subblock * 8;
                for k in 0..8usize {
                    let promo = ((block.promote_low >> (sb_off + k)) & 1) != 0;
                    let mag = qparams.quantize_mag(block.magnitude_at(sb_off + k), promo, q);
                    if mag == 0 {
                        continue;
                    }
                    let px = sub_x + (k >> 1);
                    let py = sub_y + (k & 1);
                    if px >= bw || py >= bh {
                        continue;
                    }
                    let negative = ((block.signs >> (sb_off + k)) & 1) != 0;
                    let signed = qparams.reconstruct_abs(mag, scale);
                    let val = if negative { -signed } else { signed };
                    let idx = py * bw + px;
                    if meta.is_tdc {
                        plane.data[idx] += val;
                    } else {
                        plane.data[idx] = val;
                    }
                }
            }
        }
        prev_nonzero[bi] = 1;
    }
}

/// 用复用的 `CpuEncodeWorkspace` 跑整帧 RDO 并打包成 [`EncodedFrame`]（CPU 路径）。
///
/// 当非空块数 `>= 16` 时使用 Rayon 按块并行打包，否则串行执行以避免线程池调度开销。
fn pack_frame_with_ws(
    geometry: &Geometry,
    info: &VideoInfo,
    ws: &mut CpuEncodeWorkspace,
    target_bytes: usize,
    sequence: u8,
    is_tdc_frame: bool,
    quant_profile: QuantProfile,
) -> Result<EncodedFrame> {
    let _ = prepare_pack_metas_with_ws(geometry, ws, target_bytes, is_tdc_frame, quant_profile);
    let blocks_slice = ws.blocks.as_slice();
    let metas = ws.pack_metas.as_slice();
    let use_avx2 = has_avx2();
    let use_bmi2 = has_bmi2();

    let blocks: Vec<EncodedBlock> = if metas.len() >= 16 {
        metas
            .par_iter()
            .map(|meta| {
                let mut bytes = vec![0u8; meta.padded_size as usize];
                write_block_into_slice(
                    geometry,
                    meta,
                    blocks_slice,
                    sequence,
                    quant_profile,
                    &mut bytes,
                    use_avx2,
                    use_bmi2,
                );
                EncodedBlock {
                    block_index: meta.block_index,
                    bytes,
                }
            })
            .collect()
    } else {
        metas
            .iter()
            .map(|meta| {
                let mut bytes = vec![0u8; meta.padded_size as usize];
                write_block_into_slice(
                    geometry,
                    meta,
                    blocks_slice,
                    sequence,
                    quant_profile,
                    &mut bytes,
                    use_avx2,
                    use_bmi2,
                );
                EncodedBlock {
                    block_index: meta.block_index,
                    bytes,
                }
            })
            .collect()
    };

    let total_blocks = blocks.len() as u32;
    let sequence_header = SequenceHeader::with_tdc(info, sequence, total_blocks, is_tdc_frame);

    Ok(EncodedFrame {
        sequence_header,
        blocks,
        target_bytes,
    })
}

/// 用复用的 `CpuEncodeWorkspace` 跑整帧 RDO 并并行直写进复用码流缓冲 `out`（零每块 `Vec<u8>` 分配）。
///
/// 先一次性预留 `SEQUENCE_HEADER_SIZE + payload_bytes` 并设置长度，再在 `metas.len() >= 16` 时
/// 借由 `SendMutU8Ptr` 让各线程向各自独占的 `[out_offset, out_offset + padded_size)` 区间无锁直写。
#[allow(clippy::too_many_arguments)]
fn pack_bitstream_with_ws(
    geometry: &Geometry,
    info: &VideoInfo,
    ws: &mut CpuEncodeWorkspace,
    target_bytes: usize,
    sequence: u8,
    is_tdc_frame: bool,
    quant_profile: QuantProfile,
    out: &mut Vec<u8>,
) -> Result<SequenceHeader> {
    let payload_bytes =
        prepare_pack_metas_with_ws(geometry, ws, target_bytes, is_tdc_frame, quant_profile);
    let total_blocks = ws.pack_metas.len() as u32;
    let sequence_header = SequenceHeader::with_tdc(info, sequence, total_blocks, is_tdc_frame);

    let total_len = crate::bitstream::SEQUENCE_HEADER_SIZE + payload_bytes;
    out.clear();
    out.reserve(total_len);
    // SAFETY: 马上用 sequence 头 + 所有互不重叠的块切片完整覆写 0..total_len（含每块尾部 0 填充）。
    unsafe { out.set_len(total_len) };
    out[..crate::bitstream::SEQUENCE_HEADER_SIZE].copy_from_slice(&sequence_header.to_bytes());

    let blocks_slice = ws.blocks.as_slice();
    let metas = ws.pack_metas.as_slice();
    let use_avx2 = has_avx2();
    let use_bmi2 = has_bmi2();
    let base_ptr = SendMutU8Ptr(out.as_mut_ptr());

    if metas.len() >= 16 {
        metas.par_iter().for_each(|meta| {
            // SAFETY: 各 meta 的 [out_offset, out_offset + padded_size) 严格递增不重叠且在 total_len 内。
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    base_ptr.ptr().add(meta.out_offset),
                    meta.padded_size as usize,
                )
            };
            write_block_into_slice(
                geometry,
                meta,
                blocks_slice,
                sequence,
                quant_profile,
                dst,
                use_avx2,
                use_bmi2,
            );
        });
    } else {
        for meta in metas {
            let dst = &mut out[meta.out_offset..meta.out_offset + meta.padded_size as usize];
            write_block_into_slice(
                geometry,
                meta,
                blocks_slice,
                sequence,
                quant_profile,
                dst,
                use_avx2,
                use_bmi2,
            );
        }
    }

    Ok(sequence_header)
}

/// x86_64 专用 SIMD 熵打包内核（AVX2 位平面转置 + BMI2 `PEXT` 符号位紧缩）。
#[cfg(target_arch = "x86_64")]
mod avx2_pack {
    use std::arch::x86_64::*;

    /// AVX2 位平面打包：一次处理一个 8x8 块（要求 `has_hi_mag == 0`，幅值可由 `u16` 完整表达），
    /// 把位平面字节按 MSB-first 顺序写入 `dst`，并顺手返回 64-bit 非零系数掩码 `nz_mask64`
    /// （供后续符号位零重读提取）。
    ///
    /// # 安全性
    /// 调用方必须确保当前 CPU 支持 AVX2，且 `dst` 至少拥有与 `code_word` 声明的总位平面数相等的可写字节。
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn pack_planes_and_nz_avx2(
        magnitudes: &[u16; 64],
        promote_low: u64,
        narrow_deadzone: bool,
        code_word: u32,
        q: u32,
        mut dst: *mut u8,
    ) -> (*mut u8, u64) {
        let q_bits = (code_word >> 16) & 0xf;
        let vq = _mm_cvtsi32_si128(q as i32);
        let vzero = _mm256_setzero_si256();
        let vone = _mm256_set1_epi32(1);
        let vthree = _mm256_set1_epi32(3);
        let vthr = if narrow_deadzone && q >= 3 {
            _mm256_set1_epi32((7u32 << (q - 3)) as i32)
        } else {
            vzero
        };
        let vbit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let mp = magnitudes.as_ptr();
        let mut nz_mask64 = 0u64;

        for subblock in 0..8usize {
            let planes = q_bits + ((code_word >> (2 * subblock)) & 0x3);
            if planes == 0 {
                continue;
            }
            let raw16 = _mm_loadu_si128(mp.add(subblock * 8) as *const __m128i);
            let raw32 = _mm256_cvtepu16_epi32(raw16);
            let mut shifted = _mm256_srl_epi32(raw32, vq);
            if narrow_deadzone && q > 0 {
                let promo_mask = match q {
                    1 => {
                        let pbyte = ((promote_low >> (subblock * 8)) & 0xff) as i32;
                        let vp = _mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_set1_epi32(pbyte), vbit_mask),
                            vbit_mask,
                        );
                        _mm256_and_si256(_mm256_cmpeq_epi32(raw32, vone), vp)
                    }
                    2 => {
                        let pbyte = ((promote_low >> (subblock * 8)) & 0xff) as i32;
                        let vp = _mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_set1_epi32(pbyte), vbit_mask),
                            vbit_mask,
                        );
                        _mm256_and_si256(_mm256_cmpeq_epi32(raw32, vthree), vp)
                    }
                    _ => {
                        let is_zero_base = _mm256_cmpeq_epi32(shifted, vzero);
                        let ge_thr = _mm256_cmpeq_epi32(_mm256_min_epu32(raw32, vthr), vthr);
                        _mm256_and_si256(is_zero_base, ge_thr)
                    }
                };
                shifted = _mm256_or_si256(shifted, _mm256_and_si256(promo_mask, vone));
            }
            let is_zero = _mm256_cmpeq_epi32(shifted, vzero);
            let nz8 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(is_zero))) & 0xff) as u64;
            nz_mask64 |= nz8 << (subblock * 8);

            // 把最高有效位 (planes - 1) 移至 bit 31，每拍 movemask_ps 一次抽出 8 个系数的同一位平面。
            let mut v = _mm256_sll_epi32(shifted, _mm_cvtsi32_si128((32 - planes) as i32));
            for _ in 0..planes {
                *dst = _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u8;
                dst = dst.add(1);
                v = _mm256_slli_epi32(v, 1);
            }
        }
        (dst, nz_mask64)
    }

    /// BMI2 `PEXT` 符号位打包：每活动 8x8 块 1 条 `_pext_u64` 指令抽出全部非零符号位，
    /// 经 `u128` 位累加器按小端 64-bit / 8-bit 批量刷出写入 `dst`。
    ///
    /// # 安全性
    /// 调用方必须确保当前 CPU 支持 BMI2，`num_active <= 16`，且 `dst` 至少拥有
    /// `total_sign_bits.div_ceil(8)` 字节的合法可写空间。
    #[target_feature(enable = "bmi2")]
    pub(super) unsafe fn pack_signs_bmi2(
        signs_arr: &[u64; 16],
        nz_masks: &[u64; 16],
        num_active: usize,
        mut dst: *mut u8,
    ) -> *mut u8 {
        let mut acc = 0u128;
        let mut bits = 0u32;
        for i in 0..num_active {
            let mask = nz_masks[i];
            if mask == 0 {
                continue;
            }
            let extracted = _pext_u64(signs_arr[i], mask);
            acc |= (extracted as u128) << bits;
            bits += mask.count_ones();
            while bits >= 64 {
                std::ptr::copy_nonoverlapping((acc as u64).to_le_bytes().as_ptr(), dst, 8);
                dst = dst.add(8);
                acc >>= 64;
                bits -= 64;
            }
        }
        while bits >= 8 {
            *dst = acc as u8;
            dst = dst.add(1);
            acc >>= 8;
            bits -= 8;
        }
        if bits > 0 {
            *dst = acc as u8;
            dst = dst.add(1);
        }
        dst
    }
}

/// 把单个非空 32x32 块直接写入精确长度的目标切片 `dst`（支持 AVX2 位平面 + BMI2 PEXT 符号位打包）。
///
/// 输出严格遵循 v1 块包二进制格式（6 段连续布局）：
/// 1. 8 字节 `BlockHeader`（含 `ballot`、`payload_words`、`sequence`、叠加 `q` 后的量化码与 `block_index`）；
/// 2. `N` 个 16 位小端控制字（`N = num_active`）；
/// 3. `N` 个 8 位 `qscale` 字节；
/// 4. 各活动 8x8 块按 8 个 4x2 子块顺序、MSB-first 排列的幅值位平面字节；
/// 5. 全部非零系数按 LSB-first 紧密拼装的符号位字节流；
/// 6. 尾部 0..3 字节零填充，使总长对齐到 4 字节边界 `meta.padded_size`。
///
/// 当 8x8 块存在超出 `u16` 的高位幅值（`has_hi_mag != 0`）或目标 CPU 不支持 AVX2/BMI2 时，
/// 自动回退到与 SIMD 输出逐字节一致的标量打包分支。
#[allow(clippy::too_many_arguments)]
fn write_block_into_slice(
    geometry: &Geometry,
    meta: &BlockPackMeta,
    blocks: &[CompactQuantBlock],
    sequence: u8,
    quant_profile: QuantProfile,
    dst: &mut [u8],
    use_avx2: bool,
    use_bmi2: bool,
) {
    let layout = &geometry.blocks32[meta.block_index as usize];
    let band = &geometry.bands[layout.band as usize];
    let base = meta.block_index as usize * 16;
    let q = meta.q;
    let num_active = meta.num_active as usize;

    let base_code = base_quant_code_with_profile(
        band.level,
        band.component,
        band.band,
        Precision::Fp32,
        quant_profile,
    );
    let header_code = if meta.ballot == 0 {
        0
    } else {
        modify_quant_code(base_code, q)
    };
    let header = BlockHeader::with_tdc(
        meta.ballot,
        meta.payload_words,
        sequence,
        header_code,
        meta.block_index,
        meta.is_tdc,
    );

    let mut pos = 0usize;
    // 1) 8 字节块头。
    dst[pos..pos + BLOCK_HEADER_SIZE].copy_from_slice(&header.to_bytes());
    if meta.ballot == 0 {
        // 显式 CLEAR 块（8 字节空头）无后续载荷。
        return;
    }
    pos += BLOCK_HEADER_SIZE;
    // 2) N 个 16 位控制字。
    for &code_word in &meta.active_codes[..num_active] {
        dst[pos..pos + 2].copy_from_slice(&(code_word as u16).to_le_bytes());
        pos += 2;
    }
    // 3) N 个 8 位 qscale 字节。
    for &code_word in &meta.active_codes[..num_active] {
        dst[pos] = ((code_word >> 16) & 0xff) as u8;
        pos += 1;
    }

    // 4) 写入幅值位平面，同时记录每个活动 8x8 块的 64-bit 非零掩码与符号字。
    let mut nz_masks = [0u64; 16];
    let mut signs_arr = [0u64; 16];

    let qparams = BandQuantParams::for_band(band.band);
    for i in 0..num_active {
        let code_word = meta.active_codes[i];
        let block = &blocks[base + meta.active_slots[i] as usize];
        signs_arr[i] = block.signs;

        #[cfg(target_arch = "x86_64")]
        if use_avx2 && block.has_hi_mag == 0 {
            // SAFETY: dst 长度已按 meta.padded_size 精确预留，pos 不会越界，且 use_avx2 经运行期检测保证。
            let (next_ptr, nz_mask) = unsafe {
                avx2_pack::pack_planes_and_nz_avx2(
                    &block.magnitudes,
                    block.promote_low,
                    qparams.narrow_deadzone,
                    code_word,
                    q,
                    dst.as_mut_ptr().add(pos),
                )
            };
            // SAFETY: next_ptr 与 dst.as_ptr() 同属 dst 分配对象，且 next_ptr >= dst.as_ptr()。
            pos = unsafe { next_ptr.offset_from(dst.as_ptr()) as usize };
            nz_masks[i] = nz_mask;
            continue;
        }
        let _ = use_avx2;

        let q_bits = (code_word >> 16) & 0xf;
        let mut nz_mask64 = 0u64;
        for subblock in 0..8usize {
            let planes = q_bits + ((code_word >> (2 * subblock)) & 0x3);
            if planes == 0 {
                continue;
            }
            let sb = subblock * 8;
            let pbyte = (block.promote_low >> sb) as u8;
            let (m0, m1, m2, m3, m4, m5, m6, m7) = if block.has_hi_mag == 0 {
                let mags = &block.magnitudes[sb..sb + 8];
                (
                    qparams.quantize_mag(mags[0] as u32, (pbyte & 1) != 0, q),
                    qparams.quantize_mag(mags[1] as u32, (pbyte & 2) != 0, q),
                    qparams.quantize_mag(mags[2] as u32, (pbyte & 4) != 0, q),
                    qparams.quantize_mag(mags[3] as u32, (pbyte & 8) != 0, q),
                    qparams.quantize_mag(mags[4] as u32, (pbyte & 16) != 0, q),
                    qparams.quantize_mag(mags[5] as u32, (pbyte & 32) != 0, q),
                    qparams.quantize_mag(mags[6] as u32, (pbyte & 64) != 0, q),
                    qparams.quantize_mag(mags[7] as u32, (pbyte & 128) != 0, q),
                )
            } else {
                (
                    qparams.quantize_mag(block.magnitude_at(sb), (pbyte & 1) != 0, q),
                    qparams.quantize_mag(block.magnitude_at(sb + 1), (pbyte & 2) != 0, q),
                    qparams.quantize_mag(block.magnitude_at(sb + 2), (pbyte & 4) != 0, q),
                    qparams.quantize_mag(block.magnitude_at(sb + 3), (pbyte & 8) != 0, q),
                    qparams.quantize_mag(block.magnitude_at(sb + 4), (pbyte & 16) != 0, q),
                    qparams.quantize_mag(block.magnitude_at(sb + 5), (pbyte & 32) != 0, q),
                    qparams.quantize_mag(block.magnitude_at(sb + 6), (pbyte & 64) != 0, q),
                    qparams.quantize_mag(block.magnitude_at(sb + 7), (pbyte & 128) != 0, q),
                )
            };
            let nz8 = (u64::from(m0 != 0))
                | (u64::from(m1 != 0) << 1)
                | (u64::from(m2 != 0) << 2)
                | (u64::from(m3 != 0) << 3)
                | (u64::from(m4 != 0) << 4)
                | (u64::from(m5 != 0) << 5)
                | (u64::from(m6 != 0) << 6)
                | (u64::from(m7 != 0) << 7);
            nz_mask64 |= nz8 << (subblock * 8);

            for bit in (0..planes).rev() {
                dst[pos] = (((m0 >> bit) & 1) as u8)
                    | ((((m1 >> bit) & 1) as u8) << 1)
                    | ((((m2 >> bit) & 1) as u8) << 2)
                    | ((((m3 >> bit) & 1) as u8) << 3)
                    | ((((m4 >> bit) & 1) as u8) << 4)
                    | ((((m5 >> bit) & 1) as u8) << 5)
                    | ((((m6 >> bit) & 1) as u8) << 6)
                    | ((((m7 >> bit) & 1) as u8) << 7);
                pos += 1;
            }
        }
        nz_masks[i] = nz_mask64;
    }

    // 5) 直接基于 nz_masks 写入紧密打包的非零符号位（零重读 magnitudes）。
    #[cfg(target_arch = "x86_64")]
    if use_bmi2 {
        // SAFETY: 符号字节数已在 meta.raw_size 中精确预留，且 use_bmi2 经运行期检测保证。
        let end_ptr = unsafe {
            avx2_pack::pack_signs_bmi2(
                &signs_arr,
                &nz_masks,
                num_active,
                dst.as_mut_ptr().add(pos),
            )
        };
        // SAFETY: end_ptr 与 dst.as_ptr() 同属 dst 分配对象，且 end_ptr >= dst.as_ptr()。
        pos = unsafe { end_ptr.offset_from(dst.as_ptr()) as usize };
    } else {
        let mut sign_byte = 0u8;
        let mut sign_count = 0u32;
        for i in 0..num_active {
            let signs = signs_arr[i];
            let mut m = nz_masks[i];
            while m != 0 {
                let k = m.trailing_zeros();
                m &= m - 1;
                sign_byte |= (((signs >> k) & 1) as u8) << (sign_count & 7);
                sign_count += 1;
                if sign_count & 7 == 0 {
                    dst[pos] = sign_byte;
                    pos += 1;
                    sign_byte = 0;
                }
            }
        }
        if sign_count & 7 != 0 {
            dst[pos] = sign_byte;
            pos += 1;
        }
        debug_assert_eq!(sign_count as u16, meta.total_sign_bits);
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = use_bmi2;
        let mut sign_byte = 0u8;
        let mut sign_count = 0u32;
        for i in 0..num_active {
            let signs = signs_arr[i];
            let mut m = nz_masks[i];
            while m != 0 {
                let k = m.trailing_zeros();
                m &= m - 1;
                sign_byte |= (((signs >> k) & 1) as u8) << (sign_count & 7);
                sign_count += 1;
                if sign_count & 7 == 0 {
                    dst[pos] = sign_byte;
                    pos += 1;
                    sign_byte = 0;
                }
            }
        }
        if sign_count & 7 != 0 {
            dst[pos] = sign_byte;
            pos += 1;
        }
        debug_assert_eq!(sign_count as u16, meta.total_sign_bits);
    }

    debug_assert_eq!(pos, meta.raw_size as usize);
    // 6) 4 字节对齐尾零填充。
    dst[pos..meta.padded_size as usize].fill(0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{ChromaSubsampling, Plane};

    /// 生成一个带水平/垂直渐变的 8-bit 测试帧。
    fn gradient_frame(info: VideoInfo) -> YcbcrFrame {
        let width = info.width as usize;
        let height = info.height as usize;
        let mut y = Plane::new(width, height);
        for yy in 0..height {
            for xx in 0..width {
                let v = (0.25 + 0.25 * (xx as f32 * 0.031).sin() + 0.20 * (yy as f32 * 0.027).cos())
                    .clamp(0.0, 1.0);
                y.data[yy * width + xx] = (v * 255.0 + 0.5).floor() as u8;
            }
        }
        let (cw, ch) = info.chroma_dimensions();
        let cw = cw as usize;
        let ch = ch as usize;
        let mut cb = Plane::new(cw, ch);
        let mut cr = Plane::new(cw, ch);
        for yy in 0..ch {
            for xx in 0..cw {
                let b = (0.5 + 0.1 * (xx as f32 * 0.02).sin()).clamp(0.0, 1.0);
                let r = (0.5 + 0.1 * (yy as f32 * 0.02).cos()).clamp(0.0, 1.0);
                cb.data[yy * cw + xx] = (b * 255.0 + 0.5).floor() as u8;
                cr.data[yy * cw + xx] = (r * 255.0 + 0.5).floor() as u8;
            }
        }
        YcbcrFrame::new(info, [y, cb, cr]).unwrap()
    }

    /// 一个大预算应产生非空块，且 sequence 头的 total_blocks 与实际包数一致。
    #[test]
    fn encodes_non_empty_packets() {
        let info = VideoInfo::new(128, 128, ChromaSubsampling::Chroma420);
        let frame = gradient_frame(info);
        let mut encoder = Encoder::new(info).unwrap();
        let encoded = encoder.encode(&frame, 1 << 20).unwrap();
        assert!(!encoded.blocks.is_empty());
        assert_eq!(
            encoded.sequence_header.total_blocks,
            encoded.blocks.len() as u32
        );
        assert!(encoded.size_bytes() > 8);
    }

    /// 验证扁平零分配打包（`encode_into`）与分块打包（`encode().to_bitstream()`），
    /// 以及 AVX2+BMI2 打包与纯标量打包逐字节完全一致。
    #[test]
    fn flat_and_simd_packing_are_byte_exact() {
        let info = VideoInfo::new(320, 192, ChromaSubsampling::Chroma420);
        let frame = gradient_frame(info);
        for &budget in &[8_000usize, 1 << 20] {
            let mut enc_frame = Encoder::with_options(
                info,
                EncoderOptions {
                    acceleration: Acceleration::Cpu,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut enc_flat = Encoder::with_options(
                info,
                EncoderOptions {
                    acceleration: Acceleration::Cpu,
                    ..Default::default()
                },
            )
            .unwrap();
            let bs_frame = enc_frame.encode(&frame, budget).unwrap().to_bitstream();
            let mut bs_flat = Vec::new();
            let hdr = enc_flat.encode_into(&frame, budget, &mut bs_flat).unwrap();
            assert_eq!(bs_flat, bs_frame, "flat vs frame mismatch at budget {budget}");
            assert_eq!(hdr.to_bytes(), bs_frame[..8]);

            // 再直接验证 AVX2+BMI2 与标量 write_block_into_slice 逐字节一致。
            let ws = enc_flat.cpu.as_ref().unwrap();
            let quant_profile = QuantProfile::for_pyrowave_v1(&enc_flat.info, budget);
            for meta in &ws.pack_metas {
                let mut a = vec![0u8; meta.padded_size as usize];
                let mut b = vec![0u8; meta.padded_size as usize];
                write_block_into_slice(
                    &enc_flat.geometry,
                    meta,
                    &ws.blocks,
                    0,
                    quant_profile,
                    &mut a,
                    false,
                    false,
                );
                write_block_into_slice(
                    &enc_flat.geometry,
                    meta,
                    &ws.blocks,
                    0,
                    quant_profile,
                    &mut b,
                    has_avx2(),
                    has_bmi2(),
                );
                assert_eq!(a, b, "SIMD vs scalar pack mismatch on block {}", meta.block_index);
            }
        }
    }
}
