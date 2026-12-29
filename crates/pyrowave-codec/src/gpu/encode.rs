//! GPU 编码工作区：输入上传 / 外部零拷贝（可选前置 Scaler）→ 2D Tiled Image 5 级前向 DWT
//! （首级融合 DC 平移）→ 块自适应量化与 RD 统计 → GPU RDO 归约与码率求解 → GPU 熵打包 → 回读。
//!
//! ## 整体编码管线阶段
//! 1. **输入准备与上传**：
//!    - CPU 路径支持 3-plane `R8_UNORM`（[`GpuEncoder::encode`] / [`GpuEncoder::submit_encode_planar`]）
//!      与 4:2:0 **NV12 直通输入**（`R8_UNORM` Y + `R8G8_UNORM` CbCr + 硬件 swizzle，
//!      [`GpuEncoder::encode_nv12`] / [`GpuEncoder::submit_encode_nv12`]），通过独立 `AsyncTransfer`
//!      DMA 队列（不可用时回退主队列）上传到设备本地 `CONCURRENT` 图像；
//!    - 外部 GPU 零拷贝路径（[`GpuEncoder::encode_gpu`] / [`GpuEncoder::submit_encode_gpu`]）直接
//!      采样外部纹理视图；[`GpuEncoder::encode_gpu_scaled`] 与 [`GpuEncoder::encode_gpu_scaled_planar`]
//!      会在 DWT 前经懒初始化的 `GpuScaler` 完成缩放、裁剪与色彩空间转换。
//! 2. **5 级前向 CDF 9/7 DWT（`dwt.comp`）**：
//!    - 通过 `MIRRORED_REPEAT` 采样器由硬件自动完成整样本对称补边；
//!    - 各分量首级启用 specialization constant `DCShift`，零分支融合 `clamp(0, 1) - 0.5`；
//!    - 同级 3 个分量并发派发，逐级写入共享的 2D Tiled `WaveletPyramid`；
//!    - 共享中间缓冲的 `vkCmdFillBuffer` 清零与 `pack_params`/`rdo_params` 拷贝在首级 DWT 之前
//!      不插屏障直接发射，与整个 5 级 DWT 重叠执行，仅在 Quant 首条 dispatch 前做一次统一屏障。
//! 3. **块自适应量化与 RD 统计（`quant.comp`）**：
//!    - 31 个子带按 level 0→4 倒序（大子带优先）并发派发，减少尾部调度气泡；
//!    - 对每个 32×32 块（16 个 8×8 槽位）写出 `slot_meta`、满质量位平面暂存 `payload` 与
//!      64 B 单缓存行对齐的 `slot_stats`（融合 16 档 cost 与 f16 distortion）。
//! 4. **GPU RDO 归约与目标码率求解（`rdo_analyze.comp` → `rdo_finalize.comp` → `rdo_resolve.comp`）**：
//!    - `rdo_analyze` 按块统计边际失真/节省并桶化到 `128 × 16` 网格，生成稀疏 2 B 操作表 `rdo_ops`
//!      并累加满质量总字数 `consumed`；
//!    - `rdo_finalize` 单工作组对 2048 个 `(bucket, subdivision)` 格子做 inclusive 前缀和；
//!    - `rdo_resolve` 对比 `consumed - target_words` 定位截断红线，写出每块最终量化档位 `quant`。
//! 5. **GPU 熵打包（`pack.comp`）**：
//!    - 每工作组 64 线程处理 4 个 32×32 块，依据 `quant` 裁剪位平面并通过两级原子分配写入紧凑
//!      v1 `bitstream`，同时记录每块起止字数 `meta` 与全局 `[payload_words, overflow]` 计数 `counter`。
//! 6. **回读与分包元数据组装**：
//!    - Compute 队列末尾回读 `meta` 与 `counter`，并紧跟 `copy_cmd` 按 `target_words * 4` 预算预拷
//!      `bitstream` 到 host-visible staging；
//!    - CPU 侧 [`GpuEncoder::complete_encode`] 等待 fence，校验溢出并在实际码流超出预拷字节数时
//!      执行补拷，最终返回借用本帧上下文 staging 的 [`GpuEncoded`] 供上层按 `meta` 切分网络包。
//!
//! ## 双帧上下文（`FRAME_CONTEXTS = 2`）流水线复用
//! - **上下文私有资源**（按槽位 `0`/`1` 隔离）：输入 staging/图像、输出 `bitstream`/`meta`/`counter`
//!   （设备本地 + 下载 staging）、每帧动态参数 `pack_params`/`rdo_params`、首级 DWT / RDO / Pack
//!   描述符集、命令缓冲、跨队列信号量与 fence。允许调用方交错提交与回读，使下一帧 CPU 拷贝及
//!   `AsyncTransfer` 上传与上一帧 Compute/回读重叠；
//! - **共享计算工作区**（`pyramid`、`slot_meta`、`slot_stats`、`payload`、`base_codes`、`rdo_ops`、
//!   `bucket`、`consumed`、`quant`）：仅在主 Compute 队列上按提交顺序执行，每帧首部通过全局内存屏障
//!   与金字塔 `UNDEFINED → GENERAL` 丢弃屏障防止跨帧 WAR/WAW 冒险。

use std::sync::Arc;

use ash::vk;
use bytemuck::{Pod, Zeroable};

use super::buffer::GpuBuffer;
use super::command::{Fill, Workspace};
use super::context::{GpuContext, PipelineKind, SubmitSync};
use super::image::{GpuImage, GpuImageView, WaveletPyramid};
use super::interop::{ExternalPlaneView, GpuSyncOp};
use super::scaler::{GpuScaler, ScaledEncodeInfo};
use crate::accel::Precision;
use crate::error::{Error, Result};
use crate::format::{ChromaSubsampling, YcbcrFrame};
use crate::geometry::{ComponentGeometry, Geometry, DECOMPOSITION_LEVELS};
use crate::quant::csf;
use crate::quant::scale::{
    base_quant_code_with_profile, effective_quant_resolution_with_profile, QuantProfile,
};

/// 并发帧上下文数量（对齐原版 `PYROWAVE_MAX_FRAME_CONTEXTS = 2`）。
pub const FRAME_CONTEXTS: usize = 2;

/// GPU 量化块布局（调试回读汇总用，与 CPU `QuantBlock` 对应）。
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GpuQuantBlock {
    /// 8×8 槽位原始控制字（低 16 位为 8 个 2 位子块位平面计数，高字段含块自适应量化缩放）。
    pub code_word: u32,
    /// 该 8×8 槽位的有效位平面总数（`0..=15`，0 表示全零空槽）。
    pub num_planes: u32,
    /// 低 32 位符号位掩码（当前调试回读路径仅汇总统计量，固定填 0）。
    pub signs_lo: u32,
    /// 高 32 位符号位掩码（当前调试回读路径仅汇总统计量，固定填 0）。
    pub signs_hi: u32,
    /// 各量化档位 `q = 0..16` 对应的编码比特成本（`8 * plane_bytes + sign_bits`）。
    pub cost: [u32; 16],
    /// 各量化档位 `q = 0..16` 对应的加权平方失真（`q = 0` 恒为 `0.0`，`q >= num_planes` 为整槽丢弃失真）。
    pub dist: [f32; 16],
}

// 编译期校验 C 布局大小恒为 144 B（36 个 32 位标量），无隐式填充字节。
const _: () = assert!(std::mem::size_of::<GpuQuantBlock>() == 144);
const _: () = assert!(std::mem::size_of::<GpuQuantBlock>() == 36 * 4);

// SAFETY: `GpuQuantBlock` 为 `#[repr(C)]`，仅包含 `u32` 与 `f32` 定长数组，无 padding，
// 全零字节模式与任意字节模式均对应合法的数值表示。
unsafe impl bytemuck::Zeroable for GpuQuantBlock {}
unsafe impl bytemuck::Pod for GpuQuantBlock {}

/// 8×8 槽位元数据（8 B），与 `quant.comp` / `pack.comp` 的 `SlotMeta` 一致。
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuSlotMeta {
    /// 满质量（`q = 0`）下的槽位控制字与 4 位块自适应量化缩放码。
    code_word: u32,
    /// 该 8×8 槽位位平面数据在 `payload` 缓冲数据区（offset 8 之后）中的起始字节偏移。
    offset: u32,
}

/// 8×8 槽位融合统计块（恰好 64 B 单缓存行对齐，单 SSBO）：
/// - `words[0]` = `(num_planes << 16) | cost[0]`
/// - `words[q]` = `(f16(dist[q]) << 16) | cost[q]`（`q = 1..=qmax`）
/// - `words[num_planes]` = `f16(discard_dist) << 16`（`1 <= num_planes <= 15`）
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuSlotStats {
    /// 16 个 32 位打包统计字，每档位高 16 位存 IEEE-754 binary16 失真（`q=0` 存 `num_planes`），低 16 位存比特成本。
    words: [u32; 16],
}

// 编译期校验与 shader `std430` 结构体 stride 严格一致。
const _: () = assert!(std::mem::size_of::<GpuSlotMeta>() == 8);
const _: () = assert!(std::mem::size_of::<GpuSlotStats>() == 64);

/// GPU 打包输出的每块元数据（与 `pack.comp` 的 `BlockMeta` 一致）。
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuBlockMeta {
    /// 在 bitstream 中的起始 32 位字数。
    pub offset_words: u32,
    /// 包长度（32 位字数）。
    pub payload_words: u32,
}

/// 一帧 GPU 编码结果。`bitstream`/`meta` 借用本帧上下文下载到的 host-visible staging，
/// 在下次复用同一帧上下文提交新帧之前有效。
pub struct GpuEncoded<'a> {
    /// 紧凑拼接的压缩码流字节切片，长度为 `used_bytes`（4 字节对齐）。
    pub bitstream: &'a [u8],
    /// 按块索引排列的元数据表（长度 `block_count`），上层可据此在 `bitstream` 中切出每个 32×32 块的分包。
    pub meta: &'a [GpuBlockMeta],
    /// 本帧实际写入的压缩码流字节数（`counter[0] * 4`）。
    pub used_bytes: usize,
}

/// 编码输入模式（决定首级 DWT 绑定的描述符集与是否重录静态 Compute 命令缓冲）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputMode {
    /// CPU 上传的三平面独立 `R8_UNORM` 图像（Y、Cb、Cr）。
    Planar,
    /// CPU 上传的 4:2:0 NV12（`R8_UNORM` Y + `R8G8_UNORM` 交错 CbCr 硬件 swizzle 视图）。
    Nv12,
    /// 外部 GPU 纹理零拷贝或前置 `GpuScaler` 输出视图（每帧动态绑定并重录命令缓冲）。
    External,
}

/// 单帧 GPU TDC 控制参数（由 [`crate::encoder::Encoder`] 在每帧提交前设置）。
#[derive(Clone, Copy, Debug)]
pub struct GpuTdcFrame {
    /// 是否维护编码端闭环参考金字塔（TDC 启用时关键帧与 TDC 帧均为 `true`；纯帧内 v1 为 `false`）。
    pub track_ref: bool,
    /// 本帧是否为 TDC 帧（`false` = 全量关键帧，`true` = TDC 帧）。
    pub is_tdc: bool,
    /// 滚动 Intra 刷新起始块索引（含）。
    pub refresh_start: u32,
    /// 滚动 Intra 刷新结束块索引（不含）。
    pub refresh_end: u32,
    /// L2 能量门控滞回系数（默认 `0.95`）。
    pub hysteresis: f32,
}

impl Default for GpuTdcFrame {
    fn default() -> Self {
        Self {
            track_ref: false,
            is_tdc: false,
            refresh_start: 0,
            refresh_end: 0,
            hysteresis: 0.95,
        }
    }
}

/// 单个帧上下文的私有缓冲、图像与命令/同步对象。
#[allow(dead_code)]
struct EncodeContext {
    /// 宿主可见源平面 staging（Y, Cb, Cr）。
    input_staging: [GpuBuffer; 3],
    /// 4:2:0 NV12 交错 UV staging（`cw * ch * 2` 字节）。
    uv_staging: Option<GpuBuffer>,
    /// 设备本地 2D Tiled 源平面图像（`CONCURRENT` 跨 Compute/AsyncTransfer）。
    input_images: [GpuImage; 3],
    input_views: [GpuImageView; 3],
    /// 4:2:0 NV12 交错 UV 图像（`R8G8_UNORM`）及 Cb(`R`)/Cr(`G`) swizzle 视图。
    uv_image: Option<GpuImage>,
    uv_cb_view: Option<GpuImageView>,
    uv_cr_view: Option<GpuImageView>,
    /// 压缩码流（设备本地 + 下载 staging）。
    bitstream: GpuBuffer,
    bitstream_staging: GpuBuffer,
    /// 每块 offset/length（设备本地 + 下载 staging）。
    meta: GpuBuffer,
    meta_staging: GpuBuffer,
    /// [payload_words, overflow]（设备本地 + 下载 staging）。
    counter: GpuBuffer,
    counter_staging: GpuBuffer,
    /// pack 只读参数（设备本地 + 上传 staging）。
    pack_params: GpuBuffer,
    pack_params_upload: GpuBuffer,
    /// RDO 动态目标字数（设备本地 + 上传 staging；静态几何参数走 Push Constants）。
    rdo_params: GpuBuffer,
    rdo_params_upload: GpuBuffer,
    /// TDC 动态帧参数（`[is_tdc_frame, refresh_start, refresh_end, hysteresis_bits]`，设备本地 + 上传 staging）。
    tdc_params: GpuBuffer,
    tdc_params_upload: GpuBuffer,
    /// 本上下文专用的首级 DWT 描述符集（planar / nv12 / external）。
    dwt_planar_sets: [vk::DescriptorSet; 3],
    dwt_nv12_sets: Option<[vk::DescriptorSet; 3]>,
    dwt_ext_sets: [vk::DescriptorSet; 3],
    /// 本上下文专用的 31 个子带 Quant 描述符集（绑定本上下文 `tdc_params`）。
    quant_sets: Vec<vk::DescriptorSet>,
    /// 本上下文专用的 31 个子带 `update_ref` 描述符集（读本上下文 `bitstream`/`meta`/`tdc_params` 写共享 `ref_pyramid`）。
    update_ref_sets: Vec<vk::DescriptorSet>,
    /// 本上下文专用的 RDO 与 Pack 描述符集。
    rdo_set: vk::DescriptorSet,
    pack_set: vk::DescriptorSet,
    /// AsyncTransfer 上传命令池与命令缓冲。
    transfer_pool: vk::CommandPool,
    upload_cmd: vk::CommandBuffer,
    /// Compute 主命令池与命令缓冲（静态/按需重录 + 变长码流拷贝）。
    compute_pool: vk::CommandPool,
    compute_cmd: vk::CommandBuffer,
    copy_cmd: vk::CommandBuffer,
    /// AsyncTransfer 上传完成 → Compute DWT 等待的信号量。
    upload_done_sem: vk::Semaphore,
    /// 本帧上下文完成（Compute + 回读）的 CPU 等待 fence。
    fence: vk::Fence,
    /// 本帧上下文的时间戳查询池。
    query_pool: Option<vk::QueryPool>,
    /// 当前静态录制的 `compute_cmd` 对应的 `(输入模式, track_ref)`；None 表示需重录。
    recorded_mode: Option<(InputMode, bool)>,
    /// 当前上下文是否有未完成的在途提交。
    in_flight: bool,
    /// 最近一次提交时配对拷贝的码流上限字节数（用于 `complete_encode` 判断是否需要补拷）。
    last_copy_bytes: u64,
    /// 本上下文最近一次完成帧的 GPU 时间戳采样（槽位 0=起点，1=DWT，2=Quant，3=RDO，4=Pack，5=终点）。
    last_timestamps: [u64; 8],
    /// 本上下文最近一次完成帧的纯 GPU 计算耗时（微秒，对应 `timestamps[5] - timestamps[0]`）。
    last_gpu_time_us: f64,
}

impl EncodeContext {
    /// 销毁本帧上下文持有的原生 Vulkan 命令池与同步/查询对象。
    ///
    /// 调用方须先确保 GPU 设备已空闲（`wait_idle`），保证没有任何在途提交引用这些对象。
    fn destroy_vk(&self, device: &ash::Device) {
        // SAFETY: 仅在 `GpuEncoder::drop` 调用 `wait_idle()` 之后执行，
        // 所有命令缓冲、信号量、fence 与查询池均已脱离 GPU 使用，且只销毁一次。
        unsafe {
            if let Some(pool) = self.query_pool {
                device.destroy_query_pool(pool, None);
            }
            device.destroy_fence(self.fence, None);
            device.destroy_semaphore(self.upload_done_sem, None);
            device.destroy_command_pool(self.compute_pool, None);
            device.destroy_command_pool(self.transfer_pool, None);
        }
    }
}

/// 记录在 `GpuEncoder` 内的静态 compute op 描述，用于录制不同帧上下文的 Compute 命令缓冲。
struct StaticOp {
    /// 对应的计算管线种类（`DwtDc`/`Dwt`/`Quant`/`Rdo*`/`Pack`）。
    kind: PipelineKind,
    /// 绑定描述符集与推送常量使用的管线布局。
    layout: vk::PipelineLayout,
    /// 共享描述符集；若本 op 依赖上下文槽位（`slot != OpSlot::Shared`），录制时会替换为上下文私有集。
    shared_set: vk::DescriptorSet,
    /// 描述符集解析槽位。
    slot: OpSlot,
    /// `vkCmdDispatch` 的工作组三维网格尺寸 `[x, y, z]`。
    groups: [u32; 3],
    /// 预打包的 Push Constants 原始 32 位字缓冲（最多 64 B）。
    push_constants: [u32; 20],
    /// 实际需要通过 `vkCmdPushConstants` 推送的字节数（0 表示不推送）。
    push_bytes: u32,
    /// 是否在本条 dispatch 前插入 `COMPUTE_SHADER` 内存屏障以等待前序写操作完成。
    barrier_before: bool,
    /// Quant 首条 op 前的屏障需要同时等待与 DWT 重叠执行的 `vkCmdFillBuffer`/`vkCmdCopyBuffer` (`TRANSFER`)。
    wait_transfer_before: bool,
    /// 非零时在本条 dispatch 结束后写入对应槽位的 GPU 时间戳（1=DWT、2=Quant、3=RDO、4=Pack）。
    timestamp: u32,
    /// 是否用硬件性能计数器查询包裹本条 dispatch（受 `UULAN_PERF_STAGE` 环境变量控制）。
    perf: bool,
}

/// `StaticOp` 录制时如何选择绑定的描述符集。
#[derive(Clone, Copy, PartialEq, Eq)]
enum OpSlot {
    /// 绑定跨帧上下文共享的静态描述符集（非首级 DWT）。
    Shared,
    /// 绑定当前帧上下文指定分量（0=Y、1=Cb、2=Cr）的首级 DWT 描述符集（按 `InputMode` 分发）。
    FirstLevelDwt(usize),
    /// 绑定当前帧上下文指定子带的 Quant 描述符集（接入本上下文 `tdc_params`）。
    Quant(usize),
    /// 绑定当前帧上下文的 RDO 描述符集（接入本上下文的 `rdo_params` 动态目标字数）。
    Rdo,
    /// 绑定当前帧上下文的 Pack 描述符集（写出到本上下文的 `bitstream`/`meta`/`counter`）。
    Pack,
    /// 绑定当前帧上下文指定子带的 `update_ref` 描述符集（闭环反量化更新 `ref_pyramid`）。
    UpdateRef(usize),
}

/// GPU 编码工作区（支持 4:2:0 NV12 直通、双帧上下文、AsyncTransfer 与外部 GPU 零拷贝）。
#[allow(dead_code)]
pub struct GpuEncoder {
    /// 共享基础设施（描述符池、调试辅助、perf 计数器），位于结构体首位以按字段逆序晚于各子缓冲释放或显式控序。
    ws: Workspace,
    /// 5 级 × 12 层 2D Tiled 小波金字塔（双上下文在 Compute 队列上按序复用）。
    pyramid: WaveletPyramid,
    /// TDC 持久化闭环参考小波金字塔（与 `pyramid` 同精度档位，保存上一帧重建系数 `Ŵ_{t-1}`）。
    ref_pyramid: WaveletPyramid,
    /// 低两位为块模式（`0=INTRA, 1=TDC, 2=SKIP, 3=CLEAR`），bit 2 表示 Intra 截空时须发 CLEAR。
    block_modes: GpuBuffer,
    /// 每 32×32 块在上一帧参考金字塔中是否非零（跨帧持久化，`pack.comp` 原地更新）。
    prev_nonzero: GpuBuffer,
    /// RDO 时域滞回跨帧持久化状态（每 32×32 块 1 个 `u32`：`[energy_f16:16 | 0:11 | valid:1 | prev_q:4]`）。
    prev_rdo_state: GpuBuffer,
    /// 为 `true` 时下一帧跳过读取上一帧滞回状态并覆盖写入新状态（首帧/重置/切档）。
    reset_hysteresis: bool,
    /// 下一帧提交使用的 TDC 参数（默认关闭，保持向后兼容）。
    next_tdc: GpuTdcFrame,
    /// 8x8 槽位元数据（8 B/槽，共 `block_count * 16` 槽）。
    slot_meta: GpuBuffer,
    /// 8x8 槽位融合统计块（64 B/槽：`u32[16]`，单缓存行对齐）。
    slot_stats: GpuBuffer,
    /// q=0 的紧致位平面与内联符号字节暂存区（offset 0 为原子分配计数器，数据区自 offset 8 起始）。
    payload: GpuBuffer,
    /// 每个 32×32 块的基础量化码（设备本地只读表，初始化时一次性上传）。
    base_codes: GpuBuffer,
    /// `base_codes` 初始化上传用的 host-visible staging 缓冲。
    base_code_staging: GpuBuffer,
    /// RDO 稀疏操作表：`128 × blocks_aligned × 2 B`（每项 `uint16_t((saving << 4) | quant)`）。
    rdo_ops: GpuBuffer,
    /// 2048 个 `(bucket, subdivision)` 格子的节省量直方图及 `rdo_finalize` 原地前缀和。
    bucket: GpuBuffer,
    /// 满质量（`q = 0`）下整帧编码的 payload 总字数（`consumed[0]`）。
    consumed: GpuBuffer,
    /// RDO 求解出的每 32×32 块最终量化档位 `q`（`block_count * 4 B`）。
    quant: GpuBuffer,
    /// 双帧上下文（索引 `0` 与 `1`）。
    contexts: [EncodeContext; FRAME_CONTEXTS],
    /// 当前活跃上下文索引（默认 0，供 `set_frame_context` 切换）。
    active_context: usize,
    /// 延迟初始化的前置 GPU Scaler（仅在调用 `encode_gpu_scaled*` 时创建）。
    scaler: Option<GpuScaler>,
    /// 静态 compute dispatch 模板（按 DWT → Quant → RDO → Pack 顺序排布）。
    static_ops: Vec<StaticOp>,
    /// 每帧需要清零的共享缓冲列表（在 Compute 队列上与 DWT 重叠执行）。
    shared_fills: [Fill; 5],
    /// 编码几何拷贝（用于懒初始化 Scaler 与输入尺寸校验）。
    geometry: Geometry,
    /// 当前生效的计算精度档位（`Fp16` / `Mixed` / `Fp32`）。
    precision: Precision,
    /// 当前已上传至 `base_codes` 与 `static_ops` 的自适应量化档位配置。
    quant_profile: QuantProfile,
    /// Y/Cb/Cr 三个分量的真实分辨率与起始分解层信息。
    components: [ComponentGeometry; 3],
    /// 全帧 32×32 编码块总数（覆盖 31 个子带）。
    block_count: usize,
    /// 单帧压缩码流缓冲容量（字节），按 `max(block_count * 2560, 1 MiB)` 估算。
    bitstream_capacity: usize,
    /// 最近完成一帧的纯 GPU 计算耗时（微秒）。
    last_gpu_time_us: f64,
    /// 最近完成一帧的阶段时间戳快照（槽位 0..=5 有效）。
    last_timestamps: [u64; 8],
    /// 分阶段提交中途出错时置位，指示 `Drop` 兜底调用带锁 `wait_idle()`。
    needs_device_wait: bool,
}

impl Drop for GpuEncoder {
    fn drop(&mut self) {
        // 仅等待本编码器在途帧上下文的 fence，避免在共享 `GpuContext` 上全局调用
        // `vkDeviceWaitIdle` 阻塞其他并发流；异常路径再兜底排空设备。
        let mut need_device_wait = self.needs_device_wait;
        for i in 0..self.contexts.len() {
            if self.ensure_context_idle(i).is_err() {
                need_device_wait = true;
            }
        }
        if need_device_wait {
            self.ws.ctx.wait_idle();
        }
        let device = self.ws.ctx.device();
        for ctx in &self.contexts {
            ctx.destroy_vk(device);
        }
    }
}

impl GpuEncoder {
    /// 使用进程级共享 [`GpuContext`] 与默认精度（[`Precision::Mixed`]）创建编码工作区。
    pub fn new(geometry: &Geometry) -> Result<Self> {
        Self::with_precision(geometry, Precision::default())
    }

    /// 使用进程级共享 [`GpuContext`] 与指定精度档位创建编码工作区。
    pub fn with_precision(geometry: &Geometry, precision: Precision) -> Result<Self> {
        let ctx = GpuContext::shared()?;
        Self::with_context_and_precision(ctx, geometry, precision)
    }

    /// 使用指定的 [`GpuContext`] 与默认精度（[`Precision::Mixed`]）创建编码工作区。
    pub fn with_context(ctx: Arc<GpuContext>, geometry: &Geometry) -> Result<Self> {
        Self::with_context_and_precision(ctx, geometry, Precision::default())
    }

    /// 使用指定的 [`GpuContext`] 与精度档位创建编码工作区。
    #[allow(clippy::needless_range_loop)]
    pub fn with_context_and_precision(
        ctx: Arc<GpuContext>,
        geometry: &Geometry,
        precision: Precision,
    ) -> Result<Self> {
        let precision = ctx.effective_precision(precision);
        let is_420 = geometry.info.chroma == ChromaSubsampling::Chroma420;
        let mut tight_sizes = [0usize; 3];
        for (component, comp) in geometry.components.iter().enumerate() {
            tight_sizes[component] = comp.width * comp.height;
        }

        // 按 32×32 编码块数量推导各共享 SSBO 尺寸：
        // - 每个 32×32 块包含 16 个 8×8 槽位；
        // - `payload` 前 8 B 为原子分配计数器（offset 0）+ 对齐保留，单槽最坏占 152 B（位平面+内联符号）；
        // - `rdo_ops` 为 128 个失真桶 × `blocks_aligned` 的 2 B 紧凑操作矩阵；
        // - `bucket` 为 128 桶 × 16 subdivision 的 32 位节省量/前缀和表（共 2048 项 = 8 KiB）；
        // - `bitstream_capacity` 按每块 2560 B 上界估算并至少保留 1 MiB。
        let block_count = geometry.block_count as usize;
        let slot_count = block_count as u64 * 16;
        let slot_meta_bytes = slot_count * std::mem::size_of::<GpuSlotMeta>() as u64;
        let slot_stats_bytes = slot_count * std::mem::size_of::<GpuSlotStats>() as u64;
        let payload_bytes = slot_count * 168 + 8;
        let rdo_ops_bytes = 128u64 * geometry.blocks_aligned as u64 * 2u64;
        let bucket_bytes = 128u64 * 16u64 * 4u64;
        let bitstream_capacity = (block_count * 2560).max(1 << 20);
        let bitstream_words = bitstream_capacity as u32 / 4;

        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let pyramid = WaveletPyramid::new(ctx.clone(), geometry, precision)?;
        let ref_pyramid = WaveletPyramid::new(ctx.clone(), geometry, precision)?;
        let block_modes = GpuBuffer::new(
            ctx.clone(),
            block_count as u64 * 4,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let prev_nonzero = GpuBuffer::new(
            ctx.clone(),
            block_count as u64 * 4,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let prev_rdo_state = GpuBuffer::new(
            ctx.clone(),
            block_count as u64 * 4,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;

        let slot_meta = GpuBuffer::new(
            ctx.clone(),
            slot_meta_bytes,
            usage | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let slot_stats = GpuBuffer::new(
            ctx.clone(),
            slot_stats_bytes,
            usage | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let payload = GpuBuffer::new(
            ctx.clone(),
            payload_bytes,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;

        let initial_profile = QuantProfile::for_pyrowave_v1(&geometry.info, 0);

        // 预计算每个 32×32 块所属子带的基础量化码，并在 bit 8 标记是否为高频细节带（启用 7/8 缩窄死区）。
        let mut base_code_table = Vec::with_capacity(block_count);
        for band in &geometry.bands {
            let code = base_quant_code_with_profile(
                band.level,
                band.component,
                band.band,
                precision,
                initial_profile,
            );
            let flags = if crate::quant::block::BandQuantParams::for_band(band.band).narrow_deadzone
            {
                0x100u32
            } else {
                0u32
            };
            base_code_table.resize(
                base_code_table.len() + band.block32_count as usize,
                code as u32 | flags,
            );
        }
        debug_assert_eq!(base_code_table.len(), block_count);
        let base_code_bytes = block_count as u64 * 4;
        let base_codes = GpuBuffer::new(
            ctx.clone(),
            base_code_bytes,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let base_code_staging = GpuBuffer::new(
            ctx.clone(),
            base_code_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            true,
        )?;
        base_code_staging.write_u32s(0, &base_code_table);

        let rdo_ops = GpuBuffer::new(
            ctx.clone(),
            rdo_ops_bytes,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let bucket = GpuBuffer::new(
            ctx.clone(),
            bucket_bytes,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let consumed = GpuBuffer::new(
            ctx.clone(),
            16,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let quant = GpuBuffer::new(
            ctx.clone(),
            block_count as u64 * 4,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;

        let shamt = geometry.block_index_shamt;
        let per_subdivision = geometry.block_count_per_subdivision;
        let blocks_aligned = geometry.blocks_aligned;

        // 统计总描述符集容量：共享 DWT(后续层) + 共享 Quant + 双上下文各自 (planar3 + nv12_3 + ext3 + rdo + pack)。
        let mut shared_dwt_count = 0u32;
        for level in 0..DECOMPOSITION_LEVELS {
            for component in 0..3 {
                let comp = &geometry.components[component];
                if level > comp.first_level {
                    shared_dwt_count += 1;
                }
            }
        }
        let band_count = geometry.bands.len() as u32;
        let per_ctx_dwt = if is_420 { 9 } else { 6 };
        let total_sets = shared_dwt_count
            + FRAME_CONTEXTS as u32 * (per_ctx_dwt + 2 + 2 * band_count);

        let mut ws = Workspace::new(ctx.clone(), total_sets)?;
        pyramid.transition_to_general_once(&mut ws)?;
        ref_pyramid.transition_to_general_once(&mut ws)?;
        ws.fill_once(slot_meta.buffer, slot_meta_bytes, 0)?;
        ws.fill_once(slot_stats.buffer, slot_stats_bytes, 0)?;
        ws.fill_once(block_modes.buffer, block_count as u64 * 4, 0)?;
        ws.fill_once(prev_nonzero.buffer, block_count as u64 * 4, 0)?;
        ws.fill_once(prev_rdo_state.buffer, block_count as u64 * 4, 0)?;
        ws.copy_once(base_code_staging.buffer, base_codes.buffer, base_code_bytes)?;

        // 分配共享 DWT 描述符集并构建静态 op 列表。
        let mut shared_dwt_sets = ws
            .allocate_sets_layout(ctx.dwt_set_layout(), shared_dwt_count)?
            .into_iter();

        let perf_stage = match std::env::var("UULAN_PERF_STAGE").as_deref() {
            Ok("dwt") => PipelineKind::DwtDc(precision),
            Ok("quant") => PipelineKind::Quant,
            Ok("rdo") => PipelineKind::RdoAnalyze,
            _ => PipelineKind::Pack,
        };
        let mut perf_tagged = false;
        let mut tag_perf = |kind: PipelineKind| {
            let hit = ctx.perf().is_some() && kind == perf_stage && !perf_tagged;
            if hit {
                perf_tagged = true;
            }
            hit
        };

        let mut static_ops: Vec<StaticOp> = Vec::new();

        // 1) DWT（`dwt.comp`）：外层 level (0→4)、内层 component (Y/Cb/Cr)。
        //    - 首级（`level == comp.first_level`）使用 `DwtDc`（specialization `DCShift = true`），
        //      经上下文私有描述符集采样源平面（`InputMode` 决定 planar/nv12/external）；
        //    - 后续层使用 `Dwt`（`DCShift = false`），绑定共享描述符集读取上一级 `ll_views`，
        //      写出到当前级 4-layer `layer_views`（binding 0 = 镜像采样器 + 源图，binding 1 = 目标 `image2DArray`）；
        //    - 仅在 `level > 0` 的本级首个分量前插 `barrier_before`，使同级三分量可并行执行。
        for level in 0..DECOMPOSITION_LEVELS {
            let mut first_in_level = true;
            // Mixed 模式下：level 0..1 输出为 R16_SFLOAT，使用 Mixed（FP32 SLM + 出口 RNE）；
            // level 2..4 输出为 R32_SFLOAT，直接切到纯 Fp32 管线，零 FP16 截断。
            let level_precision =
                if precision == Precision::Mixed && !pyramid.level_is_f16(level) {
                    Precision::Fp32
                } else {
                    precision
                };
            for component in 0..3 {
                let comp = &geometry.components[component];
                if level < comp.first_level {
                    continue;
                }
                let is_first = level == comp.first_level;
                let aligned_w = geometry.aligned_width >> level;
                let aligned_h = geometry.aligned_height >> level;
                let (shared_set, slot, res_w, res_h, kind) = if is_first {
                    (
                        vk::DescriptorSet::null(),
                        OpSlot::FirstLevelDwt(component),
                        comp.width as u32,
                        comp.height as u32,
                        PipelineKind::DwtDc(level_precision),
                    )
                } else {
                    let set = shared_dwt_sets.next().expect("shared dwt set");
                    ws.bind_dwt_set(
                        set,
                        ctx.mirror_sampler(),
                        pyramid.ll_views[component][level - 1].view,
                        vk::ImageLayout::GENERAL,
                        pyramid.layer_views[component][level].view,
                    );
                    (
                        set,
                        OpSlot::Shared,
                        aligned_w,
                        aligned_h,
                        PipelineKind::Dwt(level_precision),
                    )
                };
                // `dwt.comp` Push Constants（24 B）：
                // [0..2] `resolution`（有效采样分辨率，首级为真实平面尺寸以配合镜像补边，后续级为对齐尺寸）
                // [2..4] `inv_resolution`（归一化 UV 步长 `1.0 / resolution`）
                // [4..6] `aligned_resolution`（输出对齐尺寸，每 WG 处理 32×32 → 16×16×4 子带）
                let mut pc = [0u32; 20];
                pc[0] = res_w;
                pc[1] = res_h;
                pc[2] = (1.0f32 / res_w as f32).to_bits();
                pc[3] = (1.0f32 / res_h as f32).to_bits();
                pc[4] = aligned_w;
                pc[5] = aligned_h;
                static_ops.push(StaticOp {
                    kind,
                    layout: ctx.dwt_pipeline_layout(),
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
                    perf: tag_perf(kind),
                });
                first_in_level = false;
            }
        }

        // 2) Quant（`quant.comp`）：31 个子带并发（按 level 0→4 倒序、大波段优先派发，减少尾部气泡）。
        //    - 描述符集绑定契约：binding 0 = 边界补零采样器 + 单子带 `band_views`，
        //      binding 1 = `slot_meta`，binding 2 = `payload`，binding 3 = `slot_stats`；
        //    - 仅首条 Quant 前设 `barrier_before` + `wait_transfer_before`，一次性汇合 DWT (COMPUTE)
        //      与首级 DWT 前发射的共享清零/参数拷贝 (TRANSFER)。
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
            let blocks_x32 = band.width.div_ceil(32);
            let blocks_y32 = band.height.div_ceil(32);

            let qparams = crate::quant::block::BandQuantParams::for_band(band.band);
            let mut pc = [0u32; 20];
            pc[0] = band.width as u32;
            pc[1] = band.height as u32;
            pc[2] = band.blocks_x_8 as u32;
            pc[3] = band.blocks_y_8 as u32;
            pc[4] = blocks_x32 as u32;
            pc[5] = band.block32_start;
            pc[6] = quant_resolution.to_bits();
            pc[7] = rdo_scale.to_bits();
            pc[8] = (1.0f32 / band.width as f32).to_bits();
            pc[9] = (1.0f32 / band.height as f32).to_bits();
            pc[10] = perceptual.norm_scale.to_bits();
            pc[11] = perceptual.mask_min.to_bits();
            pc[12] = perceptual.mask_thresh.to_bits();
            pc[13] = perceptual.edge_boost.to_bits();
            pc[14] = qparams.recon_bias_m1.to_bits();
            pc[15] = qparams.recon_bias_hi.to_bits();
            pc[16] = u32::from(qparams.narrow_deadzone);

            static_ops.push(StaticOp {
                kind: PipelineKind::Quant,
                layout: ctx.quant_pipeline_layout(),
                shared_set: vk::DescriptorSet::null(),
                slot: OpSlot::Quant(band_idx),
                groups: [blocks_x32 as u32, blocks_y32 as u32, 1],
                push_constants: pc,
                push_bytes: 68,
                barrier_before: first_quant,
                wait_transfer_before: first_quant,
                timestamp: 0,
                perf: tag_perf(PipelineKind::Quant),
            });
            first_quant = false;
        }

        // 3) GPU RDO 三阶段（绑定当前上下文 `rdo_set`，每阶段之间均插 `COMPUTE_SHADER` 屏障）：
        //    - `rdo_analyze.comp`：`block_count` 个 64 线程 WG，读 `slot_stats` 写 `rdo_ops`/`bucket`/`consumed`；
        //    - `rdo_finalize.comp`：1 个 512 线程 WG，对 2048 项 `bucket` 做原地 inclusive 前缀和（无 PC）；
        //    - `rdo_resolve.comp`：2048 个单 subgroup WG，结合 `rdo_params.target_words` 与 `consumed`
        //      反求截断红线并用 `atomicMax` 写出每块最终 `quant`。
        //    `rdo_analyze`/`rdo_resolve` Push Constants（20 B）：
        //    [0] `block_count`、[1] `shamt`、[2] `per_subdivision`、[3] `blocks_aligned`、[4] `hysteresis_block_end`（L1–L4 上界）。
        let mut rdo_pc = [0u32; 20];
        rdo_pc[0] = block_count as u32;
        rdo_pc[1] = shamt;
        rdo_pc[2] = per_subdivision;
        rdo_pc[3] = blocks_aligned;
        rdo_pc[4] = geometry.level1_end;
        static_ops.push(StaticOp {
            kind: PipelineKind::RdoAnalyze,
            layout: ctx.wide_pipeline_layout(),
            shared_set: vk::DescriptorSet::null(),
            slot: OpSlot::Rdo,
            groups: [block_count as u32, 1, 1],
            push_constants: rdo_pc,
            push_bytes: 20,
            barrier_before: true,
            wait_transfer_before: false,
            timestamp: 0,
            perf: tag_perf(PipelineKind::RdoAnalyze),
        });
        static_ops.push(StaticOp {
            kind: PipelineKind::RdoFinalize,
            layout: ctx.wide_pipeline_layout(),
            shared_set: vk::DescriptorSet::null(),
            slot: OpSlot::Rdo,
            groups: [1, 1, 1],
            push_constants: [0; 20],
            push_bytes: 0,
            barrier_before: true,
            wait_transfer_before: false,
            timestamp: 0,
            perf: false,
        });
        static_ops.push(StaticOp {
            kind: PipelineKind::RdoResolve,
            layout: ctx.wide_pipeline_layout(),
            shared_set: vk::DescriptorSet::null(),
            slot: OpSlot::Rdo,
            groups: [2048, 1, 1],
            push_constants: rdo_pc,
            push_bytes: 20,
            barrier_before: true,
            wait_transfer_before: false,
            timestamp: 0,
            perf: false,
        });

        // 4) GPU 熵打包（`pack.comp`，绑定上下文的 `pack_set`，无 Push Constants）：
        //    每 64 线程 WG 含 4 个 16-lane 簇，对应 4 个 32×32 块，直接输出 v1 `bitstream`/`meta`/`counter`。
        static_ops.push(StaticOp {
            kind: PipelineKind::Pack,
            layout: ctx.wide_pipeline_layout(),
            shared_set: vk::DescriptorSet::null(),
            slot: OpSlot::Pack,
            groups: [(block_count.div_ceil(4).max(1)) as u32, 1, 1],
            push_constants: [0; 20],
            push_bytes: 0,
            barrier_before: true,
            wait_transfer_before: false,
            timestamp: 0,
            perf: tag_perf(PipelineKind::Pack),
        });

        // 5) TDC 闭环参考金字塔更新（仅在 `track_ref == true` 时录制执行）：
        //    与解码端 `dequant.comp` 同源反量化，按 RDO 最终打包结果原地更新 `ref_pyramid`。
        let mut first_upd = true;
        for (band_idx, band) in geometry.bands.iter().enumerate().rev() {
            let blocks_x_32 = band.width.div_ceil(32).max(1) as u32;
            let blocks_y_32 = band.height.div_ceil(32).max(1) as u32;
            let qparams = crate::quant::block::BandQuantParams::for_band(band.band);
            let mut pc = [0u32; 20];
            pc[0] = band.width as u32;
            pc[1] = band.height as u32;
            pc[2] = band.block32_start;
            pc[3] = blocks_x_32;
            pc[4] = block_count as u32;
            pc[5] = qparams.recon_bias_m1.to_bits();
            pc[6] = qparams.recon_bias_hi.to_bits();
            let kind = if ref_pyramid.level_is_f16(band.level) {
                PipelineKind::UpdateRefR16f
            } else {
                PipelineKind::UpdateRefR32f
            };
            static_ops.push(StaticOp {
                kind,
                layout: ctx.dequant_pipeline_layout(),
                shared_set: vk::DescriptorSet::null(),
                slot: OpSlot::UpdateRef(band_idx),
                groups: [blocks_x_32, blocks_y_32, 1],
                push_constants: pc,
                push_bytes: 28,
                barrier_before: first_upd,
                wait_transfer_before: false,
                timestamp: 0,
                perf: false,
            });
            first_upd = false;
        }

        // 阶段时间戳标记：DWT(1) / Quant(2) / RDO(3) / Pack(4)。
        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|op| matches!(op.kind, PipelineKind::Dwt(_) | PipelineKind::DwtDc(_)))
        {
            op.timestamp = 1;
        }
        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|op| op.kind == PipelineKind::Quant)
        {
            op.timestamp = 2;
        }
        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|op| op.kind == PipelineKind::RdoResolve)
        {
            op.timestamp = 3;
        }
        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|op| op.kind == PipelineKind::Pack)
        {
            op.timestamp = 4;
        }

        // 每帧开始时需重置的 5 个共享缓冲（`payload` 只需清零前 4 B 原子分配计数器，数据区按偏移覆写）。
        let shared_fills = [
            Fill {
                buffer: payload.buffer,
                size: 4,
                value: 0,
            },
            Fill {
                buffer: bucket.buffer,
                size: bucket_bytes,
                value: 0,
            },
            Fill {
                buffer: consumed.buffer,
                size: 16,
                value: 0,
            },
            Fill {
                buffer: quant.buffer,
                size: block_count as u64 * 4,
                value: 0,
            },
            Fill {
                buffer: rdo_ops.buffer,
                size: rdo_ops_bytes,
                value: 0,
            },
        ];

        // 创建双帧上下文。
        let concurrent_families = ctx.concurrent_queue_families();
        let sharing = concurrent_families.as_ref().map(|f| f.as_slice());
        let input_img_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let device = ctx.device();

        let mut ctx_vec = Vec::with_capacity(FRAME_CONTEXTS);
        for _ in 0..FRAME_CONTEXTS {
            let input_staging = [
                GpuBuffer::new(
                    ctx.clone(),
                    tight_sizes[0] as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )?,
                GpuBuffer::new(
                    ctx.clone(),
                    tight_sizes[1] as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )?,
                GpuBuffer::new(
                    ctx.clone(),
                    tight_sizes[2] as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )?,
            ];
            let input_images = [
                GpuImage::new_with_sharing(
                    ctx.clone(),
                    geometry.components[0].width as u32,
                    geometry.components[0].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    input_img_usage,
                    sharing,
                )?,
                GpuImage::new_with_sharing(
                    ctx.clone(),
                    geometry.components[1].width as u32,
                    geometry.components[1].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    input_img_usage,
                    sharing,
                )?,
                GpuImage::new_with_sharing(
                    ctx.clone(),
                    geometry.components[2].width as u32,
                    geometry.components[2].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    input_img_usage,
                    sharing,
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
                let stg = GpuBuffer::new(
                    ctx.clone(),
                    (cw as u64) * (ch as u64) * 2,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )?;
                let img = GpuImage::new_with_sharing(
                    ctx.clone(),
                    cw,
                    ch,
                    1,
                    1,
                    vk::Format::R8G8_UNORM,
                    input_img_usage,
                    sharing,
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

            let bitstream = GpuBuffer::new(
                ctx.clone(),
                bitstream_capacity as u64,
                usage | vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            )?;
            let bitstream_staging = GpuBuffer::new(
                ctx.clone(),
                bitstream_capacity as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;
            let meta = GpuBuffer::new(
                ctx.clone(),
                block_count as u64 * 8,
                usage | vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            )?;
            let meta_staging = GpuBuffer::new(
                ctx.clone(),
                block_count as u64 * 8,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;
            let counter = GpuBuffer::new(
                ctx.clone(),
                8,
                usage | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            let counter_staging =
                GpuBuffer::new(ctx.clone(), 8, vk::BufferUsageFlags::TRANSFER_DST, true)?;
            // `pack_params` 32 B（8×u32）布局，对应 `pack.comp` 的 `params.params[]`：
            // [0..2] 保留、[2] `capacity_words`、[3] `block_count`、[4] 每帧动态更新的 `sequence`、[5..8] 保留。
            let pack_params = GpuBuffer::new(
                ctx.clone(),
                32,
                usage | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            let pack_params_upload =
                GpuBuffer::new(ctx.clone(), 32, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
            pack_params_upload.write_u32s(
                0,
                &[0, 0, bitstream_words, block_count as u32, 0, 0, 0, 0],
            );
            // `rdo_params` 16 B（`[target_words, 0, 0, 0]`，每帧动态更新）。
            let rdo_params = GpuBuffer::new(
                ctx.clone(),
                16,
                usage | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            let rdo_params_upload =
                GpuBuffer::new(ctx.clone(), 16, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
            rdo_params_upload.write_u32s(0, &[0, 0, 0, 0]);
            // `tdc_params` 16 B（`[is_tdc_frame, refresh_start, refresh_end, hysteresis_bits]`）。
            let tdc_params = GpuBuffer::new(
                ctx.clone(),
                16,
                usage | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            let tdc_params_upload =
                GpuBuffer::new(ctx.clone(), 16, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
            tdc_params_upload.write_u32s(0, &[0, 0, 0, 0.95f32.to_bits()]);

            let planar_alloc = ws.allocate_sets_layout(ctx.dwt_set_layout(), 3)?;
            let dwt_planar_sets = [planar_alloc[0], planar_alloc[1], planar_alloc[2]];
            for c in 0..3 {
                let fl = geometry.components[c].first_level;
                ws.bind_dwt_set(
                    dwt_planar_sets[c],
                    ctx.mirror_sampler(),
                    input_views[c].view,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    pyramid.layer_views[c][fl].view,
                );
            }
            let dwt_nv12_sets = if is_420 {
                let alloc = ws.allocate_sets_layout(ctx.dwt_set_layout(), 3)?;
                let sets = [alloc[0], alloc[1], alloc[2]];
                let views = [
                    input_views[0].view,
                    uv_cb_view.as_ref().expect("nv12 cb view").view,
                    uv_cr_view.as_ref().expect("nv12 cr view").view,
                ];
                for c in 0..3 {
                    let fl = geometry.components[c].first_level;
                    ws.bind_dwt_set(
                        sets[c],
                        ctx.mirror_sampler(),
                        views[c],
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        pyramid.layer_views[c][fl].view,
                    );
                }
                Some(sets)
            } else {
                None
            };
            let ext_alloc = ws.allocate_sets_layout(ctx.dwt_set_layout(), 3)?;
            let dwt_ext_sets = [ext_alloc[0], ext_alloc[1], ext_alloc[2]];

            // 本上下文专用的 31 个子带 Quant 与 UpdateRef 描述符集。
            let quant_sets = ws.allocate_sets_layout(ctx.quant_set_layout(), band_count)?;
            let update_ref_sets = ws.allocate_sets_layout(ctx.dequant_set_layout(), band_count)?;
            for (band_idx, band) in geometry.bands.iter().enumerate() {
                ws.bind_quant_set(
                    quant_sets[band_idx],
                    ctx.border_sampler(),
                    pyramid.band_views[band.component][band.level][band.band].view,
                    ref_pyramid.band_views[band.component][band.level][band.band].view,
                    &[slot_meta.buffer, payload.buffer, slot_stats.buffer],
                    &[block_modes.buffer, prev_nonzero.buffer, tdc_params.buffer],
                );
                ws.bind_dequant_set(
                    update_ref_sets[band_idx],
                    bitstream.buffer,
                    meta.buffer,
                    ref_pyramid.band_views[band.component][band.level][band.band].view,
                    tdc_params.buffer,
                );
            }

            // 12-SSBO 宽描述符集（`wide_set_layout`）绑定契约：
            // - `rdo_set`：binding 0..=5 原槽位，9 = `block_modes`，10 = `prev_nonzero`，11 = `prev_rdo_state`；
            // - `pack_set`：binding 0..=8 原槽位，9 = `block_modes`，10 = `prev_nonzero`，11 = `prev_rdo_state`。
            let wide_alloc = ws.allocate_sets_layout(ctx.wide_set_layout(), 2)?;
            let rdo_set = wide_alloc[0];
            let pack_set = wide_alloc[1];
            ws.bind_set(
                rdo_set,
                &[
                    slot_stats.buffer,
                    rdo_ops.buffer,
                    bucket.buffer,
                    consumed.buffer,
                    quant.buffer,
                    rdo_params.buffer,
                    slot_meta.buffer,
                    base_codes.buffer,
                    payload.buffer,
                    block_modes.buffer,
                    prev_nonzero.buffer,
                    prev_rdo_state.buffer,
                ],
            );
            ws.bind_set(
                pack_set,
                &[
                    slot_meta.buffer,
                    quant.buffer,
                    meta.buffer,
                    bitstream.buffer,
                    counter.buffer,
                    pack_params.buffer,
                    payload.buffer,
                    slot_stats.buffer,
                    base_codes.buffer,
                    block_modes.buffer,
                    prev_nonzero.buffer,
                    prev_rdo_state.buffer,
                ],
            );

            // SAFETY: 逻辑设备与队列族索引由存活的 `GpuContext` 提供，
            // 以下创建的命令池、命令缓冲、信号量、fence 与查询池均交由 `EncodeContext` 托管并在 `Drop` 时销毁。
            let transfer_pool = unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(ctx.transfer_queue_family())
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .map_err(|e| Error::Gpu(format!("vkCreateCommandPool(transfer): {e:?}")))?;
            let upload_cmd = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(transfer_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .map_err(|e| Error::Gpu(format!("vkAllocateCommandBuffers(upload): {e:?}")))?[0];

            let compute_pool = unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(ctx.queue_family())
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .map_err(|e| Error::Gpu(format!("vkCreateCommandPool(compute): {e:?}")))?;
            let compute_cbs = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(compute_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(2),
                )
            }
            .map_err(|e| Error::Gpu(format!("vkAllocateCommandBuffers(compute): {e:?}")))?;

            let upload_done_sem =
                unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                    .map_err(|e| Error::Gpu(format!("vkCreateSemaphore(upload): {e:?}")))?;
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(|e| Error::Gpu(format!("vkCreateFence(encode): {e:?}")))?;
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
                transfer_pool,
                upload_cmd,
                compute_pool,
                compute_cmd: compute_cbs[0],
                copy_cmd: compute_cbs[1],
                upload_done_sem,
                fence,
                query_pool,
                recorded_mode: None,
                in_flight: false,
                last_copy_bytes: 0,
                last_timestamps: [0; 8],
                last_gpu_time_us: 0.0,
            });
        }
        let contexts: [EncodeContext; FRAME_CONTEXTS] =
            ctx_vec.try_into().ok().expect("2 encode contexts");

        Ok(Self {
            ws,
            pyramid,
            ref_pyramid,
            block_modes,
            prev_nonzero,
            prev_rdo_state,
            reset_hysteresis: true,
            next_tdc: GpuTdcFrame::default(),
            slot_meta,
            slot_stats,
            payload,
            base_codes,
            base_code_staging,
            rdo_ops,
            bucket,
            consumed,
            quant,
            contexts,
            active_context: 0,
            scaler: None,
            static_ops,
            shared_fills,
            geometry: geometry.clone(),
            precision,
            quant_profile: initial_profile,
            components: geometry.components.clone(),
            block_count,
            bitstream_capacity,
            last_gpu_time_us: 0.0,
            last_timestamps: [0; 8],
            needs_device_wait: false,
        })
    }

    /// 按本帧 `target_words` 推导并应用自适应量化档位（档位未变时零开销直接返回）。
    ///
    /// 当档位发生跨门槛切换时，先等待全部在途帧上下文完成（防止读写共享 `base_codes` 竞态），
    /// 再更新 `base_codes` 显存表、`static_ops` 中各子带 Quant push constants，并失效静态命令缓冲缓存。
    fn apply_quant_profile_for_budget(&mut self, target_words: u32) -> Result<()> {
        let approx_target_bytes =
            (target_words as usize).saturating_mul(4) + crate::bitstream::SEQUENCE_HEADER_SIZE;
        let profile = QuantProfile::for_pyrowave_v1(&self.geometry.info, approx_target_bytes);
        if profile == self.quant_profile {
            return Ok(());
        }
        for i in 0..FRAME_CONTEXTS {
            self.ensure_context_idle(i)?;
        }

        let mut base_code_table = Vec::with_capacity(self.block_count);
        for band in &self.geometry.bands {
            let code = base_quant_code_with_profile(
                band.level,
                band.component,
                band.band,
                self.precision,
                profile,
            );
            let flags = if crate::quant::block::BandQuantParams::for_band(band.band).narrow_deadzone
            {
                0x100u32
            } else {
                0u32
            };
            base_code_table.resize(
                base_code_table.len() + band.block32_count as usize,
                code as u32 | flags,
            );
        }
        self.base_code_staging.write_u32s(0, &base_code_table);
        let base_code_bytes = self.block_count as u64 * 4;
        self.ws.copy_once(
            self.base_code_staging.buffer,
            self.base_codes.buffer,
            base_code_bytes,
        )?;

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
        for fctx in &mut self.contexts {
            fctx.recorded_mode = None;
        }
        self.quant_profile = profile;
        self.reset_hysteresis = true;
        Ok(())
    }

    /// 重置跨帧 RDO 时域滞回状态（下一帧跳过读取历史状态并覆盖写入新状态）。
    pub fn reset_rdo_hysteresis(&mut self) {
        self.reset_hysteresis = true;
    }

    /// 设置下一帧 GPU 编码使用的 TDC 控制参数（纯帧内调用方无需调用，默认关闭）。
    pub fn set_next_tdc_frame(&mut self, tdc: GpuTdcFrame) {
        self.next_tdc = tdc;
    }

    /// 写入本帧动态参数（目标字数、RDO 滞回标志、3 位帧序号与 TDC 帧控制参数）。
    fn prepare_frame_params(
        &mut self,
        ctx_idx: usize,
        target_words: u32,
        sequence: u8,
        copy_bytes: u64,
    ) {
        let tdc = self.next_tdc;
        let hyst_flags = if !tdc.is_tdc {
            1u32 | if self.reset_hysteresis { 2u32 } else { 0u32 }
        } else {
            0u32
        };
        self.reset_hysteresis = false;
        let fctx = &mut self.contexts[ctx_idx];
        fctx.rdo_params_upload
            .write_u32s(0, &[target_words, hyst_flags, 0, 0]);
        fctx.pack_params_upload
            .write_u32s(16, &[sequence as u32, u32::from(tdc.is_tdc)]);
        fctx.tdc_params_upload.write_u32s(
            0,
            &[
                u32::from(tdc.is_tdc),
                tdc.refresh_start,
                tdc.refresh_end,
                tdc.hysteresis.to_bits(),
            ],
        );
        fctx.last_copy_bytes = copy_bytes;
    }

    /// 返回关联的 [`GpuContext`]。
    pub fn context(&self) -> &Arc<GpuContext> {
        &self.ws.ctx
    }

    /// 切换当前活跃帧上下文（`0` 或 `1`，对齐原版 `pyrowave_encoder_set_frame_context`）。
    pub fn set_frame_context(&mut self, context: usize) -> Result<()> {
        if context >= FRAME_CONTEXTS {
            return Err(Error::InvalidConfig(format!(
                "frame context {context} >= {FRAME_CONTEXTS}"
            )));
        }
        self.active_context = context;
        Ok(())
    }

    /// 当前活跃帧上下文索引。
    pub fn frame_context(&self) -> usize {
        self.active_context
    }

    /// 同步编码一帧 3-plane `YcbcrFrame`（使用当前活跃上下文）。
    pub fn encode(
        &mut self,
        frame: &YcbcrFrame,
        target_words: u32,
        sequence: u8,
    ) -> Result<GpuEncoded<'_>> {
        let ctx_idx = self.active_context;
        self.submit_encode_planar(ctx_idx, frame, target_words, sequence)?;
        self.complete_encode(ctx_idx)
    }

    /// 异步提交一帧 3-plane `YcbcrFrame` 到指定帧上下文（配合 [`Self::complete_encode`] 双缓冲流水线化）。
    ///
    /// 调用前会自动等待该上下文槽位上旧帧的 fence 完成，确保覆写 `input_staging` 安全。
    pub fn submit_encode_planar(
        &mut self,
        ctx_idx: usize,
        frame: &YcbcrFrame,
        target_words: u32,
        sequence: u8,
    ) -> Result<()> {
        self.ensure_context_idle(ctx_idx)?;
        for component in 0..3 {
            self.contexts[ctx_idx].input_staging[component].write(0, &frame.planes[component].data);
        }
        self.record_upload_planar(ctx_idx)?;
        self.submit_cpu_upload_and_compute(ctx_idx, InputMode::Planar, target_words, sequence)
    }

    /// 同步编码一帧借用的 3-plane Y/Cb/Cr 切片（支持 4:2:0 I420 与 4:4:4 I444，支持行步距，零每帧堆分配）。
    pub fn encode_planes(
        &mut self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        target_words: u32,
        sequence: u8,
    ) -> Result<GpuEncoded<'_>> {
        let ctx_idx = self.active_context;
        self.submit_encode_planes(ctx_idx, planes, strides, target_words, sequence)?;
        self.complete_encode(ctx_idx)
    }

    /// 异步提交一帧借用的 3-plane Y/Cb/Cr 切片到指定帧上下文。
    pub fn submit_encode_planes(
        &mut self,
        ctx_idx: usize,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        target_words: u32,
        sequence: u8,
    ) -> Result<()> {
        for component in 0..3 {
            let w = self.components[component].width;
            let h = self.components[component].height;
            let stride = strides[component];
            let min_len = if h == 0 {
                0
            } else {
                stride.saturating_mul(h - 1).saturating_add(w)
            };
            if stride < w || planes[component].len() < min_len {
                return Err(Error::InvalidFrame(format!(
                    "invalid planar input for component {component}: stride={stride}, len={}, need {w}x{h}",
                    planes[component].len()
                )));
            }
        }
        self.ensure_context_idle(ctx_idx)?;
        {
            let fctx = &mut self.contexts[ctx_idx];
            for component in 0..3 {
                let w = self.components[component].width;
                let h = self.components[component].height;
                write_strided(
                    &mut fctx.input_staging[component],
                    planes[component],
                    w,
                    h,
                    strides[component],
                );
            }
        }
        self.record_upload_planar(ctx_idx)?;
        self.submit_cpu_upload_and_compute(ctx_idx, InputMode::Planar, target_words, sequence)
    }

    /// 同步编码一帧 4:2:0 NV12（`R8_UNORM` Y + `R8G8_UNORM` 交错 CbCr，零 CPU 解交错）。
    pub fn encode_nv12(
        &mut self,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_words: u32,
        sequence: u8,
    ) -> Result<GpuEncoded<'_>> {
        let ctx_idx = self.active_context;
        self.submit_encode_nv12(ctx_idx, y, y_stride, uv, uv_stride, target_words, sequence)?;
        self.complete_encode(ctx_idx)
    }

    /// 异步提交一帧 4:2:0 NV12 到指定帧上下文。
    #[allow(clippy::too_many_arguments)]
    pub fn submit_encode_nv12(
        &mut self,
        ctx_idx: usize,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
        target_words: u32,
        sequence: u8,
    ) -> Result<()> {
        if self.geometry.info.chroma != ChromaSubsampling::Chroma420 {
            return Err(Error::InvalidFrame(
                "NV12 input requires a 4:2:0 encoder".into(),
            ));
        }
        let y_w = self.components[0].width;
        let y_h = self.components[0].height;
        let uv_w_bytes = self.components[1].width * 2;
        let uv_h = self.components[1].height;
        if y_stride < y_w || y.len() < y_stride * y_h {
            return Err(Error::InvalidFrame("invalid NV12 Y plane dimensions".into()));
        }
        if uv_stride < uv_w_bytes || uv.len() < uv_stride * uv_h {
            return Err(Error::InvalidFrame(
                "invalid NV12 UV plane dimensions".into(),
            ));
        }

        self.ensure_context_idle(ctx_idx)?;
        {
            let fctx = &mut self.contexts[ctx_idx];
            write_strided(&mut fctx.input_staging[0], y, y_w, y_h, y_stride);
            let uv_stg = fctx.uv_staging.as_mut().expect("4:2:0 uv staging");
            write_strided(uv_stg, uv, uv_w_bytes, uv_h, uv_stride);
        }
        self.record_upload_nv12(ctx_idx)?;
        self.submit_cpu_upload_and_compute(ctx_idx, InputMode::Nv12, target_words, sequence)
    }

    /// 零拷贝编码外部 GPU 纹理（3 路 Y/Cb/Cr 视图，支持 NV12 拆出的 swizzle 视图）。
    ///
    /// 对齐原版 `pyrowave_encoder_encode_gpu`：零 CPU 拷贝，直接执行外部队列获取/释放屏障、
    /// 信号量等待/触发，随后运行 DWT → Quant → RDO → Pack。
    pub fn encode_gpu(
        &mut self,
        planes: &[&ExternalPlaneView; 3],
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
        target_words: u32,
        sequence: u8,
    ) -> Result<GpuEncoded<'_>> {
        let ctx_idx = self.active_context;
        self.submit_encode_gpu(ctx_idx, planes, acquire, release, target_words, sequence)?;
        self.complete_encode(ctx_idx)
    }

    /// 异步提交外部 GPU 纹理编码到指定帧上下文。
    #[allow(clippy::too_many_arguments)]
    pub fn submit_encode_gpu(
        &mut self,
        ctx_idx: usize,
        planes: &[&ExternalPlaneView; 3],
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
        target_words: u32,
        sequence: u8,
    ) -> Result<()> {
        for c in 0..3 {
            if planes[c].width != self.components[c].width as u32
                || planes[c].height != self.components[c].height as u32
            {
                return Err(Error::InvalidFrame(format!(
                    "external plane {c} is {}x{}, expected {}x{}",
                    planes[c].width,
                    planes[c].height,
                    self.components[c].width,
                    self.components[c].height
                )));
            }
        }
        self.ensure_context_idle(ctx_idx)?;
        for c in 0..3 {
            let fl = self.components[c].first_level;
            self.ws.bind_dwt_set(
                self.contexts[ctx_idx].dwt_ext_sets[c],
                self.ws.ctx.mirror_sampler(),
                planes[c].view,
                planes[c].layout,
                self.pyramid.layer_views[c][fl].view,
            );
        }
        self.apply_quant_profile_for_budget(target_words)?;
        self.record_compute_external(ctx_idx, acquire, release, None)?;
        self.submit_external_compute(ctx_idx, acquire, release, target_words, sequence)
    }

    /// 零拷贝前置 GPU Scaler 编码单平面 RGB(A)/BGRA 外部纹理（缩放 + 色彩转换 + RGB→YCbCr → 编码）。
    ///
    /// 对齐原版 `pyrowave_encoder_encode_gpu_scaled`（RGB 路径）。
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gpu_scaled(
        &mut self,
        input: &ExternalPlaneView,
        scale_info: &ScaledEncodeInfo,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
        target_words: u32,
        sequence: u8,
    ) -> Result<GpuEncoded<'_>> {
        let ctx_idx = self.active_context;
        self.ensure_context_idle(ctx_idx)?;
        self.ensure_scaler()?;
        {
            let scaler = self.scaler.as_ref().expect("scaler initialized");
            for c in 0..3 {
                let fl = self.components[c].first_level;
                self.ws.bind_dwt_set(
                    self.contexts[ctx_idx].dwt_ext_sets[c],
                    self.ws.ctx.mirror_sampler(),
                    scaler.views[c].view,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    self.pyramid.layer_views[c][fl].view,
                );
            }
        }
        self.apply_quant_profile_for_budget(target_words)?;
        self.record_compute_external(
            ctx_idx,
            acquire,
            release,
            Some(ScaleJob::Rgb {
                input,
                info: *scale_info,
            }),
        )?;
        self.submit_external_compute(ctx_idx, acquire, release, target_words, sequence)?;
        self.complete_encode(ctx_idx)
    }

    /// 零拷贝前置 GPU Scaler 编码 3 路平面视图（例如从 NV12/P010 拆出的 Y/Cb/Cr 视图缩放后编码）。
    ///
    /// 对齐原版 `pyrowave_encoder_encode_gpu_scaled`（NV12/P010 路径）。
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gpu_scaled_planar(
        &mut self,
        inputs: &[&ExternalPlaneView; 3],
        scale_info: &ScaledEncodeInfo,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
        target_words: u32,
        sequence: u8,
    ) -> Result<GpuEncoded<'_>> {
        let ctx_idx = self.active_context;
        self.ensure_context_idle(ctx_idx)?;
        self.ensure_scaler()?;
        {
            let scaler = self.scaler.as_ref().expect("scaler initialized");
            for c in 0..3 {
                let fl = self.components[c].first_level;
                self.ws.bind_dwt_set(
                    self.contexts[ctx_idx].dwt_ext_sets[c],
                    self.ws.ctx.mirror_sampler(),
                    scaler.views[c].view,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    self.pyramid.layer_views[c][fl].view,
                );
            }
        }
        self.apply_quant_profile_for_budget(target_words)?;
        self.record_compute_external(
            ctx_idx,
            acquire,
            release,
            Some(ScaleJob::Planar {
                inputs,
                info: *scale_info,
            }),
        )?;
        self.submit_external_compute(ctx_idx, acquire, release, target_words, sequence)?;
        self.complete_encode(ctx_idx)
    }

    /// 等待指定帧上下文完成编码并返回本帧码流与元数据视图。
    ///
    /// 若实际码流长度超出提交时按 `target_words * 4` 预拷贝的字节数（例如码率小幅过冲），
    /// 会同步发起一次 `bitstream -> bitstream_staging` 补拷，确保返回切片完整。
    pub fn complete_encode(&mut self, ctx_idx: usize) -> Result<GpuEncoded<'_>> {
        if ctx_idx >= FRAME_CONTEXTS {
            return Err(Error::InvalidConfig(format!(
                "frame context {ctx_idx} >= {FRAME_CONTEXTS}"
            )));
        }
        if self.contexts[ctx_idx].in_flight {
            let fence = self.contexts[ctx_idx].fence;
            self.ws.ctx.wait_and_reset_fence(fence)?;
            self.contexts[ctx_idx].in_flight = false;
            self.read_context_timestamps(ctx_idx);
        }

        let counter = self.contexts[ctx_idx].counter_staging.cast_slice::<u32>();
        let words = counter[0] as usize;
        let overflow = counter[1];
        let used_bytes = words * 4;
        if overflow != 0 || used_bytes > self.bitstream_capacity {
            return Err(Error::Gpu(
                "GPU bitstream buffer overflow; increase capacity or lower target".into(),
            ));
        }
        // 正常情况下 RDO 会把码流压到 `target_words` 以内，预拷已覆盖全部有效字节；
        // 仅当实际码流超出 `last_copy_bytes` 时走一次性补拷兜底。
        let copied = self.contexts[ctx_idx].last_copy_bytes;
        if used_bytes as u64 > copied {
            let src = self.contexts[ctx_idx].bitstream.buffer;
            let dst = self.contexts[ctx_idx].bitstream_staging.buffer;
            self.ws.copy_once(src, dst, used_bytes as u64)?;
        }

        let bitstream = self.contexts[ctx_idx].bitstream_staging.cast_slice::<u8>();
        let meta = self.contexts[ctx_idx]
            .meta_staging
            .cast_slice::<GpuBlockMeta>();
        Ok(GpuEncoded {
            bitstream: &bitstream[..used_bytes],
            meta: &meta[..self.block_count],
            used_bytes,
        })
    }

    /// 校验帧上下文索引并在该槽位仍有在途 GPU 工作时阻塞等待其 fence 完成并回收时间戳。
    fn ensure_context_idle(&mut self, ctx_idx: usize) -> Result<()> {
        if ctx_idx >= FRAME_CONTEXTS {
            return Err(Error::InvalidConfig(format!(
                "frame context {ctx_idx} >= {FRAME_CONTEXTS}"
            )));
        }
        if self.contexts[ctx_idx].in_flight {
            let fence = self.contexts[ctx_idx].fence;
            self.ws.ctx.wait_and_reset_fence(fence)?;
            self.contexts[ctx_idx].in_flight = false;
            self.read_context_timestamps(ctx_idx);
        }
        Ok(())
    }

    /// 懒初始化前置 GPU Scaler（仅首次调用 `encode_gpu_scaled*` 时分配缩放管线与中间纹理）。
    fn ensure_scaler(&mut self) -> Result<()> {
        if self.scaler.is_none() {
            self.scaler = Some(GpuScaler::new(self.ws.ctx.clone(), &self.geometry)?);
        }
        Ok(())
    }

    /// 录制 3-plane 源平面（Y/Cb/Cr）从 host-visible staging 到设备本地 2D 图像的上传命令缓冲。
    fn record_upload_planar(&self, ctx_idx: usize) -> Result<()> {
        let fctx = &self.contexts[ctx_idx];
        let uploads: [(vk::Buffer, vk::Image, u32, u32); 3] = std::array::from_fn(|c| {
            (
                fctx.input_staging[c].buffer,
                fctx.input_images[c].image,
                self.components[c].width as u32,
                self.components[c].height as u32,
            )
        });
        self.record_image_uploads(fctx.upload_cmd, &uploads)
    }

    /// 录制 4:2:0 NV12 两路源平面（`R8_UNORM` Y + `R8G8_UNORM` 交错 UV）的上传命令缓冲。
    fn record_upload_nv12(&self, ctx_idx: usize) -> Result<()> {
        let fctx = &self.contexts[ctx_idx];
        let uv_stg = fctx.uv_staging.as_ref().expect("nv12 uv staging");
        let uv_img = fctx.uv_image.as_ref().expect("nv12 uv image");
        let uploads = [
            (
                fctx.input_staging[0].buffer,
                fctx.input_images[0].image,
                self.components[0].width as u32,
                self.components[0].height as u32,
            ),
            (
                uv_stg.buffer,
                uv_img.image,
                self.components[1].width as u32,
                self.components[1].height as u32,
            ),
        ];
        self.record_image_uploads(fctx.upload_cmd, &uploads)
    }

    /// 通用图像上传录制：布局转 `TRANSFER_DST_OPTIMAL` → `vkCmdCopyBufferToImage` → 转 `SHADER_READ_ONLY_OPTIMAL`。
    fn record_image_uploads(
        &self,
        cmd: vk::CommandBuffer,
        uploads: &[(vk::Buffer, vk::Image, u32, u32)],
    ) -> Result<()> {
        let device = self.ws.ctx.device();
        let dedicated_transfer = self.ws.ctx.has_dedicated_transfer_queue();
        // SAFETY: 调用方已通过 `ensure_context_idle` 确认 `cmd` 无在途执行；
        // `uploads` 中所有 staging 缓冲与目标图像均由当前上下文长期持有且尺寸匹配。
        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("vkResetCommandBuffer(upload): {e:?}")))?;
            device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer(upload): {e:?}")))?;

            // 上传前屏障：`UNDEFINED -> TRANSFER_DST_OPTIMAL`，允许驱动丢弃旧帧像素并建立
            // `TOP_OF_PIPE -> TRANSFER(TRANSFER_WRITE)` 的执行/写入依赖。
            let to_dst: Vec<vk::ImageMemoryBarrier> = uploads
                .iter()
                .map(|&(_, img, _, _)| {
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(img)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                })
                .collect();
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );

            for &(buf, img, w, h) in uploads {
                let region = [vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    })];
                device.cmd_copy_buffer_to_image(
                    cmd,
                    buf,
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
            }

            // 上传后屏障：`TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL`。
            // - 独立 AsyncTransfer 队列不支持 `COMPUTE_SHADER` 阶段，目标阶段设为 `BOTTOM_OF_PIPE`，
            //   由于图像以 `CONCURRENT` 共享模式创建，通过 `upload_done_sem` 跨队列信号量即可向首级 DWT 暴露写入；
            // - 无独立传输队列时直接在同队列建立 `TRANSFER(TRANSFER_WRITE) -> COMPUTE_SHADER(SHADER_READ)` 依赖。
            let (dst_stage, dst_access) = if dedicated_transfer {
                (vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::AccessFlags::empty())
            } else {
                (
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ,
                )
            };
            let to_readonly: Vec<vk::ImageMemoryBarrier> = uploads
                .iter()
                .map(|&(_, img, _, _)| {
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(img)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(dst_access)
                })
                .collect();
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_readonly,
            );
            device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer(upload): {e:?}")))?;
        }
        Ok(())
    }

    /// 缓存式录制静态 Compute 命令缓冲（`Planar`/`Nv12` 路径仅在首次或模式/TDC 跟踪切换时重录）。
    fn record_compute_static(&mut self, ctx_idx: usize, mode: InputMode) -> Result<()> {
        let track_ref = self.next_tdc.track_ref;
        if self.contexts[ctx_idx].recorded_mode == Some((mode, track_ref)) {
            return Ok(());
        }
        self.record_compute_inner(ctx_idx, mode, None, None, None)?;
        self.contexts[ctx_idx].recorded_mode = Some((mode, track_ref));
        Ok(())
    }

    /// 为外部 GPU 纹理 / 前置 Scaler 路径每帧重录 Compute 命令缓冲（并失效静态录制缓存）。
    fn record_compute_external(
        &mut self,
        ctx_idx: usize,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
        scale_job: Option<ScaleJob<'_>>,
    ) -> Result<()> {
        self.contexts[ctx_idx].recorded_mode = None;
        self.record_compute_inner(ctx_idx, InputMode::External, acquire, release, scale_job)
    }

    /// 录制主 Compute 编码命令缓冲：跨帧屏障 → 可选外部 acquire / Scaler → 异步清零与参数上传 →
    /// DWT → Quant → RDO → Pack → 可选外部 release → `meta`/`counter` 回读与宿主可见屏障。
    fn record_compute_inner(
        &mut self,
        ctx_idx: usize,
        mode: InputMode,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
        scale_job: Option<ScaleJob<'_>>,
    ) -> Result<()> {
        let device = self.ws.ctx.device();
        let queue_family = self.ws.ctx.queue_family();
        let cmd = self.contexts[ctx_idx].compute_cmd;
        let query_pool = self.contexts[ctx_idx].query_pool;
        let counter_buf = self.contexts[ctx_idx].counter.buffer;
        let pack_params_upload = self.contexts[ctx_idx].pack_params_upload.buffer;
        let pack_params = self.contexts[ctx_idx].pack_params.buffer;
        let rdo_params_upload = self.contexts[ctx_idx].rdo_params_upload.buffer;
        let rdo_params = self.contexts[ctx_idx].rdo_params.buffer;
        let tdc_params_upload = self.contexts[ctx_idx].tdc_params_upload.buffer;
        let tdc_params = self.contexts[ctx_idx].tdc_params.buffer;
        let track_ref = self.next_tdc.track_ref;
        let meta_buf = self.contexts[ctx_idx].meta.buffer;
        let meta_staging = self.contexts[ctx_idx].meta_staging.buffer;
        let counter_staging = self.contexts[ctx_idx].counter_staging.buffer;
        let dwt_sets = match mode {
            InputMode::Planar => self.contexts[ctx_idx].dwt_planar_sets,
            InputMode::Nv12 => self.contexts[ctx_idx]
                .dwt_nv12_sets
                .expect("nv12 dwt sets"),
            InputMode::External => self.contexts[ctx_idx].dwt_ext_sets,
        };
        let rdo_set = self.contexts[ctx_idx].rdo_set;
        let pack_set = self.contexts[ctx_idx].pack_set;
        let quant_sets = self.contexts[ctx_idx].quant_sets.clone();
        let update_ref_sets = self.contexts[ctx_idx].update_ref_sets.clone();
        let perf_pool = self.ws.perf_pool();

        // SAFETY: 调用方已确保当前帧上下文处于空闲状态（`cmd` 无在途提交）；
        // 所有引用的管线、描述符集、共享/上下文缓冲及外部图像视图（由调用方保障存活）均有效。
        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("vkResetCommandBuffer(compute): {e:?}")))?;
            device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer(compute): {e:?}")))?;

            if let Some(qp) = query_pool {
                device.cmd_reset_query_pool(cmd, qp, 0, 8);
            }

            // 帧首跨上下文保护屏障（`COMPUTE_SHADER(SHADER_READ | SHADER_WRITE)` →
            // `TRANSFER(TRANSFER_WRITE) | COMPUTE_SHADER(SHADER_WRITE)`）：
            // 1) 防止本帧的缓冲清零/参数拷贝与上一帧未排空的 Pack/RDO/Quant 读操作发生 WAR 冒险；
            // 2) 通过 `pyramid.discard_barriers()` 将金字塔以 `UNDEFINED → GENERAL` 复写，
            //    确保上一帧 Quant 读完旧金字塔且允许驱动丢弃旧帧压缩 AUX 状态（对齐原版）。
            let prev_frame_guard = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                );
            let (pyramid_barrier_count, pyramid_barriers) = self.pyramid.discard_barriers();
            let (ref_barrier_count, ref_barriers) = self.ref_pyramid.preserve_barriers();
            let mut img_barriers = [vk::ImageMemoryBarrier::default(); 4];
            let mut img_barrier_count = 0usize;
            for b in &pyramid_barriers[..pyramid_barrier_count] {
                img_barriers[img_barrier_count] = *b;
                img_barrier_count += 1;
            }
            if track_ref {
                for b in &ref_barriers[..ref_barrier_count] {
                    img_barriers[img_barrier_count] = *b;
                    img_barrier_count += 1;
                }
            }
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[prev_frame_guard],
                &[],
                &img_barriers[..img_barrier_count],
            );

            // 外部图像队列族所有权获取屏障：与外部生产队列侧的释放屏障配对，
            // 将图像所有权切入当前 Compute 队列并对 `COMPUTE_SHADER(SHADER_READ)` 可见。
            if let Some(acq) = acquire {
                if !acq.images.is_empty() {
                    let barriers: Vec<vk::ImageMemoryBarrier> = acq
                        .images
                        .iter()
                        .map(|r| {
                            let dst_qf = if r.queue_family_index != vk::QUEUE_FAMILY_IGNORED {
                                queue_family
                            } else {
                                vk::QUEUE_FAMILY_IGNORED
                            };
                            vk::ImageMemoryBarrier::default()
                                .old_layout(r.layout)
                                .new_layout(r.layout)
                                .src_queue_family_index(r.queue_family_index)
                                .dst_queue_family_index(dst_qf)
                                .image(r.image)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    base_mip_level: 0,
                                    level_count: 1,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .src_access_mask(vk::AccessFlags::empty())
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        })
                        .collect();
                    device.cmd_pipeline_barrier(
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

            // 若有前置 GPU Scaler，先执行缩放/色彩空间转换写入内部 R8_UNORM 平面。
            if let Some(job) = scale_job {
                let scaler = self.scaler.as_mut().expect("scaler ready");
                match job {
                    ScaleJob::Rgb { input, info } => {
                        scaler.record_rgb_to_ycbcr(cmd, input, &info)?;
                    }
                    ScaleJob::Planar { inputs, info } => {
                        scaler.record_planar_rescale(cmd, inputs, &info)?;
                    }
                }
            }

            // 清零共享中间缓冲 + 拷贝动态参数（`pack_params`/`rdo_params`）：
            // 此处故意不插屏障，让 `TRANSFER` 清零/拷贝与随后发射的 5 级 DWT 并行重叠执行；
            // Quant 首条 op 前的 `wait_transfer_before` 屏障会统一把这些 `TRANSFER_WRITE` 同步给 Quant/RDO/Pack。
            for fill in &self.shared_fills {
                device.cmd_fill_buffer(cmd, fill.buffer, 0, fill.size, fill.value);
            }
            device.cmd_fill_buffer(cmd, counter_buf, 0, 8, 0);
            device.cmd_copy_buffer(
                cmd,
                pack_params_upload,
                pack_params,
                &[vk::BufferCopy::default().size(32)],
            );
            device.cmd_copy_buffer(
                cmd,
                rdo_params_upload,
                rdo_params,
                &[vk::BufferCopy::default().size(16)],
            );
            device.cmd_copy_buffer(
                cmd,
                tdc_params_upload,
                tdc_params,
                &[vk::BufferCopy::default().size(16)],
            );

            // 起点时间戳：只计量纯 GPU 计算阶段（DWT → Quant → RDO → Pack）。
            if let Some(qp) = query_pool {
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 0);
            }

            let mut bound_kind: Option<PipelineKind> = None;
            for op in &self.static_ops {
                if !track_ref && matches!(op.slot, OpSlot::UpdateRef(_)) {
                    continue;
                }
                if op.barrier_before {
                    if op.wait_transfer_before {
                        // Quant 首条 op 前的汇合屏障：同时等待
                        // - 末级 DWT 写入小波金字塔（`COMPUTE_SHADER / SHADER_WRITE`），以及
                        // - 帧首重叠发射的 5 个共享缓冲清零、`counter` 清零和参数拷贝（`TRANSFER / TRANSFER_WRITE`），
                        // 确保 Quant/RDO/Pack 对这些资源的读写均具备完整可见性。
                        let barrier = vk::MemoryBarrier::default()
                            .src_access_mask(
                                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                            )
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            );
                        device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER
                                | vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[barrier],
                            &[],
                            &[],
                        );
                    } else {
                        // 常规计算阶段间 RAW/WAW 屏障（`COMPUTE_SHADER(SHADER_WRITE)` →
                        // `COMPUTE_SHADER(SHADER_READ | SHADER_WRITE)`）：
                        // 覆盖 DWT 级间 LL 传递、Quant → RdoAnalyze、RdoAnalyze → RdoFinalize、
                        // RdoFinalize → RdoResolve 以及 RdoResolve → Pack 的数据依赖。
                        let barrier = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            );
                        device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[barrier],
                            &[],
                            &[],
                        );
                    }
                }

                if op.perf {
                    if let Some(pool) = perf_pool {
                        device.cmd_reset_query_pool(cmd, pool, 0, 1);
                        device.cmd_begin_query(cmd, pool, 0, vk::QueryControlFlags::empty());
                    }
                }

                let set = match op.slot {
                    OpSlot::Shared => op.shared_set,
                    OpSlot::FirstLevelDwt(c) => dwt_sets[c],
                    OpSlot::Quant(band_idx) => quant_sets[band_idx],
                    OpSlot::Rdo => rdo_set,
                    OpSlot::Pack => pack_set,
                    OpSlot::UpdateRef(band_idx) => update_ref_sets[band_idx],
                };
                if bound_kind != Some(op.kind) {
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.ws.ctx.pipeline(op.kind),
                    );
                    bound_kind = Some(op.kind);
                }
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

                if op.perf {
                    if let Some(pool) = perf_pool {
                        // 关闭硬件性能计数器查询前强制排空当前 dispatch 的写入，避免后续阶段混入计数窗口。
                        let barrier = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_WRITE);
                        device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[barrier],
                            &[],
                            &[],
                        );
                        device.cmd_end_query(cmd, pool, 0);
                    }
                }

                if op.timestamp != 0 {
                    if let Some(qp) = query_pool {
                        device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            qp,
                            op.timestamp,
                        );
                    }
                }
            }

            if let Some(qp) = query_pool {
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 5);
            }

            // 外部图像队列族所有权释放屏障：确保首级 DWT / Scaler 的 `SHADER_READ` 全部完成后
            // 将外部图像所有权交还给调用方队列族。
            if let Some(rel) = release {
                if !rel.images.is_empty() {
                    let barriers: Vec<vk::ImageMemoryBarrier> = rel
                        .images
                        .iter()
                        .map(|r| {
                            let src_qf = if r.queue_family_index != vk::QUEUE_FAMILY_IGNORED {
                                queue_family
                            } else {
                                vk::QUEUE_FAMILY_IGNORED
                            };
                            vk::ImageMemoryBarrier::default()
                                .old_layout(r.layout)
                                .new_layout(r.layout)
                                .src_queue_family_index(src_qf)
                                .dst_queue_family_index(r.queue_family_index)
                                .image(r.image)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    base_mip_level: 0,
                                    level_count: 1,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .src_access_mask(vk::AccessFlags::SHADER_READ)
                                .dst_access_mask(vk::AccessFlags::empty())
                        })
                        .collect();
                    device.cmd_pipeline_barrier(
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

            // Pack 输出回读屏障 1（`COMPUTE_SHADER(SHADER_WRITE) -> TRANSFER(TRANSFER_READ)`）：
            // 等待 `pack.comp` 写完本上下文的 `meta` 与 `counter` 后再拷入 host-visible staging。
            let to_transfer = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[to_transfer],
                &[],
                &[],
            );
            let meta_bytes =
                self.block_count as u64 * std::mem::size_of::<GpuBlockMeta>() as u64;
            device.cmd_copy_buffer(
                cmd,
                meta_buf,
                meta_staging,
                &[vk::BufferCopy::default().size(meta_bytes)],
            );
            device.cmd_copy_buffer(
                cmd,
                counter_buf,
                counter_staging,
                &[vk::BufferCopy::default().size(8)],
            );
            // Pack 输出回读屏障 2（`TRANSFER(TRANSFER_WRITE) -> HOST(HOST_READ)`）：
            // 使 `meta_staging` 与 `counter_staging` 的 DMA 写入在 fence 触发后对 CPU 映射读可见。
            let to_host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[to_host],
                &[],
                &[],
            );

            device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer(compute): {e:?}")))?;
        }
        Ok(())
    }

    /// 单独录制变长码流回读命令缓冲（`bitstream -> bitstream_staging`，长度为 `copy_bytes`）。
    ///
    /// 将变长拷贝拆到独立的 `copy_cmd` 中，可使主计算 `compute_cmd` 保持静态录制无需因每帧码率变化而重录。
    fn record_bitstream_copy(&self, ctx_idx: usize, copy_bytes: u64) -> Result<()> {
        let fctx = &self.contexts[ctx_idx];
        let cmd = fctx.copy_cmd;
        let device = self.ws.ctx.device();
        // SAFETY: 当前帧上下文处于空闲状态（`copy_cmd` 未在途执行），且 `copy_bytes <= bitstream_capacity`。
        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("vkResetCommandBuffer(copy): {e:?}")))?;
            device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer(copy): {e:?}")))?;
            // 等待前一条 `compute_cmd` 中 `pack.comp` 对 `bitstream` 的 `SHADER_WRITE` 完成再执行 `TRANSFER_READ`。
            let to_transfer = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[to_transfer],
                &[],
                &[],
            );
            device.cmd_copy_buffer(
                cmd,
                fctx.bitstream.buffer,
                fctx.bitstream_staging.buffer,
                &[vk::BufferCopy::default().size(copy_bytes)],
            );
            // 确保 `bitstream_staging` 的写入在 fence 完成后对 CPU `HOST_READ` 可见。
            let to_host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[to_host],
                &[],
                &[],
            );
            device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer(copy): {e:?}")))?;
        }
        Ok(())
    }

    /// 提交 CPU 上传路径的整帧编码任务：更新本帧动态参数并按硬件能力走双队列异步或单队列回退。
    fn submit_cpu_upload_and_compute(
        &mut self,
        ctx_idx: usize,
        mode: InputMode,
        target_words: u32,
        sequence: u8,
    ) -> Result<()> {
        self.apply_quant_profile_for_budget(target_words)?;
        self.record_compute_static(ctx_idx, mode)?;
        let copy_bytes = (target_words as u64 * 4).min(self.bitstream_capacity as u64);
        self.prepare_frame_params(ctx_idx, target_words, sequence, copy_bytes);
        if copy_bytes > 0 {
            self.record_bitstream_copy(ctx_idx, copy_bytes)?;
        }
        self.ws.reset_perf_pool_pub();

        let fctx = &self.contexts[ctx_idx];
        if self.ws.ctx.has_dedicated_transfer_queue() {
            // 1) 在专用 AsyncTransfer 队列提交图像上传并触发 upload_done_sem。
            let upload_sync = SubmitSync {
                signal_semaphores: &[fctx.upload_done_sem],
                ..Default::default()
            };
            self.ws.ctx.submit_transfer_async(
                &[fctx.upload_cmd],
                &upload_sync,
                vk::Fence::null(),
            )?;

            // 2) 在主 Compute 队列等待 upload_done_sem 后执行 DWT→Quant→RDO→Pack→回读。
            let compute_sync = SubmitSync {
                wait_semaphores: &[fctx.upload_done_sem],
                wait_stages: &[vk::PipelineStageFlags::COMPUTE_SHADER],
                ..Default::default()
            };
            let compute_res = if copy_bytes > 0 {
                self.ws.ctx.submit_compute_async(
                    &[fctx.compute_cmd, fctx.copy_cmd],
                    &compute_sync,
                    fctx.fence,
                )
            } else {
                self.ws.ctx.submit_compute_async(
                    &[fctx.compute_cmd],
                    &compute_sync,
                    fctx.fence,
                )
            };
            if let Err(e) = compute_res {
                self.needs_device_wait = true;
                return Err(e);
            }
        } else if copy_bytes > 0 {
            self.ws.ctx.submit_compute_async(
                &[fctx.upload_cmd, fctx.compute_cmd, fctx.copy_cmd],
                &SubmitSync::default(),
                fctx.fence,
            )?;
        } else {
            self.ws.ctx.submit_compute_async(
                &[fctx.upload_cmd, fctx.compute_cmd],
                &SubmitSync::default(),
                fctx.fence,
            )?;
        }
        self.contexts[ctx_idx].in_flight = true;
        Ok(())
    }

    /// 提交外部 GPU 纹理零拷贝 / 前置 Scaler 路径的编码任务（附带外部 binary/timeline 信号量等待与触发）。
    fn submit_external_compute(
        &mut self,
        ctx_idx: usize,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
        target_words: u32,
        sequence: u8,
    ) -> Result<()> {
        let copy_bytes = (target_words as u64 * 4).min(self.bitstream_capacity as u64);
        self.prepare_frame_params(ctx_idx, target_words, sequence, copy_bytes);
        if copy_bytes > 0 {
            self.record_bitstream_copy(ctx_idx, copy_bytes)?;
        }
        self.ws.reset_perf_pool_pub();

        let wait_sems: Vec<vk::Semaphore> = acquire
            .and_then(|a| a.sync)
            .filter(|s| s.semaphore != vk::Semaphore::null())
            .map(|s| s.semaphore)
            .into_iter()
            .collect();
        let wait_stages: Vec<vk::PipelineStageFlags> =
            vec![vk::PipelineStageFlags::COMPUTE_SHADER; wait_sems.len()];
        let wait_vals: Vec<u64> = acquire
            .and_then(|a| a.sync)
            .filter(|s| s.semaphore != vk::Semaphore::null())
            .map(|s| s.value)
            .into_iter()
            .collect();

        let sig_sems: Vec<vk::Semaphore> = release
            .and_then(|r| r.sync)
            .filter(|s| s.semaphore != vk::Semaphore::null())
            .map(|s| s.semaphore)
            .into_iter()
            .collect();
        let sig_vals: Vec<u64> = release
            .and_then(|r| r.sync)
            .filter(|s| s.semaphore != vk::Semaphore::null())
            .map(|s| s.value)
            .into_iter()
            .collect();

        let sync = SubmitSync {
            wait_semaphores: &wait_sems,
            wait_stages: &wait_stages,
            wait_values: &wait_vals,
            signal_semaphores: &sig_sems,
            signal_values: &sig_vals,
        };
        let fctx = &self.contexts[ctx_idx];
        if copy_bytes > 0 {
            self.ws.ctx.submit_compute_async(
                &[fctx.compute_cmd, fctx.copy_cmd],
                &sync,
                fctx.fence,
            )?;
        } else {
            self.ws
                .ctx
                .submit_compute_async(&[fctx.compute_cmd], &sync, fctx.fence)?;
        }
        self.contexts[ctx_idx].in_flight = true;
        Ok(())
    }

    /// 在本帧上下文 fence 完成后读取 6 个阶段时间戳（0=起点、1=DWT、2=Quant、3=RDO、4=Pack、5=终点）并刷新耗时统计。
    fn read_context_timestamps(&mut self, ctx_idx: usize) {
        if let Some(qp) = self.contexts[ctx_idx].query_pool {
            let mut data = [0u64; 6];
            for (index, slot) in data.iter_mut().enumerate() {
                let mut one = [0u64; 1];
                // SAFETY: 仅在对应上下文的 fence 已等待完成后调用，且 `index < 6 <= 8`（查询池容量为 8）。
                let res = unsafe {
                    self.ws.ctx.device().get_query_pool_results(
                        qp,
                        index as u32,
                        &mut one,
                        vk::QueryResultFlags::TYPE_64,
                    )
                };
                if res.is_ok() {
                    *slot = one[0];
                }
            }
            if data[0] != 0 && data[5] != 0 {
                self.contexts[ctx_idx].last_timestamps[..6].copy_from_slice(&data);
                let ticks = data[5].saturating_sub(data[0]);
                let us = ticks as f64 * self.ws.ctx.info.timestamp_period as f64 / 1000.0;
                self.contexts[ctx_idx].last_gpu_time_us = us;
                self.last_timestamps[..6].copy_from_slice(&data);
                self.last_gpu_time_us = us;
            }
        }
        self.ws.read_perf_pub();
    }

    /// 最近完成一帧的 GPU 执行时间（微秒）；时间戳不可用时为 0。
    pub fn gpu_time_us(&self) -> f64 {
        self.last_gpu_time_us
    }

    /// Vulkan 设备名。
    pub fn device_name(&self) -> &str {
        &self.ws.ctx.info.device_name
    }

    /// 实际生效的小波精度档位。
    pub fn precision(&self) -> Precision {
        self.pyramid.precision
    }

    /// 供诊断：静态 dispatch 数量。
    pub fn dispatch_count(&self) -> usize {
        self.static_ops.len()
    }

    /// 阶段耗时（微秒）：DWT / 量化 / RDO / 打包 / 收尾。
    pub fn stage_timings_us(&self) -> [f64; 5] {
        let period = self.ws.ctx.info.timestamp_period as f64 / 1000.0;
        let t = &self.last_timestamps;
        if t[0] == 0 || t[5] == 0 {
            return [0.0; 5];
        }
        let mut out = [0.0; 5];
        let mut prev = t[0];
        let mut slot = 0usize;
        for value in t.iter().take(6).skip(1) {
            if *value != 0 && slot < out.len() {
                out[slot] = value.saturating_sub(prev) as f64 * period;
                slot += 1;
                prev = *value;
            }
        }
        out
    }

    /// 调试/校验：把某个分量的完整小波金字塔按旧线性布局回读到 CPU。
    pub fn debug_read_pyramid(&mut self, component: usize) -> Result<Vec<f32>> {
        self.pyramid
            .debug_read_component(&self.ws, &self.components[component])
    }

    /// 调试/校验：把融合后的量化槽位缓冲回读并组装成 `GpuQuantBlock`。
    pub fn debug_read_blocks(&mut self) -> Result<Vec<GpuQuantBlock>> {
        let count = self.block_count * 16;
        let meta_size = count as u64 * std::mem::size_of::<GpuSlotMeta>() as u64;
        let stats_size = count as u64 * std::mem::size_of::<GpuSlotStats>() as u64;
        let meta_staging = GpuBuffer::new(
            self.ws.ctx.clone(),
            meta_size,
            vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?;
        let stats_staging = GpuBuffer::new(
            self.ws.ctx.clone(),
            stats_size,
            vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?;
        self.ws
            .copy_once(self.slot_meta.buffer, meta_staging.buffer, meta_size)?;
        self.ws
            .copy_once(self.slot_stats.buffer, stats_staging.buffer, stats_size)?;
        let metas = &meta_staging.cast_slice::<GpuSlotMeta>()[..count];
        let stats = &stats_staging.cast_slice::<GpuSlotStats>()[..count];
        Ok((0..count)
            .map(|i| {
                let w = &stats[i].words;
                let np = w[0] >> 16;
                let mut cost = [0u32; 16];
                let mut dist = [0.0f32; 16];
                if np != 0 {
                    let discard = if np <= 15 {
                        f16_to_f32((w[np as usize] >> 16) as u16)
                    } else {
                        0.0
                    };
                    for q in 0..16usize {
                        if (q as u32) < np {
                            cost[q] = w[q] & 0xffff;
                            if q > 0 {
                                dist[q] = f16_to_f32((w[q] >> 16) as u16);
                            }
                        } else {
                            dist[q] = discard;
                        }
                    }
                }
                GpuQuantBlock {
                    code_word: metas[i].code_word,
                    num_planes: np,
                    signs_lo: 0,
                    signs_hi: 0,
                    cost,
                    dist,
                }
            })
            .collect())
    }
}

/// 将非负 IEEE-754 binary16 位模式解码为 `f32`（`debug_read_blocks` 回读用）。
fn f16_to_f32(h: u16) -> f32 {
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        (mant as f32) * (1.0f32 / 16_777_216.0f32)
    } else if exp == 31 {
        f32::INFINITY
    } else {
        f32::from_bits((((exp - 15 + 127) as u32) << 23) | (mant << 13))
    }
}

/// 前置 GPU Scaler 任务描述（在 `record_compute_inner` 首级 DWT 之前录制执行）。
enum ScaleJob<'a> {
    /// 单平面 RGB(A)/BGRA 外部纹理缩放与 RGB → YCbCr 转换。
    Rgb {
        /// 外部 RGB 源图像视图。
        input: &'a ExternalPlaneView,
        /// 裁剪区域、缩放目标及色彩矩阵参数。
        info: ScaledEncodeInfo,
    },
    /// 三平面 Y/Cb/Cr 外部纹理（如 NV12/P010 拆分视图）重采样缩放。
    Planar {
        /// 外部 Y/Cb/Cr 源图像视图数组。
        inputs: &'a [&'a ExternalPlaneView; 3],
        /// 裁剪区域与缩放参数。
        info: ScaledEncodeInfo,
    },
}

/// 把带行跨距（`stride >= row_bytes`）的字节切片去行填充后紧凑写入 host-visible staging 缓冲。
fn write_strided(dst: &mut GpuBuffer, src: &[u8], row_bytes: usize, height: usize, stride: usize) {
    if stride == row_bytes {
        dst.write(0, &src[..row_bytes * height]);
    } else {
        let out = dst.as_mut_bytes();
        for row in 0..height {
            let s = row * stride;
            let d = row * row_bytes;
            out[d..d + row_bytes].copy_from_slice(&src[s..s + row_bytes]);
        }
        dst.flush_all();
    }
}
