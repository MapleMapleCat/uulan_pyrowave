//! GPU 解码工作区：块 payload 与偏移表整理上传 → GPU 缺块清零/反量化（`dequant.comp`）→
//! 5 级 2D Tiled Image 并发逆 DWT（`idwt.comp`，末级融合反 DC 平移与裁剪）→
//! 异步 `AsyncTransfer` 回读 / 外部 GPU 零拷贝输出。
//!
//! ## 整体解码管线阶段
//! 1. **块 payload 与偏移表整理上传**：
//!    - 离散分包路径（[`GpuDecoder::decode_async`] / [`GpuDecoder::decode_into`] /
//!      [`GpuDecoder::decode`] / [`GpuDecoder::decode_gpu`]）将 `&[Option<Vec<u8>>]` 按 4 字节对齐
//!      紧凑拼装入 `payload_staging`，缺失块（`None`）在 `offsets_staging` 中写入哨兵值 `u32::MAX`，
//!      并在末尾追加 16 B 零填充（防止 shader 64-bit 符号位预取越界）以及在 `offsets[block_count]`
//!      写入总字节长度；
//!    - 预打包路径（[`GpuDecoder::decode_packed_async`] / [`GpuDecoder::decode_packed_into`] /
//!      [`GpuDecoder::decode_packed_gpu`]）跳过逐块遍历，直接整段拷贝连续 payload 与偏移表；
//!    - 随后通过 `upload_cmd` 执行 `vkCmdCopyBuffer` 拷入设备本地 `payload_device` / `offsets_device`，
//!      并插 `TRANSFER → COMPUTE_SHADER` 屏障向 Dequant 暴露写入。
//! 2. **缺块清零与 GPU 反量化（`dequant.comp`）**：
//!    - 31 个子带按 level 0→4 倒序（大子带优先）并发派发，每 128 线程 WG 处理一个 32×32 块；
//!    - shader 入口统一校验 `offsets[block_index]`：遇到 `u32::MAX`（丢包缺块）或越界/损坏包头时，
//!      全工作组无屏障直接将该块对应金字塔区域清零，实现抗丢包兜底；有效块则解包控制字、
//!      32-bit 批量读位平面并施加无分支符号位后写入 2D Tiled 小波金字塔。
//! 3. **5 级逆 CDF 9/7 DWT 与融合裁剪（`idwt.comp`）**：
//!    - 按 `level = 4 → 0` 逐级自粗向细合成，同级内三分量并发执行，仅在每级首个分量前插
//!      `COMPUTE_SHADER` 屏障保障级间 RAW 依赖；
//!    - 硬件 `MIRRORED_REPEAT` 采样器自动处理边界对称延拓；各分量末级（`IdwtFinal`）通过
//!      specialization constant `DCShift` 融合 `+0.5` 与 `clamp(0, 1)`，直接 `imageStore` 写向真实
//!      显示尺寸的目标纹理，对齐补边超出纹理尺寸的像素由 Vulkan 规范静默裁剪丢弃，无需额外裁剪 pass。
//! 4. **宿主回读或外部纹理零拷贝输出**：
//!    - 宿主路径由 Compute 队列将 `out_images` 从 `GENERAL` 转至 `TRANSFER_SRC_OPTIMAL`，通过信号量
//!      `compute_done_sem` 交接给专用 `AsyncTransfer` 队列（无独立传输队列时回退主队列）执行预录制的
//!      `readback_cmd` 拷入紧凑平铺的 `out_staging`；调用方经 [`GpuDecoder::decode_complete_into`]
//!      等待 fence 后零堆分配直接拷入预分配平面切片；
//!    - 外部 GPU 零拷贝路径（[`GpuDecoder::decode_gpu`] / [`GpuDecoder::decode_packed_gpu`]）让末级
//!      `IdwtFinal` 直接写入调用方 `ExternalPlaneView`，支持可选的 `acquire`/`release` 队列所有权
//!      迁移与 binary/timeline 信号量同步。
//!
//! ## 双帧上下文（`FRAME_CONTEXTS = 2`）工作区复用
//! - **上下文私有资源**（槽位 `0`/`1` 隔离）：`payload_staging`/`payload_device`、
//!   `offsets_staging`/`offsets_device`、3 张 `CONCURRENT` 输出图像 `out_images`、拼接下载缓冲
//!   `out_staging`、Dequant/末级 iDWT 描述符集、命令缓冲、`compute_done_sem` 与 `fence`。
//!   当帧 `N` 在 `AsyncTransfer` 队列回读 `out_images` 时，帧 `N+1` 可同时在 Compute 队列执行
//!   上传/Dequant/iDWT；
//! - **共享小波金字塔（`pyramid`）**：仅在主 Compute 队列上按提交顺序复用，每帧首部以
//!   `UNDEFINED → GENERAL` 丢弃屏障隔离上一帧 iDWT 读取与本帧 Dequant 写入的 WAR 冒险。

use std::sync::Arc;

use ash::vk;

use super::buffer::GpuBuffer;
use super::command::Workspace;
use super::context::{GpuContext, PipelineKind, SubmitSync};
use super::encode::FRAME_CONTEXTS;
use super::image::{GpuImage, GpuImageView, WaveletPyramid};
use super::interop::{ExternalPlaneView, GpuSyncOp};
use crate::accel::Precision;
use crate::error::{Error, Result};
use crate::format::Plane;
use crate::geometry::{ComponentGeometry, Geometry, DECOMPOSITION_LEVELS};

/// `StaticDecodeOp` 录制时如何解析当前应绑定的描述符集。
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecodeOpSlot {
    /// 绑定当前上下文第 `band_idx` 个子带的反量化描述符集（读取本上下文 `payload_device`/`offsets_device`）。
    Dequant(usize),
    /// 绑定跨上下文共享的中间层 iDWT 描述符集（从 `layer_views[c][level]` 合成到 `ll_views[c][level-1]`）。
    SharedIdwt,
    /// 绑定当前上下文指定分量（0=Y、1=Cb、2=Cr）的末级 iDWT 描述符集（内部 `out_views` 或外部 `dst_views`）。
    FinalIdwt(usize),
}

/// 外部解码输出目标模式。
#[derive(Clone, Copy, PartialEq, Eq)]
enum ExternalDecodeMode {
    /// 宿主回读路径（写入内部 `out_images[0..3]`）。
    None,
    /// 外部 3 平面 `R8_UNORM` 零拷贝路径。
    Planar,
    /// 外部 2 平面 NV12 零拷贝路径（先在内部 `out_images` / `uv_image` 合成，再用 `vkCmdCopyImage`
    /// 显存内直拷至外部 NV12 `PLANE_0` / `PLANE_1`，仅依赖 `TRANSFER_DST` 以兼容所有 GPU 驱动）。
    Nv12 {
        dst_image: vk::Image,
        y_width: u32,
        y_height: u32,
        uv_width: u32,
        uv_height: u32,
    },
    /// 外部单平面 RGBA8 (`R8G8B8A8_UNORM`, `STORAGE`) 零拷贝路径：
    /// 先由 `IdwtFinal` 写出内部 `out_images[0..3]`，再由 `ycbcr_to_rgba.comp` 一步转为 Full-Range RGBA8
    /// 写入外部共享纹理（规避 Windows 多平面 NV12 跨 API 布局缺陷，支持任意分辨率）。
    Rgba { width: u32, height: u32 },
}

/// 记录在 `GpuDecoder` 内的静态 compute dispatch 模板（覆盖全部 Dequant 与 5 级 iDWT）。
struct StaticDecodeOp {
    /// 计算管线类型（`Dequant` / `Idwt` / `IdwtFinal`）。
    kind: PipelineKind,
    /// 绑定描述符集与推送常量使用的管线布局。
    layout: vk::PipelineLayout,
    /// 共享描述符集（仅 `slot == DecodeOpSlot::SharedIdwt` 时有效）。
    shared_set: vk::DescriptorSet,
    /// 描述符集解析槽位。
    slot: DecodeOpSlot,
    /// `vkCmdDispatch` 的工作组三维网格尺寸 `[x, y, z]`。
    groups: [u32; 3],
    /// 预打包的 Push Constants 原始 32 位字缓冲（最多 48 B）。
    push_constants: [u32; 12],
    /// 实际推送的 Push Constants 字节数（Dequant 为 20 B，iDWT 为 16 B）。
    push_bytes: u32,
    /// 是否在本条 dispatch 前插入 `COMPUTE_SHADER` 内存屏障以等待前序写操作。
    barrier_before: bool,
    /// 非零时在本条 dispatch 结束后写入对应槽位的 GPU 时间戳（1=Dequant、2=iDWT）。
    timestamp: u32,
    /// 是否用硬件性能计数器查询包裹本条 dispatch（受 `UULAN_PERF_STAGE` 环境变量控制）。
    perf: bool,
}

/// 单个解码帧上下文的私有缓冲、输出纹理、描述符集与命令/同步对象。
#[allow(dead_code)]
struct DecodeContext {
    /// 宿主可见压缩码流上传 staging（大小 `payload_capacity + 16`，末尾预留 16 B 零填充）。
    payload_staging: GpuBuffer,
    /// 设备本地压缩码流 SSBO（供 `dequant.comp` binding 0 读取）。
    payload_device: GpuBuffer,
    /// 宿主可见每块偏移表 staging（`block_count + 1` 个 `u32`，缺块填 `u32::MAX`，末项存总字节数）。
    offsets_staging: GpuBuffer,
    /// 设备本地每块偏移表 SSBO（供 `dequant.comp` binding 1 读取）。
    offsets_device: GpuBuffer,
    /// 宿主可见单帧控制参数 staging（`[is_tdc_frame, 0, 0, 0]`）。
    frame_params_staging: GpuBuffer,
    /// 设备本地单帧控制参数 SSBO（供 `dequant.comp` binding 3 读取）。
    frame_params_device: GpuBuffer,
    /// 3 路设备本地 `R8_UNORM` 解码输出图像（`CONCURRENT` 跨 Compute 与 AsyncTransfer 队列）。
    out_images: [GpuImage; 3],
    /// `out_images` 对应的 2D `STORAGE` 视图（供末级 `IdwtFinal` 写入）。
    out_views: [GpuImageView; 3],
    /// 内部交错 `R8G8_UNORM` UV 中间图像（供 `decode_packed_gpu_nv12` 经 `vkCmdCopyImage` 拷入外部 NV12 `PLANE_1`）。
    uv_image: GpuImage,
    /// `uv_image` 对应的 2D `STORAGE` 视图。
    uv_view: GpuImageView,
    /// 宿主可见平铺回读 staging（按 `plane_offsets` 紧凑拼接 Y/Cb/Cr 三个平面）。
    out_staging: GpuBuffer,
    /// 本上下文专用的 31 个子带反量化描述符集。
    dequant_sets: Vec<vk::DescriptorSet>,
    /// 本上下文专用的 3 路末级 iDWT 描述符集（写入内部 `out_views`）。
    idwt_final_sets: [vk::DescriptorSet; 3],
    /// 本上下文专用的 3 路外部零拷贝末级 iDWT 描述符集（每次 `decode_*_gpu` 动态绑定外部视图）。
    idwt_ext_sets: [vk::DescriptorSet; 3],
    /// 本上下文专用的 NV12 UV 交织打包描述符集（`decode_packed_gpu_nv12` 绑定外部 NV12 `PLANE_1`）。
    nv12_uv_set: vk::DescriptorSet,
    /// 本上下文专用的 Y/Cb/Cr → RGBA8 输出描述符集（`decode_packed_gpu_rgba` 动态绑定外部 RGBA8 视图）。
    ycbcr_to_rgba_set: vk::DescriptorSet,
    /// Compute 队列命令池（承载 `upload_cmd` 与 `compute_cmd`）。
    compute_pool: vk::CommandPool,
    /// 每帧重录的压缩 payload/offsets 上传命令缓冲（`staging -> device` + `TRANSFER -> COMPUTE` 屏障）。
    upload_cmd: vk::CommandBuffer,
    /// 主计算命令缓冲（Dequant → 5 级 iDWT；宿主路径静态复用，外部零拷贝路径每帧重录）。
    compute_cmd: vk::CommandBuffer,
    /// `AsyncTransfer`（或回退主队列）命令池，承载预录制的 `readback_cmd`。
    transfer_pool: vk::CommandPool,
    /// 初始化时预录制的静态回读命令缓冲（将 3 张 `out_images` 拷入 `out_staging` 并插 `HOST_READ` 屏障）。
    readback_cmd: vk::CommandBuffer,
    /// Compute 队列写完 `out_images` 后通知 `AsyncTransfer` 队列开始回读的跨队列信号量。
    compute_done_sem: vk::Semaphore,
    /// 标识本上下文整帧解码（含异步回读，或外部零拷贝计算）完成的 CPU 等待 fence。
    fence: vk::Fence,
    /// 本上下文的 GPU 时间戳查询池（8 槽，使用 0=起点、1=Dequant、2=iDWT、5=终点）。
    query_pool: Option<vk::QueryPool>,
    /// `compute_cmd` 当前是否已缓存宿主路径的静态录制（外部路径会置为 `false` 触发下次重录）。
    static_recorded: bool,
    /// 本上下文当前是否有尚未等待完成的在途 GPU 提交。
    in_flight: bool,
}

impl DecodeContext {
    /// 销毁本帧上下文持有的原生 Vulkan 命令池、信号量、fence 与查询池。
    ///
    /// 调用方须先通过 `wait_idle()` 确保 GPU 已完全空闲，避免销毁仍在途引用的对象。
    fn destroy_vk(&self, device: &ash::Device) {
        // SAFETY: 仅在 `GpuDecoder::drop` 调用 `wait_idle()` 后执行，所有对象均无在途引用且仅销毁一次。
        unsafe {
            if let Some(pool) = self.query_pool {
                device.destroy_query_pool(pool, None);
            }
            device.destroy_fence(self.fence, None);
            device.destroy_semaphore(self.compute_done_sem, None);
            device.destroy_command_pool(self.compute_pool, None);
            device.destroy_command_pool(self.transfer_pool, None);
        }
    }
}

/// GPU 解码工作区（双帧上下文 + AsyncTransfer 回读 + 外部 GPU 零拷贝输出）。
#[allow(dead_code)]
pub struct GpuDecoder {
    /// 共享描述符池与调试辅助，与工作区缓冲共同受控释放。
    ws: Workspace,
    /// 5 级 × 12 层 2D Tiled 小波金字塔（双上下文在 Compute 队列上按提交顺序串行复用）。
    pyramid: WaveletPyramid,
    /// 双帧上下文（索引 `0` / `1`）。
    contexts: [DecodeContext; FRAME_CONTEXTS],
    /// 静态 dispatch 模板（31 个 Dequant 子带 + 5 级 iDWT）。
    static_ops: Vec<StaticDecodeOp>,
    /// Y/Cb/Cr 三个分量的真实显示分辨率与起始分解层信息。
    components: [ComponentGeometry; 3],
    /// Y/Cb/Cr 三个平面在 `out_staging` 连续缓冲中的起始字节偏移。
    plane_offsets: [usize; 3],
    /// Y/Cb/Cr 三个平面的紧凑字节大小（`width * height`）。
    plane_sizes: [usize; 3],
    /// 单帧压缩 payload 的最大可用字节容量（不含末尾 16 B 安全填充）。
    payload_capacity: usize,
    /// 全帧 32×32 编码块总数。
    block_count: usize,
    /// 最近完成一帧的纯 GPU 计算耗时（微秒，对应 `timestamps[5] - timestamps[0]`）。
    last_gpu_time_us: f64,
    /// 最近完成一帧的阶段时间戳快照（槽位 0=起点、1=Dequant、2=iDWT、5=终点）。
    last_timestamps: [u64; 8],
    /// 外部 GPU 零拷贝解码路径的双帧上下文轮转索引（0 / 1）。
    ext_ctx_next: usize,
    /// 下一帧提交是否为 TDC 帧（`false` = 全量关键帧清零缺块，`true` = TDC 帧原地保留缺块并累加残差）。
    next_is_tdc: bool,
    /// 分阶段提交中途出错时置位，指示 `Drop` 兜底调用带锁 `wait_idle()`。
    needs_device_wait: bool,
}

impl Drop for GpuDecoder {
    fn drop(&mut self) {
        // 仅等待本解码器在途帧上下文的 fence，避免在共享 `GpuContext` 上全局调用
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

impl GpuDecoder {
    /// 使用进程级共享 [`GpuContext`] 与默认精度（[`Precision::Mixed`]）创建解码工作区。
    pub fn new(geometry: &Geometry) -> Result<Self> {
        Self::with_precision(geometry, Precision::default())
    }

    /// 使用进程级共享 [`GpuContext`] 与指定精度档位创建解码工作区。
    pub fn with_precision(geometry: &Geometry, precision: Precision) -> Result<Self> {
        let ctx = GpuContext::shared()?;
        Self::with_context_and_precision(ctx, geometry, precision)
    }

    /// 使用指定的 [`GpuContext`] 与默认精度（[`Precision::Mixed`]）创建解码工作区。
    pub fn with_context(ctx: Arc<GpuContext>, geometry: &Geometry) -> Result<Self> {
        Self::with_context_and_precision(ctx, geometry, Precision::default())
    }

    /// 使用指定的 [`GpuContext`] 与精度档位创建解码工作区。
    #[allow(clippy::needless_range_loop)]
    pub fn with_context_and_precision(
        ctx: Arc<GpuContext>,
        geometry: &Geometry,
        precision: Precision,
    ) -> Result<Self> {
        let precision = ctx.effective_precision(precision);
        // 计算 `out_staging` 中三个平面的布局：起始偏移向上按 4 字节对齐，以满足纯 AsyncTransfer
        // 队列族的 `VUID-vkCmdCopyImageToBuffer-commandBuffer-07746` 约束（常规偶数分辨率零额外开销）。
        let mut plane_offsets = [0usize; 3];
        let mut plane_sizes = [0usize; 3];
        let mut plane_cursor = 0usize;

        for (component, comp) in geometry.components.iter().enumerate() {
            plane_cursor = (plane_cursor + 3) & !3;
            plane_offsets[component] = plane_cursor;
            plane_sizes[component] = comp.width * comp.height;
            plane_cursor += plane_sizes[component];
        }
        let out_bytes = plane_cursor;
        let block_count = geometry.block_count as usize;
        // 与 `GpuEncoder::bitstream_capacity` 对齐，确保码率拉高到全精度无截断时解码上传缓冲永不溢出。
        let payload_capacity = (block_count * 2560).max(1 << 20);
        // 末尾多留 16 B 零填充，避免 `dequant.comp` 在码流尾部做 32/64-bit 批量加载时越界。
        let payload_alloc = payload_capacity + 16;
        // `offsets` 长度 `block_count + 1`：前 `block_count` 项为每块字节起点（缺块填 `u32::MAX`），
        // 最后一项 `offsets[block_count]` 存放本帧 payload 总字节数供 shader 做边界校验。
        let offsets_bytes = (block_count + 1) as u64 * 4;

        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let pyramid = WaveletPyramid::new(ctx.clone(), geometry, precision)?;

        let mut shared_idwt_count = 0u32;
        for level in (0..DECOMPOSITION_LEVELS).rev() {
            for component in 0..3 {
                let comp = &geometry.components[component];
                if level > comp.first_level {
                    shared_idwt_count += 1;
                }
            }
        }
        let band_count = geometry.bands.len() as u32;
        // 总描述符集：共享中间 iDWT + 双上下文各自的 (band_count dequant + 3 final_idwt + 3 ext_idwt + 1 nv12_uv + 1 ycbcr_to_rgba)。
        let total_sets = shared_idwt_count + FRAME_CONTEXTS as u32 * (band_count + 8);

        let mut ws = Workspace::new(ctx.clone(), total_sets)?;
        pyramid.transition_to_general_once(&mut ws)?;

        let mut shared_idwt_sets = ws
            .allocate_sets_layout(ctx.dwt_set_layout(), shared_idwt_count)?
            .into_iter();

        let perf_stage = match std::env::var("UULAN_PERF_STAGE").as_deref() {
            Ok("idwt") => Some(PipelineKind::IdwtFinal(precision)),
            Ok("dequant") => Some(if pyramid.level_is_f16(0) {
                PipelineKind::DequantR16f
            } else {
                PipelineKind::DequantR32f
            }),
            _ => None,
        };
        let mut perf_tagged = false;
        let mut tag_perf = |kind: PipelineKind| {
            let hit = ctx.perf().is_some() && perf_stage == Some(kind) && !perf_tagged;
            if hit {
                perf_tagged = true;
            }
            hit
        };

        let mut static_ops: Vec<StaticDecodeOp> = Vec::new();

        // 1) Dequant（`dequant.comp`）：31 个子带按 level 0→4 倒序（大波段优先）并发写入金字塔 2D Image。
        //    - 各子带写入互不重叠的 `band_views`，全部 `barrier_before = false` 以充分并行；
        //    - 描述符绑定契约（每上下文私有 `dequant_sets[band_idx]`）：
        //      binding 0 = `payload_device`（32/16/8 位别名视图），binding 1 = `offsets_device`，
        //      binding 2 = `pyramid.band_views[c][level][band]`（`writeonly image2D`）；
        //    - Push Constants（20 B）：
        //      [0] `band_width`、[1] `band_height`、[2] `block32_start`、[3] `blocks_x_32`、[4] `block_count`。
        for (band_idx, band) in geometry.bands.iter().enumerate().rev() {
            let blocks_x_32 = band.width.div_ceil(32).max(1) as u32;
            let blocks_y_32 = band.height.div_ceil(32).max(1) as u32;
            let qparams = crate::quant::block::BandQuantParams::for_band(band.band);
            let mut pc = [0u32; 12];
            pc[0] = band.width as u32;
            pc[1] = band.height as u32;
            pc[2] = band.block32_start;
            pc[3] = blocks_x_32;
            pc[4] = block_count as u32;
            pc[5] = qparams.recon_bias_m1.to_bits();
            pc[6] = qparams.recon_bias_hi.to_bits();
            let kind = if pyramid.level_is_f16(band.level) {
                PipelineKind::DequantR16f
            } else {
                PipelineKind::DequantR32f
            };
            static_ops.push(StaticDecodeOp {
                kind,
                layout: ctx.dequant_pipeline_layout(),
                shared_set: vk::DescriptorSet::null(),
                slot: DecodeOpSlot::Dequant(band_idx),
                groups: [blocks_x_32, blocks_y_32, 1],
                push_constants: pc,
                push_bytes: 28,
                barrier_before: false,
                timestamp: 0,
                perf: tag_perf(kind),
            });
        }

        // 2) iDWT（`idwt.comp`）：外层 level (4→0) 自粗向细逐级合成、内层 component 并发执行。
        //    - 每级仅首位分量设置 `barrier_before = true`（确保 Dequant → level 4 以及 level L → L-1 的 RAW 依赖）；
        //    - 中间级（`level > comp.first_level`）使用 `Idwt`（`DCShift = false`）绑定共享描述符集，
        //      读 `layer_views[c][level]`（4 层 LL/HL/LH/HH），写 `ll_views[c][level - 1]`；
        //    - 末级（`level == comp.first_level`）使用 `IdwtFinal`（`DCShift = true`）绑定上下文描述符集，
        //      融合 `+0.5` 与 `clamp(0, 1)` 直接写入真实显示尺寸的目标纹理（越界补边自动裁剪丢弃）；
        //    - `idwt.comp` Push Constants（16 B，注意内部已转置，先垂直后水平）：
        //      [0] `resolution.x = bh`、[1] `resolution.y = bw`、
        //      [2] `inv_resolution.x = 1.0 / bh`、[3] `inv_resolution.y = 1.0 / bw`；
        //      工作组网格同步转置为 `[ceil(bh/16), ceil(bw/16), 1]`（每 WG 合成 32×32 样本）。
        for level in (0..DECOMPOSITION_LEVELS).rev() {
            let mut first_in_level = true;
            let bw = geometry.aligned_width >> (level + 1);
            let bh = geometry.aligned_height >> (level + 1);
            let mut pc = [0u32; 12];
            pc[0] = bh;
            pc[1] = bw;
            pc[2] = (1.0f32 / bh as f32).to_bits();
            pc[3] = (1.0f32 / bw as f32).to_bits();

            for component in 0..3 {
                let comp = &geometry.components[component];
                if level < comp.first_level {
                    continue;
                }
                let is_final = level == comp.first_level;
                let (kind, shared_set, slot) = if is_final {
                    // 末级直接写入 R8_UNORM：Mixed 下与 Fp32 一致走纯 FP32 合成输出。
                    let final_precision = if precision == Precision::Mixed {
                        Precision::Fp32
                    } else {
                        precision
                    };
                    (
                        PipelineKind::IdwtFinal(final_precision),
                        vk::DescriptorSet::null(),
                        DecodeOpSlot::FinalIdwt(component),
                    )
                } else {
                    // 中间级写回上一级 `ll_views[component][level - 1]`：
                    // Mixed 模式下，目标为 R32_SFLOAT（level 4→3、3→2）直接走 Fp32 管线，
                    // 目标为 R16_SFLOAT（level 2→1、1→0）走 Mixed（FP32 SLM + 出口 RNE）。
                    let dst_precision =
                        if precision == Precision::Mixed && !pyramid.level_is_f16(level - 1) {
                            Precision::Fp32
                        } else {
                            precision
                        };
                    let set = shared_idwt_sets.next().expect("shared idwt set");
                    ws.bind_dwt_set(
                        set,
                        ctx.mirror_sampler(),
                        pyramid.layer_views[component][level].view,
                        vk::ImageLayout::GENERAL,
                        pyramid.ll_views[component][level - 1].view,
                    );
                    (PipelineKind::Idwt(dst_precision), set, DecodeOpSlot::SharedIdwt)
                };
                static_ops.push(StaticDecodeOp {
                    kind,
                    layout: ctx.dwt_pipeline_layout(),
                    shared_set,
                    slot,
                    groups: [bh.div_ceil(16).max(1), bw.div_ceil(16).max(1), 1],
                    push_constants: pc,
                    push_bytes: 16,
                    barrier_before: first_in_level,
                    timestamp: 0,
                    perf: tag_perf(kind),
                });
                first_in_level = false;
            }
        }

        // 阶段时间戳标记：槽位 1 = Dequant 末条结束，槽位 2 = iDWT 末条结束（槽位 0/5 在录制首尾写入）。
        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|op| matches!(op.kind, PipelineKind::DequantR16f | PipelineKind::DequantR32f))
        {
            op.timestamp = 1;
        }
        // 阶段时间戳标记：槽位 1 = Dequant 末条结束，槽位 2 = iDWT 末条结束（槽位 0/5 在录制首尾写入）。
        if let Some(op) = static_ops
            .iter_mut()
            .rev()
            .find(|op| matches!(op.kind, PipelineKind::Idwt(_) | PipelineKind::IdwtFinal(_)))
        {
            op.timestamp = 2;
        }

        // 创建双帧上下文。
        let concurrent_families = ctx.concurrent_queue_families();
        let sharing = concurrent_families.as_ref().map(|f| f.as_slice());
        let out_img_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC;
        let device = ctx.device();

        let mut ctx_vec = Vec::with_capacity(FRAME_CONTEXTS);
        for _ in 0..FRAME_CONTEXTS {
            let payload_staging = GpuBuffer::new(
                ctx.clone(),
                payload_alloc as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )?;
            let payload_device = GpuBuffer::new(
                ctx.clone(),
                payload_alloc as u64,
                usage | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            let offsets_staging = GpuBuffer::new(
                ctx.clone(),
                offsets_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )?;
            let offsets_device = GpuBuffer::new(
                ctx.clone(),
                offsets_bytes,
                usage | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            let frame_params_staging = GpuBuffer::new(
                ctx.clone(),
                16,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )?;
            frame_params_staging.write_u32s(0, &[0, 0, 0, 0]);
            let frame_params_device = GpuBuffer::new(
                ctx.clone(),
                16,
                usage | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            let out_images = [
                GpuImage::new_with_sharing(
                    ctx.clone(),
                    geometry.components[0].width as u32,
                    geometry.components[0].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    out_img_usage,
                    sharing,
                )?,
                GpuImage::new_with_sharing(
                    ctx.clone(),
                    geometry.components[1].width as u32,
                    geometry.components[1].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    out_img_usage,
                    sharing,
                )?,
                GpuImage::new_with_sharing(
                    ctx.clone(),
                    geometry.components[2].width as u32,
                    geometry.components[2].height as u32,
                    1,
                    1,
                    vk::Format::R8_UNORM,
                    out_img_usage,
                    sharing,
                )?,
            ];
            let out_views = [
                out_images[0].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
                out_images[1].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
                out_images[2].create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?,
            ];
            let uv_image = GpuImage::new(
                ctx.clone(),
                geometry.components[1].width as u32,
                geometry.components[1].height as u32,
                1,
                1,
                vk::Format::R8G8_UNORM,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
            )?;
            let uv_view = uv_image.create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?;
            let out_staging = GpuBuffer::new(
                ctx.clone(),
                out_bytes as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;

            let dequant_sets = ws.allocate_sets_layout(ctx.dequant_set_layout(), band_count)?;
            for (band_idx, band) in geometry.bands.iter().enumerate() {
                ws.bind_dequant_set(
                    dequant_sets[band_idx],
                    payload_device.buffer,
                    offsets_device.buffer,
                    pyramid.band_views[band.component][band.level][band.band].view,
                    frame_params_device.buffer,
                );
            }
            let final_alloc = ws.allocate_sets_layout(ctx.dwt_set_layout(), 3)?;
            let idwt_final_sets = [final_alloc[0], final_alloc[1], final_alloc[2]];
            for c in 0..3 {
                let fl = geometry.components[c].first_level;
                ws.bind_dwt_set(
                    idwt_final_sets[c],
                    ctx.mirror_sampler(),
                    pyramid.layer_views[c][fl].view,
                    vk::ImageLayout::GENERAL,
                    out_views[c].view,
                );
            }
            let ext_alloc = ws.allocate_sets_layout(ctx.dwt_set_layout(), 3)?;
            let idwt_ext_sets = [ext_alloc[0], ext_alloc[1], ext_alloc[2]];
            let nv12_uv_set = ws.allocate_sets_layout(ctx.nv12_uv_set_layout(), 1)?[0];
            ws.bind_nv12_uv_set(nv12_uv_set, out_views[1].view, out_views[2].view, uv_view.view);
            let ycbcr_to_rgba_set = ws.allocate_sets_layout(ctx.ycbcr_to_rgba_set_layout(), 1)?[0];

            // SAFETY: 逻辑设备与队列族索引来自存活的 `GpuContext`；以下创建的命令池、命令缓冲、
            // 信号量、fence 与时间戳查询池均归本 `DecodeContext` 托管并在 `GpuDecoder::drop` 中统一销毁。
            let compute_pool = unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(ctx.queue_family())
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .map_err(|e| Error::Gpu(format!("vkCreateCommandPool(dec compute): {e:?}")))?;
            let compute_cbs = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(compute_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(2),
                )
            }
            .map_err(|e| Error::Gpu(format!("vkAllocateCommandBuffers(dec compute): {e:?}")))?;

            let transfer_pool = unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(ctx.transfer_queue_family())
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .map_err(|e| Error::Gpu(format!("vkCreateCommandPool(dec transfer): {e:?}")))?;
            let readback_cmd = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(transfer_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .map_err(|e| Error::Gpu(format!("vkAllocateCommandBuffers(dec readback): {e:?}")))?[0];

            let compute_done_sem =
                unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                    .map_err(|e| Error::Gpu(format!("vkCreateSemaphore(dec): {e:?}")))?;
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

            // 预录制静态回读命令缓冲（在 AsyncTransfer 或主队列上拷贝 out_images → out_staging）。
            record_readback_cmd(
                device,
                readback_cmd,
                &out_images,
                out_staging.buffer,
                &plane_offsets,
                &geometry.components,
            )?;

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
                compute_pool,
                upload_cmd: compute_cbs[0],
                compute_cmd: compute_cbs[1],
                transfer_pool,
                readback_cmd,
                compute_done_sem,
                fence,
                query_pool,
                static_recorded: false,
                in_flight: false,
            });
        }
        let contexts: [DecodeContext; FRAME_CONTEXTS] =
            ctx_vec.try_into().ok().expect("2 decode contexts");

        let mut decoder = Self {
            ws,
            pyramid,
            contexts,
            static_ops,
            components: geometry.components.clone(),
            plane_offsets,
            plane_sizes,
            payload_capacity,
            block_count,
            last_gpu_time_us: 0.0,
            last_timestamps: [0; 8],
            ext_ctx_next: 0,
            next_is_tdc: false,
            needs_device_wait: false,
        };
        for idx in 0..FRAME_CONTEXTS {
            decoder.record_static_compute(idx)?;
        }
        Ok(decoder)
    }

    /// 返回关联的 [`GpuContext`]。
    pub fn context(&self) -> &Arc<GpuContext> {
        &self.ws.ctx
    }

    /// 设置下一帧解码是否为 TDC 帧（默认 `false` 保持向后兼容）。
    pub fn set_next_frame_tdc(&mut self, is_tdc: bool) {
        self.next_is_tdc = is_tdc;
    }

    /// 异步提交已连续打包的 payload + offsets（零逐块遍历，直接批量拷贝上传）。
    pub fn decode_packed_async(
        &mut self,
        ctx_idx: usize,
        payload: &[u8],
        offsets: &[u32],
    ) -> Result<()> {
        self.ensure_context_idle(ctx_idx)?;
        if !self.contexts[ctx_idx].static_recorded {
            self.record_static_compute(ctx_idx)?;
        }
        self.record_upload_packed(ctx_idx, payload, offsets)?;
        self.submit_decode_context(ctx_idx)
    }

    /// 同步解码已连续打包的 payload + offsets 并直接写入调用方预分配缓冲。
    pub fn decode_packed_into(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
        dst_planes: [&mut [u8]; 3],
    ) -> Result<()> {
        self.decode_packed_async(0, payload, offsets)?;
        self.decode_complete_into(0, dst_planes)
    }

    /// 同步解码已连续打包的 payload + offsets，并通过回调直接借用映射好的 `out_staging` 三平面切片，
    /// 免去一次整帧 CPU 中转拷贝（适合 Viewer 直接拷贝/交织进 D3D11 staging 纹理）。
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
        let output = self.contexts[0].out_staging.cast_slice::<u8>();
        let y = &output[self.plane_offsets[0]..self.plane_offsets[0] + self.plane_sizes[0]];
        let cb = &output[self.plane_offsets[1]..self.plane_offsets[1] + self.plane_sizes[1]];
        let cr = &output[self.plane_offsets[2]..self.plane_offsets[2] + self.plane_sizes[2]];
        f([y, cb, cr])
    }

    /// 零拷贝解码已连续打包的 payload + offsets 直接写入外部 GPU 纹理视图。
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
        let ctx_idx = 0;
        self.ensure_context_idle(ctx_idx)?;
        for c in 0..3 {
            let fl = self.components[c].first_level;
            self.ws.bind_dwt_set(
                self.contexts[ctx_idx].idwt_ext_sets[c],
                self.ws.ctx.mirror_sampler(),
                self.pyramid.layer_views[c][fl].view,
                vk::ImageLayout::GENERAL,
                dst_views[c].view,
            );
        }
        self.record_upload_packed(ctx_idx, payload, offsets)?;
        self.record_external_compute(ctx_idx, ExternalDecodeMode::Planar, acquire, release)?;
        self.submit_external_decode(
            ctx_idx,
            acquire,
            release,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        )
    }

    /// 零拷贝解码已连续打包的 payload + offsets 直接写入外部 2-plane NV12 图像（显存内直拷，零 CPU 回读）。
    ///
    /// - 亮度 `Y` 与色度 `Cb`/`Cr` 先由 `IdwtFinal` 写出至设备本地 `out_images[0..3]`；
    /// - `nv12_uv.comp` 在同一命令缓冲内将 `Cb`/`Cr` 交织写入内部 `R8G8_UNORM` `uv_image`；
    /// - 随后通过两条 GPU 显存内 `vkCmdCopyImage` 将 `out_images[0]` → `PLANE_0`、`uv_image` → `PLANE_1`
    ///   拷入外部 NV12 纹理（仅依赖 `TRANSFER_DST`，全厂商驱动兼容）；
    /// - 轮转双帧上下文（`0` / `1`），与外部 Timeline Semaphore 配合实现零 CPU 阻塞流水线化。
    pub fn decode_packed_gpu_nv12(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
        dst_image: &super::interop::ExternalImage,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        if dst_image.format != vk::Format::G8_B8R8_2PLANE_420_UNORM {
            return Err(Error::InvalidConfig(format!(
                "decode_packed_gpu_nv12 requires G8_B8R8_2PLANE_420_UNORM, got {:?}",
                dst_image.format
            )));
        }
        let y_w = self.components[0].width as u32;
        let y_h = self.components[0].height as u32;
        let uv_w = self.components[1].width as u32;
        let uv_h = self.components[1].height as u32;
        if dst_image.width != y_w
            || dst_image.height != y_h
            || uv_w != y_w / 2
            || uv_h != y_h / 2
            || self.components[1].width != self.components[2].width
            || self.components[1].height != self.components[2].height
        {
            return Err(Error::InvalidFrame(format!(
                "external NV12 target is {}x{}, expected 4:2:0 {}x{}",
                dst_image.width, dst_image.height, y_w, y_h
            )));
        }
        let ctx_idx = self.ext_ctx_next;
        self.ext_ctx_next = (self.ext_ctx_next + 1) % FRAME_CONTEXTS;
        self.ensure_context_idle(ctx_idx)?;
        self.record_upload_packed(ctx_idx, payload, offsets)?;
        self.record_external_compute(
            ctx_idx,
            ExternalDecodeMode::Nv12 {
                dst_image: dst_image.image,
                y_width: y_w,
                y_height: y_h,
                uv_width: uv_w,
                uv_height: uv_h,
            },
            acquire,
            release,
        )?;
        self.submit_external_decode(ctx_idx, acquire, release, vk::PipelineStageFlags::TRANSFER)
    }

    /// 零拷贝解码已连续打包的 payload + offsets，并将 BT.709 Limited YCbCr 转换为 Full-Range
    /// `R8G8B8A8_UNORM` 直接写入外部共享 `STORAGE_IMAGE`（单平面全分辨率零拷贝，规避 Windows NV12 互操作缺陷）。
    pub fn decode_packed_gpu_rgba(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
        dst_view: &ExternalPlaneView,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        let width = self.components[0].width as u32;
        let height = self.components[0].height as u32;
        if dst_view.width != width || dst_view.height != height {
            return Err(Error::InvalidFrame(format!(
                "external RGBA target is {}x{}, expected {}x{}",
                dst_view.width, dst_view.height, width, height
            )));
        }
        let ctx_idx = self.ext_ctx_next;
        self.ext_ctx_next = (self.ext_ctx_next + 1) % FRAME_CONTEXTS;
        self.ensure_context_idle(ctx_idx)?;
        let fctx = &self.contexts[ctx_idx];
        self.ws.bind_ycbcr_to_rgba_set(
            fctx.ycbcr_to_rgba_set,
            fctx.out_views[0].view,
            fctx.out_views[1].view,
            fctx.out_views[2].view,
            dst_view.view,
        );
        self.record_upload_packed(ctx_idx, payload, offsets)?;
        self.record_external_compute(
            ctx_idx,
            ExternalDecodeMode::Rgba { width, height },
            acquire,
            release,
        )?;
        self.submit_external_decode(
            ctx_idx,
            acquire,
            release,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        )
    }

    /// 异步提交一帧解码到指定上下文（`0` 或 `1`），对齐原版 `pyrowave_decoder_decode_cpu_buffer_async`。
    ///
    /// Compute 队列完成 Dequant + iDWT 后，通过信号量交接给 `AsyncTransfer` 队列把结果回读到
    /// 本上下文的 `out_staging`；调用方随后用 [`Self::decode_complete_into`] 等待并拷贝输出。
    pub fn decode_async(&mut self, ctx_idx: usize, blocks: &[Option<Vec<u8>>]) -> Result<()> {
        self.ensure_context_idle(ctx_idx)?;
        if !self.contexts[ctx_idx].static_recorded {
            self.record_static_compute(ctx_idx)?;
        }
        let _ = self.pack_and_record_upload(ctx_idx, blocks)?;
        self.submit_decode_context(ctx_idx)
    }

    /// 提交宿主回读路径的解码上下文：
    /// - 具备独立 `AsyncTransfer` 队列时：Compute 队列执行 `upload_cmd + compute_cmd` 并触发
    ///   `compute_done_sem`；`AsyncTransfer` 队列等待该信号量后执行预录制的 `readback_cmd` 并触发 `fence`，
    ///   从而允许下一帧的 Compute 与当前帧的 PCIe 回读并行重叠；
    /// - 无独立传输队列时：三段命令缓冲顺序提交到同一 Compute 队列并以 `fence` 收尾。
    fn submit_decode_context(&mut self, ctx_idx: usize) -> Result<()> {
        self.ws.reset_perf_pool_pub();
        let fctx = &self.contexts[ctx_idx];
        if self.ws.ctx.has_dedicated_transfer_queue() {
            let comp_sync = SubmitSync {
                signal_semaphores: &[fctx.compute_done_sem],
                ..Default::default()
            };
            self.ws.ctx.submit_compute_async(
                &[fctx.upload_cmd, fctx.compute_cmd],
                &comp_sync,
                vk::Fence::null(),
            )?;
            let xfer_sync = SubmitSync {
                wait_semaphores: &[fctx.compute_done_sem],
                wait_stages: &[vk::PipelineStageFlags::TRANSFER],
                ..Default::default()
            };
            if let Err(e) = self.ws.ctx.submit_transfer_async(
                &[fctx.readback_cmd],
                &xfer_sync,
                fctx.fence,
            ) {
                self.needs_device_wait = true;
                return Err(e);
            }
        } else {
            self.ws.ctx.submit_compute_async(
                &[fctx.upload_cmd, fctx.compute_cmd, fctx.readback_cmd],
                &SubmitSync::default(),
                fctx.fence,
            )?;
        }
        self.contexts[ctx_idx].in_flight = true;
        Ok(())
    }

    /// 等待指定帧上下文解码并回读完成，直接拷贝进调用方预分配的 3 个平面切片（零每帧堆分配）。
    pub fn decode_complete_into(
        &mut self,
        ctx_idx: usize,
        dst_planes: [&mut [u8]; 3],
    ) -> Result<()> {
        for c in 0..3 {
            if dst_planes[c].len() < self.plane_sizes[c] {
                return Err(Error::InvalidFrame(format!(
                    "decode destination plane {c} has {} bytes, need {}",
                    dst_planes[c].len(),
                    self.plane_sizes[c]
                )));
            }
        }
        self.ensure_context_idle(ctx_idx)?;
        let output = self.contexts[ctx_idx].out_staging.cast_slice::<u8>();
        for c in 0..3 {
            let start = self.plane_offsets[c];
            let len = self.plane_sizes[c];
            dst_planes[c][..len].copy_from_slice(&output[start..start + len]);
        }
        Ok(())
    }

    /// 同步解码并直接写入调用方预分配的 3 个平面切片（零每帧堆分配）。
    pub fn decode_into(
        &mut self,
        blocks: &[Option<Vec<u8>>],
        dst_planes: [&mut [u8]; 3],
    ) -> Result<()> {
        self.decode_async(0, blocks)?;
        self.decode_complete_into(0, dst_planes)
    }

    /// 同步解码并返回新分配的 `[Plane; 3]`（保持旧 API 兼容）。
    pub fn decode(
        &mut self,
        blocks: &[Option<Vec<u8>>],
        geometry: &Geometry,
    ) -> Result<[Plane; 3]> {
        let mut y = vec![0u8; self.plane_sizes[0]];
        let mut cb = vec![0u8; self.plane_sizes[1]];
        let mut cr = vec![0u8; self.plane_sizes[2]];
        self.decode_into(blocks, [&mut y, &mut cb, &mut cr])?;
        Ok([
            Plane::with_data(geometry.components[0].width, geometry.components[0].height, y)?,
            Plane::with_data(geometry.components[1].width, geometry.components[1].height, cb)?,
            Plane::with_data(geometry.components[2].width, geometry.components[2].height, cr)?,
        ])
    }

    /// 零拷贝解码直接写入外部 GPU 纹理（3 路 `STORAGE` 视图，对齐 `pyrowave_decoder_decode_gpu_buffer`）。
    ///
    /// 若 `release` 中提供了信号量，则由外部同步决定何时就绪；同时本函数会等待本上下文 fence 或
    /// 在无外部 release 信号量时同步等待完成。
    pub fn decode_gpu(
        &mut self,
        blocks: &[Option<Vec<u8>>],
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
        let ctx_idx = 0;
        self.ensure_context_idle(ctx_idx)?;
        for c in 0..3 {
            let fl = self.components[c].first_level;
            self.ws.bind_dwt_set(
                self.contexts[ctx_idx].idwt_ext_sets[c],
                self.ws.ctx.mirror_sampler(),
                self.pyramid.layer_views[c][fl].view,
                vk::ImageLayout::GENERAL,
                dst_views[c].view,
            );
        }
        let _ = self.pack_and_record_upload(ctx_idx, blocks)?;
        self.record_external_compute(ctx_idx, ExternalDecodeMode::Planar, acquire, release)?;
        self.submit_external_decode(
            ctx_idx,
            acquire,
            release,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        )
    }

    /// 提交外部 GPU 零拷贝解码路径（`upload_cmd + compute_cmd`），附带可选外部 acquire/release 信号量。
    ///
    /// 若调用方未提供 release 信号量，则立即等待本上下文 fence 完成以保证函数返回时外部纹理已写完。
    fn submit_external_decode(
        &mut self,
        ctx_idx: usize,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
        wait_stage: vk::PipelineStageFlags,
    ) -> Result<()> {
        self.ws.reset_perf_pool_pub();

        let wait_sems: Vec<vk::Semaphore> = acquire
            .and_then(|a| a.sync)
            .filter(|s| s.semaphore != vk::Semaphore::null())
            .map(|s| s.semaphore)
            .into_iter()
            .collect();
        let wait_stages: Vec<vk::PipelineStageFlags> = vec![wait_stage; wait_sems.len()];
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
        self.ws
            .ctx
            .submit_compute_async(&[fctx.upload_cmd, fctx.compute_cmd], &sync, fctx.fence)?;
        self.contexts[ctx_idx].in_flight = true;

        // 若调用方未提供外部 release 信号量，直接等待 fence 完成以保证返回时结果就绪。
        if sig_sems.is_empty() {
            self.ensure_context_idle(ctx_idx)?;
        }
        Ok(())
    }

    /// 将调用方已连续打包好的 `payload` 与 `offsets` 写入 staging，并录制 `upload_cmd` 上传至设备本地缓冲。
    ///
    /// 末尾自动补齐至多 16 B 零填充，并在 `offsets[block_count]` 写入总长度供 `dequant.comp` 校验边界。
    fn record_upload_packed(
        &mut self,
        ctx_idx: usize,
        payload: &[u8],
        offsets: &[u32],
    ) -> Result<()> {
        let block_count = self.block_count;
        if payload.len() > self.payload_capacity {
            return Err(Error::Gpu(
                "compressed payload exceeds buffer capacity".into(),
            ));
        }
        if offsets.len() < block_count {
            return Err(Error::InvalidBitstream("offsets table shorter than block_count"));
        }
        let is_tdc = u32::from(self.next_is_tdc);
        let fctx = &mut self.contexts[ctx_idx];
        let payload_dst = fctx.payload_staging.as_mut_bytes();
        payload_dst[..payload.len()].copy_from_slice(payload);
        let pad_end = (payload.len() + 16).min(payload_dst.len());
        payload_dst[payload.len()..pad_end].fill(0);
        let offsets_dst: &mut [u32] =
            bytemuck::cast_slice_mut(&mut fctx.offsets_staging.as_mut_bytes()[..(block_count + 1) * 4]);
        offsets_dst[..block_count].copy_from_slice(&offsets[..block_count]);
        offsets_dst[block_count] = payload.len() as u32;
        fctx.frame_params_staging.write_u32s(0, &[is_tdc, 0, 0, 0]);
        fctx.payload_staging.flush_all();
        fctx.offsets_staging.flush_all();
        fctx.frame_params_staging.flush_all();

        let upload_bytes = ((payload.len() + 15) & !3).min(fctx.payload_device.size as usize) as u64;
        let offsets_bytes = (block_count + 1) as u64 * 4;
        let device = self.ws.ctx.device();
        let cmd = fctx.upload_cmd;
        // SAFETY: 调用方已通过 `ensure_context_idle` 确保 `cmd` 无在途执行，
        // 且 `upload_bytes` / `offsets_bytes` 均不超过对应 staging 与 device 缓冲容量。
        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("vkResetCommandBuffer(dec upload): {e:?}")))?;
            device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer(dec upload): {e:?}")))?;
            if upload_bytes > 0 {
                device.cmd_copy_buffer(
                    cmd,
                    fctx.payload_staging.buffer,
                    fctx.payload_device.buffer,
                    &[vk::BufferCopy::default().size(upload_bytes)],
                );
            }
            device.cmd_copy_buffer(
                cmd,
                fctx.offsets_staging.buffer,
                fctx.offsets_device.buffer,
                &[vk::BufferCopy::default().size(offsets_bytes)],
            );
            device.cmd_copy_buffer(
                cmd,
                fctx.frame_params_staging.buffer,
                fctx.frame_params_device.buffer,
                &[vk::BufferCopy::default().size(16)],
            );
            // 上传完成屏障（`TRANSFER(TRANSFER_WRITE) -> COMPUTE_SHADER(SHADER_READ | SHADER_WRITE)`）：
            // 确保随后 `compute_cmd` 中的 `dequant.comp` 读取 `payload_device` 和 `offsets_device` 时数据已就绪。
            let to_compute = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[to_compute],
                &[],
                &[],
            );
            device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer(dec upload): {e:?}")))?;
        }
        Ok(())
    }

    /// 校验上下文索引，若该槽位仍有在途提交则阻塞等待 fence 完成并回收时间戳。
    fn ensure_context_idle(&mut self, ctx_idx: usize) -> Result<()> {
        if ctx_idx >= FRAME_CONTEXTS {
            return Err(Error::InvalidConfig(format!(
                "decode frame context {ctx_idx} >= {FRAME_CONTEXTS}"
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

    /// 将离散分包切片 `&[Option<Vec<u8>>]` 整理拼装至 staging 并录制上传命令缓冲：
    /// - 全部偏移槽预填 `u32::MAX`（抗丢包哨兵，`dequant.comp` 遇到后直接清零对应 32×32 小波块）；
    /// - 每个有效分包按 4 字节对齐写入 `payload_staging`（缝隙补零），确保 shader 32-bit 批量加载自然对齐；
    /// - 末尾额外零填充 16 B 并在 `offsets[block_count]` 写入总字节数。
    fn pack_and_record_upload(
        &mut self,
        ctx_idx: usize,
        blocks: &[Option<Vec<u8>>],
    ) -> Result<u64> {
        let payload_cap = self.payload_capacity;
        let block_count = self.block_count;
        let is_tdc = u32::from(self.next_is_tdc);
        let fctx = &mut self.contexts[ctx_idx];
        let payload_dst = fctx.payload_staging.as_mut_bytes();
        let offsets_dst: &mut [u32] =
            bytemuck::cast_slice_mut(&mut fctx.offsets_staging.as_mut_bytes()[..(block_count + 1) * 4]);
        offsets_dst.fill(u32::MAX);

        let mut cursor = 0usize;
        for (index, packet) in blocks.iter().enumerate().take(block_count) {
            let Some(packet) = packet else {
                continue;
            };
            let aligned = (cursor + 3) & !3;
            let end = aligned + packet.len();
            if end > payload_cap {
                return Err(Error::Gpu(
                    "compressed payload exceeds buffer capacity".into(),
                ));
            }
            if aligned > cursor {
                payload_dst[cursor..aligned].fill(0);
            }
            payload_dst[aligned..end].copy_from_slice(packet);
            offsets_dst[index] = aligned as u32;
            cursor = end;
        }
        let pad_end = (cursor + 16).min(payload_dst.len());
        payload_dst[cursor..pad_end].fill(0);
        offsets_dst[block_count] = cursor as u32;
        fctx.frame_params_staging.write_u32s(0, &[is_tdc, 0, 0, 0]);

        fctx.payload_staging.flush_all();
        fctx.offsets_staging.flush_all();
        fctx.frame_params_staging.flush_all();

        let upload_bytes = ((cursor + 15) & !3).min(fctx.payload_device.size as usize) as u64;
        let offsets_bytes = (block_count + 1) as u64 * 4;
        let device = self.ws.ctx.device();
        let cmd = fctx.upload_cmd;
        // SAFETY: 当前上下文已经过 `ensure_context_idle` 确认无在途引用，且拷贝范围严格在缓冲容量内。
        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("vkResetCommandBuffer(dec upload): {e:?}")))?;
            device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer(dec upload): {e:?}")))?;
            if upload_bytes > 0 {
                device.cmd_copy_buffer(
                    cmd,
                    fctx.payload_staging.buffer,
                    fctx.payload_device.buffer,
                    &[vk::BufferCopy::default().size(upload_bytes)],
                );
            }
            device.cmd_copy_buffer(
                cmd,
                fctx.offsets_staging.buffer,
                fctx.offsets_device.buffer,
                &[vk::BufferCopy::default().size(offsets_bytes)],
            );
            device.cmd_copy_buffer(
                cmd,
                fctx.frame_params_staging.buffer,
                fctx.frame_params_device.buffer,
                &[vk::BufferCopy::default().size(16)],
            );
            // 上传完成屏障（`TRANSFER(TRANSFER_WRITE) -> COMPUTE_SHADER(SHADER_READ | SHADER_WRITE)`）：
            // 保证设备本地 `payload_device`/`offsets_device` 拷贝对紧随其后的 Dequant 计算可见。
            let to_compute = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[to_compute],
                &[],
                &[],
            );
            device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer(dec upload): {e:?}")))?;
        }
        Ok(upload_bytes)
    }

    /// 录制宿主回读路径的静态 Compute 命令缓冲（后续同路径解码直接复用，避免每帧重录）。
    fn record_static_compute(&mut self, ctx_idx: usize) -> Result<()> {
        self.record_compute_inner(ctx_idx, ExternalDecodeMode::None, None, None)?;
        self.contexts[ctx_idx].static_recorded = true;
        Ok(())
    }

    /// 为外部 GPU 零拷贝路径每帧重录 Compute 命令缓冲（同时失效 `static_recorded` 缓存标志）。
    fn record_external_compute(
        &mut self,
        ctx_idx: usize,
        mode: ExternalDecodeMode,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        self.contexts[ctx_idx].static_recorded = false;
        self.record_compute_inner(ctx_idx, mode, acquire, release)
    }

    /// 录制主解码 Compute 命令缓冲：金字塔跨帧丢弃屏障 → 输出图像布局准备（内部或外部 acquire）→
    /// Dequant → 5 级 iDWT → 可选 NV12 UV 交织 → 输出图像交接屏障（内部转 `TRANSFER_SRC_OPTIMAL` 或外部 release）。
    fn record_compute_inner(
        &self,
        ctx_idx: usize,
        mode: ExternalDecodeMode,
        acquire: Option<&GpuSyncOp>,
        release: Option<&GpuSyncOp>,
    ) -> Result<()> {
        let external = mode != ExternalDecodeMode::None;
        let device = self.ws.ctx.device();
        let queue_family = self.ws.ctx.queue_family();
        let dedicated_transfer = self.ws.ctx.has_dedicated_transfer_queue();
        let fctx = &self.contexts[ctx_idx];
        let cmd = fctx.compute_cmd;
        let perf_pool = self.ws.perf_pool();

        // SAFETY: 调用方已确认本上下文空闲（`cmd` 无在途提交）；
        // 所有引用的管线、描述符集、金字塔及输出图像视图（外部路径由调用方保障存活）均有效。
        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("vkResetCommandBuffer(dec compute): {e:?}")))?;
            device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer(dec compute): {e:?}")))?;

            if let Some(qp) = fctx.query_pool {
                device.cmd_reset_query_pool(cmd, qp, 0, 8);
            }

            // 帧首共享金字塔保留屏障（`GENERAL → GENERAL`，`SHADER_READ | SHADER_WRITE → SHADER_READ | SHADER_WRITE`）：
            // 1) 隔离上一帧 iDWT 读取与本帧 Dequant 读写的 WAR/WAW 冒险；
            // 2) 保留 31 个编码子带的上一帧系数，使 `pyramid` 直接兼任 TDC 解码参考缓存（零额外显存）。
            let (pyramid_barrier_count, pyramid_barriers) = self.pyramid.preserve_barriers();
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &pyramid_barriers[..pyramid_barrier_count],
            );

            if mode == ExternalDecodeMode::Planar {
                // 外部目标纹理获取屏障：将目标图像转至 `GENERAL` 以供末级 `IdwtFinal` 执行 `SHADER_WRITE`。
                // - 若指定了源队列族（`!= QUEUE_FAMILY_IGNORED`），与外部释放屏障配对完成队列族所有权获取；
                // - 否则仅执行同队列 `UNDEFINED -> GENERAL` 丢弃旧内容的布局转换。
                if let Some(acq) = acquire {
                    if !acq.images.is_empty() {
                        let barriers: Vec<vk::ImageMemoryBarrier> = acq
                            .images
                            .iter()
                            .map(|r| {
                                if r.queue_family_index != vk::QUEUE_FAMILY_IGNORED {
                                    vk::ImageMemoryBarrier::default()
                                        .old_layout(r.layout)
                                        .new_layout(vk::ImageLayout::GENERAL)
                                        .src_queue_family_index(r.queue_family_index)
                                        .dst_queue_family_index(queue_family)
                                        .image(r.image)
                                        .subresource_range(vk::ImageSubresourceRange {
                                            aspect_mask: vk::ImageAspectFlags::COLOR,
                                            base_mip_level: 0,
                                            level_count: 1,
                                            base_array_layer: 0,
                                            layer_count: 1,
                                        })
                                        .src_access_mask(vk::AccessFlags::empty())
                                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                                } else {
                                    vk::ImageMemoryBarrier::default()
                                        .old_layout(vk::ImageLayout::UNDEFINED)
                                        .new_layout(vk::ImageLayout::GENERAL)
                                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                        .image(r.image)
                                        .subresource_range(vk::ImageSubresourceRange {
                                            aspect_mask: vk::ImageAspectFlags::COLOR,
                                            base_mip_level: 0,
                                            level_count: 1,
                                            base_array_layer: 0,
                                            layer_count: 1,
                                        })
                                        .src_access_mask(vk::AccessFlags::empty())
                                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                                }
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
            } else {
                // 内部输出图像准备屏障（`TOP_OF_PIPE -> COMPUTE_SHADER(SHADER_WRITE)`，`UNDEFINED -> GENERAL`）：
                // 每帧覆写全图，允许驱动丢弃旧帧像素并准备接收末级 `IdwtFinal`（及 NV12 模式下的 `nv12_uv`）写入。
                let mut to_general = Vec::with_capacity(4);
                for c in 0..3 {
                    to_general.push(
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(fctx.out_images[c].image)
                            .subresource_range(fctx.out_images[c].full_range())
                            .src_access_mask(vk::AccessFlags::empty())
                            .dst_access_mask(vk::AccessFlags::SHADER_WRITE),
                    );
                }
                if matches!(mode, ExternalDecodeMode::Nv12 { .. }) {
                    to_general.push(
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(fctx.uv_image.image)
                            .subresource_range(fctx.uv_image.full_range())
                            .src_access_mask(vk::AccessFlags::empty())
                            .dst_access_mask(vk::AccessFlags::SHADER_WRITE),
                    );
                }
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_general,
                );
            }

            if let Some(qp) = fctx.query_pool {
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 0);
            }

            let mut bound_kind: Option<PipelineKind> = None;
            for op in &self.static_ops {
                if op.barrier_before {
                    // 级间 RAW/WAW 屏障（`COMPUTE_SHADER(SHADER_WRITE)` →
                    // `COMPUTE_SHADER(SHADER_READ | SHADER_WRITE)`）：
                    // 确保 Dequant 写完全部 31 个子带后再启动 level 4 iDWT，以及每级 iDWT 写完
                    // 上一层 `ll_views` 后再启动下一更细层级的 iDWT。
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

                if op.perf {
                    if let Some(pool) = perf_pool {
                        device.cmd_reset_query_pool(cmd, pool, 0, 1);
                        device.cmd_begin_query(cmd, pool, 0, vk::QueryControlFlags::empty());
                    }
                }

                let set = match op.slot {
                    DecodeOpSlot::Dequant(idx) => fctx.dequant_sets[idx],
                    DecodeOpSlot::SharedIdwt => op.shared_set,
                    DecodeOpSlot::FinalIdwt(c) => match mode {
                        ExternalDecodeMode::None
                        | ExternalDecodeMode::Nv12 { .. }
                        | ExternalDecodeMode::Rgba { .. } => fctx.idwt_final_sets[c],
                        ExternalDecodeMode::Planar => fctx.idwt_ext_sets[c],
                    },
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
                        // 关闭硬件性能查询前排空本 dispatch 写操作，确保计数器窗口边界准确。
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
                    if let Some(qp) = fctx.query_pool {
                        device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            qp,
                            op.timestamp,
                        );
                    }
                }
            }

            if let ExternalDecodeMode::Nv12 {
                dst_image,
                y_width,
                y_height,
                uv_width,
                uv_height,
            } = mode
            {
                // 1) 等待末级 iDWT 写完内部 Cb/Cr（`out_images[1..3]`），再交织写入内部 `uv_image`。
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ws.ctx.pipeline(PipelineKind::Nv12Uv),
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ws.ctx.nv12_uv_pipeline_layout(),
                    0,
                    &[fctx.nv12_uv_set],
                    &[],
                );
                device.cmd_dispatch(cmd, uv_width.div_ceil(16), uv_height.div_ceil(16), 1);

                // 2) 将内部 Y (`out_images[0]`) 与 UV (`uv_image`) 转至 `TRANSFER_SRC_OPTIMAL`，
                //    同时获取外部 NV12 纹理所有权并转至 `TRANSFER_DST_OPTIMAL`（全帧覆写，old_layout=UNDEFINED）。
                let src_qf = acquire
                    .and_then(|a| a.images.first())
                    .map(|r| r.queue_family_index)
                    .unwrap_or(vk::QUEUE_FAMILY_IGNORED);
                let ext_acquire = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(src_qf)
                    .dst_queue_family_index(if src_qf != vk::QUEUE_FAMILY_IGNORED {
                        queue_family
                    } else {
                        vk::QUEUE_FAMILY_IGNORED
                    })
                    .image(dst_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                let pre_copy = [
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(fctx.out_images[0].image)
                        .subresource_range(fctx.out_images[0].full_range())
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(fctx.uv_image.image)
                        .subresource_range(fctx.uv_image.full_range())
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                    ext_acquire,
                ];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &pre_copy,
                );

                // 3) 显存内直拷 Y → PLANE_0、UV → PLANE_1。
                let y_copy = [vk::ImageCopy::default()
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
                    })];
                device.cmd_copy_image(
                    cmd,
                    fctx.out_images[0].image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &y_copy,
                );
                let uv_copy = [vk::ImageCopy::default()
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
                    })];
                device.cmd_copy_image(
                    cmd,
                    fctx.uv_image.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &uv_copy,
                );

                if let Some(qp) = fctx.query_pool {
                    device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TRANSFER, qp, 5);
                }

                // 4) 释放外部 NV12 纹理所有权交还 D3D11。
                if let Some(rel) = release {
                    if !rel.images.is_empty() {
                        let barriers: Vec<vk::ImageMemoryBarrier> = rel
                            .images
                            .iter()
                            .map(|r| {
                                vk::ImageMemoryBarrier::default()
                                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                                    .new_layout(r.layout)
                                    .src_queue_family_index(
                                        if r.queue_family_index != vk::QUEUE_FAMILY_IGNORED {
                                            queue_family
                                        } else {
                                            vk::QUEUE_FAMILY_IGNORED
                                        },
                                    )
                                    .dst_queue_family_index(r.queue_family_index)
                                    .image(r.image)
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: vk::ImageAspectFlags::COLOR,
                                        base_mip_level: 0,
                                        level_count: 1,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    })
                                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                    .dst_access_mask(vk::AccessFlags::empty())
                            })
                            .collect();
                        device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &barriers,
                        );
                    }
                }
            } else if let ExternalDecodeMode::Rgba { width, height } = mode {
                // 1) 等待末级 iDWT 写完内部 Y/Cb/Cr（`out_images[0..3]`），同时获取外部 RGBA8 纹理所有权并转至 `GENERAL`。
                let mem_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                let mut acq_barriers: Vec<vk::ImageMemoryBarrier> = Vec::new();
                if let Some(acq) = acquire {
                    for r in &acq.images {
                        let dst_qf = if r.queue_family_index != vk::QUEUE_FAMILY_IGNORED {
                            queue_family
                        } else {
                            vk::QUEUE_FAMILY_IGNORED
                        };
                        acq_barriers.push(
                            vk::ImageMemoryBarrier::default()
                                .old_layout(vk::ImageLayout::UNDEFINED)
                                .new_layout(vk::ImageLayout::GENERAL)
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
                                .dst_access_mask(vk::AccessFlags::SHADER_WRITE),
                        );
                    }
                }
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mem_barrier],
                    &[],
                    &acq_barriers,
                );
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ws.ctx.pipeline(PipelineKind::YcbcrToRgba),
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ws.ctx.ycbcr_to_rgba_pipeline_layout(),
                    0,
                    &[fctx.ycbcr_to_rgba_set],
                    &[],
                );
                device.cmd_dispatch(cmd, width.div_ceil(16), height.div_ceil(16), 1);

                if let Some(qp) = fctx.query_pool {
                    device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 5);
                }

                // 2) 释放外部 RGBA8 纹理所有权交还 D3D11。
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
                                    .old_layout(vk::ImageLayout::GENERAL)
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
                                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                    .dst_access_mask(vk::AccessFlags::empty())
                            })
                            .collect();
                        device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &barriers,
                        );
                    }
                }
            } else {
                if let Some(qp) = fctx.query_pool {
                    device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 5);
                }

                if external {
                    // 外部目标纹理释放屏障：等待末级 `IdwtFinal` 的 `SHADER_WRITE` 完成，
                    // 将布局从 `GENERAL` 恢复为调用方期望布局并交还外部队列族所有权。
                    if let Some(rel) = release {
                        if !rel.images.is_empty() {
                            let barriers: Vec<vk::ImageMemoryBarrier> = rel
                                .images
                                .iter()
                                .map(|r| {
                                    vk::ImageMemoryBarrier::default()
                                        .old_layout(vk::ImageLayout::GENERAL)
                                        .new_layout(r.layout)
                                        .src_queue_family_index(queue_family)
                                        .dst_queue_family_index(r.queue_family_index)
                                        .image(r.image)
                                        .subresource_range(vk::ImageSubresourceRange {
                                            aspect_mask: vk::ImageAspectFlags::COLOR,
                                            base_mip_level: 0,
                                            level_count: 1,
                                            base_array_layer: 0,
                                            layer_count: 1,
                                        })
                                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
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
                } else {
                    // 宿主回读前布局转换屏障：`out_images` 从 `GENERAL` 转至 `TRANSFER_SRC_OPTIMAL`。
                    // - 有独立 `AsyncTransfer` 队列时，目标阶段设为 `BOTTOM_OF_PIPE`（`out_images` 为 `CONCURRENT`），
                    //   由 `compute_done_sem` 跨队列信号量把写入可见性传递给 `readback_cmd` 的 `TRANSFER` 阶段；
                    // - 同队列回退模式下直接建立 `COMPUTE_SHADER(SHADER_WRITE) -> TRANSFER(TRANSFER_READ)` 依赖。
                    let (dst_stage, dst_access) = if dedicated_transfer {
                        (vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::AccessFlags::empty())
                    } else {
                        (
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_READ,
                        )
                    };
                    let to_src: [vk::ImageMemoryBarrier; 3] = std::array::from_fn(|c| {
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(fctx.out_images[c].image)
                            .subresource_range(fctx.out_images[c].full_range())
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(dst_access)
                    });
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_src,
                    );
                }
            }

            device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer(dec compute): {e:?}")))?;
        }
        Ok(())
    }

    /// 在本帧上下文 fence 完成后读取 6 个时间戳槽位（0=起点、1=Dequant、2=iDWT、5=终点）并刷新耗时统计。
    fn read_context_timestamps(&mut self, ctx_idx: usize) {
        if let Some(qp) = self.contexts[ctx_idx].query_pool {
            let mut data = [0u64; 6];
            for (index, slot) in data.iter_mut().enumerate() {
                let mut one = [0u64; 1];
                // SAFETY: 仅在对应上下文 fence 已完成之后读取，且 `index < 6 <= 8`（查询池容量为 8）。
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
                self.last_timestamps[..6].copy_from_slice(&data);
                let ticks = data[5].saturating_sub(data[0]);
                self.last_gpu_time_us =
                    ticks as f64 * self.ws.ctx.info.timestamp_period as f64 / 1000.0;
            }
        }
        self.ws.read_perf_pub();
    }

    /// 最近一帧的 GPU 执行时间（微秒）；时间戳不可用时为 0。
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

    /// 阶段耗时（微秒）：反量化 / 逆 DWT（含融合收尾） / 其他 / 0。
    pub fn stage_timings_us(&self) -> [f64; 4] {
        let period = self.ws.ctx.info.timestamp_period as f64 / 1000.0;
        let t = &self.last_timestamps;
        if t[0] == 0 || t[5] == 0 {
            return [0.0; 4];
        }
        let mut out = [0.0; 4];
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

    /// 调试/校验：把某个分量反量化后的完整金字塔按旧线性布局回读到 CPU。
    pub fn debug_read_pyramid(&mut self, component: usize) -> Result<Vec<f32>> {
        self.pyramid
            .debug_read_component(&self.ws, &self.components[component])
    }
}

/// 预录制静态回读命令缓冲：将 3 张 `out_images`（处于 `TRANSFER_SRC_OPTIMAL` 布局）
/// 按 `plane_offsets` 紧邻拷入 `out_staging`，并插入 `TRANSFER -> HOST` 屏障使写入对 CPU 可见。
fn record_readback_cmd(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    out_images: &[GpuImage; 3],
    out_staging: vk::Buffer,
    plane_offsets: &[usize; 3],
    components: &[ComponentGeometry; 3],
) -> Result<()> {
    // SAFETY: 仅在 `GpuDecoder` 初始化阶段调用，此时 `cmd` 尚未提交；
    // `out_images` 尺寸与 `components` 一致，且 `out_staging` 容量恰好覆盖三平面拼接总长。
    unsafe {
        device
            .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
            .map_err(|e| Error::Gpu(format!("vkResetCommandBuffer(readback): {e:?}")))?;
        device
            .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer(readback): {e:?}")))?;
        for c in 0..3 {
            let region = [vk::BufferImageCopy::default()
                .buffer_offset(plane_offsets[c] as u64)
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
                    width: components[c].width as u32,
                    height: components[c].height as u32,
                    depth: 1,
                })];
            device.cmd_copy_image_to_buffer(
                cmd,
                out_images[c].image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                out_staging,
                &region,
            );
        }
        // 回读可见性屏障（`TRANSFER(TRANSFER_WRITE) -> HOST(HOST_READ)`）：
        // 保证 `copy_image_to_buffer` 写回的像素在 fence 触发后可被 CPU 映射切片安全读取。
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
            .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer(readback): {e:?}")))?;
    }
    Ok(())
}
