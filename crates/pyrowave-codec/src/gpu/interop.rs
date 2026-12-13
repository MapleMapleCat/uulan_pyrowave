//! 外部 GPU 纹理与同步对象零拷贝互操作（D3D11 / D3D12 / DMA-BUF / Opaque Vulkan）。
//!
//! # 跨平台互操作架构
//!
//! 本模块对齐原版 `pyrowave.h` / `pyrowave_c.cpp` 的零拷贝互操作语义，在编解码工作区之外
//! 统一封装“外部显存导入/导出 → 平面视图合成 → 跨 API 同步与队列族所有权转移”三层抽象：
//!
//! - **Windows**（`VK_KHR_external_memory_win32` / `VK_KHR_external_semaphore_win32`）：
//!   - 显存支持 `D3D11_TEXTURE`、`D3D11_TEXTURE_KMT`、`D3D12_RESOURCE`、
//!     `OPAQUE_WIN32`、`OPAQUE_WIN32_KMT`；
//!   - 同步支持 `D3D12_FENCE`（含 D3D11.4 `ID3D11Fence`，须搭配 Timeline Semaphore）、
//!     `OPAQUE_WIN32`、`OPAQUE_WIN32_KMT`；
//!   - 对 NVIDIA 专有驱动上导入的 D3D 多平面 YCbCr 纹理自动补齐 `MUTABLE_FORMAT | EXTENDED_USAGE`。
//! - **Unix / Linux**（`VK_KHR_external_memory_fd` / `VK_KHR_external_semaphore_fd` /
//!   `VK_EXT_image_drm_format_modifier`）：
//!   - 显存支持 `OPAQUE_FD` 与 `DMA_BUF`（显式 DRM format modifier + 每平面 `VkSubresourceLayout`）；
//!   - 同步支持 `OPAQUE_FD` 与 `SYNC_FD`（临时二值信号量导入）。
//! - **其他平台（如 macOS / Metal 等）**：
//!   - 当前未启用平台外部显存/信号量扩展，运行期调用导入或导出方法会返回 [`Error::Gpu`]；
//!   - 同 Vulkan/MoltenVK 设备内已有纹理仍可通过 [`ExternalPlaneView::borrowed`] 零拷贝借用。
//!
//! # 多平面视图与同步时序
//!
//! - 对 2-plane NV12 (`G8_B8R8_2PLANE_420_UNORM`) 与 P010/P016 等格式，[`ExternalImage::create_plane_view`]
//!   自动借助 `VkComponentSwizzle` 将交错 UV 平面拆分为独立的 Cb (`R`) / Cr (`G`) 只读采样视图，
//!   直接供 DWT 编码器零拷贝采样或前置 Scaler 读取。
//! - 外部编解码提交通过 [`GpuSyncOp`] 配合 [`ExternalQueueRef`] 和 [`GpuSyncPoint`] 表达完整的
//!   “等待生产者信号量 → 队列族所有权获取屏障 → 计算管线读写 → 队列族所有权释放屏障 → 触发消费者信号量”
//!   同步时序。

use std::sync::Arc;

#[cfg(unix)]
use ash::khr::{external_memory_fd, external_semaphore_fd};
#[cfg(windows)]
use ash::khr::{external_memory_win32, external_semaphore_win32};
use ash::vk;

use super::context::GpuContext;
use crate::error::{Error, Result};

/// 跨 API / 跨进程外部显存句柄。
///
/// # 句柄所有权与平台语义
/// - **Windows NT 句柄**（`D3d11Texture`、`D3d12Resource`、`OpaqueWin32`）：Vulkan 导入时驱动会
///   递增内核对象引用计数，**不会**关闭调用方传入的句柄；调用方在导入后仍须按 Win32 规则自行
///   `CloseHandle`（或在不再需要导出句柄时关闭）。
/// - **Windows KMT 全局句柄**（`D3d11TextureKmt`、`OpaqueWin32Kmt`）：无引用计数，由创建方管理生命周期。
/// - **POSIX FD**（`OpaqueFd`、`DmaBuf`）：按 `VK_KHR_external_memory_fd` 规范，成功导入后 FD 所有权
///   立即移交 Vulkan 驱动（调用方不得再次 `close`）；若导入失败，FD 仍归调用方所有。
#[derive(Clone, Debug)]
pub enum ExternalMemoryHandle {
    /// Windows `ID3D11Texture2D` NT 共享句柄（创建时需带 `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`）。
    #[cfg(windows)]
    D3d11Texture(isize),
    /// Windows `ID3D11Texture2D` 传统 KMT 共享句柄（`D3D11_RESOURCE_MISC_SHARED`）。
    #[cfg(windows)]
    D3d11TextureKmt(isize),
    /// Windows `ID3D12Resource` NT 共享句柄（由 `ID3D12Device::CreateSharedHandle` 生成）。
    #[cfg(windows)]
    D3d12Resource(isize),
    /// Windows Vulkan Opaque NT 句柄（由同驱动 Vulkan 实例通过 `VK_KHR_external_memory_win32` 导出）。
    #[cfg(windows)]
    OpaqueWin32(isize),
    /// Windows Vulkan Opaque KMT 句柄。
    #[cfg(windows)]
    OpaqueWin32Kmt(isize),
    /// POSIX Vulkan Opaque 文件描述符（由同驱动 Vulkan 实例通过 `VK_KHR_external_memory_fd` 导出）。
    #[cfg(unix)]
    OpaqueFd(i32),
    /// Linux DMA-BUF 文件描述符（搭配 `VK_EXT_image_drm_format_modifier` 显式布局）。
    #[cfg(unix)]
    DmaBuf {
        /// 指向外部共享显存对象的 DMA-BUF 文件描述符。
        fd: i32,
        /// DRM format modifier（如 `DRM_FORMAT_MOD_LINEAR` 或厂商平铺修饰符）。
        modifier: u64,
        /// 各色彩平面的显式字节偏移、行步长（`row_pitch`）与尺寸布局。
        plane_layouts: Vec<vk::SubresourceLayout>,
    },
}

impl ExternalMemoryHandle {
    /// 返回与当前句柄变体对应的 Vulkan 外部内存句柄类型标志。
    pub fn handle_type(&self) -> vk::ExternalMemoryHandleTypeFlags {
        match self {
            #[cfg(windows)]
            Self::D3d11Texture(_) => vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE,
            #[cfg(windows)]
            Self::D3d11TextureKmt(_) => vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE_KMT,
            #[cfg(windows)]
            Self::D3d12Resource(_) => vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE,
            #[cfg(windows)]
            Self::OpaqueWin32(_) => vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32,
            #[cfg(windows)]
            Self::OpaqueWin32Kmt(_) => vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32_KMT,
            #[cfg(unix)]
            Self::OpaqueFd(_) => vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
            #[cfg(unix)]
            Self::DmaBuf { .. } => vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
        }
    }
}

/// 跨 API / 跨进程外部信号量句柄。
///
/// # 句柄所有权与导入语义
/// - **Windows NT 句柄**（`D3d12Fence`、`OpaqueWin32`）：`vkImportSemaphoreWin32HandleKHR` 仅引用
///   句柄对象而不接管所有权，调用方仍需负责关闭原始 NT 句柄。
/// - **POSIX FD**（`OpaqueFd`、`SyncFd`）：`vkImportSemaphoreFdKHR` 成功导入后，FD 所有权移交
///   Vulkan 驱动；导入失败时 FD 仍由调用方关闭。
/// - **`SyncFd`** 仅支持临时导入（[`ExternalSync::import`] 传入 `temporary = true`）且仅适用于
///   二值信号量；**`D3d12Fence`** 必须搭配 `vk::SemaphoreType::TIMELINE` 使用。
#[derive(Clone, Copy, Debug)]
pub enum ExternalSemaphoreHandle {
    /// Windows `ID3D12Fence` / `ID3D11Fence` 共享 NT 句柄（必须搭配 Timeline Semaphore）。
    #[cfg(windows)]
    D3d12Fence(isize),
    /// Windows Vulkan Opaque NT 句柄（支持二值或 Timeline Semaphore）。
    #[cfg(windows)]
    OpaqueWin32(isize),
    /// Windows Vulkan Opaque KMT 句柄。
    #[cfg(windows)]
    OpaqueWin32Kmt(isize),
    /// POSIX Vulkan Opaque FD（支持永久导入的二值或 Timeline Semaphore）。
    #[cfg(unix)]
    OpaqueFd(i32),
    /// Linux Sync FD（必须采用临时导入 `temporary = true` 的二值同步对象）。
    #[cfg(unix)]
    SyncFd(i32),
}

impl ExternalSemaphoreHandle {
    /// 返回与当前信号量句柄变体对应的 Vulkan 外部信号量句柄类型标志。
    pub fn handle_type(&self) -> vk::ExternalSemaphoreHandleTypeFlags {
        match self {
            #[cfg(windows)]
            Self::D3d12Fence(_) => vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE,
            #[cfg(windows)]
            Self::OpaqueWin32(_) => vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32,
            #[cfg(windows)]
            Self::OpaqueWin32Kmt(_) => vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32_KMT,
            #[cfg(unix)]
            Self::OpaqueFd(_) => vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
            #[cfg(unix)]
            Self::SyncFd(_) => vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD,
        }
    }
}

/// 外部 2D 纹理描述（用于导入外部句柄或创建可导出的外部图像）。
#[derive(Clone, Copy, Debug)]
pub struct ExternalImageDesc {
    /// 图像亮度/主平面宽度（像素，实际创建时下限钳制为 1）。
    pub width: u32,
    /// 图像亮度/主平面高度（像素，实际创建时下限钳制为 1）。
    pub height: u32,
    /// 底层 Vulkan 图像格式（须与外部 API 创建时的格式兼容，如 NV12、P010、BGRA8 等）。
    pub format: vk::Format,
    /// Vulkan 图像用途位（如编码采样用 `SAMPLED`，解码写出用 `STORAGE`）。
    pub usage: vk::ImageUsageFlags,
    /// 图像创建标志（例如多平面格式拆分视图所需的 `MUTABLE_FORMAT | EXTENDED_USAGE`）。
    pub flags: vk::ImageCreateFlags,
    /// Mipmap 层数（下限钳制为 1）。
    pub mip_levels: u32,
    /// 纹理数组层数（下限钳制为 1）。
    pub array_layers: u32,
}

impl ExternalImageDesc {
    /// 构造 2-plane NV12 (`G8_B8R8_2PLANE_420_UNORM`) 外部图像描述。
    ///
    /// 默认附加 `MUTABLE_FORMAT | EXTENDED_USAGE`，允许后续为 Y 平面创建 `R8_UNORM` 视图、
    /// 为交错 UV 平面创建 `R8G8_UNORM` 视图，同时规避容器格式对单个平面 usage 的限制。
    pub fn nv12(width: u32, height: u32, usage: vk::ImageUsageFlags) -> Self {
        Self {
            width,
            height,
            format: vk::Format::G8_B8R8_2PLANE_420_UNORM,
            usage,
            flags: vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    /// 构造单平面 BGRA8 (`B8G8R8A8_UNORM`，Windows 桌面采集常见格式) 描述。
    ///
    /// 附加 `MUTABLE_FORMAT` 以便在需要时以 `UNORM` / `SRGB` 视图重解释。
    pub fn bgra8(width: u32, height: u32, usage: vk::ImageUsageFlags) -> Self {
        Self {
            width,
            height,
            format: vk::Format::B8G8R8A8_UNORM,
            usage,
            flags: vk::ImageCreateFlags::MUTABLE_FORMAT,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    /// 构造单平面 RGBA8 (`R8G8B8A8_UNORM`，全厂商兼容 `STORAGE`/`SAMPLED` 零拷贝格式) 描述。
    pub fn rgba8(width: u32, height: u32, usage: vk::ImageUsageFlags) -> Self {
        Self {
            width,
            height,
            format: vk::Format::R8G8B8A8_UNORM,
            usage,
            flags: vk::ImageCreateFlags::empty(),
            mip_levels: 1,
            array_layers: 1,
        }
    }

    /// 构造单平面 8-bit 灰度 (`R8_UNORM`) 描述，常用于单通道亮度/色度独立平面或测试。
    pub fn r8(width: u32, height: u32, usage: vk::ImageUsageFlags) -> Self {
        Self {
            width,
            height,
            format: vk::Format::R8_UNORM,
            usage,
            flags: vk::ImageCreateFlags::empty(),
            mip_levels: 1,
            array_layers: 1,
        }
    }
}

/// 指向外部或借用 Vulkan 图像的单个平面视图。
///
/// 既可由 [`ExternalImage::create_plane_view`] 拥有其 `vk::ImageView`（`Drop` 时自动销毁视图，
/// 但不销毁底层 [`ExternalImage`]），也可通过 [`ExternalPlaneView::borrowed`] 直接包装同设备
/// 已有图像视图（零额外对象分配，且 `Drop` 不销毁）。
///
/// # 生命周期要求
/// 本结构仅在自有视图模式下持有 [`GpuContext`] 强引用，**不持有** [`ExternalImage`] 所有权；
/// 调用方须确保底层 `image`（及借用模式下的 `view`）在所有引用本视图的 GPU 命令执行完毕前保持存活。
pub struct ExternalPlaneView {
    /// 非 `None` 时表示拥有 `view` 的所有权，在 `Drop` 时调用 `vkDestroyImageView`。
    ctx: Option<Arc<GpuContext>>,
    /// 关联的底层 Vulkan 图像句柄。
    pub image: vk::Image,
    /// 绑定到着色器描述符的 2D 图像视图句柄。
    pub view: vk::ImageView,
    /// 当前平面的有效宽度（像素；例如 4:2:0 色度平面为亮度宽度的一半）。
    pub width: u32,
    /// 当前平面的有效高度（像素；例如 4:2:0 色度平面为亮度高度的一半）。
    pub height: u32,
    /// 底层 `vk::Image` 创建时使用的原始容器格式（如 `G8_B8R8_2PLANE_420_UNORM`）。
    pub image_format: vk::Format,
    /// 本视图实际采用的兼容格式（如 `R8_UNORM`、`R8G8_UNORM` 或去 sRGB 后的 `UNORM` 格式）。
    pub view_format: vk::Format,
    /// 视图绑定的子资源 aspect（`COLOR` 或 `PLANE_0` / `PLANE_1` / `PLANE_2`）。
    pub aspect: vk::ImageAspectFlags,
    /// 绑定到计算管线（DWT / Scaler）时预期图像所处的布局（默认为 `GENERAL`）。
    pub layout: vk::ImageLayout,
}

// SAFETY: `vk::Image` 与 `vk::ImageView` 为不透明整数句柄，`Arc<GpuContext>` 为线程安全；
// 视图本身不保存可变线程局部状态，跨线程移动安全（并发访问由 Vulkan 外部同步规则约束）。
unsafe impl Send for ExternalPlaneView {}

impl ExternalPlaneView {
    /// 借用同设备上由调用方管理的 `vk::Image` 与 `vk::ImageView`（`Drop` 时不销毁任何 Vulkan 对象）。
    ///
    /// - `width` / `height`：本平面的实际像素分辨率；
    /// - `image_format` / `view_format`：原始图像格式与视图格式（前置 Scaler 会据此判断是否已硬件脱伽马）；
    /// - `aspect` / `layout`：描述符更新与屏障使用的子资源 aspect 及当前图像布局。
    #[allow(clippy::too_many_arguments)]
    pub fn borrowed(
        image: vk::Image,
        view: vk::ImageView,
        width: u32,
        height: u32,
        image_format: vk::Format,
        view_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        layout: vk::ImageLayout,
    ) -> Self {
        Self {
            ctx: None,
            image,
            view,
            width,
            height,
            image_format,
            view_format,
            aspect,
            layout,
        }
    }
}

impl Drop for ExternalPlaneView {
    fn drop(&mut self) {
        if let Some(ctx) = &self.ctx {
            // SAFETY: 仅在 `ctx` 为 `Some` 时本对象独占 `self.view` 所有权；`Arc<GpuContext>` 保证
            // 逻辑设备仍存活。调用方须保证所有使用该视图的已提交命令缓冲均已执行完毕。
            unsafe {
                ctx.device.destroy_image_view(self.view, None);
            }
        }
    }
}

/// 单个信号量等待/触发点，用于在 `vkQueueSubmit` 上与外部 GPU 队列建立时间序依赖。
///
/// 通过 `value` 区分两种 Vulkan 信号量模型：
/// - `value == 0`：**二值信号量**（Binary Semaphore），提交时等待其被触发（并在等待后重置）或在完成时置位；
/// - `value > 0`：**Vulkan 1.2 Timeline Semaphore**（含 D3D12/D3D11 Fence 导入），等待时阻塞至计数器
///   `>= value`，触发时将计数器单调推进到 `value`。
#[derive(Clone, Copy, Debug)]
pub struct GpuSyncPoint {
    /// Vulkan 信号量句柄（通常来自 [`ExternalSync::semaphore`] 或外部上下文）。
    pub semaphore: vk::Semaphore,
    /// Timeline 目标值；填 `0` 表示按传统二值信号量提交。
    pub value: u64,
}

/// 外部图像队列族所有权转移引用（对齐 `pyrowave_gpu_external_reference`）。
///
/// 在跨 API（`QUEUE_FAMILY_EXTERNAL` / `QUEUE_FAMILY_FOREIGN_EXT`）或同设备不同队列族之间
/// 零拷贝交接图像时，配合 [`GpuSyncOp`] 在命令缓冲头/尾插入 `vkCmdPipelineBarrier` 完成
/// acquire / release 队列族所有权转移。
#[derive(Clone, Copy, Debug)]
pub struct ExternalQueueRef {
    /// 需要执行所有权获取或释放屏障的 Vulkan 图像句柄。
    pub image: vk::Image,
    /// 对端队列族索引：
    /// - 在 `acquire` 中作为 `src_queue_family_index`（如 `vk::QUEUE_FAMILY_EXTERNAL`、
    ///   `vk::QUEUE_FAMILY_FOREIGN_EXT` 或生产队列族索引）；
    /// - 在 `release` 中作为 `dst_queue_family_index`；
    /// - 填 `vk::QUEUE_FAMILY_IGNORED` 表示不执行跨队列族所有权转移（仅同队列内存可见性）。
    pub queue_family_index: u32,
    /// 图像在交接时所处的布局（一般为 `GENERAL`；解码端若源队列为 `QUEUE_FAMILY_IGNORED` 可填
    /// `UNDEFINED` 以允许驱动丢弃旧内容及压缩元数据）。
    pub layout: vk::ImageLayout,
}

/// 外部 GPU 编解码的获取（acquire）/ 释放（release）同步描述（对齐 `pyrowave_gpu_sync_operation`）。
///
/// # 完整执行时序（以外部纹理编码为例）
/// 1. **提交前等待（`acquire.sync`）**：`vkQueueSubmit` 在计算阶段开始前等待 `acquire.sync`
///    （二值信号量被触发，或 Timeline 达到 `>= value`），确保外部生产者（如 D3D11/DXGI 采集）写入完成；
/// 2. **队列所有权获取（`acquire.images`）**：命令缓冲开头对每张外部图像插入
///    `src_queue_family = r.queue_family_index → dst_queue_family = compute_queue_family` 的图像屏障，
///    使外部写入对 `COMPUTE_SHADER` 的 `SHADER_READ` 可见；
/// 3. **片上计算**：执行前置 Scaler（如有）与 DWT / 量化 / RDO / 熵打包管线；
/// 4. **队列所有权释放（`release.images`）**：命令缓冲尾部插入
///    `src_queue_family = compute_queue_family → dst_queue_family = r.queue_family_index` 的图像屏障；
/// 5. **提交后触发（`release.sync`）**：计算队列完成后发信号（二值置位，或 Timeline 推进至 `value`），
///    通知外部 API 可安全复用或继续写入该纹理。
#[derive(Clone, Debug, Default)]
pub struct GpuSyncOp {
    /// 需要在命令缓冲边界执行队列族所有权获取/释放的外部图像列表。
    pub images: Vec<ExternalQueueRef>,
    /// 可选的信号量同步点（`acquire` 时用于等待，`release` 时用于发信号）。
    pub sync: Option<GpuSyncPoint>,
}

/// 导入外部显存或可导出共享句柄的 Vulkan 2D 图像（RAII 拥有 `vk::Image` 与 `vk::DeviceMemory`）。
pub struct ExternalImage {
    /// 所属 Vulkan 上下文（保活逻辑设备直至本对象释放）。
    ctx: Arc<GpuContext>,
    /// 绑定外部或可导出显存的 Vulkan 图像句柄。
    pub image: vk::Image,
    /// 底层设备显存分配句柄（通过 dedicated allocation 绑定到 `image`）。
    memory: vk::DeviceMemory,
    /// 图像逻辑宽度（像素）。
    pub width: u32,
    /// 图像逻辑高度（像素）。
    pub height: u32,
    /// 图像 Vulkan 格式。
    pub format: vk::Format,
    /// 导入或导出时绑定的外部显存句柄类型标志。
    handle_type: vk::ExternalMemoryHandleTypeFlags,
}

// SAFETY: `vk::Image`/`vk::DeviceMemory` 为不透明句柄，`Arc<GpuContext>` 线程安全；
// 资源仅在独占 `&mut self`（`Drop`）时销毁，跨线程转移所有权安全。
unsafe impl Send for ExternalImage {}

impl ExternalImage {
    /// 导入外部显存句柄（D3D11 / D3D12 / Opaque Win32 / Opaque FD / DMA-BUF），创建并绑定 Vulkan 图像。
    ///
    /// # 参数
    /// - `ctx`：已启用平台外部显存扩展（DMA-BUF 还需 `VK_EXT_image_drm_format_modifier`）的 [`GpuContext`]；
    /// - `desc`：与外部资源匹配的尺寸、格式、用途与创建标志描述；
    /// - `handle`：外部平台显存句柄（参见 [`ExternalMemoryHandle`] 的跨平台所有权语义）。
    ///
    /// # 错误
    /// - 设备缺少平台外部显存扩展或 DMA-BUF modifier 扩展；
    /// - 找不到同时满足图像内存需求与外部句柄属性位图的 Vulkan 内存类型；
    /// - `vkCreateImage` / 属性查询 / `vkAllocateMemory` / `vkBindImageMemory` 返回驱动错误
    ///   （失败路径会自动销毁已创建的中间 `vk::Image` 与 `vk::DeviceMemory`，无 Vulkan 对象泄漏）。
    ///
    /// # Safety
    /// - 调用方须保证 `handle` 有效、来自兼容的物理设备/驱动，且与 `desc` 描述的尺寸、格式、平铺方式及用途一致；
    /// - 按 Vulkan 规范，Unix FD 导入成功后所有权移交给驱动，调用方不得再次关闭；Windows NT 句柄驱动仅增加引用，
    ///   调用方仍须按需释放原始句柄。
    pub unsafe fn import(
        ctx: Arc<GpuContext>,
        desc: &ExternalImageDesc,
        handle: ExternalMemoryHandle,
    ) -> Result<Self> {
        if !ctx.info().external_memory {
            return Err(Error::Gpu(
                "Vulkan device does not support platform external memory extension".into(),
            ));
        }
        let handle_type = handle.handle_type();
        let mut usage = desc.usage;
        let mut flags = desc.flags;

        // 对齐原版 `pyrowave_c.cpp:618-635`：NVIDIA Windows 驱动上 D3D 多平面格式采用视频兼容布局，
        // 须附加 `VIDEO_ENCODE_SRC_KHR`（及 `VIDEO_PROFILE_INDEPENDENT_KHR`），否则平铺布局不匹配会导致 GPU 页错误。
        #[cfg(windows)]
        if ctx.info().driver_id == vk::DriverId::NVIDIA_PROPRIETARY
            && (handle_type == vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE
                || handle_type == vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE)
            && is_multiplanar_ycbcr(desc.format)
        {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            if ctx.info().video_encode_queue {
                let props = ctx
                    .instance()
                    .get_physical_device_format_properties(ctx.physical_device(), desc.format);
                if props
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::VIDEO_ENCODE_INPUT_KHR)
                {
                    usage |= vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR;
                    if ctx.info().video_maintenance1 {
                        flags |= vk::ImageCreateFlags::VIDEO_PROFILE_INDEPENDENT_KHR;
                    }
                }
            }
        }

        let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle_type);
        #[allow(unused_mut)]
        let mut tiling = vk::ImageTiling::OPTIMAL;

        #[cfg(unix)]
        let mut drm_mod_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default();
        #[cfg(unix)]
        let mut format_list = vk::ImageFormatListCreateInfo::default();
        #[cfg(unix)]
        let nv12_formats = [vk::Format::R8_UNORM, vk::Format::R8G8_UNORM];
        #[cfg(unix)]
        let r8_formats = [vk::Format::R8_UNORM];
        #[cfg(unix)]
        let single_format = [desc.format];

        #[allow(unused_mut)]
        let mut img_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(desc.format)
            .extent(vk::Extent3D {
                width: desc.width.max(1),
                height: desc.height.max(1),
                depth: 1,
            })
            .mip_levels(desc.mip_levels.max(1))
            .array_layers(desc.array_layers.max(1))
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(tiling)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img_info);

        // DMA-BUF 需要切换为 DRM_FORMAT_MODIFIER_EXT 平铺，并附带显式 modifier、每平面布局
        // 以及允许后续按平面拆分视图的 VkImageFormatListCreateInfo。
        #[cfg(unix)]
        if let ExternalMemoryHandle::DmaBuf {
            modifier,
            ref plane_layouts,
            ..
        } = handle
        {
            if !ctx.info().drm_format_modifier {
                return Err(Error::Gpu(
                    "Vulkan device lacks VK_EXT_image_drm_format_modifier for DMA-BUF".into(),
                ));
            }
            tiling = vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT;
            img_info.tiling = tiling;
            drm_mod_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
                .drm_format_modifier(modifier)
                .plane_layouts(plane_layouts);
            // 为常见多平面 YCbCr 格式声明可兼容的子平面视图格式列表。
            let view_fmts: &[vk::Format] = match desc.format {
                vk::Format::G8_B8R8_2PLANE_420_UNORM => &nv12_formats,
                vk::Format::G8_B8_R8_3PLANE_420_UNORM => &r8_formats,
                _ => &single_format,
            };
            format_list = vk::ImageFormatListCreateInfo::default().view_formats(view_fmts);
            img_info = img_info
                .push_next(&mut drm_mod_info)
                .push_next(&mut format_list);
        }

        let _ = (&mut usage, tiling);
        // SAFETY: 本函数为 `unsafe fn`，调用方保证句柄与 `desc` 匹配；`img_info` 的 pNext 链条均指向当前栈帧存活对象。
        let image = ctx
            .device
            .create_image(&img_info, None)
            .map_err(|e| Error::Gpu(format!("vkCreateImage(external): {e:?}")))?;

        let req = ctx.device.get_image_memory_requirements(image);
        let mut type_bits = req.memory_type_bits;

        #[cfg(windows)]
        let memory = {
            let raw_handle = match handle {
                ExternalMemoryHandle::D3d11Texture(h)
                | ExternalMemoryHandle::D3d11TextureKmt(h)
                | ExternalMemoryHandle::D3d12Resource(h)
                | ExternalMemoryHandle::OpaqueWin32(h)
                | ExternalMemoryHandle::OpaqueWin32Kmt(h) => h as vk::HANDLE,
            };
            // 按 Vulkan 规范，非 Opaque 外部句柄（如 D3D11/D3D12）须先查询驱动支持的内存类型位图并与图像需求取交集。
            if handle_type != vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32
                && handle_type != vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32_KMT
            {
                let ext_loader =
                    external_memory_win32::Device::new(ctx.instance(), ctx.device());
                let mut props = vk::MemoryWin32HandlePropertiesKHR::default();
                if let Err(e) = ext_loader.get_memory_win32_handle_properties(
                    handle_type,
                    raw_handle,
                    &mut props,
                ) {
                    ctx.device.destroy_image(image, None);
                    return Err(Error::Gpu(format!(
                        "vkGetMemoryWin32HandlePropertiesKHR: {e:?}"
                    )));
                }
                type_bits &= props.memory_type_bits;
            }
            // 优先选择 DEVICE_LOCAL 内存类型；若外部句柄仅允许非本地类型则回退到首个兼容类型。
            let memory_index = ctx
                .find_memory_type(type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| ctx.find_memory_type(type_bits, vk::MemoryPropertyFlags::empty()))
                .ok_or_else(|| {
                    ctx.device.destroy_image(image, None);
                    Error::Gpu("no compatible Vulkan memory type for Win32 external image".into())
                })?;

            // D3D11/D3D12 外部纹理按规范要求使用 dedicated allocation 显式绑定目标 `image`。
            let mut import_info = vk::ImportMemoryWin32HandleInfoKHR::default()
                .handle_type(handle_type)
                .handle(raw_handle);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(memory_index)
                .push_next(&mut dedicated)
                .push_next(&mut import_info);
            match ctx.device.allocate_memory(&alloc_info, None) {
                Ok(mem) => mem,
                Err(e) => {
                    ctx.device.destroy_image(image, None);
                    return Err(Error::Gpu(format!(
                        "vkAllocateMemory(import Win32): {e:?}"
                    )));
                }
            }
        };

        #[cfg(unix)]
        let memory = {
            let fd = match handle {
                ExternalMemoryHandle::OpaqueFd(fd) | ExternalMemoryHandle::DmaBuf { fd, .. } => fd,
            };
            // 非 OPAQUE_FD（即 DMA-BUF）须先查询 FD 允许的内存类型位图并与图像需求取交集。
            if handle_type != vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD {
                let ext_loader = external_memory_fd::Device::new(ctx.instance(), ctx.device());
                let mut props = vk::MemoryFdPropertiesKHR::default();
                if let Err(e) = ext_loader.get_memory_fd_properties(handle_type, fd, &mut props) {
                    ctx.device.destroy_image(image, None);
                    return Err(Error::Gpu(format!("vkGetMemoryFdPropertiesKHR: {e:?}")));
                }
                type_bits &= props.memory_type_bits;
            }
            let memory_index = ctx
                .find_memory_type(type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| ctx.find_memory_type(type_bits, vk::MemoryPropertyFlags::empty()))
                .ok_or_else(|| {
                    ctx.device.destroy_image(image, None);
                    Error::Gpu("no compatible Vulkan memory type for FD external image".into())
                })?;
            // 通过 dedicated allocation 导入 FD；成功返回后 FD 所有权已移交驱动。
            let mut import_info = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(handle_type)
                .fd(fd);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(memory_index)
                .push_next(&mut dedicated)
                .push_next(&mut import_info);
            match ctx.device.allocate_memory(&alloc_info, None) {
                Ok(mem) => mem,
                Err(e) => {
                    ctx.device.destroy_image(image, None);
                    return Err(Error::Gpu(format!("vkAllocateMemory(import FD): {e:?}")));
                }
            }
        };

        #[cfg(not(any(windows, unix)))]
        let memory: vk::DeviceMemory = {
            ctx.device.destroy_image(image, None);
            return Err(Error::Gpu("external memory not supported on this OS".into()));
        };

        // 将导入的专用显存绑定至图像；若绑定失败则回滚释放 `memory` 与 `image`。
        if let Err(e) = ctx.device.bind_image_memory(image, memory, 0) {
            ctx.device.free_memory(memory, None);
            ctx.device.destroy_image(image, None);
            return Err(Error::Gpu(format!("vkBindImageMemory(external): {e:?}")));
        }

        Ok(Self {
            ctx,
            image,
            memory,
            width: desc.width,
            height: desc.height,
            format: desc.format,
            handle_type,
        })
    }

    /// 创建一张可导出外部句柄的设备本地图像（用于跨上下文/跨进程零拷贝共享与集成测试）。
    ///
    /// 图像始终以 `OPTIMAL` 平铺与 `MemoryDedicatedAllocateInfo` 分配，随后可通过
    /// [`Self::export_handle`] 导出 `handle_type` 对应的平台句柄。
    ///
    /// # 错误
    /// - 设备不支持平台外部显存扩展；
    /// - 找不到兼容内存类型，或创建/分配/绑定任一步骤失败（失败时自动清理已创建的中间对象）。
    pub fn create_exportable(
        ctx: Arc<GpuContext>,
        desc: &ExternalImageDesc,
        handle_type: vk::ExternalMemoryHandleTypeFlags,
    ) -> Result<Self> {
        if !ctx.info().external_memory {
            return Err(Error::Gpu(
                "Vulkan device does not support platform external memory extension".into(),
            ));
        }
        let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle_type);
        let img_info = vk::ImageCreateInfo::default()
            .flags(desc.flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(desc.format)
            .extent(vk::Extent3D {
                width: desc.width.max(1),
                height: desc.height.max(1),
                depth: 1,
            })
            .mip_levels(desc.mip_levels.max(1))
            .array_layers(desc.array_layers.max(1))
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(desc.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img_info);
        // SAFETY: `ctx.device` 有效且 `img_info` 及其 `pNext` 链在调用期间有效。
        let image = unsafe { ctx.device.create_image(&img_info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateImage(exportable): {e:?}")))?;
        // SAFETY: `image` 刚由同一设备成功创建。
        let req = unsafe { ctx.device.get_image_memory_requirements(image) };
        let memory_index = ctx
            .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| {
                ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty())
            })
            .ok_or_else(|| {
                // SAFETY: `image` 尚未对外暴露，失败路径立即销毁防止泄漏。
                unsafe { ctx.device.destroy_image(image, None) };
                Error::Gpu("no memory type for exportable image".into())
            })?;
        let mut export_info = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(memory_index)
            .push_next(&mut dedicated)
            .push_next(&mut export_info);
        // SAFETY: `alloc_info` 的 `memory_type_index` 来自 `req.memory_type_bits` 且 `dedicated`/`export_info` 有效。
        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(e) => {
                // SAFETY: 分配失败时回滚销毁尚未绑定的 `image`。
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(Error::Gpu(format!(
                    "vkAllocateMemory(exportable): {e:?}"
                )));
            }
        };
        // SAFETY: `image` 与 `memory` 尚未绑定且尺寸满足 `req.size`。
        if let Err(e) = unsafe { ctx.device.bind_image_memory(image, memory, 0) } {
            // SAFETY: 绑定失败时按先释放内存再销毁/先销毁再释放的合法顺序清理（均未绑定成功）。
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_image(image, None);
            }
            return Err(Error::Gpu(format!("vkBindImageMemory(exportable): {e:?}")));
        }
        Ok(Self {
            ctx,
            image,
            memory,
            width: desc.width,
            height: desc.height,
            format: desc.format,
            handle_type,
        })
    }

    /// 导出底层显存的平台共享句柄（仅对 [`Self::create_exportable`] 创建的图像有效）。
    ///
    /// # 句柄生命周期
    /// - Windows `OpaqueWin32`：返回新分配的 NT 句柄，调用方须在不再需要时关闭（`CloseHandle`）；
    /// - Windows `OpaqueWin32Kmt`：返回共享 KMT 句柄，无需也不得单独 `CloseHandle`；
    /// - Unix `OpaqueFd`：返回新打开的文件描述符，调用方须负责 `close` 或通过 [`Self::import`] 移交给接收端。
    ///
    /// # 错误
    /// - 当前平台不支持导出，或底层 `vkGetMemoryWin32HandleKHR` / `vkGetMemoryFdKHR` 调用失败。
    pub fn export_handle(&self) -> Result<ExternalMemoryHandle> {
        #[cfg(windows)]
        {
            let ext_loader =
                external_memory_win32::Device::new(self.ctx.instance(), self.ctx.device());
            let info = vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(self.memory)
                .handle_type(self.handle_type);
            // SAFETY: `self.memory` 存活于 `self.ctx.device()`，且设备已启用 Win32 外部显存扩展。
            let h = unsafe { ext_loader.get_memory_win32_handle(&info) }
                .map_err(|e| Error::Gpu(format!("vkGetMemoryWin32HandleKHR: {e:?}")))?;
            let raw = h as isize;
            Ok(match self.handle_type {
                vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32_KMT => {
                    ExternalMemoryHandle::OpaqueWin32Kmt(raw)
                }
                _ => ExternalMemoryHandle::OpaqueWin32(raw),
            })
        }
        #[cfg(unix)]
        {
            let ext_loader =
                external_memory_fd::Device::new(self.ctx.instance(), self.ctx.device());
            let info = vk::MemoryGetFdInfoKHR::default()
                .memory(self.memory)
                .handle_type(self.handle_type);
            // SAFETY: `self.memory` 存活于 `self.ctx.device()`，且设备已启用 FD 外部显存扩展。
            let fd = unsafe { ext_loader.get_memory_fd(&info) }
                .map_err(|e| Error::Gpu(format!("vkGetMemoryFdKHR: {e:?}")))?;
            Ok(ExternalMemoryHandle::OpaqueFd(fd))
        }
        #[cfg(not(any(windows, unix)))]
        {
            Err(Error::Gpu("external memory export unsupported on this OS".into()))
        }
    }

    /// 按原版 `pyrowave_image_get_image_view` 规则为指定平面创建独立 2D 视图。
    ///
    /// # 参数
    /// - `aspect`：`COLOR`（整图单平面视图）或 `PLANE_0`（Y）/ `PLANE_1`（Cb）/ `PLANE_2`（Cr）；
    /// - `usage`：必须为 `SAMPLED`（编码/前置 Scaler 采样）或 `STORAGE`（解码写入）。
    ///
    /// # 格式与 Swizzle 映射规则
    /// - `COLOR` 整图视图：将 `*_SRGB` 格式重解释为对应 `*_UNORM`（防止采样器隐式硬件脱伽马，
    ///   由前置 Scaler 按 [`super::scaler::ColorSpace`] 显式执行 EOTF）；
    /// - `R8_UNORM` / `R16_UNORM`：单通道直接透传；
    /// - `R8G8_UNORM` / `R16G16_UNORM`：仅允许 `SAMPLED` + `PLANE_1`/`PLANE_2`，分别以 `SWIZZLE_R` / `SWIZZLE_G` 提取 Cb/Cr；
    /// - 3-plane YCbCr（`G8_B8_R8_3PLANE_420_UNORM` / `444`）：各平面映射为 `R8_UNORM`（4:2:0 色度宽高减半）；
    /// - 2-plane NV12 / P010 / P016：`PLANE_0` 映射为单通道 Y 视图，`PLANE_1` / `PLANE_2` 均绑定到物理
    ///   `PLANE_1` 的双通道交错视图并通过 `SWIZZLE_R` / `SWIZZLE_G` 合成独立 Cb / Cr 视图（因此仅支持 `SAMPLED`，不可作 `STORAGE`）。
    ///
    /// # 错误
    /// - `usage` 非 `SAMPLED`/`STORAGE`；
    /// - 对 2-plane 色度平面或 `R8G8`/`R16G16` 请求 `STORAGE`（Vulkan `imageStore` 不支持 swizzle 分量写）；
    /// - 不支持的格式/aspect 组合，或 `vkCreateImageView` 失败。
    pub fn create_plane_view(
        &self,
        aspect: vk::ImageAspectFlags,
        usage: vk::ImageUsageFlags,
    ) -> Result<ExternalPlaneView> {
        if usage != vk::ImageUsageFlags::SAMPLED && usage != vk::ImageUsageFlags::STORAGE {
            return Err(Error::InvalidConfig(
                "external plane view usage must be SAMPLED or STORAGE".into(),
            ));
        }

        let (view_format, view_aspect, r_swizzle, plane_w, plane_h) = if aspect
            == vk::ImageAspectFlags::COLOR
        {
            // 将 sRGB 格式重解释为 UNORM，避免采样时重复脱伽马，统一交由 Scaler 控制 EOTF。
            let vf = match self.format {
                vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
                vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
                vk::Format::A8B8G8R8_SRGB_PACK32 => vk::Format::A8B8G8R8_UNORM_PACK32,
                other => other,
            };
            (
                vf,
                vk::ImageAspectFlags::COLOR,
                vk::ComponentSwizzle::IDENTITY,
                self.width,
                self.height,
            )
        } else {
            match self.format {
                vk::Format::R8_UNORM | vk::Format::R16_UNORM => (
                    self.format,
                    vk::ImageAspectFlags::COLOR,
                    vk::ComponentSwizzle::IDENTITY,
                    self.width,
                    self.height,
                ),
                vk::Format::R8G8_UNORM | vk::Format::R16G16_UNORM => {
                    if usage == vk::ImageUsageFlags::STORAGE
                        || aspect == vk::ImageAspectFlags::PLANE_0
                    {
                        return Err(Error::InvalidConfig(
                            "R8G8/R16G16 plane view requires SAMPLED and PLANE_1/PLANE_2".into(),
                        ));
                    }
                    let swz = if aspect == vk::ImageAspectFlags::PLANE_2 {
                        vk::ComponentSwizzle::G
                    } else {
                        vk::ComponentSwizzle::R
                    };
                    (
                        self.format,
                        vk::ImageAspectFlags::COLOR,
                        swz,
                        self.width,
                        self.height,
                    )
                }
                vk::Format::G8_B8_R8_3PLANE_420_UNORM => {
                    let sub = aspect != vk::ImageAspectFlags::PLANE_0;
                    (
                        vk::Format::R8_UNORM,
                        aspect,
                        vk::ComponentSwizzle::IDENTITY,
                        if sub { self.width / 2 } else { self.width },
                        if sub { self.height / 2 } else { self.height },
                    )
                }
                vk::Format::G8_B8_R8_3PLANE_444_UNORM => (
                    vk::Format::R8_UNORM,
                    aspect,
                    vk::ComponentSwizzle::IDENTITY,
                    self.width,
                    self.height,
                ),
                vk::Format::G8_B8R8_2PLANE_420_UNORM | vk::Format::G8_B8R8_2PLANE_444_UNORM => {
                    let is_420 = self.format == vk::Format::G8_B8R8_2PLANE_420_UNORM;
                    match aspect {
                        vk::ImageAspectFlags::PLANE_0 => (
                            vk::Format::R8_UNORM,
                            vk::ImageAspectFlags::PLANE_0,
                            vk::ComponentSwizzle::IDENTITY,
                            self.width,
                            self.height,
                        ),
                        vk::ImageAspectFlags::PLANE_1 | vk::ImageAspectFlags::PLANE_2 => {
                            if usage == vk::ImageUsageFlags::STORAGE {
                                return Err(Error::InvalidConfig(
                                    "2-plane NV12 chroma cannot be bound as STORAGE".into(),
                                ));
                            }
                            let swz = if aspect == vk::ImageAspectFlags::PLANE_2 {
                                vk::ComponentSwizzle::G
                            } else {
                                vk::ComponentSwizzle::R
                            };
                            (
                                vk::Format::R8G8_UNORM,
                                vk::ImageAspectFlags::PLANE_1,
                                swz,
                                if is_420 { self.width / 2 } else { self.width },
                                if is_420 { self.height / 2 } else { self.height },
                            )
                        }
                        _ => {
                            return Err(Error::InvalidConfig(
                                "invalid plane aspect for 2-plane YCbCr".into(),
                            ))
                        }
                    }
                }
                vk::Format::G16_B16R16_2PLANE_420_UNORM
                | vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 => {
                    let (y_fmt, uv_fmt) = if self.format == vk::Format::G16_B16R16_2PLANE_420_UNORM {
                        (vk::Format::R16_UNORM, vk::Format::R16G16_UNORM)
                    } else {
                        (
                            vk::Format::R10X6_UNORM_PACK16,
                            vk::Format::R10X6G10X6_UNORM_2PACK16,
                        )
                    };
                    match aspect {
                        vk::ImageAspectFlags::PLANE_0 => (
                            y_fmt,
                            vk::ImageAspectFlags::PLANE_0,
                            vk::ComponentSwizzle::IDENTITY,
                            self.width,
                            self.height,
                        ),
                        vk::ImageAspectFlags::PLANE_1 | vk::ImageAspectFlags::PLANE_2 => {
                            if usage == vk::ImageUsageFlags::STORAGE {
                                return Err(Error::InvalidConfig(
                                    "2-plane P010/P016 chroma cannot be STORAGE".into(),
                                ));
                            }
                            let swz = if aspect == vk::ImageAspectFlags::PLANE_2 {
                                vk::ComponentSwizzle::G
                            } else {
                                vk::ComponentSwizzle::R
                            };
                            (
                                uv_fmt,
                                vk::ImageAspectFlags::PLANE_1,
                                swz,
                                self.width / 2,
                                self.height / 2,
                            )
                        }
                        _ => {
                            return Err(Error::InvalidConfig(
                                "invalid plane aspect for P010/P016".into(),
                            ))
                        }
                    }
                }
                other => {
                    return Err(Error::InvalidConfig(format!(
                        "unsupported external image format for planar view: {other:?}"
                    )))
                }
            }
        };

        let components = vk::ComponentMapping {
            r: r_swizzle,
            g: vk::ComponentSwizzle::IDENTITY,
            b: vk::ComponentSwizzle::IDENTITY,
            a: vk::ComponentSwizzle::IDENTITY,
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(view_aspect)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1);
        let mut view_usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(view_format)
            .components(components)
            .subresource_range(range)
            .push_next(&mut view_usage);
        // SAFETY: `self.image` 存活于 `self.ctx.device()`，且 `view_format` 与 `view_aspect` 满足上述兼容校验。
        let view = unsafe { self.ctx.device.create_image_view(&view_info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateImageView(external): {e:?}")))?;
        Ok(ExternalPlaneView {
            ctx: Some(self.ctx.clone()),
            image: self.image,
            view,
            width: plane_w,
            height: plane_h,
            image_format: self.format,
            view_format,
            aspect: view_aspect,
            layout: vk::ImageLayout::GENERAL,
        })
    }

    /// 一次性为多平面 YCbCr 图像（如 NV12、P010、YUV420P 或 YUV444P）生成 `[Y, Cb, Cr]` 三个平面视图。
    ///
    /// 返回数组按 `[PLANE_0, PLANE_1, PLANE_2]` 排列，可直接传给 GPU 编码器或前置 Scaler 的平面缩放接口。
    pub fn create_ycbcr_plane_views(
        &self,
        usage: vk::ImageUsageFlags,
    ) -> Result<[ExternalPlaneView; 3]> {
        Ok([
            self.create_plane_view(vk::ImageAspectFlags::PLANE_0, usage)?,
            self.create_plane_view(vk::ImageAspectFlags::PLANE_1, usage)?,
            self.create_plane_view(vk::ImageAspectFlags::PLANE_2, usage)?,
        ])
    }

    /// 为 2-plane NV12 (`G8_B8R8_2PLANE_420_UNORM`) 外部图像生成 `[Y (R8_UNORM), UV (R8G8_UNORM)]`
    /// 两路 `IDENTITY` swizzle 的 `STORAGE` 视图，供解码器直接零拷贝写入 D3D11/DXGI NV12 纹理。
    pub fn create_nv12_storage_views(&self) -> Result<[ExternalPlaneView; 2]> {
        if self.format != vk::Format::G8_B8R8_2PLANE_420_UNORM {
            return Err(Error::InvalidConfig(format!(
                "create_nv12_storage_views requires G8_B8R8_2PLANE_420_UNORM, got {:?}",
                self.format
            )));
        }
        let y_view = self.create_plane_view(
            vk::ImageAspectFlags::PLANE_0,
            vk::ImageUsageFlags::STORAGE,
        )?;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::PLANE_1)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1);
        let mut view_usage =
            vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8_UNORM)
            .components(vk::ComponentMapping::default())
            .subresource_range(range)
            .push_next(&mut view_usage);
        let view = unsafe { self.ctx.device.create_image_view(&view_info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateImageView(external nv12 uv storage): {e:?}")))?;
        let uv_view = ExternalPlaneView {
            ctx: Some(self.ctx.clone()),
            image: self.image,
            view,
            width: self.width / 2,
            height: self.height / 2,
            image_format: self.format,
            view_format: vk::Format::R8G8_UNORM,
            aspect: vk::ImageAspectFlags::PLANE_1,
            layout: vk::ImageLayout::GENERAL,
        };
        Ok([y_view, uv_view])
    }
}

impl Drop for ExternalImage {
    fn drop(&mut self) {
        // SAFETY: `self` 独占 `self.image` 与 `self.memory`；按 Vulkan 规范先销毁图像再释放底层显存，
        // `Arc<GpuContext>` 保证设备在释放期间保持存活。调用方须保证所有派生视图与在途 GPU 命令已结束。
        unsafe {
            self.ctx.device.destroy_image(self.image, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

/// 外部同步对象（RAII 封装 `vk::Semaphore`，支持二值信号量与 Vulkan 1.2 Timeline Semaphore，
/// 含 Windows D3D12/D3D11 Fence 导入及跨上下文/跨进程导出）。
pub struct ExternalSync {
    /// 所属 Vulkan 上下文（保活逻辑设备直至信号量销毁）。
    ctx: Arc<GpuContext>,
    /// 底层 Vulkan 信号量句柄。
    semaphore: vk::Semaphore,
    /// 信号量类型（`BINARY` 或 `TIMELINE`），用于校验 CPU wait/signal 调用合法性。
    semaphore_type: vk::SemaphoreType,
    /// 导入或导出时使用的外部信号量句柄类型标志。
    handle_type: vk::ExternalSemaphoreHandleTypeFlags,
}

// SAFETY: `vk::Semaphore` 为不透明句柄，`Arc<GpuContext>` 线程安全；
// 销毁仅发生在独占 `Drop` 路径，跨线程转移所有权安全（外部同步调用需遵守 Vulkan 线程约束）。
unsafe impl Send for ExternalSync {}

impl ExternalSync {
    /// 导入外部信号量句柄或 D3D12/D3D11 Fence 共享句柄。
    ///
    /// # 参数
    /// - `ctx`：已启用平台外部信号量扩展的 [`GpuContext`]（Timeline 模式还须启用 `timelineSemaphore` 特性）；
    /// - `semaphore_type`：`BINARY` 或 `TIMELINE`（`D3d12Fence` 必须为 `TIMELINE`，`SyncFd` 必须为 `BINARY`）；
    /// - `handle`：外部平台信号量/Fence 句柄；
    /// - `temporary`：是否设置 `VK_SEMAPHORE_IMPORT_TEMPORARY_BIT`（仅临时替换当前 payload，用于 Linux `SYNC_FD`
    ///   或单次消费的外部同步；`false` 表示永久绑定共享底层同步原语，如 `D3D12_FENCE` / `OPAQUE_FD`）。
    ///
    /// # 错误
    /// - 设备缺少平台外部信号量扩展或 `timelineSemaphore` 特性；
    /// - `vkCreateSemaphore` 或平台导入扩展调用失败（失败时自动销毁已创建的 `vk::Semaphore`）。
    ///
    /// # Safety
    /// - 调用方须保证 `handle` 有效且其语义与 `semaphore_type`、`temporary` 匹配；
    /// - 按 Vulkan 规范，Unix FD 导入成功后所有权移交给驱动（不得再 `close`）；Windows NT 句柄驱动不接管关闭责任。
    pub unsafe fn import(
        ctx: Arc<GpuContext>,
        semaphore_type: vk::SemaphoreType,
        handle: ExternalSemaphoreHandle,
        temporary: bool,
    ) -> Result<Self> {
        if !ctx.info().external_semaphore {
            return Err(Error::Gpu(
                "Vulkan device does not support platform external semaphore extension".into(),
            ));
        }
        if semaphore_type == vk::SemaphoreType::TIMELINE && !ctx.info().timeline_semaphore {
            return Err(Error::Gpu(
                "Vulkan device lacks timelineSemaphore feature".into(),
            ));
        }
        let handle_type = handle.handle_type();
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(semaphore_type)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: 本函数为 `unsafe fn`，`sem_info` 与 `type_info` 在调用期间有效。
        let semaphore = ctx
            .device
            .create_semaphore(&sem_info, None)
            .map_err(|e| Error::Gpu(format!("vkCreateSemaphore(external): {e:?}")))?;

        let import_flags = if temporary {
            vk::SemaphoreImportFlags::TEMPORARY
        } else {
            vk::SemaphoreImportFlags::empty()
        };

        // 按平台分派外部信号量 payload 导入。
        #[cfg(windows)]
        let import_res = {
            let raw = match handle {
                ExternalSemaphoreHandle::D3d12Fence(h)
                | ExternalSemaphoreHandle::OpaqueWin32(h)
                | ExternalSemaphoreHandle::OpaqueWin32Kmt(h) => h as vk::HANDLE,
            };
            let loader = external_semaphore_win32::Device::new(ctx.instance(), ctx.device());
            let info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
                .semaphore(semaphore)
                .flags(import_flags)
                .handle_type(handle_type)
                .handle(raw);
            loader.import_semaphore_win32_handle(&info)
        };
        #[cfg(unix)]
        let import_res = {
            let fd = match handle {
                ExternalSemaphoreHandle::OpaqueFd(fd) | ExternalSemaphoreHandle::SyncFd(fd) => fd,
            };
            let loader = external_semaphore_fd::Device::new(ctx.instance(), ctx.device());
            let info = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(semaphore)
                .flags(import_flags)
                .handle_type(handle_type)
                .fd(fd);
            loader.import_semaphore_fd(&info)
        };
        #[cfg(not(any(windows, unix)))]
        let import_res: std::result::Result<(), vk::Result> = Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);

        // 导入失败时立即销毁空壳信号量，避免泄漏。
        if let Err(e) = import_res {
            ctx.device.destroy_semaphore(semaphore, None);
            return Err(Error::Gpu(format!("import external semaphore: {e:?}")));
        }
        Ok(Self {
            ctx,
            semaphore,
            semaphore_type,
            handle_type,
        })
    }

    /// 创建可导出的外部信号量（用于跨上下文/跨进程同步或向 D3D12/外部进程导出 Fence）。
    ///
    /// # 参数
    /// - `semaphore_type`：`BINARY` 或 `TIMELINE`；
    /// - `handle_type`：后续 [`Self::export_handle`] 将导出的平台句柄类型；
    /// - `initial_value`：Timeline Semaphore 的初始计数器值（二值信号量忽略此值，通常传 `0`）。
    ///
    /// # 错误
    /// - 设备缺少平台外部信号量扩展或 `timelineSemaphore` 特性，或 `vkCreateSemaphore` 失败。
    pub fn create_exportable(
        ctx: Arc<GpuContext>,
        semaphore_type: vk::SemaphoreType,
        handle_type: vk::ExternalSemaphoreHandleTypeFlags,
        initial_value: u64,
    ) -> Result<Self> {
        if !ctx.info().external_semaphore {
            return Err(Error::Gpu(
                "Vulkan device does not support platform external semaphore extension".into(),
            ));
        }
        if semaphore_type == vk::SemaphoreType::TIMELINE && !ctx.info().timeline_semaphore {
            return Err(Error::Gpu(
                "Vulkan device lacks timelineSemaphore feature".into(),
            ));
        }
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(semaphore_type)
            .initial_value(initial_value);
        let mut export_info =
            vk::ExportSemaphoreCreateInfo::default().handle_types(handle_type);
        let sem_info = vk::SemaphoreCreateInfo::default()
            .push_next(&mut type_info)
            .push_next(&mut export_info);
        // SAFETY: `ctx.device` 有效且 `pNext` 链均指向当前栈上变量。
        let semaphore = unsafe { ctx.device.create_semaphore(&sem_info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateSemaphore(exportable): {e:?}")))?;
        Ok(Self {
            ctx,
            semaphore,
            semaphore_type,
            handle_type,
        })
    }

    /// 导出底层信号量的平台共享句柄（仅对 [`Self::create_exportable`] 创建的信号量有效）。
    ///
    /// 调用方获得返回 OS 句柄（Windows NT 句柄或 Unix FD）的所有权，须自行关闭或移交给对端导入。
    pub fn export_handle(&self) -> Result<ExternalSemaphoreHandle> {
        #[cfg(windows)]
        {
            let loader =
                external_semaphore_win32::Device::new(self.ctx.instance(), self.ctx.device());
            let info = vk::SemaphoreGetWin32HandleInfoKHR::default()
                .semaphore(self.semaphore)
                .handle_type(self.handle_type);
            // SAFETY: `self.semaphore` 有效且创建时已声明对应的 `ExportSemaphoreCreateInfo`。
            let h = unsafe { loader.get_semaphore_win32_handle(&info) }
                .map_err(|e| Error::Gpu(format!("vkGetSemaphoreWin32HandleKHR: {e:?}")))?;
            let raw = h as isize;
            Ok(match self.handle_type {
                vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32_KMT => {
                    ExternalSemaphoreHandle::OpaqueWin32Kmt(raw)
                }
                vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE => {
                    ExternalSemaphoreHandle::D3d12Fence(raw)
                }
                _ => ExternalSemaphoreHandle::OpaqueWin32(raw),
            })
        }
        #[cfg(unix)]
        {
            let loader = external_semaphore_fd::Device::new(self.ctx.instance(), self.ctx.device());
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(self.semaphore)
                .handle_type(self.handle_type);
            // SAFETY: `self.semaphore` 有效且创建时已声明对应的 `ExportSemaphoreCreateInfo`。
            let fd = unsafe { loader.get_semaphore_fd(&info) }
                .map_err(|e| Error::Gpu(format!("vkGetSemaphoreFdKHR: {e:?}")))?;
            Ok(match self.handle_type {
                vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD => {
                    ExternalSemaphoreHandle::SyncFd(fd)
                }
                _ => ExternalSemaphoreHandle::OpaqueFd(fd),
            })
        }
        #[cfg(not(any(windows, unix)))]
        {
            Err(Error::Gpu("external semaphore export unsupported on this OS".into()))
        }
    }

    /// 返回底层 Vulkan 信号量句柄，可用于组装 [`GpuSyncPoint`]。
    pub fn semaphore(&self) -> vk::Semaphore {
        self.semaphore
    }

    /// 在宿主 CPU 上阻塞等待 Timeline Semaphore 计数器达到 `>= value`。
    ///
    /// - `value`：目标 Timeline 计数器值；
    /// - `timeout_ns`：最长等待时间（纳秒，`u64::MAX` 表示无限等待）；
    /// - 返回值：`Ok(true)` 表示已到达目标值，`Ok(false)` 表示等待超时（`VK_TIMEOUT`）。
    ///
    /// # 错误
    /// - 当前信号量不是 `TIMELINE` 类型（返回 [`Error::InvalidConfig`]）；
    /// - `vkWaitSemaphores` 返回非超时错误（如设备丢失）。
    pub fn cpu_wait(&self, value: u64, timeout_ns: u64) -> Result<bool> {
        if self.semaphore_type != vk::SemaphoreType::TIMELINE {
            return Err(Error::InvalidConfig(
                "cpu_wait requires a TIMELINE semaphore".into(),
            ));
        }
        let sems = [self.semaphore];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: 已校验为 TIMELINE 类型，`sems`/`vals` 长度一致且 `self.semaphore` 存活。
        match unsafe { self.ctx.device.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(Error::Gpu(format!("vkWaitSemaphores: {e:?}"))),
        }
    }

    /// 在宿主 CPU 上将 Timeline Semaphore 计数器单调推进至 `value`。
    ///
    /// 按 Vulkan 规范，`value` 必须严格大于信号量当前计数器值，常用于在 CPU 端解除等待该
    /// Timeline 点的 GPU 提交或通知对端跨 API 队列。
    ///
    /// # 错误
    /// - 当前信号量不是 `TIMELINE` 类型（返回 [`Error::InvalidConfig`]）；
    /// - `vkSignalSemaphore` 返回驱动错误。
    pub fn cpu_signal(&self, value: u64) -> Result<()> {
        if self.semaphore_type != vk::SemaphoreType::TIMELINE {
            return Err(Error::InvalidConfig(
                "cpu_signal requires a TIMELINE semaphore".into(),
            ));
        }
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(value);
        // SAFETY: 已校验为 TIMELINE 类型且 `self.semaphore` 存活于 `self.ctx.device`。
        unsafe { self.ctx.device.signal_semaphore(&info) }
            .map_err(|e| Error::Gpu(format!("vkSignalSemaphore: {e:?}")))
    }
}

impl Drop for ExternalSync {
    fn drop(&mut self) {
        // SAFETY: `self` 独占 `self.semaphore` 所有权，`Arc<GpuContext>` 保证逻辑设备存活；
        // 调用方须确保没有尚未完成的 GPU 队列提交仍引用该信号量。
        unsafe {
            self.ctx.device.destroy_semaphore(self.semaphore, None);
        }
    }
}

/// 判断格式是否为需要 NVIDIA D3D 互操作兼容标志的多平面 YCbCr 格式。
#[cfg(windows)]
fn is_multiplanar_ycbcr(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::G8_B8R8_2PLANE_420_UNORM
            | vk::Format::G8_B8R8_2PLANE_444_UNORM
            | vk::Format::G8_B8_R8_3PLANE_420_UNORM
            | vk::Format::G8_B8_R8_3PLANE_444_UNORM
            | vk::Format::G16_B16R16_2PLANE_420_UNORM
            | vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
    )
}
