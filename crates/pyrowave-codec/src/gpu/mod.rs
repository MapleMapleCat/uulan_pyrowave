//! 原生 Vulkan compute 后端。
//!
//! 模块层次：
//! - `context`：进程级 Vulkan 实例、设备、队列、采样器、描述符布局与 compute 管线；
//! - `buffer`：设备本地/宿主可见缓冲的 RAII 封装与缓存一致性管理；
//! - `image`：2D Tiled 图像、图像视图与多精度小波金字塔的 RAII 封装；
//! - `command`：工作区共享描述符池、一次性辅助命令缓冲与硬件性能查询池管理；
//! - `shaders`：构建期由 `glslc` 预编译并内嵌的 SPIR-V 着色器字节码；
//! - `encode`：编码工作区（上传 → 补边/DWT → 量化 → RDO → 熵打包 → 异步回读）；
//! - `decode`：解码工作区（payload 上传 → 反量化 → 逆 DWT → 裁剪/下载）；
//! - [`interop`]：外部显存纹理与外部信号量的跨 API 零拷贝互操作；
//! - [`scaler`]：前置 GPU 缩放、色彩空间转换与 RGB→YCbCr 预处理。
//!
//! 着色器用 GLSL 编写，构建时由 `glslc` 预编译成 SPIR-V 内嵌，运行时不依赖编译器。

pub(crate) mod buffer;
pub(crate) mod command;
pub(crate) mod context;
pub(crate) mod decode;
pub(crate) mod encode;
pub(crate) mod image;
pub mod interop;
pub mod scaler;
mod shaders;

use std::sync::OnceLock;

pub use ash::vk;
pub use context::{DeviceFilter, GpuContext, GpuInfo};
pub use decode::GpuDecoder;
pub use encode::{GpuBlockMeta, GpuEncoded, GpuEncoder, GpuTdcFrame, FRAME_CONTEXTS};
pub use interop::{
    ExternalImage, ExternalImageDesc, ExternalMemoryHandle, ExternalPlaneView, ExternalQueueRef,
    ExternalSemaphoreHandle, ExternalSync, GpuSyncOp, GpuSyncPoint,
};
pub use scaler::{ColorSpace, ScaledEncodeInfo};

/// 是否输出 GPU 诊断日志。
///
/// 在首次调用时读取 `PYROWAVE_GPU_DEBUG` 环境变量并缓存结果，用于控制
/// 显存类型枚举、调度与回读等诊断信息的输出。
pub(crate) fn debug_enabled() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("PYROWAVE_GPU_DEBUG").is_some())
}
