//! HT-PyroPaCo v2 原生 Vulkan Compute 编解码后端（直接复用 `uulan_pyrowave::gpu::GpuContext` 与外部互操作类型）。

mod decode;
mod encode;
mod vk_util;

pub use decode::GpuDecoder;
pub use encode::{GpuBlockMeta, GpuEncoded, GpuEncoder, FRAME_CONTEXTS};
pub use uulan_pyrowave::gpu::{
    vk, DeviceFilter, ExternalImage, ExternalImageDesc, ExternalMemoryHandle, ExternalPlaneView,
    ExternalQueueRef, ExternalSemaphoreHandle, ExternalSync, GpuContext, GpuInfo, GpuSyncOp,
    GpuSyncPoint, GpuTdcFrame,
};
