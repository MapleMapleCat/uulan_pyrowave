//! 共享 Vulkan 设备、队列、采样器、描述符/管线布局与 compute 管线。
//!
//! 整个进程通常通过 [`GpuContext::shared`] 共享同一个 [`GpuContext`]（也可按
//! [`DeviceFilter`] / DXGI LUID 创建匹配特定 GPU 的独立上下文）：实例、物理设备、
//! 逻辑设备、队列、采样器和全部静态管线均为不可变资源，可安全地被多路编码器/解码器共享。
//!
//! 工作区各自维护私有缓冲、描述符池与命令缓冲；队列提交通过 `submit_lock` /
//! `transfer_submit_lock` 仅在 `vkQueueSubmit` 期间串行化，fence 等待在锁外进行，
//! 因此多路流以及独立 `AsyncTransfer` 队列可以同时在途。
//!
//! 环境变量诊断开关：
//! - `UULAN_PIPELINE_PROBE`：启用 `VK_KHR_pipeline_executable_properties` 输出编译统计与 ISA；
//! - `UULAN_COUNTER_PROBE`：枚举 `VK_KHR_performance_query` 硬件计数器清单；
//! - `UULAN_PERF_QUERY` / `UULAN_PERF_STAGE`：采集指定阶段的硬件性能计数器；
//! - `PYROWAVE_WG`：覆盖诊断/探测用的 DWT workgroup 大小。

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::{khr, vk, Device, Entry, Instance};

use super::debug_enabled;
use super::shaders;
use crate::accel::Precision;
use crate::error::{Error, Result};

/// 一个 compute 阶段。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PipelineKind {
    /// 二维前向 DWT（后续层级，直接采样上一级 LL）。
    Dwt(Precision),
    /// 二维前向 DWT（首级输入：clamp `[0, 1]` + DC 平移 `-0.5`）。
    DwtDc(Precision),
    /// 8x8 量化 + RD。
    Quant,
    /// 二维逆 DWT（中间层级，写回上一级 LL）。
    Idwt(Precision),
    /// 二维逆 DWT（末级输出：加回 `+0.5` + clamp `[0, 1]` + 硬件裁剪）。
    IdwtFinal(Precision),
    /// GPU RDO：逐块统计。
    RdoAnalyze,
    /// GPU RDO：桶前缀和。
    RdoFinalize,
    /// GPU RDO：按阈值写 q。
    RdoResolve,
    /// GPU 熵打包。
    Pack,
    /// GPU 码流解析 + 反量化（`R16_SFLOAT` 存储图像变体）。
    DequantR16f,
    /// GPU 码流解析 + 反量化（`R32_SFLOAT` 存储图像变体）。
    DequantR32f,
    /// GPU 编码端 TDC 参考金字塔闭环更新（`R16_SFLOAT` 存储图像变体）。
    UpdateRefR16f,
    /// GPU 编码端 TDC 参考金字塔闭环更新（`R32_SFLOAT` 存储图像变体）。
    UpdateRefR32f,
    /// GPU 解码端 Cb/Cr → 交错 NV12 UV 打包。
    Nv12Uv,
    /// GPU 解码端 Y/Cb/Cr (BT.709 Limited) → 单平面 RGBA8 输出。
    YcbcrToRgba,
}

/// 预编译的全部静态 compute 管线句柄集合。
///
/// 句柄为 `vk::Pipeline::null()` 表示尚未创建，或设备不支持 `shaderFloat16` 时跳过的 `Precision::Fp16` 档位。
#[derive(Clone, Copy)]
pub(crate) struct Pipelines {
    /// 前向 DWT（中间层级），按 `Precision::as_u8()` 索引：`0 = Fp16`、`1 = Mixed`、`2 = Fp32`。
    pub(crate) dwt: [vk::Pipeline; 3],
    /// 前向 DWT（首级输入：融合 `[0, 1]` 钳位与 `-0.5` DC 平移），按 `Precision` 索引。
    pub(crate) dwt_dc: [vk::Pipeline; 3],
    /// 8×8 自适应量化与 RD 统计管线。
    pub(crate) quant: vk::Pipeline,
    /// 逆 DWT（中间层级，写回上一级 LL），按 `Precision` 索引。
    pub(crate) idwt: [vk::Pipeline; 3],
    /// 逆 DWT（末级输出：融合 `+0.5` DC 恢复、`[0, 1]` 钳位与裁剪），按 `Precision` 索引。
    pub(crate) idwt_final: [vk::Pipeline; 3],
    /// GPU RDO 阶段 1：逐块统计率失真斜率直方图。
    pub(crate) rdo_analyze: vk::Pipeline,
    /// GPU RDO 阶段 2：2048 桶前缀和并定位全局 λ 阈值。
    pub(crate) rdo_finalize: vk::Pipeline,
    /// GPU RDO 阶段 3：按全局阈值写回各块量化步长索引 `q`。
    pub(crate) rdo_resolve: vk::Pipeline,
    /// GPU 熵打包管线。
    pub(crate) pack: vk::Pipeline,
    /// GPU 解码端熵解包与反量化管线（`R16_SFLOAT`）。
    pub(crate) dequant_r16f: vk::Pipeline,
    /// GPU 解码端熵解包与反量化管线（`R32_SFLOAT`）。
    pub(crate) dequant_r32f: vk::Pipeline,
    /// GPU 编码端 TDC 参考金字塔更新管线（`R16_SFLOAT`）。
    pub(crate) update_ref_r16f: vk::Pipeline,
    /// GPU 编码端 TDC 参考金字塔更新管线（`R32_SFLOAT`）。
    pub(crate) update_ref_r32f: vk::Pipeline,
    /// GPU 解码端 Cb/Cr → NV12 UV 交织打包管线。
    pub(crate) nv12_uv: vk::Pipeline,
    /// GPU 解码端 Y/Cb/Cr → RGBA8 输出管线。
    pub(crate) ycbcr_to_rgba: vk::Pipeline,
}

impl Pipelines {
    /// 构造全部句柄为 `null` 的占位集合，便于部分初始化失败时由 `GpuContext::drop` 安全跳过未创建项。
    const fn null() -> Self {
        Self {
            dwt: [vk::Pipeline::null(); 3],
            dwt_dc: [vk::Pipeline::null(); 3],
            quant: vk::Pipeline::null(),
            idwt: [vk::Pipeline::null(); 3],
            idwt_final: [vk::Pipeline::null(); 3],
            rdo_analyze: vk::Pipeline::null(),
            rdo_finalize: vk::Pipeline::null(),
            rdo_resolve: vk::Pipeline::null(),
            pack: vk::Pipeline::null(),
            dequant_r16f: vk::Pipeline::null(),
            dequant_r32f: vk::Pipeline::null(),
            update_ref_r16f: vk::Pipeline::null(),
            update_ref_r32f: vk::Pipeline::null(),
            nv12_uv: vk::Pipeline::null(),
            ycbcr_to_rgba: vk::Pipeline::null(),
        }
    }

    /// 全部管线句柄，供 Drop 统一销毁。
    fn all(&self) -> [vk::Pipeline; 23] {
        [
            self.dwt[0],
            self.dwt[1],
            self.dwt[2],
            self.dwt_dc[0],
            self.dwt_dc[1],
            self.dwt_dc[2],
            self.quant,
            self.idwt[0],
            self.idwt[1],
            self.idwt[2],
            self.idwt_final[0],
            self.idwt_final[1],
            self.idwt_final[2],
            self.rdo_analyze,
            self.rdo_finalize,
            self.rdo_resolve,
            self.pack,
            self.dequant_r16f,
            self.dequant_r32f,
            self.update_ref_r16f,
            self.update_ref_r32f,
            self.nv12_uv,
            self.ycbcr_to_rgba,
        ]
    }

    /// 按阶段取对应管线（若设备无 FP16 管线则自动回退到 Mixed）。
    fn get(&self, kind: PipelineKind) -> vk::Pipeline {
        let pick = |arr: [vk::Pipeline; 3], p: Precision| {
            let h = arr[p.as_u8() as usize];
            if h != vk::Pipeline::null() {
                h
            } else {
                arr[Precision::Mixed.as_u8() as usize]
            }
        };
        match kind {
            PipelineKind::Dwt(p) => pick(self.dwt, p),
            PipelineKind::DwtDc(p) => pick(self.dwt_dc, p),
            PipelineKind::Quant => self.quant,
            PipelineKind::Idwt(p) => pick(self.idwt, p),
            PipelineKind::IdwtFinal(p) => pick(self.idwt_final, p),
            PipelineKind::RdoAnalyze => self.rdo_analyze,
            PipelineKind::RdoFinalize => self.rdo_finalize,
            PipelineKind::RdoResolve => self.rdo_resolve,
            PipelineKind::Pack => self.pack,
            PipelineKind::DequantR16f => self.dequant_r16f,
            PipelineKind::DequantR32f => self.dequant_r32f,
            PipelineKind::UpdateRefR16f => self.update_ref_r16f,
            PipelineKind::UpdateRefR32f => self.update_ref_r32f,
            PipelineKind::Nv12Uv => self.nv12_uv,
            PipelineKind::YcbcrToRgba => self.ycbcr_to_rgba,
        }
    }
}

/// 设备选择过滤条件（对齐原版 `pyrowave_create_device_by_compat`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceFilter {
    /// 非零时匹配 `vendorID`。
    pub vendor_id: u32,
    /// 非零时匹配 `deviceID`。
    pub device_id: u32,
    /// 非 `None` 时匹配 `VkPhysicalDeviceIDProperties::deviceUUID`。
    pub device_uuid: Option<[u8; 16]>,
    /// 非 `None` 时匹配 `VkPhysicalDeviceIDProperties::driverUUID`。
    pub driver_uuid: Option<[u8; 16]>,
    /// 非 `None` 时匹配 `VkPhysicalDeviceIDProperties::deviceLUID`（Windows D3D11/D3D12 互操作）。
    pub device_luid: Option<[u8; 8]>,
}

/// 单次 `vkQueueSubmit` 的信号量同步依赖（同时支持二值信号量与 Vulkan 1.2 Timeline Semaphore）。
///
/// # 契约
/// - `wait_semaphores` 与 `wait_stages` 必须等长，一一对应；
/// - 若存在任意非零的 `wait_values` 或 `signal_values`，则提交时附加
///   `VkTimelineSemaphoreSubmitInfo`；此时数组须与对应信号量列表等长，且其中
///   混用的二值信号量对应槽位按 Vulkan 规范填 `0` 占位。
#[derive(Clone, Copy, Default)]
pub(crate) struct SubmitSync<'a> {
    /// 提交执行前需等待的信号量列表。
    pub wait_semaphores: &'a [vk::Semaphore],
    /// 与 `wait_semaphores` 一一对应的目标等待管线阶段掩码。
    pub wait_stages: &'a [vk::PipelineStageFlags],
    /// 与 `wait_semaphores` 一一对应的 timeline 等待值；全 `0` 表示纯二值等待，无需 `TimelineSemaphoreSubmitInfo`。
    pub wait_values: &'a [u64],
    /// 提交完成后触发的信号量列表。
    pub signal_semaphores: &'a [vk::Semaphore],
    /// 与 `signal_semaphores` 一一对应的 timeline 触发值；全 `0` 表示纯二值触发。
    pub signal_values: &'a [u64],
}

/// GPU 身份、队列拓扑与互操作能力，供日志/基准与外部互操作查询。
#[derive(Clone, Debug)]
pub struct GpuInfo {
    /// 设备名（例如 `Intel(R) Arc(TM) 130T GPU`）。
    pub device_name: String,
    /// PCI 厂商 ID。
    pub vendor_id: u32,
    /// PCI 设备 ID。
    pub device_id: u32,
    /// Vulkan API 版本 `(major, minor, patch)`。
    pub api_version: (u32, u32, u32),
    /// 驱动版本号（厂商自定义编码）。
    pub driver_version: u32,
    /// 驱动 ID（Vulkan 1.2）。
    pub driver_id: vk::DriverId,
    /// 设备 UUID。
    pub device_uuid: [u8; 16],
    /// 驱动 UUID。
    pub driver_uuid: [u8; 16],
    /// 设备 LUID（Windows 上与 DXGI `AdapterLuid` 对应）。
    pub device_luid: Option<[u8; 8]>,
    /// 时间戳 tick 对应的纳秒数。
    pub timestamp_period: f32,
    /// 队列支持的时间戳位数；0 表示不支持 `vkCmdWriteTimestamp`。
    pub timestamp_valid_bits: u32,
    /// 为 DWT/IDWT tile 内核选定的 workgroup 线程数。
    pub workgroup_size: u32,
    /// 是否存在独立的 `AsyncTransfer` 队列族（与主计算队列不同族）。
    pub has_async_transfer: bool,
    /// 设备是否暴露独立的 `AsyncCompute` 队列族。
    pub has_async_compute: bool,
    /// 是否启用了 Vulkan 1.2 Timeline Semaphore。
    pub timeline_semaphore: bool,
    /// 是否启用了平台外部显存互操作扩展（Win32 HANDLE / POSIX FD）。
    pub external_memory: bool,
    /// 是否启用了平台外部信号量互操作扩展（Win32 HANDLE / POSIX FD）。
    pub external_semaphore: bool,
    /// 是否启用了 DMA-BUF + DRM format modifier 扩展（Linux）。
    pub drm_format_modifier: bool,
    /// 是否启用了 Vulkan 1.2 `shaderFloat16`（用于 `Precision::Fp16` 全 FP16 算术）。
    pub shader_float16: bool,
    /// 是否启用了 `VK_KHR_video_encode_queue`（用于 NVIDIA Windows D3D11/D3D12 多平面 NV12 视频布局互操作）。
    pub video_encode_queue: bool,
    /// 是否启用了 `VK_KHR_video_maintenance1`（允许 `VIDEO_PROFILE_INDEPENDENT_KHR` 标志）。
    pub video_maintenance1: bool,
}

/// 进程级或按设备过滤条件创建的 Vulkan 上下文。
///
/// 集中持有实例、物理/逻辑设备、队列、不可变采样器、描述符/管线布局与全部 compute 管线。
/// `Drop` 会在 `device_wait_idle` 后按依赖逆序销毁所有 Vulkan 对象与逻辑设备、实例，
/// 最后释放 `_entry` 持有的动态加载器句柄。
pub struct GpuContext {
    /// 动态加载的 Vulkan loader 入口（保持 `vulkan-1.dll`/`libvulkan.so` 在 `destroy_instance` 之后才卸载）。
    _entry: Entry,
    /// Vulkan 1.2 实例句柄。
    instance: Instance,
    /// 选中的物理设备句柄。
    physical_device: vk::PhysicalDevice,
    /// 逻辑设备句柄（供同 crate 缓冲/图像/工作区调用设备级 Vulkan 命令）。
    pub(crate) device: Device,
    /// 主计算队列（至少支持 `COMPUTE` 与 `TRANSFER`）。
    queue: vk::Queue,
    /// 主计算队列所属队列族索引。
    queue_family: u32,
    /// 独立 DMA 拷贝队列；若设备无专用 transfer 族则与主队列相同。
    transfer_queue: vk::Queue,
    /// 专用 transfer 队列族索引（无独立族时等于 `queue_family`）。
    transfer_queue_family: u32,
    /// 缓存的物理设备显存类型与堆属性（用于快速查表分配缓冲/图像显存）。
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// 设备身份、队列拓扑与互操作/精度能力摘要。
    pub(crate) info: GpuInfo,
    /// DWT/iDWT 硬件镜像边界采样器（`MIRRORED_REPEAT` + `NEAREST`）。
    pub(crate) mirror_sampler: vk::Sampler,
    /// Quant 越界补零采样器（`CLAMP_TO_BORDER` + `FLOAT_TRANSPARENT_BLACK`）。
    pub(crate) border_sampler: vk::Sampler,
    /// 前置 Scaler 线性钳位采样器（`LINEAR` + `CLAMP_TO_EDGE`）。
    pub(crate) linear_clamp_sampler: vk::Sampler,
    /// DWT/iDWT 描述符集布局：binding 0 = combined image sampler，binding 1 = storage image。
    pub(crate) dwt_set_layout: vk::DescriptorSetLayout,
    /// DWT/iDWT 管线布局（绑定 `dwt_set_layout` + 32 B push constant）。
    pub(crate) dwt_pipeline_layout: vk::PipelineLayout,
    /// Quant 描述符集布局：binding 0 = combined image sampler，binding 1..=3 = storage buffer。
    pub(crate) quant_set_layout: vk::DescriptorSetLayout,
    /// Quant 管线布局（绑定 `quant_set_layout` + 64 B push constant）。
    pub(crate) quant_pipeline_layout: vk::PipelineLayout,
    /// Dequant 描述符集布局：binding 0..=1 = storage buffer，binding 2 = storage image。
    pub(crate) dequant_set_layout: vk::DescriptorSetLayout,
    /// Dequant 管线布局（绑定 `dequant_set_layout` + 32 B push constant）。
    pub(crate) dequant_pipeline_layout: vk::PipelineLayout,
    /// RDO/打包使用的 9 槽 storage buffer 描述符集布局。
    pub(crate) wide_set_layout: vk::DescriptorSetLayout,
    /// RDO/打包管线布局（绑定 `wide_set_layout` + 16 B push constant）。
    pub(crate) wide_pipeline_layout: vk::PipelineLayout,
    /// 前置 Scaler 描述符集布局（binding 0..=6：采样图像、采样器、存储图像、权重 SSBO、UBO、输出平面）。
    pub(crate) scaler_set_layout: vk::DescriptorSetLayout,
    /// 前置 Scaler 管线布局（绑定 `scaler_set_layout` + 64 B push constant）。
    pub(crate) scaler_pipeline_layout: vk::PipelineLayout,
    /// 解码端 NV12 UV 交织打包描述符集布局（3 个 `STORAGE_IMAGE`）。
    pub(crate) nv12_uv_set_layout: vk::DescriptorSetLayout,
    /// 解码端 NV12 UV 交织打包管线布局。
    pub(crate) nv12_uv_pipeline_layout: vk::PipelineLayout,
    /// 解码端 Y/Cb/Cr → RGBA8 输出描述符集布局（4 个 `STORAGE_IMAGE`）。
    pub(crate) ycbcr_to_rgba_set_layout: vk::DescriptorSetLayout,
    /// 解码端 Y/Cb/Cr → RGBA8 输出管线布局。
    pub(crate) ycbcr_to_rgba_pipeline_layout: vk::PipelineLayout,
    /// 前置 Scaler 着色器模块（常驻以支持运行期按特化常量动态编译新变体）。
    scaler_module: vk::ShaderModule,
    /// 按特化常量 `(control, eotf, oetf, output_planes)` 延迟编译并缓存的 Scaler 管线表。
    scaler_pipelines: Mutex<HashMap<(u32, u32, u32, u32), vk::Pipeline>>,
    /// 启动时一次性编译完成的 18 条编/解码静态 compute 管线。
    pipelines: Pipelines,
    /// 管线可执行属性查询（`VK_KHR_pipeline_executable_properties`）。
    /// 只在 `UULAN_PIPELINE_PROBE` 置位且驱动支持时创建。
    probe: Option<khr::pipeline_executable_properties::Device>,
    /// 硬件性能计数器会话（`VK_KHR_performance_query`）。
    /// 只在 `UULAN_PERF_QUERY` 置位且驱动支持时创建。
    perf: Option<PerfCounters>,
    /// 是否支持按管线指定 `requiredSubgroupSize = 16`（`VK_EXT_subgroup_size_control`）。
    subgroup_size_16: bool,
    /// 是否支持按管线指定 `requiredSubgroupSize = 32`（`VK_EXT_subgroup_size_control`）。
    subgroup_size_32: bool,
    /// 设备默认子组宽度（无 `EXT_subgroup_size_control` 时用于回退单 subgroup 管线）。
    default_subgroup_size: u32,
    /// 主计算队列提交互斥锁：`vkQueueSubmit` 要求队列外部同步，锁仅包住提交本身。
    submit_lock: Mutex<()>,
    /// 独立 AsyncTransfer 队列的提交锁（与主队列不同族时使用，避免阻塞计算提交）。
    transfer_submit_lock: Mutex<()>,
    /// 设备进入 `ERROR_DEVICE_LOST` 后置位，防止后续 `Drop` / `wait_idle` 在驱动复位期间无限阻塞。
    device_lost: AtomicBool,
}

// SAFETY: Vulkan 实例、设备、队列、管线与布局句柄均为线程安全的不透明句柄；
// 需外部同步的队列提交由 `submit_lock` / `transfer_submit_lock` 串行化，动态编译的
// `scaler_pipelines` 由互斥锁保护，而缓冲/命令池/描述符池均归各工作区私有。
unsafe impl Send for GpuContext {}
unsafe impl Sync for GpuContext {}

/// 进程级共享 [`GpuContext`] 的一次性初始化状态。
enum Shared {
    /// 初始化成功并缓存共享实例。
    Ready(Arc<GpuContext>),
    /// 首次初始化失败的错误消息（缓存以避免后续每帧重复加载和探测设备）。
    Failed(String),
}

/// 进程级共享上下文缓存。
static SHARED: OnceLock<Shared> = OnceLock::new();

impl GpuContext {
    /// 返回进程级共享上下文；首次调用时初始化。
    ///
    /// 初始化失败会被缓存，后续调用立即返回同一个错误，避免每帧重试
    /// 创建 Vulkan 设备。
    pub fn shared() -> Result<Arc<Self>> {
        match SHARED.get_or_init(|| match Self::new_with_filter(DeviceFilter::default()) {
            Ok(context) => Shared::Ready(Arc::new(context)),
            Err(error) => Shared::Failed(error.to_string()),
        }) {
            Shared::Ready(context) => Ok(context.clone()),
            Shared::Failed(message) => Err(Error::Gpu(message.clone())),
        }
    }

    /// 按设备过滤条件创建独立上下文（用于按 DXGI LUID / UUID 匹配同一张 GPU）。
    pub fn for_compat(filter: DeviceFilter) -> Result<Arc<Self>> {
        Ok(Arc::new(Self::new_with_filter(filter)?))
    }

    /// 按 Windows DXGI 适配器 LUID 创建匹配同一块 GPU 的上下文。
    pub fn for_luid(luid: [u8; 8]) -> Result<Arc<Self>> {
        Self::for_compat(DeviceFilter {
            device_luid: Some(luid),
            ..Default::default()
        })
    }

    /// 按 Windows DXGI 适配器 LUID 获取上下文：若进程级共享上下文已位于同一 GPU 则直接复用，
    /// 否则按 LUID 创建独立上下文，避免同卡场景下重复创建 Vulkan 设备。
    pub fn for_luid_or_shared(luid: [u8; 8]) -> Result<Arc<Self>> {
        if let Ok(shared) = Self::shared() {
            if shared.info.device_luid == Some(luid) {
                return Ok(shared);
            }
        }
        Self::for_luid(luid)
    }

    /// 查询当前设备是否完整支持平台外部纹理 + 外部信号量零拷贝互操作
    /// （对齐原版 `pyrowave_device_confirm_interop_support`）。
    ///
    /// 除检查扩展与 Timeline Semaphore 特性已启用外，还会实际查询物理设备对具体外部句柄类型的
    /// `IMPORTABLE` 支持情况：
    /// - Windows：验证 `OPAQUE_WIN32`（二值与 Timeline）及 `D3D12_FENCE` 信号量可导入，且
    ///   `D3D11_TEXTURE`、`D3D12_RESOURCE`、`OPAQUE_WIN32` 外部显存支持 `R8_UNORM` `OPTIMAL`
    ///   图像的 `SAMPLED | STORAGE` 用途；
    /// - Unix：验证 `OPAQUE_FD` Timeline 信号量可导入。
    pub fn confirm_interop_support(&self) -> bool {
        if !self.info.external_memory
            || !self.info.external_semaphore
            || !self.info.timeline_semaphore
        {
            return false;
        }
        #[cfg(windows)]
        {
            let check_sem = |handle_type: vk::ExternalSemaphoreHandleTypeFlags,
                             sem_type: Option<vk::SemaphoreType>|
             -> bool {
                let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                    .semaphore_type(sem_type.unwrap_or(vk::SemaphoreType::BINARY));
                let mut sem_info =
                    vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(handle_type);
                if sem_type.is_some() {
                    sem_info = sem_info.push_next(&mut type_info);
                }
                let mut props = vk::ExternalSemaphoreProperties::default();
                unsafe {
                    self.instance.get_physical_device_external_semaphore_properties(
                        self.physical_device,
                        &sem_info,
                        &mut props,
                    );
                }
                props
                    .external_semaphore_features
                    .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE)
            };
            if !check_sem(
                vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32,
                Some(vk::SemaphoreType::BINARY),
            ) || !check_sem(
                vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32,
                Some(vk::SemaphoreType::TIMELINE),
            ) || !check_sem(vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE, None)
            {
                return false;
            }
            for handle_type in [
                vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE,
                vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE,
                vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32,
            ] {
                let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
                    .handle_type(handle_type);
                let fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(vk::Format::R8_UNORM)
                    .ty(vk::ImageType::TYPE_2D)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE)
                    .push_next(&mut ext_info);
                let mut ext_props = vk::ExternalImageFormatProperties::default();
                let mut props2 = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
                if unsafe {
                    self.instance.get_physical_device_image_format_properties2(
                        self.physical_device,
                        &fmt_info,
                        &mut props2,
                    )
                }
                .is_err()
                {
                    return false;
                }
                if !ext_props
                    .external_memory_properties
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                {
                    return false;
                }
            }
            true
        }
        #[cfg(unix)]
        {
            let mut sem_info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE);
            sem_info = sem_info.push_next(&mut type_info);
            let mut props = vk::ExternalSemaphoreProperties::default();
            unsafe {
                self.instance.get_physical_device_external_semaphore_properties(
                    self.physical_device,
                    &sem_info,
                    &mut props,
                );
            }
            props
                .external_semaphore_features
                .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE)
        }
        #[cfg(not(any(windows, unix)))]
        {
            false
        }
    }

    /// 设备信息。
    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    /// Vulkan 实例句柄。
    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    /// 物理设备句柄。
    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    /// 逻辑设备。
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// compute 队列族。
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// 专用 AsyncTransfer 队列族（无独立 transfer 族时等于 `queue_family()`）。
    pub fn transfer_queue_family(&self) -> u32 {
        self.transfer_queue_family
    }

    /// 是否存在与主计算队列族不同的专用 AsyncTransfer 队列。
    pub fn has_dedicated_transfer_queue(&self) -> bool {
        self.transfer_queue_family != self.queue_family
    }

    /// 需要 `CONCURRENT` 跨队列共享图像时的队列族数组。
    pub(crate) fn concurrent_queue_families(&self) -> Option<[u32; 2]> {
        self.has_dedicated_transfer_queue()
            .then_some([self.queue_family, self.transfer_queue_family])
    }

    /// DWT/iDWT 镜像采样器。
    pub(crate) fn mirror_sampler(&self) -> vk::Sampler {
        self.mirror_sampler
    }

    /// Quant 越界补零采样器。
    pub(crate) fn border_sampler(&self) -> vk::Sampler {
        self.border_sampler
    }

    /// 前置 Scaler 线性钳位采样器。
    pub(crate) fn linear_clamp_sampler(&self) -> vk::Sampler {
        self.linear_clamp_sampler
    }

    /// 前置 Scaler 描述符集布局。
    pub(crate) fn scaler_set_layout(&self) -> vk::DescriptorSetLayout {
        self.scaler_set_layout
    }

    /// 前置 Scaler 管线布局。
    pub(crate) fn scaler_pipeline_layout(&self) -> vk::PipelineLayout {
        self.scaler_pipeline_layout
    }

    /// NV12 UV 打包描述符集布局。
    pub(crate) fn nv12_uv_set_layout(&self) -> vk::DescriptorSetLayout {
        self.nv12_uv_set_layout
    }

    /// NV12 UV 打包管线布局。
    pub(crate) fn nv12_uv_pipeline_layout(&self) -> vk::PipelineLayout {
        self.nv12_uv_pipeline_layout
    }

    /// Y/Cb/Cr → RGBA8 描述符集布局。
    pub(crate) fn ycbcr_to_rgba_set_layout(&self) -> vk::DescriptorSetLayout {
        self.ycbcr_to_rgba_set_layout
    }

    /// Y/Cb/Cr → RGBA8 管线布局。
    pub(crate) fn ycbcr_to_rgba_pipeline_layout(&self) -> vk::PipelineLayout {
        self.ycbcr_to_rgba_pipeline_layout
    }

    /// 按特化常量 `(control, eotf, oetf, output_planes)` 获取或按需编译前置 Scaler 管线。
    ///
    /// 四个特化常量（`constant_id = 0..=3`）在管线编译期固化缩放控制标志、输入 EOTF、
    /// 输出 OETF 与目标平面数，消除着色器热循环内的动态分支；编译结果缓存在
    /// `self.scaler_pipelines` 中并在 `GpuContext::drop` 时统一销毁。
    pub(crate) fn scaler_pipeline(
        &self,
        control: u32,
        eotf: u32,
        oetf: u32,
        output_planes: u32,
    ) -> Result<vk::Pipeline> {
        let key = (control, eotf, oetf, output_planes);
        let mut cache = self
            .scaler_pipelines
            .lock()
            .map_err(|_| Error::Gpu("scaler pipeline cache poisoned".into()))?;
        if let Some(&pipeline) = cache.get(&key) {
            return Ok(pipeline);
        }
        let name = CString::new("main").expect("static entry point");
        let spec_vals = [control, eotf, oetf, output_planes];
        let spec_bytes: &[u8] = bytemuck::cast_slice(&spec_vals);
        let entries = [
            vk::SpecializationMapEntry::default()
                .constant_id(0)
                .offset(0)
                .size(4),
            vk::SpecializationMapEntry::default()
                .constant_id(1)
                .offset(4)
                .size(4),
            vk::SpecializationMapEntry::default()
                .constant_id(2)
                .offset(8)
                .size(4),
            vk::SpecializationMapEntry::default()
                .constant_id(3)
                .offset(12)
                .size(4),
        ];
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(spec_bytes);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.scaler_module)
            .name(&name)
            .specialization_info(&spec_info);
        let infos = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.scaler_pipeline_layout)];
        let pipeline = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &infos, None)
        }
        .map(|pipelines| pipelines[0])
        .map_err(|(_, e)| Error::Gpu(format!("vkCreateComputePipelines(scaler): {e:?}")))?;
        cache.insert(key, pipeline);
        Ok(pipeline)
    }

    /// DWT/iDWT 描述符集布局。
    pub(crate) fn dwt_set_layout(&self) -> vk::DescriptorSetLayout {
        self.dwt_set_layout
    }

    /// DWT/iDWT 管线布局。
    pub(crate) fn dwt_pipeline_layout(&self) -> vk::PipelineLayout {
        self.dwt_pipeline_layout
    }

    /// Quant 描述符集布局。
    pub(crate) fn quant_set_layout(&self) -> vk::DescriptorSetLayout {
        self.quant_set_layout
    }

    /// Quant 管线布局。
    pub(crate) fn quant_pipeline_layout(&self) -> vk::PipelineLayout {
        self.quant_pipeline_layout
    }

    /// Dequant 描述符集布局。
    pub(crate) fn dequant_set_layout(&self) -> vk::DescriptorSetLayout {
        self.dequant_set_layout
    }

    /// Dequant 管线布局。
    pub(crate) fn dequant_pipeline_layout(&self) -> vk::PipelineLayout {
        self.dequant_pipeline_layout
    }

    /// RDO/打包使用的 9 槽描述符布局。
    pub(crate) fn wide_set_layout(&self) -> vk::DescriptorSetLayout {
        self.wide_set_layout
    }

    /// RDO/打包管线布局。
    pub(crate) fn wide_pipeline_layout(&self) -> vk::PipelineLayout {
        self.wide_pipeline_layout
    }

    /// 按阶段取管线。
    pub(crate) fn pipeline(&self, kind: PipelineKind) -> vk::Pipeline {
        self.pipelines.get(kind)
    }

    /// 把请求的精度档位解析为当前设备实际可运行的档位（不支持 `shaderFloat16` 时 `Fp16` 回退 `Mixed`）。
    pub fn effective_precision(&self, requested: Precision) -> Precision {
        match requested {
            Precision::Fp16 if !self.info.shader_float16 => Precision::Mixed,
            other => other,
        }
    }

    /// 硬件性能计数器会话（未启用时为 None）。
    pub(crate) fn perf(&self) -> Option<&PerfCounters> {
        self.perf.as_ref()
    }

    /// 在给定内存类型位图中找满足属性的类型。
    pub(crate) fn find_memory_type(
        &self,
        type_bits: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        (0..self.memory_properties.memory_type_count).find(|&index| {
            type_bits & (1 << index) != 0
                && self.memory_properties.memory_types[index as usize]
                    .property_flags
                    .contains(properties)
        })
    }

    /// 提交一个命令缓冲并等待 fence，然后重置 fence。
    ///
    /// 队列锁只覆盖 `vkQueueSubmit`；等待期间允许其他工作区提交。
    pub(crate) fn submit_and_wait(
        &self,
        command_buffer: vk::CommandBuffer,
        fence: vk::Fence,
    ) -> Result<()> {
        self.submit_and_wait_batch(&[command_buffer], fence)
    }

    /// 在一次 `vkQueueSubmit` 中提交多个命令缓冲并按提交顺序执行。
    pub(crate) fn submit_and_wait_batch(
        &self,
        command_buffers: &[vk::CommandBuffer],
        fence: vk::Fence,
    ) -> Result<()> {
        self.submit_compute_async(command_buffers, &SubmitSync::default(), fence)?;
        self.wait_and_reset_fence(fence)
    }

    /// 异步提交到主 Compute 队列（支持二值/Timeline 信号量等待与触发）。
    pub(crate) fn submit_compute_async(
        &self,
        command_buffers: &[vk::CommandBuffer],
        sync: &SubmitSync<'_>,
        fence: vk::Fence,
    ) -> Result<()> {
        let _guard = self
            .submit_lock
            .lock()
            .map_err(|_| Error::Gpu("Vulkan submit lock poisoned".into()))?;
        self.submit_to_queue_locked(self.queue, command_buffers, sync, fence, true)
    }

    /// 在主计算队列提交锁保护下提交外部自录的 `VkSubmitInfo`。
    ///
    /// 复用共享 [`GpuContext`] 自行提交外部互操作命令缓冲时，应通过此方法而非直接调用
    /// `device().queue_submit`，以满足 Vulkan 对同一 `VkQueue` 的外部同步要求。
    ///
    /// # Safety
    /// 调用方须保证 `submits` 中引用的命令缓冲、信号量、pNext 链与 `fence` 均有效且合法。
    pub unsafe fn queue_submit_compute(
        &self,
        submits: &[vk::SubmitInfo<'_>],
        fence: vk::Fence,
    ) -> Result<()> {
        let _guard = self
            .submit_lock
            .lock()
            .map_err(|_| Error::Gpu("Vulkan submit lock poisoned".into()))?;
        unsafe { self.device.queue_submit(self.queue, submits, fence) }
            .map_err(|e| Error::Gpu(format!("vkQueueSubmit: {e:?}")))?;
        Ok(())
    }

    /// 异步提交到专用 AsyncTransfer 队列（若无独立 transfer 族则走主队列）。
    pub(crate) fn submit_transfer_async(
        &self,
        command_buffers: &[vk::CommandBuffer],
        sync: &SubmitSync<'_>,
        fence: vk::Fence,
    ) -> Result<()> {
        if self.has_dedicated_transfer_queue() {
            let _guard = self
                .transfer_submit_lock
                .lock()
                .map_err(|_| Error::Gpu("Vulkan transfer submit lock poisoned".into()))?;
            self.submit_to_queue_locked(self.transfer_queue, command_buffers, sync, fence, false)
        } else {
            let _guard = self
                .submit_lock
                .lock()
                .map_err(|_| Error::Gpu("Vulkan submit lock poisoned".into()))?;
            self.submit_to_queue_locked(self.queue, command_buffers, sync, fence, false)
        }
    }

    /// 在调用方已持有对应队列提交锁的前提下执行 `vkQueueSubmit`。
    ///
    /// # 契约与实现细节
    /// - **外部同步**：Vulkan 规范要求对同一 `vk::Queue` 的 `vkQueueSubmit` 互斥调用，
    ///   调用方必须先锁定 `submit_lock`（`self.queue`）或 `transfer_submit_lock`（`self.transfer_queue`）；
    /// - **Timeline Semaphore**：仅当 `wait_values` 或 `signal_values` 中存在非零项时才挂载
    ///   `VkTimelineSemaphoreSubmitInfo`，纯二值或无信号量提交保持零开销；
    /// - **性能查询**：仅在主计算队列且 `attach_perf == true` 时挂载单遍 `PerformanceQuerySubmitInfoKHR`
    ///   （`counter_pass_index = 0`）。
    fn submit_to_queue_locked(
        &self,
        queue: vk::Queue,
        command_buffers: &[vk::CommandBuffer],
        sync: &SubmitSync<'_>,
        fence: vk::Fence,
        attach_perf: bool,
    ) -> Result<()> {
        let mut perf_submit = vk::PerformanceQuerySubmitInfoKHR::default().counter_pass_index(0);
        let has_timeline =
            sync.wait_values.iter().any(|&v| v != 0) || sync.signal_values.iter().any(|&v| v != 0);
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default();
        if has_timeline {
            if !sync.wait_values.is_empty() {
                timeline_info = timeline_info.wait_semaphore_values(sync.wait_values);
            }
            if !sync.signal_values.is_empty() {
                timeline_info = timeline_info.signal_semaphore_values(sync.signal_values);
            }
        }
        let mut submit = vk::SubmitInfo::default().command_buffers(command_buffers);
        if !sync.wait_semaphores.is_empty() {
            submit = submit
                .wait_semaphores(sync.wait_semaphores)
                .wait_dst_stage_mask(sync.wait_stages);
        }
        if !sync.signal_semaphores.is_empty() {
            submit = submit.signal_semaphores(sync.signal_semaphores);
        }
        if has_timeline {
            submit = submit.push_next(&mut timeline_info);
        }
        if attach_perf && self.perf.is_some() {
            submit = submit.push_next(&mut perf_submit);
        }
        let submits = [submit];
        // SAFETY: 调用方已持有该 `queue` 对应的提交锁，且 `command_buffers`、信号量、
        // `fence` 与 `pNext` 链上各结构体在 `queue_submit` 返回前保持有效。
        if self.device_lost.load(Ordering::Acquire) {
            return Err(Error::Gpu("vkQueueSubmit: ERROR_DEVICE_LOST (cached)".into()));
        }
        unsafe { self.device.queue_submit(queue, &submits, fence) }.map_err(|e| {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.device_lost.store(true, Ordering::Release);
            }
            Error::Gpu(format!("vkQueueSubmit: {e:?}"))
        })?;
        Ok(())
    }

    /// 阻塞等待单个 fence 触发（5 秒超时保护）并立即将其重置为 unsignaled 状态以供下次提交复用。
    pub(crate) fn wait_and_reset_fence(&self, fence: vk::Fence) -> Result<()> {
        if self.device_lost.load(Ordering::Acquire) {
            return Err(Error::Gpu("vkWaitForFences: ERROR_DEVICE_LOST (cached)".into()));
        }
        const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;
        // SAFETY: `fence` 由 `self.device` 创建且未被其他线程并发销毁。
        unsafe { self.device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) }.map_err(|e| {
            if e == vk::Result::ERROR_DEVICE_LOST || e == vk::Result::TIMEOUT {
                self.device_lost.store(true, Ordering::Release);
            }
            Error::Gpu(format!("vkWaitForFences: {e:?}"))
        })?;
        unsafe { self.device.reset_fences(&[fence]) }.map_err(|e| {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.device_lost.store(true, Ordering::Release);
            }
            Error::Gpu(format!("vkResetFences: {e:?}"))
        })?;
        Ok(())
    }

    /// 打印每条管线的驱动统计，并把内部表示（Intel 上是 ISA 反汇编）落盘。
    ///
    /// 只在 `UULAN_PIPELINE_PROBE` 置位时运行。统计项通常包含寄存器数、
    /// spill 字节数、SIMD 宽度等，用来判断一个着色器是真的吃满算力还是
    /// 被占用率/本地内存拖住。
    fn probe_pipelines(&self) {
        let Some(probe) = self.probe.as_ref() else {
            return;
        };
        let out_dir = std::env::temp_dir().join("uulan-pipeline-probe");
        let _ = std::fs::create_dir_all(&out_dir);
        println!("[probe] 内部表示目录: {}", out_dir.display());
        self.probe_original_pack(probe, &out_dir);
        let stages: [(&str, vk::Pipeline); 21] = [
            ("dwt_fp16", self.pipelines.dwt[0]),
            ("dwt_mixed", self.pipelines.dwt[1]),
            ("dwt_fp32", self.pipelines.dwt[2]),
            ("dwt_dc_fp16", self.pipelines.dwt_dc[0]),
            ("dwt_dc_mixed", self.pipelines.dwt_dc[1]),
            ("dwt_dc_fp32", self.pipelines.dwt_dc[2]),
            ("quant", self.pipelines.quant),
            ("idwt_fp16", self.pipelines.idwt[0]),
            ("idwt_mixed", self.pipelines.idwt[1]),
            ("idwt_fp32", self.pipelines.idwt[2]),
            ("idwt_final_fp16", self.pipelines.idwt_final[0]),
            ("idwt_final_mixed", self.pipelines.idwt_final[1]),
            ("idwt_final_fp32", self.pipelines.idwt_final[2]),
            ("rdo_analyze", self.pipelines.rdo_analyze),
            ("rdo_finalize", self.pipelines.rdo_finalize),
            ("rdo_resolve", self.pipelines.rdo_resolve),
            ("pack", self.pipelines.pack),
            ("dequant_r16f", self.pipelines.dequant_r16f),
            ("dequant_r32f", self.pipelines.dequant_r32f),
            ("update_ref_r16f", self.pipelines.update_ref_r16f),
            ("update_ref_r32f", self.pipelines.update_ref_r32f),
        ];
        for (label, pipeline) in stages {
            if pipeline == vk::Pipeline::null() {
                continue;
            }
            self.probe_one(probe, label, pipeline, &out_dir);
        }
    }

    /// 打印一条管线的驱动统计。
    fn probe_one(
        &self,
        probe: &khr::pipeline_executable_properties::Device,
        label: &str,
        pipeline: vk::Pipeline,
        out_dir: &std::path::Path,
    ) {
        let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
        let properties = match unsafe { probe.get_pipeline_executable_properties(&info) } {
            Ok(properties) => properties,
            Err(e) => {
                println!("[probe] {label}: 查询可执行体失败 {e:?}");
                return;
            }
        };
        for (index, property) in properties.iter().enumerate() {
            let name = unsafe { CStr::from_ptr(property.name.as_ptr()) }.to_string_lossy();
            println!(
                "[probe] {label}[{index}] \"{name}\" stages={:?} subgroup={}",
                property.stages, property.subgroup_size
            );
            let executable = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipeline)
                .executable_index(index as u32);
            match unsafe { probe.get_pipeline_executable_statistics(&executable) } {
                Ok(statistics) => {
                    for statistic in statistics {
                        let key =
                            unsafe { CStr::from_ptr(statistic.name.as_ptr()) }.to_string_lossy();
                        // 联合体只能按 format 指定的成员读。
                        let value = unsafe {
                            match statistic.format {
                                vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                                    statistic.value.b32.to_string()
                                }
                                vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                                    statistic.value.u64.to_string()
                                }
                                vk::PipelineExecutableStatisticFormatKHR::INT64 => {
                                    statistic.value.i64.to_string()
                                }
                                vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => {
                                    format!("{:.3}", statistic.value.f64)
                                }
                                _ => "?".to_string(),
                            }
                        };
                        println!("[probe]   {key} = {value}");
                    }
                }
                Err(e) => println!("[probe]   统计查询失败 {e:?}"),
            }
            self.probe_write_representations(probe, &executable, label, index, out_dir);
        }
    }

    /// 用探针编译原版 PyroWave 的打包着色器，只比较静态指标（不派发）。
    ///
    /// 原版用 6 个 storage buffer + 48 B push constant，这里复用 8 槽布局
    /// （超集）并补一个 push constant 范围，然后用同样的 CAPTURE 标志建管线。
    fn probe_original_pack(
        &self,
        probe: &khr::pipeline_executable_properties::Device,
        out_dir: &std::path::Path,
    ) {
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(48)];
        let layouts = [self.wide_set_layout];
        let layout = match unsafe {
            self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            )
        } {
            Ok(layout) => layout,
            Err(e) => {
                println!("[probe] orig_pack: 创建布局失败 {e:?}");
                return;
            }
        };
        let module =
            match self.create_module(&shaders::to_words(shaders::ORIG_PACK_SPV), "orig_pack.spv") {
                Ok(module) => module,
                Err(e) => {
                    println!("[probe] orig_pack: 加载模块失败 {e:?}");
                    unsafe { self.device.destroy_pipeline_layout(layout, None) };
                    return;
                }
            };
        let name = CString::new("main").expect("static entry point");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&name);
        let infos = [vk::ComputePipelineCreateInfo::default()
            .flags(
                vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
                    | vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR,
            )
            .stage(stage)
            .layout(layout)];
        match unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &infos, None)
        } {
            Ok(pipelines) => {
                self.probe_one(probe, "orig_pack", pipelines[0], out_dir);
                unsafe { self.device.destroy_pipeline(pipelines[0], None) };
            }
            Err((_, e)) => println!("[probe] orig_pack: 建管线失败 {e:?}"),
        }
        unsafe {
            self.device.destroy_shader_module(module, None);
            self.device.destroy_pipeline_layout(layout, None);
        }
    }

    /// 取一条可执行体的全部内部表示并写盘（驱动可能给空）。
    fn probe_write_representations(
        &self,
        probe: &khr::pipeline_executable_properties::Device,
        executable: &vk::PipelineExecutableInfoKHR<'_>,
        label: &str,
        index: usize,
        out_dir: &std::path::Path,
    ) {
        let get = probe
            .fp()
            .get_pipeline_executable_internal_representations_khr;
        let mut count = 0u32;
        // 第一次只问数量；第二次让驱动填 data_size；第三次带缓冲取内容。
        let _ = unsafe { get(probe.device(), executable, &mut count, std::ptr::null_mut()) };
        if count == 0 {
            return;
        }
        let mut reps: Vec<vk::PipelineExecutableInternalRepresentationKHR<'static>> =
            std::iter::repeat_with(Default::default)
                .take(count as usize)
                .collect();
        let result = unsafe { get(probe.device(), executable, &mut count, reps.as_mut_ptr()) };
        if result != vk::Result::SUCCESS {
            println!("[probe]   内部表示查询失败 {result:?}");
            return;
        }
        let mut buffers: Vec<Vec<u8>> = Vec::with_capacity(reps.len());
        for rep in reps.iter() {
            buffers.push(vec![0u8; rep.data_size]);
        }
        for (rep, buffer) in reps.iter_mut().zip(buffers.iter_mut()) {
            rep.p_data = buffer.as_mut_ptr().cast();
        }
        let result = unsafe { get(probe.device(), executable, &mut count, reps.as_mut_ptr()) };
        if result != vk::Result::SUCCESS {
            println!("[probe]   内部表示读取失败 {result:?}");
            return;
        }
        for (ri, (rep, buffer)) in reps.iter().zip(buffers.iter()).enumerate() {
            if buffer.is_empty() || buffer[0] == 0 {
                continue;
            }
            let name = unsafe { CStr::from_ptr(rep.name.as_ptr()) }
                .to_string_lossy()
                .replace(['/', '\\', ' ', ':', '*', '?', '"', '<', '>', '|'], "_");
            let path = out_dir.join(format!("{label}_{index}_{ri}_{name}.txt"));
            match std::fs::write(&path, buffer) {
                Ok(()) => println!("[probe]   -> {}", path.display()),
                Err(e) => println!("[probe]   写 {} 失败: {e}", path.display()),
            }
        }
    }

    /// 枚举驱动暴露的硬件性能计数器（`VK_KHR_performance_query`）。
    ///
    /// 只打印能力清单：这台机器的 Intel 驱动虽然能枚举一千多个计数器，
    /// 但真正创建性能查询池并提交会直接 ERROR_DEVICE_LOST（单个 `GpuTime`
    /// 也一样），所以这里不启用采集。要做停顿级归因需要 Intel GPA 的
    /// 私有采样路径。
    fn probe_counters(
        entry: &Entry,
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        queue_family: u32,
    ) {
        let query = khr::performance_query::Instance::new(entry, instance);
        let count = match unsafe {
            query.enumerate_physical_device_queue_family_performance_query_counters_len(
                physical_device,
                queue_family,
            )
        } {
            Ok(count) => count,
            Err(e) => {
                println!("[counter] 枚举计数器失败 {e:?}");
                return;
            }
        };
        println!("[counter] 队列族 {queue_family} 暴露 {count} 个性能计数器（仅枚举）");
        if count == 0 {
            return;
        }
        let mut counters: Vec<vk::PerformanceCounterKHR<'_>> =
            std::iter::repeat_with(Default::default)
                .take(count)
                .collect();
        let mut descriptions: Vec<vk::PerformanceCounterDescriptionKHR<'_>> =
            std::iter::repeat_with(Default::default)
                .take(count)
                .collect();
        if unsafe {
            query.enumerate_physical_device_queue_family_performance_query_counters(
                physical_device,
                queue_family,
                &mut counters,
                &mut descriptions,
            )
        }
        .is_err()
        {
            return;
        }
        for wanted in [
            "XveActive",
            "XveStall",
            "XveThreadOccupancy",
            "ShaderMemoryAccesses",
            "ShaderAtomics",
            "ShaderBarriers",
            "GtiReadThroughput",
            "GtiWriteThroughput",
        ] {
            let found = descriptions.iter().position(|description| {
                let name = unsafe { CStr::from_ptr(description.name.as_ptr()) };
                name.to_string_lossy() == wanted
            });
            if let Some(index) = found {
                println!("[counter] #{index} {wanted}");
            }
        }
    }
}

/// 进程级性能计数器会话（`VK_KHR_performance_query`）。
///
/// 持有通过 `vkAcquireProfilingLockKHR` 获取的设备级 profiling 锁，在 `Drop` 时释放。
pub(crate) struct PerfCounters {
    /// `VK_KHR_performance_query` 设备级函数表。
    loader: khr::performance_query::Device,
    /// 已选中硬件计数器的驱动索引列表（传给 `VkQueryPoolPerformanceCreateInfoKHR`）。
    indices: Vec<u32>,
    /// 与 `indices` 一一对应的可读名称与单位标签（用于打印）。
    names: Vec<String>,
    /// 每个计数器的结果存储宽度（决定从原始查询字节流中拆包的字节数与类型）。
    storages: Vec<vk::PerformanceCounterStorageKHR>,
}

impl PerfCounters {
    /// 进程级性能计数器会话（`VK_KHR_performance_query`）。
    /// 枚举计数器、挑出需要的几项、查采集遍数并拿到 profiling 锁。
    ///
    /// `VK_INTEL_performance_query` 返回的是 metrics-discovery 的不透明报告
    /// 块，必须额外链接 MDAPI 才能解码；Khronos 的 KHR 扩展暴露同一批 Intel
    /// 硬件计数器，但带名字和存储宽度，所以采集走 KHR。
    fn new(
        entry: &Entry,
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        device: &Device,
        queue_family: u32,
    ) -> Option<Self> {
        let query = khr::performance_query::Instance::new(entry, instance);
        let count = unsafe {
            query.enumerate_physical_device_queue_family_performance_query_counters_len(
                physical_device,
                queue_family,
            )
        }
        .ok()?;
        if count == 0 {
            println!("[perf] 队列族 {queue_family} 没有性能计数器");
            return None;
        }
        let mut counters: Vec<vk::PerformanceCounterKHR<'_>> =
            std::iter::repeat_with(Default::default)
                .take(count)
                .collect();
        let mut descriptions: Vec<vk::PerformanceCounterDescriptionKHR<'_>> =
            std::iter::repeat_with(Default::default)
                .take(count)
                .collect();
        unsafe {
            query.enumerate_physical_device_queue_family_performance_query_counters(
                physical_device,
                queue_family,
                &mut counters,
                &mut descriptions,
            )
        }
        .ok()?;
        // 只挑能直接回答「pack 是等内存还是算力受限」的几项，且只取
        // FLOAT32 的——混合宽度时驱动会按 8 字节对齐 u64，紧凑拆包会错位。
        let wanted = ["XveActive", "XveStall", "XveThreadOccupancy"];
        let mut indices = Vec::new();
        let mut names = Vec::new();
        let mut storages = Vec::new();
        for (index, (counter, description)) in counters.iter().zip(descriptions.iter()).enumerate()
        {
            let name = unsafe { CStr::from_ptr(description.name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if wanted.contains(&name.as_str()) {
                indices.push(index as u32);
                names.push(format!("{name}[{:?}]", counter.unit));
                storages.push(counter.storage);
            }
        }
        if indices.is_empty() {
            println!("[perf] 未找到可用的计数器");
            return None;
        }
        let create = vk::QueryPoolPerformanceCreateInfoKHR::default()
            .queue_family_index(queue_family)
            .counter_indices(&indices);
        let passes = unsafe {
            query
                .get_physical_device_queue_family_performance_query_passes(physical_device, &create)
        };
        println!(
            "[perf] 选中 {} 个计数器 {:?}，需要 {passes} 遍采集",
            indices.len(),
            names
        );
        let loader = khr::performance_query::Device::new(instance, device);
        // 性能查询必须先拿 profiling 锁；不拿直接提交会丢设备。
        match unsafe {
            loader.acquire_profiling_lock(
                &vk::AcquireProfilingLockInfoKHR::default().timeout(u64::MAX),
            )
        } {
            Ok(()) => println!("[perf] profiling 锁已获取"),
            Err(e) => {
                println!("[perf] 获取 profiling 锁失败: {e:?}");
                return None;
            }
        }
        Some(Self {
            loader,
            indices,
            names,
            storages,
        })
    }
}

impl Drop for PerfCounters {
    /// 释放创建会话时获取的设备 profiling 锁，避免阻塞同设备其他进程或后续会话采样。
    fn drop(&mut self) {
        // SAFETY: 本实例构造成功即表示已成功调用 `acquire_profiling_lock`。
        unsafe { self.loader.release_profiling_lock() };
    }
}

impl PerfCounters {
    /// 按已选计数器创建一条查询的性能查询池。
    pub(crate) fn create_pool(&self, queue_family: u32, device: &Device) -> Option<vk::QueryPool> {
        let mut create = vk::QueryPoolPerformanceCreateInfoKHR::default()
            .queue_family_index(queue_family)
            .counter_indices(&self.indices);
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::PERFORMANCE_QUERY_KHR)
            .query_count(1)
            .push_next(&mut create);
        unsafe { device.create_query_pool(&info, None) }.ok()
    }

    /// 读取一条查询的全部计数器值。
    ///
    /// 结果按计数器声明顺序紧排，每个值的宽度由 `storages` 决定，所以这里
    /// 按字节读回再逐个拆包。
    pub(crate) fn read(&self, pool: vk::QueryPool, device: &Device) -> Vec<(String, f64)> {
        fn width(storage: vk::PerformanceCounterStorageKHR) -> usize {
            match storage {
                vk::PerformanceCounterStorageKHR::UINT32
                | vk::PerformanceCounterStorageKHR::INT32 => 4,
                _ => 8,
            }
        }
        let total: usize = self.storages.iter().copied().map(width).sum();
        let mut bytes = vec![0u8; total];
        let result = unsafe {
            (device.fp_v1_0().get_query_pool_results)(
                device.handle(),
                pool,
                0,
                1,
                total,
                bytes.as_mut_ptr().cast(),
                total as u64,
                vk::QueryResultFlags::empty(),
            )
        };
        if result != vk::Result::SUCCESS {
            // 解码端工作区也建了池但从不记录查询，这里静默跳过。
            if result != vk::Result::NOT_READY {
                println!("[perf] 读取查询结果失败: {result:?}");
            }
            return Vec::new();
        }
        let mut offset = 0usize;
        let mut out = Vec::with_capacity(self.names.len());
        for (name, storage) in self.names.iter().zip(self.storages.iter()) {
            let value = {
                match *storage {
                    vk::PerformanceCounterStorageKHR::UINT32 => {
                        let v = u32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        f64::from(v)
                    }
                    vk::PerformanceCounterStorageKHR::INT32 => {
                        let v = i32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        f64::from(v)
                    }
                    vk::PerformanceCounterStorageKHR::UINT64 => {
                        let v = u64::from_ne_bytes(bytes[offset..offset + 8].try_into().unwrap());
                        offset += 8;
                        v as f64
                    }
                    vk::PerformanceCounterStorageKHR::INT64 => {
                        let v = i64::from_ne_bytes(bytes[offset..offset + 8].try_into().unwrap());
                        offset += 8;
                        v as f64
                    }
                    _ => {
                        let v = f32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        f64::from(v)
                    }
                }
            };
            out.push((name.clone(), value));
        }
        out
    }
}

impl GpuContext {
    /// 等待设备空闲（销毁上下文或异常兜底时）。
    ///
    /// Vulkan 规范要求 `vkDeviceWaitIdle` 对设备上所有队列具备外部同步，因此按固定顺序
    /// （`submit_lock` → `transfer_submit_lock`）获取全部队列提交锁后再等待。
    pub(crate) fn wait_idle(&self) {
        let _compute_guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _transfer_guard = if self.has_dedicated_transfer_queue() {
            Some(
                self.transfer_submit_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            )
        } else {
            None
        };
        if self.device_lost.load(Ordering::Acquire) {
            return;
        }
        unsafe {
            if !self.device_lost.load(Ordering::Relaxed) {
                let _ = self.device.device_wait_idle();
            }
        }
    }

    /// 创建 Vulkan 1.2 实例、按 `filter` 筛选物理设备并探测能力、创建逻辑设备与全部静态管线。
    ///
    /// 初始化分为五个阶段：
    /// 1. 加载 Vulkan loader 并创建 Vulkan 1.2 实例；
    /// 2. 枚举物理设备，应用 [`DeviceFilter`]、硬性硬件下限与设备类型打分（独显 > 集显 > 虚拟 GPU > CPU），
    ///    同时识别独立的纯 DMA `AsyncTransfer` 与 `AsyncCompute` 队列族；
    /// 3. 探测 `VK_EXT_subgroup_size_control` 与环境变量触发的诊断扩展；
    /// 4. 校验必需特性（8/16 位存储与算术、无格式存储图像写、≥16 lane clustered subgroup），
    ///    按平台条件启用外部显存/信号量扩展并创建逻辑设备；
    /// 5. 先用 `null` 句柄构造半成品 `Self`，再依次创建采样器、布局与管线——这样任一步失败
    ///    提前返回 `Err` 时，[`Drop`] 会自动按逆序安全销毁已创建的 Vulkan 对象。
    fn new_with_filter(filter: DeviceFilter) -> Result<Self> {
        // SAFETY: 动态加载系统 Vulkan loader（`vulkan-1.dll` / `libvulkan.so.1`），由 `Self._entry` 维持生命周期。
        let entry = unsafe { Entry::load() }
            .map_err(|e| Error::Gpu(format!("cannot load Vulkan loader: {e}")))?;
        let app_name = CString::new("uulan-pyrowave").expect("static string");
        let engine_name = CString::new("uulan").expect("static string");
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(&engine_name)
            // 需要 Vulkan 1.2 的 8/16 位存储、Timeline Semaphore 与设备属性2。
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let probe_requested = std::env::var_os("UULAN_PIPELINE_PROBE").is_some();
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app_info),
                None,
            )
        }
        .map_err(|e| Error::Gpu(format!("vkCreateInstance: {e:?}")))?;

        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devices) => devices,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(Error::Gpu(format!("vkEnumeratePhysicalDevices: {e:?}")));
            }
        };

        // 阶段 2：按过滤条件与能力下限挑选最优 compute 物理设备（独显 > 集显 > 虚拟 GPU > CPU）。
        // 元组依次保存：(评分, 物理设备, 主计算队列族, 主队列属性, 传输队列族, 是否有异步计算族, 设备 ID 属性)。
        let mut best: Option<(
            u32,
            vk::PhysicalDevice,
            u32,
            vk::QueueFamilyProperties,
            u32,
            bool,
            vk::PhysicalDeviceIDProperties<'static>,
        )> = None;
        for physical in physical_devices {
            let mut id_props = vk::PhysicalDeviceIDProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
            unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
            let properties = props2.properties;

            if filter.vendor_id != 0 && properties.vendor_id != filter.vendor_id {
                continue;
            }
            if filter.device_id != 0 && properties.device_id != filter.device_id {
                continue;
            }
            if let Some(uuid) = filter.device_uuid {
                if id_props.device_uuid != uuid {
                    continue;
                }
            }
            if let Some(uuid) = filter.driver_uuid {
                if id_props.driver_uuid != uuid {
                    continue;
                }
            }
            if let Some(luid) = filter.device_luid {
                if id_props.device_luid_valid == vk::FALSE || id_props.device_luid != luid {
                    continue;
                }
            }

            let queues = unsafe { instance.get_physical_device_queue_family_properties(physical) };
            let Some((family, queue_properties)) = queues.iter().enumerate().find(|(_, q)| {
                q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.queue_count > 0
            }) else {
                continue;
            };
            // 优先选不含 GRAPHICS/COMPUTE 的纯 DMA Transfer 队列族，其次不含 GRAPHICS 的 Transfer 族。
            let transfer_family = queues
                .iter()
                .enumerate()
                .find(|(idx, q)| {
                    *idx != family
                        && q.queue_count > 0
                        && q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                        && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && !q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                })
                .or_else(|| {
                    queues.iter().enumerate().find(|(idx, q)| {
                        *idx != family
                            && q.queue_count > 0
                            && q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    })
                })
                .map(|(idx, _)| idx as u32)
                .unwrap_or(family as u32);
            let has_async_compute = queues.iter().enumerate().any(|(idx, q)| {
                idx != family
                    && q.queue_count > 0
                    && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            });

            // 4 个 storage buffer 是本后端的硬性下限。
            if properties.limits.max_per_stage_descriptor_storage_buffers < 4 {
                continue;
            }
            if properties.limits.max_compute_work_group_invocations < 64 {
                continue;
            }
            // DWT tile 需要约 6.5 KB workgroup 存储（Vulkan 保证至少 16 KB）。
            if properties.limits.max_compute_shared_memory_size < 8 * 1024 {
                continue;
            }
            let score = match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                vk::PhysicalDeviceType::CPU => 1,
                _ => 0,
            };
            if best
                .as_ref()
                .is_none_or(|(best_score, ..)| score > *best_score)
            {
                best = Some((
                    score,
                    physical,
                    family as u32,
                    *queue_properties,
                    transfer_family,
                    has_async_compute,
                    id_props,
                ));
            }
        }
        let Some((
            _,
            physical_device,
            queue_family,
            queue_properties,
            transfer_queue_family,
            has_async_compute,
            id_props,
        )) = best
        else {
            unsafe { instance.destroy_instance(None) };
            return Err(Error::Gpu(
                "no matching Vulkan device with compute and 4 storage buffers".into(),
            ));
        };

        // 阶段 3：枚举设备扩展并探测 subgroup size 控制与可选诊断扩展。
        let counter_probe = std::env::var_os("UULAN_COUNTER_PROBE").is_some();
        let perf_requested = std::env::var_os("UULAN_PERF_QUERY").is_some();
        let device_ext =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }
                .unwrap_or_default();
        let has_ext = |name: &CStr| {
            device_ext.iter().any(|ext| {
                let found = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
                found == name
            })
        };
        // 探测 `VK_EXT_subgroup_size_control`：允许 RDO/pack 管线锁定 16 或 32 lane 子组宽度，
        // 并在 Quant/Dequant 等管线上启用 `ALLOW_VARYING_SUBGROUP_SIZE` 以避免寄存器溢出。
        let mut subgroup_size_16 = false;
        let mut subgroup_size_32 = false;
        if has_ext(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME) {
            let mut ssc_feat = vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default();
            let mut feat_query = vk::PhysicalDeviceFeatures2::default().push_next(&mut ssc_feat);
            unsafe { instance.get_physical_device_features2(physical_device, &mut feat_query) };
            let mut ssc_props = vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT::default();
            let mut props_query =
                vk::PhysicalDeviceProperties2::default().push_next(&mut ssc_props);
            unsafe { instance.get_physical_device_properties2(physical_device, &mut props_query) };
            let has_compute_ssc = ssc_feat.subgroup_size_control == vk::TRUE
                && ssc_props
                    .required_subgroup_size_stages
                    .contains(vk::ShaderStageFlags::COMPUTE);
            subgroup_size_16 = has_compute_ssc
                && ssc_props.min_subgroup_size <= 16
                && ssc_props.max_subgroup_size >= 16;
            subgroup_size_32 = has_compute_ssc
                && ssc_props.min_subgroup_size <= 32
                && ssc_props.max_subgroup_size >= 32;
        }
        let mut probe_enabled = false;
        let mut perf_enabled = false;
        if probe_requested || counter_probe || perf_requested {
            if counter_probe {
                // 只枚举能力：这台驱动的 KHR 性能查询一旦真正提交就
                // ERROR_DEVICE_LOST，所以不做采集，仅打印可用计数器。
                Self::probe_counters(&entry, &instance, physical_device, queue_family);
            }
            probe_enabled = probe_requested && has_ext(vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME);
            if probe_enabled {
                let mut pep = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
                let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut pep);
                unsafe { instance.get_physical_device_features2(physical_device, &mut query) };
                if pep.pipeline_executable_info == vk::FALSE {
                    probe_enabled = false;
                }
            }
            if perf_requested {
                perf_enabled = has_ext(vk::KHR_PERFORMANCE_QUERY_NAME);
                if perf_enabled {
                    let mut feat = vk::PhysicalDevicePerformanceQueryFeaturesKHR::default();
                    let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut feat);
                    unsafe { instance.get_physical_device_features2(physical_device, &mut query) };
                    if feat.performance_counter_query_pools == vk::FALSE {
                        println!("[perf] 设备不支持 performanceCounterQueryPools");
                        perf_enabled = false;
                    }
                } else {
                    println!("[perf] 设备未暴露 VK_KHR_performance_query");
                }
            }
        }

        let priorities = [1.0f32];
        let mut queue_infos = vec![vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        if transfer_queue_family != queue_family {
            queue_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(transfer_queue_family)
                    .queue_priorities(&priorities),
            );
        }

        // 阶段 4：校验硬性 Vulkan 特性并组装逻辑设备创建参数。
        // 着色器直接读写 `uint8_t`/`uint16_t` 存储缓冲，无格式写入 `R16_SFLOAT`/`R32_SFLOAT`
        // 存储图像，并用 16-lane subgroup clustered 扫描打包，因此这几项是硬性前提；
        // `shaderFloat16`、`timelineSemaphore` 与 `samplerYcbcrConversion` 则按设备能力按需开启。
        let mut query11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut query12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut query = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut query11)
            .push_next(&mut query12);
        unsafe { instance.get_physical_device_features2(physical_device, &mut query) };
        let shader_int16 = query.features.shader_int16;
        let write_without_format = query.features.shader_storage_image_write_without_format;
        let timeline_semaphore = query12.timeline_semaphore == vk::TRUE;
        let shader_float16 = query12.shader_float16 == vk::TRUE;
        let sampler_ycbcr = query11.sampler_ycbcr_conversion == vk::TRUE;
        if query12.storage_buffer8_bit_access != vk::TRUE || query12.shader_int8 != vk::TRUE {
            unsafe { instance.destroy_instance(None) };
            return Err(Error::Gpu(
                "device lacks storageBuffer8BitAccess / shaderInt8".into(),
            ));
        }
        if query11.storage_buffer16_bit_access != vk::TRUE || shader_int16 != vk::TRUE {
            unsafe { instance.destroy_instance(None) };
            return Err(Error::Gpu(
                "device lacks storageBuffer16BitAccess / shaderInt16".into(),
            ));
        }
        if write_without_format != vk::TRUE {
            unsafe { instance.destroy_instance(None) };
            return Err(Error::Gpu(
                "device lacks shaderStorageImageWriteWithoutFormat".into(),
            ));
        }
        // pack 依赖 `subgroupClusteredAdd(., 16)`：子组至少 16 lane 且支持
        // clustered 操作。
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup)
            .push_next(&mut props12);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props) };
        if subgroup.subgroup_size < 16
            || !subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::CLUSTERED)
        {
            unsafe { instance.destroy_instance(None) };
            return Err(Error::Gpu(
                "device lacks 16-lane subgroup clustered operations".into(),
            ));
        }

        let core_features = vk::PhysicalDeviceFeatures::default()
            .shader_int16(true)
            .shader_storage_image_write_without_format(true);
        let mut features11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(true)
            .sampler_ycbcr_conversion(sampler_ycbcr);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .storage_buffer8_bit_access(true)
            .shader_int8(true)
            .shader_float16(shader_float16)
            .timeline_semaphore(timeline_semaphore);
        let has_ssc = subgroup_size_16 || subgroup_size_32;
        let mut ssc_features = vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default()
            .subgroup_size_control(has_ssc);
        let mut probe_features =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                .pipeline_executable_info(probe_enabled);
        let mut perf_features = vk::PhysicalDevicePerformanceQueryFeaturesKHR::default()
            .performance_counter_query_pools(perf_enabled);
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_features(&core_features);
        device_info = device_info.push_next(&mut features11);
        device_info = device_info.push_next(&mut features12);
        let mut device_exts: Vec<CString> = Vec::new();
        if has_ssc {
            device_exts.push(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME.to_owned());
        }
        #[cfg(windows)]
        let (external_memory, external_semaphore, drm_format_modifier, video_encode_queue, video_maintenance1) = {
            let em = has_ext(vk::KHR_EXTERNAL_MEMORY_WIN32_NAME);
            let es = has_ext(vk::KHR_EXTERNAL_SEMAPHORE_WIN32_NAME);
            if em {
                device_exts.push(vk::KHR_EXTERNAL_MEMORY_WIN32_NAME.to_owned());
            }
            if es {
                device_exts.push(vk::KHR_EXTERNAL_SEMAPHORE_WIN32_NAME.to_owned());
            }
            let has_sync2 = has_ext(vk::KHR_SYNCHRONIZATION2_NAME);
            let has_vq = has_ext(vk::KHR_VIDEO_QUEUE_NAME);
            let has_veq = has_vq && has_sync2 && has_ext(vk::KHR_VIDEO_ENCODE_QUEUE_NAME);
            let mut has_vm1 = false;
            if has_veq {
                device_exts.push(vk::KHR_SYNCHRONIZATION2_NAME.to_owned());
                device_exts.push(vk::KHR_VIDEO_QUEUE_NAME.to_owned());
                device_exts.push(vk::KHR_VIDEO_ENCODE_QUEUE_NAME.to_owned());
                if has_ext(vk::KHR_VIDEO_MAINTENANCE1_NAME) {
                    let mut vm1 = vk::PhysicalDeviceVideoMaintenance1FeaturesKHR::default();
                    let mut q = vk::PhysicalDeviceFeatures2::default().push_next(&mut vm1);
                    unsafe { instance.get_physical_device_features2(physical_device, &mut q) };
                    if vm1.video_maintenance1 == vk::TRUE {
                        device_exts.push(vk::KHR_VIDEO_MAINTENANCE1_NAME.to_owned());
                        has_vm1 = true;
                    }
                }
            }
            (em, es, false, has_veq, has_vm1)
        };
        #[cfg(unix)]
        let (external_memory, external_semaphore, drm_format_modifier, video_encode_queue, video_maintenance1) = {
            let em = has_ext(vk::KHR_EXTERNAL_MEMORY_FD_NAME);
            let es = has_ext(vk::KHR_EXTERNAL_SEMAPHORE_FD_NAME);
            let dmabuf = em && has_ext(vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME);
            let drm = dmabuf && has_ext(vk::EXT_IMAGE_DRM_FORMAT_MODIFIER_NAME);
            if em {
                device_exts.push(vk::KHR_EXTERNAL_MEMORY_FD_NAME.to_owned());
            }
            if es {
                device_exts.push(vk::KHR_EXTERNAL_SEMAPHORE_FD_NAME.to_owned());
            }
            if dmabuf {
                device_exts.push(vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME.to_owned());
            }
            if drm {
                device_exts.push(vk::EXT_IMAGE_DRM_FORMAT_MODIFIER_NAME.to_owned());
            }
            (em, es, drm, false, false)
        };
        #[cfg(not(any(windows, unix)))]
        let (external_memory, external_semaphore, drm_format_modifier, video_encode_queue, video_maintenance1) =
            (false, false, false, false, false);
        let mut vm1_features = vk::PhysicalDeviceVideoMaintenance1FeaturesKHR::default()
            .video_maintenance1(video_maintenance1);
        if video_maintenance1 {
            device_info = device_info.push_next(&mut vm1_features);
        }
        if probe_enabled {
            device_exts.push(vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME.to_owned());
        }
        if perf_enabled {
            device_exts.push(vk::KHR_PERFORMANCE_QUERY_NAME.to_owned());
        }
        let device_ext_ptrs: Vec<*const std::ffi::c_char> =
            device_exts.iter().map(|name| name.as_ptr()).collect();
        if !device_ext_ptrs.is_empty() {
            device_info = device_info.enabled_extension_names(&device_ext_ptrs);
        }
        if has_ssc {
            device_info = device_info.push_next(&mut ssc_features);
        }
        if probe_enabled {
            device_info = device_info.push_next(&mut probe_features);
        }
        if perf_enabled {
            device_info = device_info.push_next(&mut perf_features);
        }
        let device = match unsafe { instance.create_device(physical_device, &device_info, None) } {
            Ok(device) => device,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(Error::Gpu(format!("vkCreateDevice: {e:?}")));
            }
        };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let transfer_queue = if transfer_queue_family != queue_family {
            unsafe { device.get_device_queue(transfer_queue_family, 0) }
        } else {
            queue
        };
        let probe = probe_enabled
            .then(|| khr::pipeline_executable_properties::Device::new(&instance, &device));
        let perf = perf_enabled
            .then(|| PerfCounters::new(&entry, &instance, physical_device, &device, queue_family))
            .flatten();
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let device_name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let info = GpuInfo {
            device_name,
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            api_version: (
                vk::api_version_major(properties.api_version),
                vk::api_version_minor(properties.api_version),
                vk::api_version_patch(properties.api_version),
            ),
            driver_version: properties.driver_version,
            driver_id: props12.driver_id,
            device_uuid: id_props.device_uuid,
            driver_uuid: id_props.driver_uuid,
            device_luid: (id_props.device_luid_valid == vk::TRUE).then_some(id_props.device_luid),
            timestamp_period: properties.limits.timestamp_period,
            timestamp_valid_bits: queue_properties.timestamp_valid_bits,
            workgroup_size: pick_workgroup_size(&properties.limits),
            has_async_transfer: transfer_queue_family != queue_family,
            has_async_compute,
            timeline_semaphore,
            external_memory,
            external_semaphore,
            drm_format_modifier,
            shader_float16,
            video_encode_queue,
            video_maintenance1,
        };
        if debug_enabled() {
            for index in 0..memory_properties.memory_type_count as usize {
                let ty = &memory_properties.memory_types[index];
                let heap = &memory_properties.memory_heaps[ty.heap_index as usize];
                eprintln!(
                    "vulkan memory type {index}: {:?}, heap {} ({} MiB)",
                    ty.property_flags,
                    ty.heap_index,
                    heap.size / (1024 * 1024)
                );
            }
        }

        // 阶段 5：先以全 `null` 句柄构造半成品 `Self`，后续采样器/布局/管线任一步失败时
        // 可直接依赖 `Drop for GpuContext` 按逆序清理已创建对象并销毁设备与实例。
        let mut context = Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            queue_family,
            transfer_queue,
            transfer_queue_family,
            memory_properties,
            info,
            mirror_sampler: vk::Sampler::null(),
            border_sampler: vk::Sampler::null(),
            linear_clamp_sampler: vk::Sampler::null(),
            dwt_set_layout: vk::DescriptorSetLayout::null(),
            dwt_pipeline_layout: vk::PipelineLayout::null(),
            quant_set_layout: vk::DescriptorSetLayout::null(),
            quant_pipeline_layout: vk::PipelineLayout::null(),
            dequant_set_layout: vk::DescriptorSetLayout::null(),
            dequant_pipeline_layout: vk::PipelineLayout::null(),
            wide_set_layout: vk::DescriptorSetLayout::null(),
            wide_pipeline_layout: vk::PipelineLayout::null(),
            scaler_set_layout: vk::DescriptorSetLayout::null(),
            scaler_pipeline_layout: vk::PipelineLayout::null(),
            nv12_uv_set_layout: vk::DescriptorSetLayout::null(),
            nv12_uv_pipeline_layout: vk::PipelineLayout::null(),
            ycbcr_to_rgba_set_layout: vk::DescriptorSetLayout::null(),
            ycbcr_to_rgba_pipeline_layout: vk::PipelineLayout::null(),
            scaler_module: vk::ShaderModule::null(),
            scaler_pipelines: Mutex::new(HashMap::new()),
            pipelines: Pipelines::null(),
            probe,
            perf,
            subgroup_size_16,
            subgroup_size_32,
            default_subgroup_size: subgroup.subgroup_size,
            submit_lock: Mutex::new(()),
            transfer_submit_lock: Mutex::new(()),
            device_lost: AtomicBool::new(false),
        };
        context.create_samplers()?;
        context.create_layouts()?;
        context.create_pipelines()?;
        context.probe_pipelines();
        Ok(context)
    }

    /// 创建 3 个跨全管线复用的不可变采样器：
    /// - `mirror_sampler`：`NEAREST` + `MIRRORED_REPEAT`，供 DWT/iDWT 通过硬件 `textureGather`
    ///   免费实现 2×2 采样与对称边界延拓；
    /// - `border_sampler`：`NEAREST` + `CLAMP_TO_BORDER`（透明黑 `0.0`），供 Quant 采样 8×8 块
    ///   越界位置时自动补零；
    /// - `linear_clamp_sampler`：`LINEAR` + `CLAMP_TO_EDGE`，供前置 Scaler 双线性重采样。
    fn create_samplers(&mut self) -> Result<()> {
        let mirror_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::MIRRORED_REPEAT)
            .address_mode_v(vk::SamplerAddressMode::MIRRORED_REPEAT)
            .address_mode_w(vk::SamplerAddressMode::MIRRORED_REPEAT);
        self.mirror_sampler = unsafe { self.device.create_sampler(&mirror_info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateSampler(mirror): {e:?}")))?;

        let border_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        self.border_sampler = unsafe { self.device.create_sampler(&border_info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateSampler(border): {e:?}")))?;

        let linear_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        self.linear_clamp_sampler = unsafe { self.device.create_sampler(&linear_info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreateSampler(linear_clamp): {e:?}")))?;
        Ok(())
    }

    /// 创建全部 5 套描述符集布局与对应的管线布局。
    ///
    /// 各管线 push constant 大小（16 B ~ 64 B）均不超过 Vulkan 规范保证的 128 B 下限，
    /// 所有绑定均仅暴露给 `COMPUTE` 阶段。
    fn create_layouts(&mut self) -> Result<()> {
        // DWT / iDWT: binding 0 = sampler, binding 1 = storage image + 32 B push constant
        self.dwt_set_layout = self.create_typed_set_layout(&[
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::STORAGE_IMAGE,
        ])?;
        self.dwt_pipeline_layout =
            self.create_pipeline_layout(self.dwt_set_layout, 32)?;

        // Quant: binding 0 = uBand sampler, 1..=3 = storage buffer,
        //        binding 4 = uRefBand sampler, 5..=7 = block_modes / prev_nonzero / tdc_params + 48 B push constant
        self.quant_set_layout = self.create_typed_set_layout(&[
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
        ])?;
        self.quant_pipeline_layout =
            self.create_pipeline_layout(self.quant_set_layout, 80)?;

        // Dequant / UpdateRef: binding 0..=1 = storage buffer, binding 2 = storage image, binding 3 = frame_params + 32 B push constant
        self.dequant_set_layout = self.create_typed_set_layout(&[
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_BUFFER,
        ])?;
        self.dequant_pipeline_layout =
            self.create_pipeline_layout(self.dequant_set_layout, 32)?;

        // RDO / Pack: 12 槽 storage buffer（0..=8 原槽位 + 9=block_modes + 10=prev_nonzero + 11=prev_rdo_state）+ 20 B push constant
        let wide_types = [vk::DescriptorType::STORAGE_BUFFER; 12];
        self.wide_set_layout = self.create_typed_set_layout(&wide_types)?;
        self.wide_pipeline_layout =
            self.create_pipeline_layout(self.wide_set_layout, 20)?;

        // Scaler: binding 0 = SAMPLED_IMAGE, 1 = SAMPLER, 2 = STORAGE_IMAGE,
        //         3 = STORAGE_BUFFER (weights), 4 = UNIFORM_BUFFER, 5..=6 = STORAGE_IMAGE
        self.scaler_set_layout = self.create_typed_set_layout(&[
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::SAMPLER,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
        ])?;
        self.scaler_pipeline_layout =
            self.create_pipeline_layout(self.scaler_set_layout, 64)?;

        // NV12 UV pack: binding 0 = Cb, 1 = Cr, 2 = NV12 UV (all STORAGE_IMAGE)
        self.nv12_uv_set_layout = self.create_typed_set_layout(&[
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
        ])?;
        self.nv12_uv_pipeline_layout =
            self.create_pipeline_layout(self.nv12_uv_set_layout, 0)?;

        // YCbCr → RGBA8: binding 0 = Y, 1 = Cb, 2 = Cr, 3 = RGBA8 (all STORAGE_IMAGE)
        self.ycbcr_to_rgba_set_layout = self.create_typed_set_layout(&[
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
        ])?;
        self.ycbcr_to_rgba_pipeline_layout =
            self.create_pipeline_layout(self.ycbcr_to_rgba_set_layout, 0)?;
        Ok(())
    }

    /// 按给定的描述符类型序列创建从 `binding = 0` 开始连续编号的计算阶段描述符集布局。
    fn create_typed_set_layout(
        &self,
        types: &[vk::DescriptorType],
    ) -> Result<vk::DescriptorSetLayout> {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = types
            .iter()
            .enumerate()
            .map(|(index, ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(index as u32)
                    .descriptor_type(*ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // SAFETY: `self.device` 有效，`bindings` 切片在调用期间保持存活。
        unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| Error::Gpu(format!("vkCreateDescriptorSetLayout: {e:?}")))
    }

    /// 用单个描述符集布局和可选 `COMPUTE` 阶段 push constant 范围（偏移 0）创建管线布局。
    fn create_pipeline_layout(
        &self,
        set_layout: vk::DescriptorSetLayout,
        push_constant_bytes: u32,
    ) -> Result<vk::PipelineLayout> {
        let layouts = [set_layout];
        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_bytes)];
        let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
        if push_constant_bytes > 0 {
            info = info.push_constant_ranges(&push_range);
        }
        // SAFETY: `set_layout` 由 `self.device` 创建，`layouts`/`push_range` 在调用期间有效。
        unsafe { self.device.create_pipeline_layout(&info, None) }
            .map_err(|e| Error::Gpu(format!("vkCreatePipelineLayout: {e:?}")))
    }

    /// 加载预编译 SPIR-V 并创建全部静态 compute 管线（以及常驻的 `scaler_module`）。
    ///
    /// # 生命周期与特化策略
    /// - 除 `scaler_module`（运行期需按色彩/平面组合动态编译变体）外，其余临时 `vk::ShaderModule`
    ///   均在对应管线创建完毕后立即销毁（Vulkan 允许管线创建完成后释放着色器模块）；
    /// - DWT/iDWT 按 `Precision` 三档（无 `shaderFloat16` 时跳过 `Fp16`）分别通过特化常量
    ///   `constant_id = 0`（`0` = 中间级、`1` = 首级 DC / 末级裁剪）从同一模块派生两条管线；
    /// - 子组宽度策略：`rdo_analyze` 与 `pack` 在支持时锁定 16 lane 以匹配 16-lane clustered 规约并
    ///   抑制寄存器压力；`rdo_finalize`/`rdo_resolve` 优先 32 其次 16（并将实际宽度通过 `spec_const0`
    ///   传给单子组 `rdo_resolve`）；其余内核启用 `ALLOW_VARYING_SUBGROUP_SIZE` 交由驱动自适应。
    fn create_pipelines(&mut self) -> Result<()> {
        let dwt_layout = self.dwt_pipeline_layout;
        let quant_layout = self.quant_pipeline_layout;
        let dequant_layout = self.dequant_pipeline_layout;
        let wide = self.wide_pipeline_layout;

        let dwt_variants: [(usize, &[u8], &str, &[u8], &str, bool); 3] = [
            (
                Precision::Fp16.as_u8() as usize,
                shaders::DWT_FP16_SPV,
                "dwt_fp16.spv",
                shaders::IDWT_FP16_SPV,
                "idwt_fp16.spv",
                self.info.shader_float16,
            ),
            (
                Precision::Mixed.as_u8() as usize,
                shaders::DWT_MIXED_SPV,
                "dwt_mixed.spv",
                shaders::IDWT_MIXED_SPV,
                "idwt_mixed.spv",
                true,
            ),
            (
                Precision::Fp32.as_u8() as usize,
                shaders::DWT_FP32_SPV,
                "dwt_fp32.spv",
                shaders::IDWT_FP32_SPV,
                "idwt_fp32.spv",
                true,
            ),
        ];
        for (idx, dwt_spv, dwt_label, idwt_spv, idwt_label, enabled) in dwt_variants {
            if !enabled {
                continue;
            }
            let dwt_module = self.create_module(&shaders::to_words(dwt_spv), dwt_label)?;
            let idwt_module = self.create_module(&shaders::to_words(idwt_spv), idwt_label)?;
            let result: Result<()> = (|| {
                self.pipelines.dwt[idx] =
                    self.create_pipeline_full(dwt_module, "main", dwt_layout, None, Some(0))?;
                self.pipelines.dwt_dc[idx] =
                    self.create_pipeline_full(dwt_module, "main", dwt_layout, None, Some(1))?;
                self.pipelines.idwt[idx] =
                    self.create_pipeline_full(idwt_module, "main", dwt_layout, None, Some(0))?;
                self.pipelines.idwt_final[idx] =
                    self.create_pipeline_full(idwt_module, "main", dwt_layout, None, Some(1))?;
                Ok(())
            })();
            unsafe {
                self.device.destroy_shader_module(dwt_module, None);
                self.device.destroy_shader_module(idwt_module, None);
            }
            result?;
        }

        let quant_module =
            self.create_module(&shaders::to_words(shaders::QUANT_SPV), "quant.spv")?;
        let result: Result<()> = (|| {
            // 与原版 `set_subgroup_size_log2(true, 3, 7)` 对齐：启用 ALLOW_VARYING_SUBGROUP_SIZE，
            // 让驱动按寄存器压力自动选最优宽度（Arc 130T 自动选 0-scratch 的 SIMD16，而非溢出 1.5 KB 的 SIMD32）。
            self.pipelines.quant =
                self.create_pipeline_full(quant_module, "main", quant_layout, None, None)?;
            Ok(())
        })();
        unsafe { self.device.destroy_shader_module(quant_module, None) };
        result?;

        let analyze_module = self.create_module(
            &shaders::to_words(shaders::RDO_ANALYZE_SPV),
            "rdo_analyze.spv",
        )?;
        let finalize_module = self.create_module(
            &shaders::to_words(shaders::RDO_FINALIZE_SPV),
            "rdo_finalize.spv",
        )?;
        let resolve_module = self.create_module(
            &shaders::to_words(shaders::RDO_RESOLVE_SPV),
            "rdo_resolve.spv",
        )?;
        let result: Result<()> = (|| {
            self.pipelines.rdo_analyze = self.create_pipeline_full(
                analyze_module,
                "main",
                wide,
                self.subgroup_size_16.then_some(16),
                None,
            )?;
            let finalize_req_sg = if self.subgroup_size_32 {
                Some(32)
            } else if self.subgroup_size_16 {
                Some(16)
            } else {
                None
            };
            self.pipelines.rdo_finalize = self.create_pipeline_full(
                finalize_module,
                "main",
                wide,
                finalize_req_sg,
                None,
            )?;
            let (resolve_req_sg, resolve_wg_size) = if self.subgroup_size_32 {
                (Some(32), 32)
            } else if self.subgroup_size_16 {
                (Some(16), 16)
            } else {
                (None, self.default_subgroup_size)
            };
            self.pipelines.rdo_resolve = self.create_pipeline_full(
                resolve_module,
                "main",
                wide,
                resolve_req_sg,
                Some(resolve_wg_size),
            )?;
            Ok(())
        })();
        unsafe {
            self.device.destroy_shader_module(analyze_module, None);
            self.device.destroy_shader_module(finalize_module, None);
            self.device.destroy_shader_module(resolve_module, None);
        }
        result?;

        let pack_module = self.create_module(&shaders::to_words(shaders::PACK_SPV), "pack.spv")?;
        let result: Result<()> = (|| {
            self.pipelines.pack = self.create_pipeline_full(
                pack_module,
                "main",
                wide,
                self.subgroup_size_16.then_some(16),
                None,
            )?;
            Ok(())
        })();
        unsafe { self.device.destroy_shader_module(pack_module, None) };
        result?;

        let (dq16, dq32, up16, up32) = {
            let build_dequant = |spv: &[u8], name: &str| -> Result<vk::Pipeline> {
                let module = self.create_module(&shaders::to_words(spv), name)?;
                // 与原版 `set_subgroup_size_log2(true, 4, 7)` 对齐：启用 ALLOW_VARYING_SUBGROUP_SIZE，
                // 让驱动按寄存器压力自动选最优宽度（Arc 130T 自动选 0-scratch 的 SIMD16）。
                let res = self.create_pipeline_full(module, "main", dequant_layout, None, None);
                unsafe { self.device.destroy_shader_module(module, None) };
                res
            };
            (
                build_dequant(shaders::DEQUANT_R16F_SPV, "dequant_r16f.spv")?,
                build_dequant(shaders::DEQUANT_R32F_SPV, "dequant_r32f.spv")?,
                build_dequant(shaders::UPDATE_REF_R16F_SPV, "update_ref_r16f.spv")?,
                build_dequant(shaders::UPDATE_REF_R32F_SPV, "update_ref_r32f.spv")?,
            )
        };
        self.pipelines.dequant_r16f = dq16;
        self.pipelines.dequant_r32f = dq32;
        self.pipelines.update_ref_r16f = up16;
        self.pipelines.update_ref_r32f = up32;

        self.scaler_module =
            self.create_module(&shaders::to_words(shaders::SCALER_SPV), "scaler.spv")?;

        let nv12_uv_module =
            self.create_module(&shaders::to_words(shaders::NV12_UV_SPV), "nv12_uv.spv")?;
        let nv12_uv_res: Result<()> = (|| {
            self.pipelines.nv12_uv = self.create_pipeline_full(
                nv12_uv_module,
                "main",
                self.nv12_uv_pipeline_layout,
                None,
                None,
            )?;
            Ok(())
        })();
        unsafe { self.device.destroy_shader_module(nv12_uv_module, None) };
        nv12_uv_res?;

        let ycbcr_rgba_module = self.create_module(
            &shaders::to_words(shaders::YCBCR_TO_RGBA_SPV),
            "ycbcr_to_rgba.spv",
        )?;
        let ycbcr_rgba_res: Result<()> = (|| {
            self.pipelines.ycbcr_to_rgba = self.create_pipeline_full(
                ycbcr_rgba_module,
                "main",
                self.ycbcr_to_rgba_pipeline_layout,
                None,
                None,
            )?;
            Ok(())
        })();
        unsafe { self.device.destroy_shader_module(ycbcr_rgba_module, None) };
        ycbcr_rgba_res?;
        Ok(())
    }

    /// 把已编译的 SPIR-V 包装成 shader module。
    fn create_module(&self, words: &[u32], label: &str) -> Result<vk::ShaderModule> {
        unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
        }
        .map_err(|e| Error::Gpu(format!("vkCreateShaderModule({label}): {e:?}")))
    }

    /// 创建单条 compute 管线，支持可选的固定子组大小与 `constant_id = 0` 特化常量。
    ///
    /// - `required_subgroup_size` 为 `Some(n)` 时通过 `PipelineShaderStageRequiredSubgroupSizeCreateInfo`
    ///   锁定 SIMD 宽度；为 `None` 且设备支持 `EXT_subgroup_size_control` 时设置
    ///   `ALLOW_VARYING_SUBGROUP_SIZE`，允许驱动按寄存器占用动态择优；
    /// - `spec_const0` 为 `Some(v)` 时向着色器的 `layout(constant_id = 0)` 传入 32 位常量 `v`；
    /// - 启用 `self.probe` 时自动附加 `CAPTURE_STATISTICS_KHR | CAPTURE_INTERNAL_REPRESENTATIONS_KHR`
    ///   以便后续提取寄存器数、spill 与驱动 ISA。
    fn create_pipeline_full(
        &self,
        module: vk::ShaderModule,
        entry: &str,
        layout: vk::PipelineLayout,
        required_subgroup_size: Option<u32>,
        spec_const0: Option<u32>,
    ) -> Result<vk::Pipeline> {
        let name = CString::new(entry).expect("static entry point");
        let mut subgroup_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(required_subgroup_size.unwrap_or(0));
        let spec_val: u32 = spec_const0.unwrap_or(0);
        let spec_bytes = spec_val.to_ne_bytes();
        let spec_entries = [vk::SpecializationMapEntry::default()
            .constant_id(0)
            .offset(0)
            .size(4)];
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&spec_entries)
            .data(&spec_bytes);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&name);
        if spec_const0.is_some() {
            stage = stage.specialization_info(&spec_info);
        }
        if required_subgroup_size.is_some() {
            stage = stage.push_next(&mut subgroup_info);
        } else if self.subgroup_size_16 || self.subgroup_size_32 {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE);
        }
        // 探针模式下要求驱动保留统计与内部表示；否则 Intel 驱动返回空。
        let flags = if self.probe.is_some() {
            vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
                | vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR
        } else {
            vk::PipelineCreateFlags::empty()
        };
        let infos = [vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(stage)
            .layout(layout)];
        unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &infos, None)
        }
        .map(|pipelines| pipelines[0])
        .map_err(|(_, e)| Error::Gpu(format!("vkCreateComputePipelines({entry}): {e:?}")))
    }
}

impl Drop for GpuContext {
    /// 等待设备空闲后按“动态/静态管线 → 着色器模块 → 管线布局 → 描述符集布局 → 采样器 → 逻辑设备 → 实例”的逆依赖顺序销毁。
    ///
    /// # 安全与回滚设计
    /// - 所有句柄逐项跳过 `null`，确保 `new_with_filter` 中途任一步失败时半成品 `Self` 也能安全 Drop；
    /// - 先调用 `device_wait_idle()` 排空全部队列（包括主计算队列与独立传输队列）；
    /// - 字段 `_entry` 持有动态加载器库句柄，在 `Drop::drop` 结束后才自动释放，保证 `destroy_instance`
    ///   调用期间 Vulkan loader 函数表仍然有效。
    fn drop(&mut self) {
        // SAFETY: 所有非空句柄均由本 `self.device`/`self.instance` 创建，且 `device_wait_idle` 已确保无在途使用。
        unsafe {
            if !self.device_lost.load(Ordering::Relaxed) {
                let _ = self.device.device_wait_idle();
            }
            if let Ok(mut cache) = self.scaler_pipelines.lock() {
                for (_, pipeline) in cache.drain() {
                    if pipeline != vk::Pipeline::null() {
                        self.device.destroy_pipeline(pipeline, None);
                    }
                }
            }
            if self.scaler_module != vk::ShaderModule::null() {
                self.device.destroy_shader_module(self.scaler_module, None);
            }
            for pipeline in self.pipelines.all() {
                if pipeline != vk::Pipeline::null() {
                    self.device.destroy_pipeline(pipeline, None);
                }
            }
            for pl in [
                self.dwt_pipeline_layout,
                self.quant_pipeline_layout,
                self.dequant_pipeline_layout,
                self.wide_pipeline_layout,
                self.scaler_pipeline_layout,
                self.nv12_uv_pipeline_layout,
                self.ycbcr_to_rgba_pipeline_layout,
            ] {
                if pl != vk::PipelineLayout::null() {
                    self.device.destroy_pipeline_layout(pl, None);
                }
            }
            for dsl in [
                self.dwt_set_layout,
                self.quant_set_layout,
                self.dequant_set_layout,
                self.wide_set_layout,
                self.scaler_set_layout,
                self.nv12_uv_set_layout,
                self.ycbcr_to_rgba_set_layout,
            ] {
                if dsl != vk::DescriptorSetLayout::null() {
                    self.device.destroy_descriptor_set_layout(dsl, None);
                }
            }
            for sampler in [
                self.mirror_sampler,
                self.border_sampler,
                self.linear_clamp_sampler,
            ] {
                if sampler != vk::Sampler::null() {
                    self.device.destroy_sampler(sampler, None);
                }
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
            // entry 只保存函数指针，最后自然释放。
            let _ = &self.physical_device;
            let _ = &self.queue;
            let _ = &self.transfer_queue;
        }
    }
}

/// 选择 DWT/IDWT tile 内核的 workgroup 线程数。
///
/// DWT 的 workgroup 大小在 GLSL 里是编译期常量（固定 256），这里只用于
/// 诊断输出与设备能力检查。候选值从大到小：
/// - 256：本内核在 Intel Arc 上的实测最优点，共享内存占用不变，
///   驻留 warp 数比 64 线程高 4 倍；
/// - 512 反而变慢，单个 workgroup 太大，屏障与调度成本上升；
/// - 128/64 用于只支持较小 workgroup 的设备。
fn pick_workgroup_size(limits: &vk::PhysicalDeviceLimits) -> u32 {
    let max = limits
        .max_compute_work_group_invocations
        .min(limits.max_compute_work_group_size[0]);
    // 调试/调优开关：允许强制指定，但必须落在设备上限内且为 32 的倍数。
    if let Ok(text) = std::env::var("PYROWAVE_WG") {
        if let Ok(size) = text.parse::<u32>() {
            if (32..=max).contains(&size) && size % 32 == 0 {
                return size;
            }
        }
    }
    [256u32, 128, 64]
        .into_iter()
        .find(|size| *size <= max)
        .unwrap_or(32)
}
