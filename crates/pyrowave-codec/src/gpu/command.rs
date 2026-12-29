//! 工作区共享的描述符池、一次性初始化/调试命令缓冲与硬件性能计数器管理。
//!
//! 每个编/解码工作区各自持有一个 [`Workspace`] 实例：
//! - **描述符池**：集中分配本工作区全部管线所需的 `vk::DescriptorSet`，随工作区整池销毁；
//! - **一次性命令路径**：提供初始化清零、图像布局转换以及调试/补拷用的同步提交封装
//!   （热路径的每帧命令缓冲与多帧在途调度由 `encode`/`decode` 各自维护）；
//! - **硬件性能查询池**：在启用 `UULAN_PERF_QUERY` 时按 `VK_KHR_performance_query`
//!   采集并限流输出目标阶段的 GPU 计数器。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ash::vk;

use super::context::GpuContext;
use crate::error::{Error, Result};

/// 一次 `vkCmdFillBuffer` 操作的参数描述。
#[derive(Clone, Copy)]
pub(crate) struct Fill {
    /// 要清零/填充的缓冲句柄。
    pub buffer: vk::Buffer,
    /// 填充字节数（Vulkan 规范要求为 4 的倍数或 `vk::WHOLE_SIZE`）。
    pub size: u64,
    /// 填充值（按 32 位主机字重复写入）。
    pub value: u32,
}

/// 一个工作区的共享描述符池、一次性辅助命令缓冲与 perf 查询池。
///
/// 工作区内的所有一次性命令均通过 `submit_and_wait` 同步等待完成；所属编/解码器在
/// 析构时会先排空各自在途帧上下文的 fence，因此正常析构无需再调用全局 `vkDeviceWaitIdle`，
/// 仅在一次性同步提交异常失败时兜底调用 `wait_idle()`。
pub(crate) struct Workspace {
    /// 进程级共享 Vulkan 上下文（保持逻辑设备与管线存活）。
    pub ctx: Arc<GpuContext>,
    /// 主计算队列族命令池（带 `RESET_COMMAND_BUFFER` 标志，支持单缓冲重置与临时分配）。
    command_pool: vk::CommandPool,
    /// 复用的一次性初始化/布局转换主命令缓冲（由 `&mut self` 保证独占串行录制）。
    command_buffer: vk::CommandBuffer,
    /// 与 `command_buffer` 配对的同步围栏，用于提交后阻塞等待 GPU 完成并重置。
    fence: vk::Fence,
    /// 工作区私有描述符池（不启用单集释放，于 `Drop` 时整池回收所有描述符集）。
    descriptor_pool: vk::DescriptorPool,
    /// 硬件性能计数器查询池（`VK_KHR_performance_query`）；未启用时为 `None`。
    perf_pool: Option<vk::QueryPool>,
    /// 已读取性能计数器的帧数（用于前 3 帧全打、之后每 32 帧限流打印）。
    perf_frames: u32,
    /// 若一次性同步提交异常失败导致无法确认在途状态，析构时兜底调用 `ctx.wait_idle()`。
    needs_device_wait: AtomicBool,
}

impl Workspace {
    /// 创建命令池、一次性命令缓冲、fence 和可容纳 `set_count` 个描述符集的池。
    ///
    /// 描述符池容量按每集最多 9 个 `STORAGE_BUFFER`（匹配最宽的 `wide_set_layout`）、
    /// 2 个 `COMBINED_IMAGE_SAMPLER` 与 2 个 `STORAGE_IMAGE` 预留上界；创建中途任一步
    /// 失败时会按逆序销毁此前已创建的 Vulkan 对象，避免泄漏。
    pub(crate) fn new(ctx: Arc<GpuContext>, set_count: u32) -> Result<Self> {
        let device = ctx.device();
        let count = set_count.max(1);
        // 按工作区各类描述符集的最大需求留足余量（wide_set_layout 含 12 个 SSBO），避免按布局分别建池。
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(count * 12),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(count * 2),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(count * 4),
        ];
        // SAFETY: `device` 有效，且 `count >= 1` 保证所有 pool size 的 `descriptor_count > 0`。
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(count)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| Error::Gpu(format!("vkCreateDescriptorPool: {e:?}")))?;

        // 启用 `RESET_COMMAND_BUFFER` 允许 `fill_once` 等反复重置单个 `command_buffer`，
        // 而无需重置整个池（以免影响同池临时分配的命令缓冲）。
        let command_pool = match unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.queue_family())
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        } {
            Ok(pool) => pool,
            Err(e) => {
                unsafe { device.destroy_descriptor_pool(descriptor_pool, None) };
                return Err(Error::Gpu(format!("vkCreateCommandPool: {e:?}")));
            }
        };
        let command_buffer = match unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        } {
            Ok(buffers) => buffers[0],
            Err(e) => {
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_descriptor_pool(descriptor_pool, None);
                }
                return Err(Error::Gpu(format!("vkAllocateCommandBuffers: {e:?}")));
            }
        };
        let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(fence) => fence,
            Err(e) => {
                // 销毁 `command_pool` 会隐式释放从中分配的 `command_buffer`。
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_descriptor_pool(descriptor_pool, None);
                }
                return Err(Error::Gpu(format!("vkCreateFence: {e:?}")));
            }
        };

        let perf_pool = match ctx.perf() {
            Some(perf) => perf.create_pool(ctx.queue_family(), device),
            None => None,
        };

        Ok(Self {
            ctx,
            command_pool,
            command_buffer,
            fence,
            descriptor_pool,
            perf_pool,
            perf_frames: 0,
            needs_device_wait: AtomicBool::new(false),
        })
    }

    /// 从工作区描述符池中按指定 `layout` 分配 `count` 个描述符集。
    ///
    /// 所分配的描述符集随 `self.descriptor_pool` 销毁而统一回收；调用方须确保
    /// 累计分配数不超过 [`Workspace::new`] 预留的 `set_count` 与槽位配额。
    pub(crate) fn allocate_sets_layout(
        &self,
        layout: vk::DescriptorSetLayout,
        count: u32,
    ) -> Result<Vec<vk::DescriptorSet>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let layouts = vec![layout; count as usize];
        // SAFETY: `self.descriptor_pool` 与 `layout` 均属于同一 `self.ctx.device()`。
        unsafe {
            self.ctx.device().allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| Error::Gpu(format!("vkAllocateDescriptorSets: {e:?}")))
    }

    /// 把一组 storage buffer 顺序绑定到描述符集的 `0..buffers.len()` 号绑定（对应 `wide_set_layout`）。
    ///
    /// 调用方须保证 `set` 当前未被任何在途命令缓冲引用（Vulkan 禁止更新使用中的描述符集）。
    pub(crate) fn bind_set(&self, set: vk::DescriptorSet, buffers: &[vk::Buffer]) {
        let infos: Vec<vk::DescriptorBufferInfo> = buffers
            .iter()
            .map(|buffer| {
                vk::DescriptorBufferInfo::default()
                    .buffer(*buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(index, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(index as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        // SAFETY: `infos` 在 `update_descriptor_sets` 调用期间存活，`set` 与各缓冲均有效且未在途。
        unsafe {
            self.ctx.device().update_descriptor_sets(&writes, &[]);
        }
    }

    /// 绑定 DWT / iDWT 描述符集（对应 `dwt_set_layout`）：
    /// `binding 0` = `COMBINED_IMAGE_SAMPLER`（`sampler` + `src_view`），
    /// `binding 1` = `STORAGE_IMAGE`（`dst_view`，布局固定为 `GENERAL`）。
    ///
    /// `src_layout` 参数化是为了兼容首级输入图像（可能处于 `SHADER_READ_ONLY_OPTIMAL` 或
    /// `GENERAL`）与中间小波金字塔（统一处于 `GENERAL`）。
    pub(crate) fn bind_dwt_set(
        &self,
        set: vk::DescriptorSet,
        sampler: vk::Sampler,
        src_view: vk::ImageView,
        src_layout: vk::ImageLayout,
        dst_view: vk::ImageView,
    ) {
        let src_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(src_view)
            .image_layout(src_layout)];
        let dst_info = [vk::DescriptorImageInfo::default()
            .image_view(dst_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&src_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&dst_info),
        ];
        // SAFETY: 描述符集与引用的采样器/视图句柄均有效，且 `set` 未被在途提交引用。
        unsafe {
            self.ctx.device().update_descriptor_sets(&writes, &[]);
        }
    }

    /// 绑定 NV12 UV 交织打包描述符集（对应 `nv12_uv_set_layout`）：
    /// `binding 0` = Cb `STORAGE_IMAGE`，`binding 1` = Cr `STORAGE_IMAGE`，`binding 2` = NV12 `PLANE_1` `STORAGE_IMAGE`。
    pub(crate) fn bind_nv12_uv_set(
        &self,
        set: vk::DescriptorSet,
        cb_view: vk::ImageView,
        cr_view: vk::ImageView,
        uv_view: vk::ImageView,
    ) {
        let cb_info = [vk::DescriptorImageInfo::default()
            .image_view(cb_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let cr_info = [vk::DescriptorImageInfo::default()
            .image_view(cr_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let uv_info = [vk::DescriptorImageInfo::default()
            .image_view(uv_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&cb_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&cr_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&uv_info),
        ];
        // SAFETY: 描述符集与引用的视图句柄均有效，且 `set` 未被在途提交引用。
        unsafe {
            self.ctx.device().update_descriptor_sets(&writes, &[]);
        }
    }

    /// 绑定 Y/Cb/Cr → RGBA8 输出描述符集（对应 `ycbcr_to_rgba_set_layout`）：
    /// `binding 0` = Y，`binding 1` = Cb，`binding 2` = Cr，`binding 3` = 目标 RGBA8（均为 `STORAGE_IMAGE`）。
    pub(crate) fn bind_ycbcr_to_rgba_set(
        &self,
        set: vk::DescriptorSet,
        y_view: vk::ImageView,
        cb_view: vk::ImageView,
        cr_view: vk::ImageView,
        rgba_view: vk::ImageView,
    ) {
        let y_info = [vk::DescriptorImageInfo::default()
            .image_view(y_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let cb_info = [vk::DescriptorImageInfo::default()
            .image_view(cb_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let cr_info = [vk::DescriptorImageInfo::default()
            .image_view(cr_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let rgba_info = [vk::DescriptorImageInfo::default()
            .image_view(rgba_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&y_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&cb_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&cr_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&rgba_info),
        ];
        // SAFETY: 描述符集与引用的视图句柄均有效，且 `set` 未被在途提交引用。
        unsafe {
            self.ctx.device().update_descriptor_sets(&writes, &[]);
        }
    }

    /// 绑定 Quant 描述符集（对应 `quant_set_layout`）：
    /// `binding 0` = `COMBINED_IMAGE_SAMPLER`（`sampler` + `band_view`），
    /// `binding 1..=3` = `STORAGE_BUFFER`（`slot_meta`/`payload`/`slot_stats`），
    /// `binding 4` = `COMBINED_IMAGE_SAMPLER`（`sampler` + `ref_band_view`），
    /// `binding 5..=7` = `STORAGE_BUFFER`（`block_modes`/`prev_nonzero`/`tdc_params`）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_quant_set(
        &self,
        set: vk::DescriptorSet,
        sampler: vk::Sampler,
        band_view: vk::ImageView,
        ref_band_view: vk::ImageView,
        buffers: &[vk::Buffer; 3],
        tdc_buffers: &[vk::Buffer; 3],
    ) {
        let img_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(band_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let ref_img_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(ref_band_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let buf_infos: [vk::DescriptorBufferInfo; 3] = buffers.map(|buffer| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)
        });
        let tdc_buf_infos: [vk::DescriptorBufferInfo; 3] = tdc_buffers.map(|buffer| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)
        });
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_infos[0..1]),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_infos[1..2]),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_infos[2..3]),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ref_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&tdc_buf_infos[0..1]),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&tdc_buf_infos[1..2]),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(7)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&tdc_buf_infos[2..3]),
        ];
        // SAFETY: 所有 info 数组在调用期间有效，`set` 未被在途提交引用。
        unsafe {
            self.ctx.device().update_descriptor_sets(&writes, &[]);
        }
    }

    /// 绑定 Dequant / UpdateRef 描述符集（对应 `dequant_set_layout`）：
    /// `binding 0` = `payload_buf`，`binding 1` = `offsets_or_meta_buf`（均为 `STORAGE_BUFFER`），
    /// `binding 2` = `coeff_view`（`STORAGE_IMAGE`，布局 `GENERAL`），
    /// `binding 3` = `frame_params_buf`（`STORAGE_BUFFER`，首字为 `is_tdc_frame`）。
    pub(crate) fn bind_dequant_set(
        &self,
        set: vk::DescriptorSet,
        payload_buf: vk::Buffer,
        offsets_buf: vk::Buffer,
        coeff_view: vk::ImageView,
        frame_params_buf: vk::Buffer,
    ) {
        let buf_infos = [
            vk::DescriptorBufferInfo::default()
                .buffer(payload_buf)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(offsets_buf)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(frame_params_buf)
                .offset(0)
                .range(vk::WHOLE_SIZE),
        ];
        let img_info = [vk::DescriptorImageInfo::default()
            .image_view(coeff_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_infos[0..1]),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_infos[1..2]),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_infos[2..3]),
        ];
        // SAFETY: `buf_infos` 与 `img_info` 在调用期间有效，`set` 未被在途提交引用。
        unsafe {
            self.ctx.device().update_descriptor_sets(&writes, &[]);
        }
    }

    /// 用一次性的 `vkCmdFillBuffer` 清零或填充缓冲并阻塞等待完成（初始化用）。
    ///
    /// 复用工作区私有的 `self.command_buffer` 与 `self.fence`，通过 `&mut self` 串行化。
    pub(crate) fn fill_once(&mut self, buffer: vk::Buffer, size: u64, value: u32) -> Result<()> {
        let device = self.ctx.device();
        // SAFETY: 每次提交后都经过 `submit_and_wait` 等待完成，故重置和重录 `self.command_buffer` 安全。
        unsafe {
            device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("vkResetCommandBuffer: {e:?}")))?;
            device
                .begin_command_buffer(self.command_buffer, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer: {e:?}")))?;
            device.cmd_fill_buffer(self.command_buffer, buffer, 0, size, value);
            device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer: {e:?}")))?;
        }
        let res = self.ctx.submit_and_wait(self.command_buffer, self.fence);
        if res.is_err() {
            self.needs_device_wait.store(true, Ordering::Release);
        }
        res
    }

    /// 一次性把图像从 `UNDEFINED` 转到 `GENERAL` 布局并等待完成（初始化金字塔用）。
    ///
    /// 屏障设计意图：
    /// - `UNDEFINED → GENERAL`：丢弃未初始化内容，允许驱动跳过旧数据/压缩元数据保留；
    /// - 目标布局采用 `GENERAL`，使小波金字塔可同时作为 `STORAGE_IMAGE` 写入与
    ///   `COMBINED_IMAGE_SAMPLER` 采样，无需在逐级 DWT/iDWT 间反复切换布局；
    /// - `TOP_OF_PIPE (empty) → COMPUTE_SHADER (SHADER_READ | SHADER_WRITE)`：确保后续所有
    ///   计算着色器读写均在布局转换生效之后执行。
    pub(crate) fn transition_image_to_general_once(
        &mut self,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
    ) -> Result<()> {
        let device = self.ctx.device();
        // SAFETY: `self.command_buffer` 空闲可重录，`image` 与 `range` 合法且由同一设备创建。
        unsafe {
            device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Gpu(format!("vkResetCommandBuffer: {e:?}")))?;
            device
                .begin_command_buffer(self.command_buffer, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer: {e:?}")))?;
            let barrier = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
            device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer: {e:?}")))?;
        }
        let res = self.ctx.submit_and_wait(self.command_buffer, self.fence);
        if res.is_err() {
            self.needs_device_wait.store(true, Ordering::Release);
        }
        res
    }

    /// 一次性把图像的多个子区域拷到 staging 缓冲并等待完成（调试回读金字塔用）。
    ///
    /// 仅借用 `&self`：临时分配独立命令缓冲与 fence，不与 `self.command_buffer` 冲突。
    /// 内部插入两道全局内存屏障：
    /// 1. `COMPUTE_SHADER (SHADER_WRITE) → TRANSFER (TRANSFER_READ)`：确保此前计算着色器
    ///    对图像的写入已刷新并对传输拷贝可见；
    /// 2. `TRANSFER (TRANSFER_WRITE) → HOST (HOST_READ)`：配合随后的 fence 等待及调用方
    ///    非 coherent 内存 invalidate，构成完整的 GPU→CPU 内存可见性链。
    pub(crate) fn copy_image_to_buffer_once(
        &self,
        image: vk::Image,
        layout: vk::ImageLayout,
        dst: vk::Buffer,
        regions: &[vk::BufferImageCopy],
    ) -> Result<()> {
        let device = self.ctx.device();
        let command = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| Error::Gpu(format!("vkAllocateCommandBuffers: {e:?}")))?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| Error::Gpu(format!("vkCreateFence: {e:?}")))?;
        let result = (|| -> Result<()> {
            unsafe {
                device
                    .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                    .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer: {e:?}")))?;
                // 先让上一阶段 compute 对图像的写入可见于传输引擎读取。
                let to_transfer = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[to_transfer],
                    &[],
                    &[],
                );
                device.cmd_copy_image_to_buffer(command, image, layout, dst, regions);
                // 再把传输写入刷新到 HOST 域，供 CPU 读取 staging 缓冲。
                let to_host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[to_host],
                    &[],
                    &[],
                );
                device
                    .end_command_buffer(command)
                    .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer: {e:?}")))?;
            }
            self.ctx.submit_and_wait(command, fence)
        })();
        // SAFETY: 若提交成功，`submit_and_wait` 已等待 fence 完成；若录制/提交失败则命令未在途，
        // 两种情况下释放临时 fence 与命令缓冲均安全。
        unsafe {
            device.destroy_fence(fence, None);
            device.free_command_buffers(self.command_pool, &[command]);
        }
        result
    }

    /// 一次性把 `src` 拷到 `dst` 并等待完成（初始化/回读补拷/调试用）。
    ///
    /// 与 [`Self::copy_image_to_buffer_once`] 类似，临时分配命令缓冲与 fence 以支持 `&self`
    /// 调用，并在拷贝后插入 `TRANSFER_WRITE → HOST_READ` 屏障确保拷贝结果对宿主可见。
    pub(crate) fn copy_once(&self, src: vk::Buffer, dst: vk::Buffer, size: u64) -> Result<()> {
        let device = self.ctx.device();
        let command = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| Error::Gpu(format!("vkAllocateCommandBuffers: {e:?}")))?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| Error::Gpu(format!("vkCreateFence: {e:?}")))?;
        let result = (|| -> Result<()> {
            unsafe {
                device
                    .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                    .map_err(|e| Error::Gpu(format!("vkBeginCommandBuffer: {e:?}")))?;
                device.cmd_copy_buffer(command, src, dst, &[vk::BufferCopy::default().size(size)]);
                // 刷新传输写入到 HOST 可见域（对纯 device→device 拷贝无害，但简化调用方契约）。
                let to_host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[to_host],
                    &[],
                    &[],
                );
                device
                    .end_command_buffer(command)
                    .map_err(|e| Error::Gpu(format!("vkEndCommandBuffer: {e:?}")))?;
            }
            self.ctx.submit_and_wait(command, fence)
        })();
        // SAFETY: 提交已通过 fence 完成或尚未提交，释放临时资源安全。
        unsafe {
            device.destroy_fence(fence, None);
            device.free_command_buffers(self.command_pool, &[command]);
        }
        result
    }

    /// 返回可选的硬件性能查询池句柄（未启用 `UULAN_PERF_QUERY` 时为 `None`）。
    pub(crate) fn perf_pool(&self) -> Option<vk::QueryPool> {
        self.perf_pool
    }

    /// 供编码/解码多帧上下文调用的 perf pool 宿主侧重置入口。
    ///
    /// 调用方须保证当前没有在途命令缓冲引用该查询池（通常在对应帧的 fence 等待之后调用）。
    pub(crate) fn reset_perf_pool_pub(&self) {
        if let Some(pool) = self.perf_pool {
            // SAFETY: `pool` 有效且此时无在途查询命令使用它。
            unsafe { self.ctx.device().reset_query_pool(pool, 0, 1) };
        }
    }

    /// 读取并打印围住目标 dispatch 的硬件计数器。
    ///
    /// 前 3 帧全部输出以观测冷启动行为，之后每 32 帧打印一行避免刷屏；
    /// 阶段标签由 `UULAN_PERF_STAGE` 环境变量指定（默认为 `"pack"`）。
    pub(crate) fn read_perf_pub(&mut self) {
        let (Some(perf), Some(pool)) = (self.ctx.perf(), self.perf_pool) else {
            return;
        };
        let values = perf.read(pool, self.ctx.device());
        if values.is_empty() {
            return;
        }
        self.perf_frames += 1;
        if self.perf_frames > 3 && !self.perf_frames.is_multiple_of(32) {
            return;
        }
        let text: Vec<String> = values
            .iter()
            .map(|(name, value)| format!("{name}={value:.2}"))
            .collect();
        let stage = std::env::var("UULAN_PERF_STAGE").unwrap_or_else(|_| "pack".to_string());
        println!(
            "[perf] {stage} #{:<4} {}",
            self.perf_frames,
            text.join("  ")
        );
    }
}

impl Drop for Workspace {
    /// 按逆序销毁查询池、围栏、命令池与描述符池。
    ///
    /// # 销毁顺序与依赖关系
    /// 1. 正常情况下，工作区的一次性命令已同步等待完成，且所属 `GpuEncoder`/`GpuDecoder`
    ///    在析构时已等待其全部在途帧上下文 fence；仅当 `needs_device_wait` 为真（异常路径）
    ///    时才兜底调用带锁的 `wait_idle()`；
    /// 2. 销毁 `perf_pool` 与 `fence`；
    /// 3. 销毁 `command_pool`（隐式释放 `command_buffer`）与 `descriptor_pool`（隐式释放全部分配的集）；
    /// 4. 最后释放字段 `ctx: Arc<GpuContext>`，保证 `vk::Device` 存活至所有子对象销毁完毕。
    fn drop(&mut self) {
        if self.needs_device_wait.load(Ordering::Acquire) {
            self.ctx.wait_idle();
        }
        // SAFETY: 所有引用本工作区对象的提交均已通过 fence 或异常兜底 `wait_idle()` 完成。
        unsafe {
            let device = self.ctx.device();
            if let Some(pool) = self.perf_pool {
                device.destroy_query_pool(pool, None);
            }
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}
