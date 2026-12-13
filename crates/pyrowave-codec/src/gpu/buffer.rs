//! 设备内存缓冲的 RAII 封装。
//!
//! 统一封装两类 Vulkan 缓冲：
//! - **设备本地缓冲**（`host = false`）：优先分配 `DEVICE_LOCAL` 显存，仅由 GPU 着色器或 DMA 传输访问；
//! - **宿主可见缓冲**（`host = true`）：分配 `HOST_VISIBLE` 内存并在创建时持久映射，避免每帧重复
//!   `vkMapMemory`/`vkUnmapMemory`，同时按内存属性自动处理非 `HOST_COHERENT` 显存的 flush/invalidate。
//!
//! 每个缓冲持有 `Arc<GpuContext>`，Drop 时自动按逆序解除映射并销毁 Vulkan 对象；工作区
//! 可以按任意顺序释放缓冲，不会出现“逻辑设备先于缓冲销毁”的悬垂句柄。

use std::sync::Arc;

use ash::vk;
use bytemuck::Pod;

use super::context::GpuContext;
use crate::error::{Error, Result};

/// 一块绑定了独立 `vk::DeviceMemory` 的 Vulkan 缓冲。
///
/// 不变量：
/// - `ptr` 非空当且仅当创建时 `host == true`，且在 `Drop` 之前始终保持有效持久映射；
/// - `size` 始终 ≥ 4，且不超过底层 `vk::DeviceMemory` 的实际分配大小 `req.size`。
pub(crate) struct GpuBuffer {
    /// 保持设备和实例存活至缓冲释放之后；同时提供 `device` 句柄。
    ctx: Arc<GpuContext>,
    /// Vulkan 缓冲句柄。
    pub(crate) buffer: vk::Buffer,
    /// 绑定到 `buffer` 的设备内存句柄。
    memory: vk::DeviceMemory,
    /// 逻辑字节数（已向上钳位至至少 4 字节）。
    pub(crate) size: u64,
    /// 持久映射的宿主指针；仅 host-visible 缓冲非空，device-local 缓冲为空指针。
    ptr: *mut u8,
    /// 是否为 `HOST_COHERENT` 内存（为 `false` 时，CPU 写后需 flush、读前需 invalidate）。
    coherent: bool,
}

// SAFETY: 原始指针 `ptr` 指向本对象独占持有的持久映射 Vulkan 显存；`GpuBuffer` 未实现 `Sync`，
// 不会发生跨线程共享并发读写。跨线程转移所有权（`Send`）时由所属工作区通过 `&mut self`
// 串行访问，且 `ctx` 为 `Arc<GpuContext>`（`Send + Sync`）。
unsafe impl Send for GpuBuffer {}

impl GpuBuffer {
    /// 创建缓冲并按访问模式选择最合适的 Vulkan 内存类型。
    ///
    /// 内存类型选择策略：
    /// - `host == true`：按 `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` →
    ///   `HOST_VISIBLE | HOST_COHERENT` → `HOST_VISIBLE` 三级回退。优先 cached+coherent
    ///   可避免 CPU 读回大缓冲时落入 uncached 内存导致性能暴跌；仅落到最后一级时标记
    ///   `coherent = false` 并在读写路径手动维护缓存一致性。创建成功后立即持久映射并清零。
    /// - `host == false`：优先 `DEVICE_LOCAL`，若设备无纯设备本地类型（如部分核显或软件实现）
    ///   则回退为任意满足 `memory_type_bits` 的内存类型。
    pub(crate) fn new(
        ctx: Arc<GpuContext>,
        size: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
    ) -> Result<Self> {
        // Vulkan 不允许 0 字节缓冲；参数/空数据也至少保留 4 字节。
        let size = size.max(4);
        // SAFETY: `ctx.device` 为有效逻辑设备，`BufferCreateInfo` 指针仅在调用期间借用。
        let buffer = unsafe {
            ctx.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| Error::Gpu(format!("vkCreateBuffer({size} B): {e:?}")))?;
        // SAFETY: `buffer` 刚由同一 `ctx.device` 创建且尚未销毁。
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };

        let (memory_index, coherent) = if host {
            // 优先 cached + coherent：回读 27 MB 量化块时，未缓存映射会让
            // CPU 逐字段读取慢一个数量级。
            let cached = ctx.find_memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
            );
            let coherent = ctx.find_memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            );
            match (cached, coherent) {
                (Some(index), _) => (index, true),
                (None, Some(index)) => (index, true),
                (None, None) => {
                    let index = ctx
                        .find_memory_type(
                            req.memory_type_bits,
                            vk::MemoryPropertyFlags::HOST_VISIBLE,
                        )
                        .ok_or_else(|| Error::Gpu("no host-visible Vulkan memory type".into()))?;
                    (index, false)
                }
            }
        } else {
            let index = ctx
                .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| {
                    // 集成 GPU 或软件实现可能没有纯 DEVICE_LOCAL 类型。
                    ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty())
                })
                .ok_or_else(|| Error::Gpu("no Vulkan memory type for device buffer".into()))?;
            (index, true)
        };

        // 按 `req.size`（含对齐与驱动填充）而非逻辑 `size` 分配底层显存。
        // SAFETY: `memory_index` 来自 `req.memory_type_bits` 中匹配的有效类型索引。
        let memory = match unsafe {
            ctx.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(memory_index),
                None,
            )
        } {
            Ok(memory) => memory,
            Err(e) => {
                // 分配失败时回滚销毁已创建的缓冲句柄，避免资源泄漏。
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(Error::Gpu(format!("vkAllocateMemory({size} B): {e:?}")));
            }
        };

        // SAFETY: `memory` 满足 `req.size` 与 `req.alignment`（偏移 0 天然对齐）且未被重复绑定。
        if let Err(e) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_buffer(buffer, None);
            }
            return Err(Error::Gpu(format!("vkBindBufferMemory: {e:?}")));
        }

        let ptr = if host {
            // 持久映射直到 `Drop::drop` 才解除；映射长度取逻辑 `size`（≤ `req.size`）。
            match unsafe {
                ctx.device
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            } {
                Ok(ptr) => {
                    // 初始清零，尤其是解码端金字塔里不传输的中间 LL 区域。
                    // SAFETY: `ptr` 指向至少 `size` 字节的可写映射区间。
                    unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, size as usize) };
                    ptr as *mut u8
                }
                Err(e) => {
                    unsafe {
                        ctx.device.free_memory(memory, None);
                        ctx.device.destroy_buffer(buffer, None);
                    }
                    return Err(Error::Gpu(format!("vkMapMemory: {e:?}")));
                }
            }
        } else {
            std::ptr::null_mut()
        };

        Ok(Self {
            ctx,
            buffer,
            memory,
            size,
            ptr,
            coherent,
        })
    }

    /// 是否可被宿主直接访问。
    #[inline]
    pub(crate) fn is_host_visible(&self) -> bool {
        !self.ptr.is_null()
    }

    /// 把 `data` 写到缓冲的 `byte_offset` 处，并在非 coherent 内存上自动 flush。
    ///
    /// # 前置条件
    /// - 仅允许对 host-visible 缓冲调用；
    /// - 调用方须保证 `byte_offset + data.len() <= self.size`，且当前无 GPU 命令在读写该区域。
    pub(crate) fn write(&self, byte_offset: u64, data: &[u8]) {
        debug_assert!(self.is_host_visible());
        debug_assert!(byte_offset + data.len() as u64 <= self.size);
        // SAFETY: `self.ptr` 指向至少 `self.size` 字节的有效映射区，且 `data` 为独立切片不与之重叠。
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.ptr.add(byte_offset as usize),
                data.len(),
            );
        }
        self.flush();
    }

    /// 把一片 `u32` 数据按原始字节顺序写到缓冲偏移处，并自动处理非 coherent flush。
    pub(crate) fn write_u32s(&self, byte_offset: u64, data: &[u32]) {
        self.write(byte_offset, bytemuck::cast_slice(data));
    }

    /// 获取整个 host-visible 缓冲的可变字节切片，用于零拷贝就地填充。
    ///
    /// 通过 `&mut self` 阻止与其它切片产生别名冲突；写入完成后，调用方必须
    /// 调用 [`Self::flush_all`] 以确保非 `HOST_COHERENT` 内存上的修改对 GPU 可见。
    pub(crate) fn as_mut_bytes(&mut self) -> &mut [u8] {
        debug_assert!(self.is_host_visible());
        // SAFETY: 仅在 `self.ptr` 非空时调用，且持有 `&mut self` 保证独占访问整个映射区间。
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size as usize) }
    }

    /// 对非 `HOST_COHERENT` 内存执行全缓冲写后 flush，使宿主写入对后续 GPU 提交可见。
    pub(crate) fn flush_all(&self) {
        self.flush();
    }

    /// 把整个 host-visible 缓冲按类型 `T` 解释为只读切片。
    ///
    /// 读取前会自动对非 `HOST_COHERENT` 内存执行 invalidate；调用方仍需先通过
    /// fence 等待与 `TRANSFER_WRITE → HOST_READ` 管线屏障确保 GPU 写入已完成。
    /// 返回切片的生命周期绑定到 `&self`，且假设映射基址满足 `align_of::<T>()`
    /// （Vulkan `minMemoryMapAlignment` 至少为 64 字节）。
    pub(crate) fn cast_slice<T: Pod>(&self) -> &[T] {
        debug_assert!(self.is_host_visible());
        self.invalidate();
        let len = self.size as usize / std::mem::size_of::<T>();
        // SAFETY: `self.ptr` 满足对齐且覆盖 `len * size_of::<T>() <= self.size` 字节，`T: Pod` 允许任意位模式。
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, len) }
    }

    /// 非 `HOST_COHERENT` 内存的写后 flush。
    ///
    /// 使用 `offset = 0` + `vk::WHOLE_SIZE` 可自动满足 `nonCoherentAtomSize` 对齐要求，
    /// 避免局部刷新因边界未对齐违反 Vulkan 规范。
    fn flush(&self) {
        if !self.coherent && !self.ptr.is_null() {
            let range = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: `self.memory` 当前处于持久映射状态且由 `self.ctx.device` 分配。
            unsafe {
                let _ = self.ctx.device.flush_mapped_memory_ranges(&range);
            }
        }
    }

    /// 非 `HOST_COHERENT` 内存的读前 invalidate，使 GPU 侧已提交的写入刷新到 CPU 缓存视图。
    fn invalidate(&self) {
        if !self.coherent && !self.ptr.is_null() {
            let range = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: `self.memory` 当前处于持久映射状态且由 `self.ctx.device` 分配。
            unsafe {
                let _ = self.ctx.device.invalidate_mapped_memory_ranges(&range);
            }
        }
    }
}

impl Drop for GpuBuffer {
    /// 按“解除映射 → 销毁缓冲 → 释放显存”的逆创建顺序回收资源。
    ///
    /// # 生命周期与同步依赖
    /// - 所属工作区在释放缓冲前已通过 `Workspace::drop`（`device_wait_idle`）保证设备上
    ///   不再有引用此缓冲的在途命令；
    /// - 字段 `ctx: Arc<GpuContext>` 在 `Drop::drop` 返回后才释放，确保 `vk::Device`
    ///   在整个销毁流程中保持有效。
    fn drop(&mut self) {
        // SAFETY: 句柄均由 `self.ctx.device` 创建，且无在途 GPU 命令引用该缓冲与显存。
        unsafe {
            if !self.ptr.is_null() {
                self.ctx.device.unmap_memory(self.memory);
            }
            self.ctx.device.destroy_buffer(self.buffer, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}
