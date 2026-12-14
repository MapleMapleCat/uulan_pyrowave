//! Windows D3D11 ↔ Vulkan zero-copy interop helpers for PyroWave (single-plane NT shared
//! BGRA8/RGBA8 textures + shared `ID3D11Fence` imported as Vulkan 1.2 Timeline Semaphore).
//!
//! Single-plane BGRA8 (Host input) and RGBA8 (Viewer output) avoid the Windows multi-planar NV12
//! tiling quirks documented in upstream PyroWave (`pyrowave_c_interop_test.cpp`), working cleanly
//! across all resolutions (1080p, 1440p, 4K, etc.).

use anyhow::{anyhow, Context, Result};
use std::sync::Arc;
use uulan_pyrowave::gpu::{
    vk, ExternalImage, ExternalImageDesc, ExternalMemoryHandle, ExternalPlaneView,
    ExternalQueueRef, ExternalSemaphoreHandle, ExternalSync, GpuContext, GpuSyncOp, GpuSyncPoint,
};
use windows::core::Interface;
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Device, ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4, ID3D11Fence,
    ID3D11Texture2D, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_FENCE_FLAG_SHARED,
    D3D11_RESOURCE_MISC_SHARED, D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_DEFAULT,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{IDXGIDevice, IDXGIResource1};

struct HandleGuard(HANDLE);

impl Drop for HandleGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

/// Returns whether D3D11 ↔ Vulkan single-plane zero-copy should be enabled for `(device, vk_ctx)`.
///
/// - `UULAN_PYROWAVE_NO_ZEROCOPY=1` disables it everywhere (for A/B benchmarking).
/// - Requires matching DXGI / Vulkan adapter LUIDs so cross-GPU handles are never imported.
/// - `UULAN_PYROWAVE_ZEROCOPY=1` forces enabling it when Vulkan reports interop support.
/// - Intel Windows drivers (`INTEL_PROPRIETARY_WINDOWS`) are excluded by default for stability
///   and because unified-memory iGPUs already achieve fast direct-mapped staging.
pub fn zerocopy_allowed(device: &ID3D11Device, vk_ctx: &GpuContext) -> bool {
    if std::env::var("UULAN_PYROWAVE_NO_ZEROCOPY").is_ok_and(|v| !v.is_empty() && v != "0") {
        return false;
    }
    let d3d_luid = adapter_luid(device);
    if d3d_luid.is_none() || d3d_luid != vk_ctx.info().device_luid {
        return false;
    }
    if !vk_ctx.confirm_interop_support() {
        return false;
    }
    if std::env::var("UULAN_PYROWAVE_ZEROCOPY").is_ok_and(|v| !v.is_empty() && v != "0") {
        return true;
    }
    vk_ctx.info().driver_id != vk::DriverId::INTEL_PROPRIETARY_WINDOWS
}

/// Returns the 8-byte DXGI adapter LUID backing `device`, formatted to match Vulkan's `deviceLUID`.
pub fn adapter_luid(device: &ID3D11Device) -> Option<[u8; 8]> {
    unsafe {
        let dxgi: IDXGIDevice = device.cast().ok()?;
        let adapter = dxgi.GetAdapter().ok()?;
        let desc = adapter.GetDesc().ok()?;
        let mut out = [0u8; 8];
        out[..4].copy_from_slice(&desc.AdapterLuid.LowPart.to_le_bytes());
        out[4..].copy_from_slice(&desc.AdapterLuid.HighPart.to_le_bytes());
        Some(out)
    }
}

/// Shared D3D11.4 `ID3D11Fence` paired with its imported Vulkan Timeline Semaphore.
pub struct SharedFence {
    pub d3d_fence: ID3D11Fence,
    pub d3d_ctx4: ID3D11DeviceContext4,
    pub vk_sync: ExternalSync,
}

// SAFETY: Both D3D11 devices in uulan enable `ID3D11Multithread::SetMultithreadProtected(true)`
// and `ExternalSync` is `Send`.
unsafe impl Send for SharedFence {}
unsafe impl Sync for SharedFence {}

impl SharedFence {
    pub fn new(
        device: &ID3D11Device,
        ctx: &ID3D11DeviceContext,
        vk_ctx: Arc<GpuContext>,
    ) -> Result<Self> {
        unsafe {
            let dev5: ID3D11Device5 = device
                .cast()
                .context("D3D11 device lacks ID3D11Device5 (Windows 10 1703+ required)")?;
            let ctx4: ID3D11DeviceContext4 = ctx
                .cast()
                .context("D3D11 context lacks ID3D11DeviceContext4")?;
            let mut fence: Option<ID3D11Fence> = None;
            dev5.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut fence)
                .context("ID3D11Device5::CreateFence(SHARED)")?;
            let d3d_fence = fence.ok_or_else(|| anyhow!("CreateFence returned null"))?;
            let handle = d3d_fence
                .CreateSharedHandle(None, GENERIC_ALL.0, None)
                .context("ID3D11Fence::CreateSharedHandle")?;
            let _guard = HandleGuard(handle);
            let vk_sync = ExternalSync::import(
                vk_ctx,
                vk::SemaphoreType::TIMELINE,
                ExternalSemaphoreHandle::D3d12Fence(handle.0 as isize),
                false,
            )
            .context("ExternalSync::import(D3d12Fence)")?;
            Ok(Self {
                d3d_fence,
                d3d_ctx4: ctx4,
                vk_sync,
            })
        }
    }

    pub fn d3d_signal_and_flush(&self, value: u64) -> Result<()> {
        unsafe {
            self.d3d_ctx4
                .Signal(&self.d3d_fence, value)
                .context("ID3D11DeviceContext4::Signal")?;
            self.d3d_ctx4.Flush();
        }
        Ok(())
    }

    pub fn d3d_wait(&self, value: u64) -> Result<()> {
        unsafe {
            self.d3d_ctx4
                .Wait(&self.d3d_fence, value)
                .context("ID3D11DeviceContext4::Wait")?;
        }
        Ok(())
    }

    pub fn vk_point(&self, value: u64) -> GpuSyncPoint {
        GpuSyncPoint {
            semaphore: self.vk_sync.semaphore(),
            value,
        }
    }
}

/// Shared D3D11 `BGRA8_UNORM` texture imported into Vulkan (`SAMPLED`) for zero-copy
/// `encode_gpu_scaled_into` (GPU RGB→YCbCr 4:2:0 + DWT + Quant + RDO + Pack in one submission).
pub struct SharedBgraInput {
    /// View MUST be declared before `vk_image` so Vulkan destroys the image view before the image.
    pub view: ExternalPlaneView,
    pub vk_image: ExternalImage,
    pub d3d_tex: ID3D11Texture2D,
}

// SAFETY: `ID3D11Texture2D` is on a multithread-protected D3D11 device; Vulkan objects are `Send`.
unsafe impl Send for SharedBgraInput {}

impl SharedBgraInput {
    pub fn new(
        device: &ID3D11Device,
        vk_ctx: Arc<GpuContext>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let d3d_tex = create_shared_2d(device, width, height, DXGI_FORMAT_B8G8R8A8_UNORM)?;
        let handle = export_dxgi_nt_handle(&d3d_tex)?;
        let _guard = HandleGuard(handle);
        let desc = ExternalImageDesc {
            width,
            height,
            format: vk::Format::B8G8R8A8_UNORM,
            usage: vk::ImageUsageFlags::SAMPLED,
            flags: vk::ImageCreateFlags::empty(),
            mip_levels: 1,
            array_layers: 1,
        };
        let vk_image = unsafe {
            ExternalImage::import(
                vk_ctx,
                &desc,
                ExternalMemoryHandle::D3d11Texture(handle.0 as isize),
            )
        }
        .context("ExternalImage::import(D3D11 BGRA8 input)")?;
        let view = vk_image
            .create_plane_view(vk::ImageAspectFlags::COLOR, vk::ImageUsageFlags::SAMPLED)
            .context("create_plane_view(BGRA8 SAMPLED)")?;
        Ok(Self {
            view,
            vk_image,
            d3d_tex,
        })
    }

    pub fn sync_op(&self, sync: Option<GpuSyncPoint>) -> GpuSyncOp {
        GpuSyncOp {
            images: vec![ExternalQueueRef {
                image: self.vk_image.image,
                queue_family_index: vk::QUEUE_FAMILY_EXTERNAL,
                layout: vk::ImageLayout::GENERAL,
            }],
            sync,
        }
    }
}

/// Shared D3D11 `RGBA8_UNORM` texture imported into Vulkan (`STORAGE`) for zero-copy
/// `take_frame_gpu_rgba` decoding and direct D3D11 VideoProcessor presentation.
pub struct SharedRgbaOutput {
    /// View MUST be declared before `vk_image` so Vulkan destroys the image view before the image.
    pub view: ExternalPlaneView,
    pub vk_image: ExternalImage,
    pub d3d_tex: ID3D11Texture2D,
}

// SAFETY: `ID3D11Texture2D` is on a multithread-protected D3D11 device; Vulkan objects are `Send`.
unsafe impl Send for SharedRgbaOutput {}

impl SharedRgbaOutput {
    pub fn new(
        device: &ID3D11Device,
        vk_ctx: Arc<GpuContext>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let d3d_tex = create_shared_2d(device, width, height, DXGI_FORMAT_R8G8B8A8_UNORM)?;
        let handle = export_dxgi_nt_handle(&d3d_tex)?;
        let _guard = HandleGuard(handle);
        let desc = ExternalImageDesc::rgba8(width, height, vk::ImageUsageFlags::STORAGE);
        let vk_image = unsafe {
            ExternalImage::import(
                vk_ctx,
                &desc,
                ExternalMemoryHandle::D3d11Texture(handle.0 as isize),
            )
        }
        .context("ExternalImage::import(D3D11 RGBA8 output)")?;
        let view = vk_image
            .create_plane_view(vk::ImageAspectFlags::COLOR, vk::ImageUsageFlags::STORAGE)
            .context("create_plane_view(RGBA8 STORAGE)")?;
        Ok(Self {
            view,
            vk_image,
            d3d_tex,
        })
    }

    pub fn sync_op(&self, sync: Option<GpuSyncPoint>) -> GpuSyncOp {
        GpuSyncOp {
            images: vec![ExternalQueueRef {
                image: self.vk_image.image,
                queue_family_index: vk::QUEUE_FAMILY_EXTERNAL,
                layout: vk::ImageLayout::GENERAL,
            }],
            sync,
        }
    }
}

fn create_shared_2d(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
) -> Result<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0) as u32,
    };
    let mut tex = None;
    unsafe {
        device
            .CreateTexture2D(&desc, None, Some(&mut tex))
            .with_context(|| format!("CreateTexture2D (shared {format:?})"))?;
    }
    tex.ok_or_else(|| anyhow!("CreateTexture2D (shared {format:?}) returned null"))
}

fn export_dxgi_nt_handle(tex: &ID3D11Texture2D) -> Result<HANDLE> {
    unsafe {
        let res: IDXGIResource1 = tex
            .cast()
            .context("ID3D11Texture2D lacks IDXGIResource1")?;
        res.CreateSharedHandle(None, GENERIC_ALL.0, None)
            .context("IDXGIResource1::CreateSharedHandle")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d11_vk_single_plane_zerocopy_roundtrip() {
        use uulan_pyrowave::gpu::ScaledEncodeInfo;
        use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
        use windows::Win32::Graphics::Direct3D11::{
            D3D11CreateDevice, ID3D11Multithread, ID3D11VideoDevice, D3D11_CPU_ACCESS_READ,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
            D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_READ, D3D11_SDK_VERSION,
            D3D11_TEX2D_VPIV, D3D11_USAGE_STAGING, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
            D3D11_VIDEO_PROCESSOR_CONTENT_DESC, D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC,
            D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0, D3D11_VIDEO_USAGE_OPTIMAL_SPEED,
            D3D11_VPIV_DIMENSION_TEXTURE2D,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_RATIONAL;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};

        let Ok(vk_ctx) = GpuContext::shared() else {
            return;
        };
        let Some(vk_luid) = vk_ctx.info().device_luid else {
            return;
        };
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
            return;
        };
        let mut adapter = None;
        for i in 0..16u32 {
            let Ok(a) = (unsafe { factory.EnumAdapters1(i) }) else {
                break;
            };
            let Ok(d) = (unsafe { a.GetDesc1() }) else {
                continue;
            };
            let mut luid = [0u8; 8];
            luid[..4].copy_from_slice(&d.AdapterLuid.LowPart.to_le_bytes());
            luid[4..].copy_from_slice(&d.AdapterLuid.HighPart.to_le_bytes());
            if luid == vk_luid {
                adapter = Some(a);
                break;
            }
        }
        let Some(adapter) = adapter else { return };

        let mut dev = None;
        let mut ctx = None;
        let created = unsafe {
            D3D11CreateDevice(
                &adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                None,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut dev),
                None,
                Some(&mut ctx),
            )
            .or_else(|_| {
                D3D11CreateDevice(
                    &adapter,
                    D3D_DRIVER_TYPE_UNKNOWN,
                    None,
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut dev),
                    None,
                    Some(&mut ctx),
                )
            })
        };
        if created.is_err() {
            return;
        }
        let dev = dev.unwrap();
        let ctx = ctx.unwrap();
        if let Ok(mt) = dev.cast::<ID3D11Multithread>() {
            unsafe {
                let _ = mt.SetMultithreadProtected(true);
            }
        }
        if !zerocopy_allowed(&dev, &vk_ctx) {
            return;
        }

        let scale_info = ScaledEncodeInfo {
            ycbcr_range: uulan_pyrowave::YcbcrRange::Limited,
            ycbcr_range_bit_depth: 8,
            ycbcr_chroma_midpoint: 128.0 / 255.0,
            ..Default::default()
        };

        for (w, h, chroma) in [
            (1920u32, 1080u32, uulan_pyrowave::ChromaSubsampling::Chroma420),
            (1920u32, 1080u32, uulan_pyrowave::ChromaSubsampling::Chroma444),
            (2560u32, 1440u32, uulan_pyrowave::ChromaSubsampling::Chroma420),
            (2560u32, 1440u32, uulan_pyrowave::ChromaSubsampling::Chroma444),
        ] {
            let mut info = uulan_pyrowave::VideoInfo::new(w, h, chroma);
            info.ycbcr_range = uulan_pyrowave::YcbcrRange::Limited;

            let mut enc = uulan_pyrowave::Encoder::with_options(
                info,
                uulan_pyrowave::EncoderOptions {
                    acceleration: uulan_pyrowave::Acceleration::Vulkan,
                    device_luid: Some(vk_luid),
                    ..Default::default()
                },
            )
            .unwrap();
            let mut dec = uulan_pyrowave::Decoder::with_options(
                info,
                uulan_pyrowave::DecoderOptions {
                    acceleration: uulan_pyrowave::Acceleration::Vulkan,
                    device_luid: Some(vk_luid),
                    ..Default::default()
                },
            )
            .unwrap();

            let d3d_to_vk = SharedFence::new(&dev, &ctx, vk_ctx.clone()).unwrap();
            let vk_to_d3d = SharedFence::new(&dev, &ctx, vk_ctx.clone()).unwrap();
            let slot_in = SharedBgraInput::new(&dev, vk_ctx.clone(), w, h).unwrap();
            let slot_out = SharedRgbaOutput::new(&dev, vk_ctx.clone(), w, h).unwrap();

            // Verify D3D11 VideoProcessor accepts SharedRgbaOutput as an input surface.
            if let Ok(vdev) = dev.cast::<ID3D11VideoDevice>() {
                unsafe {
                    let vp_desc = D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
                        InputFrameFormat: D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
                        InputFrameRate: DXGI_RATIONAL {
                            Numerator: 60,
                            Denominator: 1,
                        },
                        InputWidth: w,
                        InputHeight: h,
                        OutputFrameRate: DXGI_RATIONAL {
                            Numerator: 60,
                            Denominator: 1,
                        },
                        OutputWidth: w,
                        OutputHeight: h,
                        Usage: D3D11_VIDEO_USAGE_OPTIMAL_SPEED,
                    };
                    let en = vdev.CreateVideoProcessorEnumerator(&vp_desc).unwrap();
                    let ivd = D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
                        FourCC: 0,
                        ViewDimension: D3D11_VPIV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0 {
                            Texture2D: D3D11_TEX2D_VPIV {
                                MipSlice: 0,
                                ArraySlice: 0,
                            },
                        },
                    };
                    let mut view = None;
                    vdev.CreateVideoProcessorInputView(&slot_out.d3d_tex, &en, &ivd, Some(&mut view))
                        .expect("CreateVideoProcessorInputView(RGBA8)");
                }
            }

            // Build deterministic BGRA test pattern and upload into SharedBgraInput.
            let mut bgra = vec![0u8; (w * h * 4) as usize];
            for row in 0..h as usize {
                for col in 0..w as usize {
                    let i = (row * w as usize + col) * 4;
                    bgra[i] = ((col * 255) / w as usize) as u8; // B
                    bgra[i + 1] = ((row * 255) / h as usize) as u8; // G
                    bgra[i + 2] = (((col + row) / 4) & 0xFF) as u8; // R
                    bgra[i + 3] = 255;
                }
            }
            let mut bs = Vec::new();
            for frame_i in 1..=3u64 {
                unsafe {
                    ctx.UpdateSubresource(&slot_in.d3d_tex, 0, None, bgra.as_ptr() as *const _, w * 4, 0);
                }
                d3d_to_vk.d3d_signal_and_flush(frame_i).unwrap();

                let acq_in = slot_in.sync_op(Some(d3d_to_vk.vk_point(frame_i)));
                let rel_in = slot_in.sync_op(None);
                enc.encode_gpu_scaled_into(
                    &slot_in.view,
                    &scale_info,
                    Some(&acq_in),
                    Some(&rel_in),
                    200_000,
                    &mut bs,
                )
                .unwrap();

                dec.push_packet(&bs).unwrap();
                let acq_out = slot_out.sync_op(None);
                let rel_out = slot_out.sync_op(Some(vk_to_d3d.vk_point(frame_i)));
                let seq = dec
                    .take_frame_gpu_rgba(true, &slot_out.view, Some(&acq_out), Some(&rel_out))
                    .unwrap();
                assert!(seq.is_some());
                vk_to_d3d.d3d_wait(frame_i).unwrap();
            }

            // Read back RGBA8 output via D3D11 staging texture and check RGB PSNR vs input BGRA.
            let rb_desc = D3D11_TEXTURE2D_DESC {
                Width: w,
                Height: h,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut rb = None;
            unsafe {
                dev.CreateTexture2D(&rb_desc, None, Some(&mut rb)).unwrap();
            }
            let rb = rb.unwrap();
            let psnr = unsafe {
                ctx.CopyResource(&rb, &slot_out.d3d_tex);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                ctx.Map(&rb, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                    .unwrap();
                let pitch = mapped.RowPitch as usize;
                let base = mapped.pData as *const u8;
                let mut sse = 0.0f64;
                for row in 0..h as usize {
                    let got = std::slice::from_raw_parts(base.add(row * pitch), (w * 4) as usize);
                    let exp = &bgra[row * (w * 4) as usize..(row + 1) * (w * 4) as usize];
                    for col in 0..w as usize {
                        let gi = col * 4;
                        let dr = got[gi] as f64 - exp[gi + 2] as f64;
                        let dg = got[gi + 1] as f64 - exp[gi + 1] as f64;
                        let db = got[gi + 2] as f64 - exp[gi] as f64;
                        sse += dr * dr + dg * dg + db * db;
                    }
                }
                ctx.Unmap(&rb, 0);
                let mse = sse / (w as f64 * h as f64 * 3.0);
                if mse <= 1e-12 {
                    99.0
                } else {
                    10.0 * (255.0 * 255.0 / mse).log10()
                }
            };
            eprintln!(
                "single-plane zero-copy {w}x{h} {:?}: RGB PSNR = {psnr:.2} dB ({} B/f)",
                chroma,
                bs.len()
            );
            assert!(psnr > 35.0, "low RGB PSNR {psnr:.2} dB at {w}x{h} {chroma:?}");

            // Drop codec objects before shared views/images/fences.
            drop(enc);
            drop(dec);
        }
    }
}
