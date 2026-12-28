//! D3D11 presentation: the decoder's NV12 surface is converted and scaled to the
//! flip-model swap chain by the GPU's fixed-function video processor in one Blt.

use super::decoder::Decoded;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::mem::ManuallyDrop;
use windows::core::Interface;
use windows::Win32::Foundation::{BOOL, HWND, RECT, S_FALSE, S_OK};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

const GPU_TIMER_SLOTS: usize = 4;

struct GpuTimerSlot {
    disjoint: ID3D11Query,
    start: ID3D11Query,
    end: ID3D11Query,
    in_flight: bool,
}

/// Non-blocking ring of D3D11 timestamp queries measuring true GPU `VideoProcessorBlt` execution
/// time (read back 1–2 frames later with `DONOTFLUSH` so it never stalls the render loop).
struct GpuTimer {
    slots: Vec<GpuTimerSlot>,
    write: usize,
    read: usize,
    last_gpu_us: Option<u64>,
}

impl GpuTimer {
    unsafe fn new(device: &ID3D11Device) -> Option<Self> {
        let make = |q: D3D11_QUERY| -> Option<ID3D11Query> {
            let desc = D3D11_QUERY_DESC {
                Query: q,
                MiscFlags: 0,
            };
            let mut out = None;
            device.CreateQuery(&desc, Some(&mut out)).ok()?;
            out
        };
        let mut slots = Vec::with_capacity(GPU_TIMER_SLOTS);
        for _ in 0..GPU_TIMER_SLOTS {
            slots.push(GpuTimerSlot {
                disjoint: make(D3D11_QUERY_TIMESTAMP_DISJOINT)?,
                start: make(D3D11_QUERY_TIMESTAMP)?,
                end: make(D3D11_QUERY_TIMESTAMP)?,
                in_flight: false,
            });
        }
        Some(Self {
            slots,
            write: 0,
            read: 0,
            last_gpu_us: None,
        })
    }

    unsafe fn poll(&mut self, ctx: &ID3D11DeviceContext) {
        let flags = D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32;
        while self.slots[self.read].in_flight {
            let slot = &mut self.slots[self.read];
            let mut dj = D3D11_QUERY_DATA_TIMESTAMP_DISJOINT::default();
            let hr = (Interface::vtable(ctx).GetData)(
                ctx.as_raw(),
                slot.disjoint.as_raw(),
                &mut dj as *mut _ as *mut core::ffi::c_void,
                std::mem::size_of::<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>() as u32,
                flags,
            );
            if hr == S_FALSE {
                break;
            }
            if hr != S_OK {
                slot.in_flight = false;
                self.read = (self.read + 1) % self.slots.len();
                continue;
            }
            let mut t0 = 0u64;
            let mut t1 = 0u64;
            let hr0 = (Interface::vtable(ctx).GetData)(
                ctx.as_raw(),
                slot.start.as_raw(),
                &mut t0 as *mut _ as *mut core::ffi::c_void,
                std::mem::size_of::<u64>() as u32,
                flags,
            );
            let hr1 = (Interface::vtable(ctx).GetData)(
                ctx.as_raw(),
                slot.end.as_raw(),
                &mut t1 as *mut _ as *mut core::ffi::c_void,
                std::mem::size_of::<u64>() as u32,
                flags,
            );
            if hr0 == S_FALSE || hr1 == S_FALSE {
                break;
            }
            if hr0 == S_OK && hr1 == S_OK && !dj.Disjoint.as_bool() && dj.Frequency > 0 && t1 >= t0
            {
                let us = ((t1 - t0) as u128 * 1_000_000 / dj.Frequency as u128) as u64;
                self.last_gpu_us = Some(us);
            }
            slot.in_flight = false;
            self.read = (self.read + 1) % self.slots.len();
        }
    }

    unsafe fn begin(&mut self, ctx: &ID3D11DeviceContext) -> Option<usize> {
        let idx = self.write;
        if self.slots[idx].in_flight {
            return None;
        }
        let slot = &self.slots[idx];
        ctx.Begin(&slot.disjoint);
        ctx.End(&slot.start);
        Some(idx)
    }

    unsafe fn end(&mut self, ctx: &ID3D11DeviceContext, idx: usize) {
        let slot = &mut self.slots[idx];
        ctx.End(&slot.end);
        ctx.End(&slot.disjoint);
        slot.in_flight = true;
        self.write = (idx + 1) % self.slots.len();
    }
}

pub struct Renderer {
    pub device: ID3D11Device,
    ctx: ID3D11DeviceContext,
    vdev: ID3D11VideoDevice,
    vctx: ID3D11VideoContext,
    swapchain: IDXGISwapChain1,
    tearing: bool,
    /// Wait for vblank when presenting (switchable during the session).
    pub vsync: bool,
    size: (u32, u32),
    vp: Option<Vp>,
    gpu_timer: Option<GpuTimer>,
}

// SAFETY: The D3D11 device is configured with `ID3D11Multithread::SetMultithreadProtected(true)`
// and `Renderer` is uniquely owned by one thread at a time (created on the HWND owner thread so
// `CreateSwapChainForHwnd` runs same-thread, then transferred exclusively to `render_thread`).
unsafe impl Send for Renderer {}

struct Vp {
    en: ID3D11VideoProcessorEnumerator,
    vp: ID3D11VideoProcessor,
    out: ID3D11VideoProcessorOutputView,
    inputs: HashMap<(usize, u32), ID3D11VideoProcessorInputView>,
    in_size: (u32, u32),
    in_format: DXGI_FORMAT,
}

/// Largest rect with the video's aspect ratio centred in the client area.
pub fn fit(client: (u32, u32), video: (u32, u32)) -> RECT {
    let (cw, ch) = (client.0.max(1) as u64, client.1.max(1) as u64);
    let (vw, vh) = (video.0.max(1) as u64, video.1.max(1) as u64);
    let (w, h) = if cw * vh > ch * vw { (ch * vw / vh, ch) } else { (cw, cw * vh / vw) };
    let x = (cw - w) / 2;
    let y = (ch - h) / 2;
    RECT { left: x as i32, top: y as i32, right: (x + w) as i32, bottom: (y + h) as i32 }
}

/// Like `fit`, but when the stream already has (almost) the size it would be scaled to, draw it
/// pixel for pixel: the host sizes the stream to the window, and a 0.2 % rescale blurs everything.
pub fn fit_exact(client: (u32, u32), video: (u32, u32)) -> RECT {
    let r = fit(client, video);
    let (fw, fh) = ((r.right - r.left) as i64, (r.bottom - r.top) as i64);
    let (vw, vh) = (video.0 as i64, video.1 as i64);
    if vw <= client.0 as i64 && vh <= client.1 as i64 && (fw - vw).abs() <= 8 && (fh - vh).abs() <= 8 {
        let x = (client.0 as i64 - vw) / 2;
        let y = (client.1 as i64 - vh) / 2;
        return RECT { left: x as i32, top: y as i32, right: (x + vw) as i32, bottom: (y + vh) as i32 };
    }
    r
}

impl Renderer {
    pub fn new(hwnd: HWND, size: (u32, u32), vsync: bool) -> Result<Self> {
        unsafe {
            let mut device = None;
            let mut ctx = None;
            let levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0];
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                None,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                Some(&levels),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut ctx),
            )
            .context("D3D11CreateDevice (video support)")?;
            let device = device.unwrap();
            let ctx = ctx.unwrap();
            super::log_crumb("d3d11_device_ok");
            // Media Foundation uses the device from its own threads.
            if let Ok(mt) = device.cast::<ID3D11Multithread>() {
                let _ = mt.SetMultithreadProtected(true);
            }
            if let Ok(d) = device.cast::<IDXGIDevice1>() {
                let _ = d.SetMaximumFrameLatency(1);
            }
            let vdev: ID3D11VideoDevice = device.cast()?;
            let vctx: ID3D11VideoContext = ctx.cast()?;

            let dxgi: IDXGIDevice = device.cast()?;
            let factory: IDXGIFactory2 = dxgi.GetAdapter()?.GetParent()?;
            let mut tearing = BOOL(0);
            if let Ok(f5) = factory.cast::<IDXGIFactory5>() {
                let _ = f5.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    &mut tearing as *mut _ as *mut _,
                    std::mem::size_of::<BOOL>() as u32,
                );
            }
            let tearing = tearing.as_bool();
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: size.0.max(1),
                Height: size.1.max(1),
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                Scaling: DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                AlphaMode: DXGI_ALPHA_MODE_IGNORE,
                Flags: if tearing { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32 } else { 0 },
                ..Default::default()
            };
            let swapchain = factory
                .CreateSwapChainForHwnd(&device, hwnd, &desc, None, None)
                .context("CreateSwapChainForHwnd")?;
            let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_WINDOW_CHANGES);
            super::log_crumb(&format!("swapchain_ok {}x{} tearing={}", desc.Width, desc.Height, tearing));

            let gpu_timer = GpuTimer::new(&device);
            Ok(Renderer { device, ctx, vdev, vctx, swapchain, tearing, vsync, size: (desc.Width, desc.Height), vp: None, gpu_timer })
        }
    }

    pub fn tearing(&self) -> bool {
        self.tearing
    }

    /// Most recent completed GPU execution time (µs) for `VideoProcessorBlt` (non-blocking).
    pub fn last_gpu_blt_us(&self) -> Option<u64> {
        self.gpu_timer.as_ref().and_then(|t| t.last_gpu_us)
    }

    pub fn resize(&mut self, size: (u32, u32)) -> Result<()> {
        if size.0 == 0 || size.1 == 0 || size == self.size {
            return Ok(());
        }
        self.vp = None; // releases the back-buffer view
        unsafe {
            let flags = if self.tearing { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING } else { DXGI_SWAP_CHAIN_FLAG(0) };
            self.swapchain.ResizeBuffers(0, size.0, size.1, DXGI_FORMAT_UNKNOWN, flags).context("ResizeBuffers")?;
        }
        self.size = size;
        Ok(())
    }

    pub fn invalidate_inputs(&mut self) {
        if let Some(vp) = self.vp.as_mut() {
            vp.inputs.clear();
        }
    }

    unsafe fn ensure_vp(&mut self, in_size: (u32, u32), in_format: DXGI_FORMAT) -> Result<()> {
        if self.vp.as_ref().is_some_and(|v| v.in_size == in_size && v.in_format == in_format) {
            return Ok(());
        }
        self.vp = None;
        let desc = D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
            InputFrameFormat: D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
            InputFrameRate: DXGI_RATIONAL { Numerator: 60, Denominator: 1 },
            InputWidth: in_size.0,
            InputHeight: in_size.1,
            OutputFrameRate: DXGI_RATIONAL { Numerator: 60, Denominator: 1 },
            OutputWidth: self.size.0,
            OutputHeight: self.size.1,
            Usage: D3D11_VIDEO_USAGE_OPTIMAL_SPEED,
        };
        let en = self.vdev.CreateVideoProcessorEnumerator(&desc).context("CreateVideoProcessorEnumerator")?;
        let vp = self.vdev.CreateVideoProcessor(&en, 0).context("CreateVideoProcessor")?;
        let back: ID3D11Texture2D = self.swapchain.GetBuffer(0)?;
        let ovd = D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC {
            ViewDimension: D3D11_VPOV_DIMENSION_TEXTURE2D,
            Anonymous: D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_VPOV { MipSlice: 0 } },
        };
        let mut out = None;
        self.vdev.CreateVideoProcessorOutputView(&back, &en, &ovd, Some(&mut out)).context("CreateVideoProcessorOutputView")?;

        let is_rgb = matches!(
            in_format,
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM
        );
        let v = &self.vctx;
        v.VideoProcessorSetStreamFrameFormat(&vp, 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
        v.VideoProcessorSetStreamAutoProcessingMode(&vp, 0, false);
        if let Ok(v1) = v.cast::<ID3D11VideoContext1>() {
            // BGRA / RGBA: 4:4:4 region updates canvas or PyroWave RGBA8, in screen colours already.
            let stream = if is_rgb {
                DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
            } else {
                DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709
            };
            v1.VideoProcessorSetStreamColorSpace1(&vp, 0, stream);
            v1.VideoProcessorSetOutputColorSpace1(&vp, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
        } else {
            // YCbCr_Matrix = BT.709 (bit 2), Nominal_Range = 16-235 (bits 4-5 = 1); RGB Full = 0.
            let stream = D3D11_VIDEO_PROCESSOR_COLOR_SPACE {
                _bitfield: if is_rgb { 0 } else { (1 << 2) | (1 << 4) },
            };
            let output = D3D11_VIDEO_PROCESSOR_COLOR_SPACE { _bitfield: 0 };
            v.VideoProcessorSetStreamColorSpace(&vp, 0, &stream);
            v.VideoProcessorSetOutputColorSpace(&vp, &output);
        }
        let black = D3D11_VIDEO_COLOR { Anonymous: D3D11_VIDEO_COLOR_0 { RGBA: D3D11_VIDEO_COLOR_RGBA { R: 0.0, G: 0.0, B: 0.0, A: 1.0 } } };
        v.VideoProcessorSetOutputBackgroundColor(&vp, false, &black);
        v.VideoProcessorSetOutputTargetRect(&vp, false, None);

        self.vp = Some(Vp { en, vp, out: out.unwrap(), inputs: HashMap::new(), in_size, in_format });
        Ok(())
    }

    /// Draws a decoded picture (`video` = picture size) letterboxed into the window and presents.
    pub fn draw(&mut self, d: &Decoded, video: (u32, u32)) -> Result<()> {
        unsafe {
            let mut td = D3D11_TEXTURE2D_DESC::default();
            d.texture.GetDesc(&mut td);
            self.ensure_vp((td.Width, td.Height), td.Format)?;
            let vp = self.vp.as_mut().unwrap();

            let key = (d.texture.as_raw() as usize, d.index);
            if !vp.inputs.contains_key(&key) {
                if vp.inputs.len() > 64 {
                    vp.inputs.clear();
                }
                let ivd = D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
                    FourCC: 0,
                    ViewDimension: D3D11_VPIV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0 {
                        Texture2D: D3D11_TEX2D_VPIV { MipSlice: 0, ArraySlice: d.index },
                    },
                };
                let mut view = None;
                self.vdev
                    .CreateVideoProcessorInputView(&d.texture, &vp.en, &ivd, Some(&mut view))
                    .context("CreateVideoProcessorInputView")?;
                vp.inputs.insert(key, view.unwrap());
            }
            let input = vp.inputs[&key].clone();

            // Coded size can exceed the picture (e.g. 1080 coded as 1088).
            let src = RECT {
                left: 0,
                top: 0,
                right: video.0.min(td.Width) as i32,
                bottom: video.1.min(td.Height) as i32,
            };
            let dst = fit_exact(self.size, video);
            self.vctx.VideoProcessorSetStreamSourceRect(&vp.vp, 0, true, Some(&src));
            self.vctx.VideoProcessorSetStreamDestRect(&vp.vp, 0, true, Some(&dst));

            let mut stream = D3D11_VIDEO_PROCESSOR_STREAM {
                Enable: true.into(),
                OutputIndex: 0,
                InputFrameOrField: 0,
                PastFrames: 0,
                FutureFrames: 0,
                ppPastSurfaces: std::ptr::null_mut(),
                pInputSurface: ManuallyDrop::new(Some(input)),
                ppFutureSurfaces: std::ptr::null_mut(),
                ppPastSurfacesRight: std::ptr::null_mut(),
                pInputSurfaceRight: ManuallyDrop::new(None),
                ppFutureSurfacesRight: std::ptr::null_mut(),
            };
            if let Some(gt) = self.gpu_timer.as_mut() {
                gt.poll(&self.ctx);
            }
            let timer_slot = self.gpu_timer.as_mut().and_then(|gt| gt.begin(&self.ctx));
            let r = self.vctx.VideoProcessorBlt(&vp.vp, &vp.out, 0, std::slice::from_ref(&stream));
            ManuallyDrop::drop(&mut stream.pInputSurface);
            if let (Some(gt), Some(idx)) = (self.gpu_timer.as_mut(), timer_slot) {
                gt.end(&self.ctx, idx);
            }
            r.context("VideoProcessorBlt")?;

            let (interval, flags) = if self.vsync {
                (1, DXGI_PRESENT(0))
            } else if self.tearing {
                (0, DXGI_PRESENT_ALLOW_TEARING)
            } else {
                (0, DXGI_PRESENT(0))
            };
            self.swapchain.Present(interval, flags).ok().context("Present")?;
        }
        Ok(())
    }
}
