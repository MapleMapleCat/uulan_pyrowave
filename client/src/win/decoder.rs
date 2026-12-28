//! Hardware video decoding: Media Foundation (DXVA via the D3D11-aware H.264/HEVC MFT), or for
//! HEVC without an MF decoder (no "HEVC Video Extensions") our own D3D11VA decoder (d3d11va.rs).
//! Output stays on the GPU as NV12 texture-array slices; nothing is copied to RAM.

use super::d3d11va::VaDecoder;
use super::vk_interop::{self, SharedFence, SharedRgbaOutput};
use anyhow::{anyhow, bail, Context, Result};
use std::mem::ManuallyDrop;
use std::sync::Arc;
use uulan_pyrowave::{
    Acceleration, ChromaSubsampling, Decoder as PyroWaveCodec, DecoderOptions, Precision, VideoInfo,
};
use windows::core::{Interface, GUID};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D, D3D11_BIND_DECODER,
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_WRITE,
    D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_WRITE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
    D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_NV12, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::{CoCreateInstance, CoTaskMemFree, CLSCTX_INPROC_SERVER};

pub struct Decoded {
    /// Keeps the decoder's surface from being reused while we may still draw it.
    pub _keep: Keep,
    pub texture: ID3D11Texture2D,
    pub index: u32,
    /// Output sample time (`frame_id * 10_000`), used to correlate output to input frame.
    pub sample_time: Option<i64>,
    /// Asynchronous GPU decode execution time (µs) from hardware timestamp queries (Vulkan
    /// `vkCmdWriteTimestamp` on PyroWave GPU zero-copy), when `decode()` returns before GPU finishes.
    pub gpu_decode_us: Option<u64>,
    /// Pure CPU packet-parse/staging prep time (µs) before async GPU submission.
    pub cpu_prep_us: u64,
}

#[allow(dead_code)] // held only for its Drop
pub enum Keep {
    /// A texture of our own (the region canvas).
    Surface,
    Mf(IMFSample),
    Va(Arc<()>),
    Pyro(Arc<()>),
}

pub struct Decoder {
    inner: Inner,
    device: ID3D11Device,
    hevc: bool,
    width: u32,
    height: u32,
    is_444: bool,
    pub name: &'static str,
    /// Set when the output format/texture pool was renegotiated.
    pub stream_changed: bool,
}

enum Inner {
    Mf(MfDecoder),
    Va(VaDecoder),
    Pyro(PyroWaveDecoder),
}

const PYRO_DEC_SLOTS: usize = 4;

struct PyroWaveZeroCopy {
    slots: Vec<SharedRgbaOutput>,
    slot_keep: Vec<Arc<()>>,
    slot_d3d_done: Vec<u64>,
    vk_to_d3d: SharedFence,
    d3d_to_vk: SharedFence,
    vk_val: u64,
    d3d_val: u64,
    prev_slot: Option<usize>,
    cursor: usize,
}

struct PyroWaveCpuUpload {
    context: ID3D11DeviceContext,
    texture: ID3D11Texture2D,
    /// 4-slot staging ring paired 1:1 with `texture` slices so `Map(WRITE)` doesn't stall
    /// waiting for the previous frame's `CopySubresourceRegion` to retire on the GPU.
    staging: [ID3D11Texture2D; 4],
    slice: u32,
}

struct PyroWaveDecoder {
    /// Declared FIRST so `GpuDecoder::drop()` awaits all Vulkan fences BEFORE `zerocopy`
    /// destroys external image views, external images, and timeline semaphores.
    codec: PyroWaveCodec,
    zerocopy: Option<PyroWaveZeroCopy>,
    cpu_upload: Option<PyroWaveCpuUpload>,
    width: u32,
    height: u32,
    chroma_444: bool,
    /// Active frame_id currently being fed via zero-reassembly `push_chunk()`.
    streamed_fid: Option<u32>,
    /// Accumulated CPU `push_packet` prep time (µs) for `streamed_fid`.
    streamed_prep_us: u64,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn interleave_uv_row_avx2(cb: &[u8], cr: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let cw = cb.len();
    let mut x = 0usize;
    let cb_ptr = cb.as_ptr();
    let cr_ptr = cr.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    while x + 32 <= cw {
        let vcb = _mm256_loadu_si256(cb_ptr.add(x) as *const __m256i);
        let vcr = _mm256_loadu_si256(cr_ptr.add(x) as *const __m256i);
        let lo = _mm256_unpacklo_epi8(vcb, vcr);
        let hi = _mm256_unpackhi_epi8(vcb, vcr);
        let out0 = _mm256_permute2x128_si256(lo, hi, 0x20);
        let out1 = _mm256_permute2x128_si256(lo, hi, 0x31);
        _mm256_storeu_si256(dst_ptr.add(x * 2) as *mut __m256i, out0);
        _mm256_storeu_si256(dst_ptr.add(x * 2 + 32) as *mut __m256i, out1);
        x += 32;
    }
    while x < cw {
        *dst_ptr.add(x * 2) = *cb_ptr.add(x);
        *dst_ptr.add(x * 2 + 1) = *cr_ptr.add(x);
        x += 1;
    }
}

fn interleave_uv_row(cb: &[u8], cr: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(cb.len(), cr.len());
    debug_assert!(dst.len() >= cb.len() * 2);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked at runtime; slice bounds verified by caller/debug_assert.
        unsafe {
            interleave_uv_row_avx2(cb, cr, dst);
        }
        return;
    }
    for x in 0..cb.len() {
        dst[x * 2] = cb[x];
        dst[x * 2 + 1] = cr[x];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ycbcr444_to_rgba_row_avx2(y_row: &[u8], cb_row: &[u8], cr_row: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let w = y_row.len();
    let mut x = 0usize;
    let y_ptr = y_row.as_ptr();
    let cb_ptr = cb_row.as_ptr();
    let cr_ptr = cr_row.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    let v16 = _mm256_set1_epi16(16);
    let v128 = _mm256_set1_epi16(128);
    let cy = _mm256_set1_epi16(596); // (255/219) * 512
    let cr_r = _mm256_set1_epi16(918); // 1.5748 * (255/224) * 512
    let cb_g = _mm256_set1_epi16(-109); // -0.18732427 * (255/224) * 512
    let cr_g = _mm256_set1_epi16(-273); // -0.46812427 * (255/224) * 512
    let cb_b = _mm256_set1_epi16(1082); // 1.8556 * (255/224) * 512
    let alpha = _mm256_set1_epi8(-1i8);

    while x + 16 <= w {
        let y8 = _mm_loadu_si128(y_ptr.add(x) as *const __m128i);
        let cb8 = _mm_loadu_si128(cb_ptr.add(x) as *const __m128i);
        let cr8 = _mm_loadu_si128(cr_ptr.add(x) as *const __m128i);

        let c = _mm256_slli_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(y8), v16), 6);
        let d = _mm256_slli_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(cb8), v128), 6);
        let e = _mm256_slli_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(cr8), v128), 6);

        let yt = _mm256_mulhrs_epi16(c, cy);
        let r16 = _mm256_add_epi16(yt, _mm256_mulhrs_epi16(e, cr_r));
        let g16 = _mm256_add_epi16(
            yt,
            _mm256_add_epi16(_mm256_mulhrs_epi16(d, cb_g), _mm256_mulhrs_epi16(e, cr_g)),
        );
        let b16 = _mm256_add_epi16(yt, _mm256_mulhrs_epi16(d, cb_b));

        let r_u8 = _mm256_packus_epi16(r16, r16);
        let g_u8 = _mm256_packus_epi16(g16, g16);
        let b_u8 = _mm256_packus_epi16(b16, b16);

        let rg = _mm256_unpacklo_epi8(r_u8, g_u8);
        let ba = _mm256_unpacklo_epi8(b_u8, alpha);
        let rgba_0_2 = _mm256_unpacklo_epi16(rg, ba);
        let rgba_1_3 = _mm256_unpackhi_epi16(rg, ba);
        let out0 = _mm256_permute2x128_si256(rgba_0_2, rgba_1_3, 0x20);
        let out1 = _mm256_permute2x128_si256(rgba_0_2, rgba_1_3, 0x31);
        _mm256_storeu_si256(dst_ptr.add(x * 4) as *mut __m256i, out0);
        _mm256_storeu_si256(dst_ptr.add(x * 4 + 32) as *mut __m256i, out1);
        x += 16;
    }
    if x < w {
        ycbcr444_to_rgba_row_scalar(&y_row[x..], &cb_row[x..], &cr_row[x..], &mut dst[x * 4..]);
    }
}

fn ycbcr444_to_rgba_row_scalar(y_row: &[u8], cb_row: &[u8], cr_row: &[u8], dst: &mut [u8]) {
    for (x, out) in dst.chunks_exact_mut(4).take(y_row.len()).enumerate() {
        let c = y_row[x] as i32 - 16;
        let d = cb_row[x] as i32 - 128;
        let e = cr_row[x] as i32 - 128;
        let y298 = 298 * c + 128;
        out[0] = ((y298 + 459 * e) >> 8).clamp(0, 255) as u8;
        out[1] = ((y298 - 55 * d - 136 * e) >> 8).clamp(0, 255) as u8;
        out[2] = ((y298 + 541 * d) >> 8).clamp(0, 255) as u8;
        out[3] = 255;
    }
}

/// Converts one BT.709 limited-range 4:4:4 YCbCr row into Full-Range RGBA8 (`R8G8B8A8_UNORM`),
/// matching `ycbcr_to_rgba.comp` for the CPU / non-zerocopy PyroWave 4:4:4 upload path.
fn ycbcr444_to_rgba_row(y_row: &[u8], cb_row: &[u8], cr_row: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(y_row.len(), cb_row.len());
    debug_assert_eq!(y_row.len(), cr_row.len());
    debug_assert!(dst.len() >= y_row.len() * 4);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked at runtime; slice bounds verified by caller/debug_assert.
        unsafe {
            ycbcr444_to_rgba_row_avx2(y_row, cb_row, cr_row, dst);
        }
        return;
    }
    ycbcr444_to_rgba_row_scalar(y_row, cb_row, cr_row, dst);
}

impl PyroWaveDecoder {
    fn new(
        device: &ID3D11Device,
        width: u32,
        height: u32,
        gpu: bool,
        chroma_444: bool,
    ) -> Result<Self> {
        if width == 0 || height == 0 || (!chroma_444 && (width % 2 != 0 || height % 2 != 0)) {
            bail!(
                "PyroWave {} needs non-zero{} dimensions",
                if chroma_444 { "4:4:4" } else { "4:2:0" },
                if chroma_444 { "" } else { " even" }
            );
        }
        let chroma = if chroma_444 {
            ChromaSubsampling::Chroma444
        } else {
            ChromaSubsampling::Chroma420
        };
        let info = VideoInfo::new(width, height, chroma);
        let force_cpu = std::env::var("UULAN_PYROWAVE_CPU")
            .is_ok_and(|v| !v.is_empty() && v != "0");
        let acceleration = if !gpu || force_cpu {
            Acceleration::Cpu
        } else {
            Acceleration::Auto
        };
        let device_luid = if acceleration.allows_vulkan() {
            vk_interop::adapter_luid(device)
        } else {
            None
        };
        let codec = PyroWaveCodec::with_options(
            info,
            DecoderOptions {
                acceleration,
                precision: Precision::from_env(),
                device_luid,
                ..Default::default()
            },
        )
        .context("PyroWave decoder")?;
        if codec.backend_name() != "vulkan" {
            if let Some(error) = codec.gpu_error() {
                crate::host::log(format!("pyrowave: Vulkan 不可用，回退 CPU: {error}"));
            }
        }
        let context = unsafe { device.GetImmediateContext()? };

        let mut zerocopy = None;
        if codec.backend_name() == "vulkan" {
            if let Some(vk_ctx) = codec.gpu_context() {
                if vk_interop::zerocopy_allowed(device, &vk_ctx) {
                    let setup_zc = (|| -> Result<PyroWaveZeroCopy> {
                        let vk_to_d3d = SharedFence::new(device, &context, vk_ctx.clone())?;
                        let d3d_to_vk = SharedFence::new(device, &context, vk_ctx.clone())?;
                        let mut slots = Vec::with_capacity(PYRO_DEC_SLOTS);
                        for _ in 0..PYRO_DEC_SLOTS {
                            slots.push(SharedRgbaOutput::new(device, vk_ctx.clone(), width, height)?);
                        }
                        Ok(PyroWaveZeroCopy {
                            slots,
                            slot_keep: (0..PYRO_DEC_SLOTS).map(|_| Arc::new(())).collect(),
                            slot_d3d_done: vec![0u64; PYRO_DEC_SLOTS],
                            vk_to_d3d,
                            d3d_to_vk,
                            vk_val: 0,
                            d3d_val: 0,
                            prev_slot: None,
                            cursor: 0,
                        })
                    })();
                    match setup_zc {
                        Ok(zc) => {
                            super::log_crumb(&format!(
                                "pyrowave decoder: Vulkan→D3D11 zero-copy ready ({width}x{height} {})",
                                if chroma_444 { "4:4:4" } else { "4:2:0" }
                            ));
                            zerocopy = Some(zc);
                        }
                        Err(e) => {
                            super::log_crumb(&format!(
                                "pyrowave decoder: zero-copy unavailable ({e:#}), using staging ring"
                            ));
                        }
                    }
                }
            }
        }

        let cpu_upload = if zerocopy.is_none() {
            let (tex_fmt, gpu_bind, fmt_tag) = if chroma_444 {
                (
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
                    "RGBA8",
                )
            } else {
                (DXGI_FORMAT_NV12, D3D11_BIND_DECODER.0 as u32, "NV12")
            };
            let make = |cpu: bool| -> Result<ID3D11Texture2D> {
                let desc = D3D11_TEXTURE2D_DESC {
                    Width: width,
                    Height: height,
                    MipLevels: 1,
                    ArraySize: if cpu { 1 } else { 4 },
                    Format: tex_fmt,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: if cpu {
                        D3D11_USAGE_STAGING
                    } else {
                        D3D11_USAGE_DEFAULT
                    },
                    BindFlags: if cpu { 0 } else { gpu_bind },
                    CPUAccessFlags: if cpu {
                        D3D11_CPU_ACCESS_WRITE.0 as u32
                    } else {
                        0
                    },
                    MiscFlags: 0,
                };
                let mut texture = None;
                unsafe {
                    device
                        .CreateTexture2D(&desc, None, Some(&mut texture))
                        .with_context(|| {
                            format!("CreateTexture2D (PyroWave {fmt_tag}, staging={cpu})")
                        })?;
                }
                texture.ok_or_else(|| {
                    anyhow!("CreateTexture2D (PyroWave {fmt_tag}) returned null")
                })
            };
            let texture = make(false)
                .with_context(|| format!("allocate PyroWave GPU {fmt_tag} texture"))?;
            let staging = [
                make(true).with_context(|| format!("allocate PyroWave staging {fmt_tag} texture 0"))?,
                make(true).with_context(|| format!("allocate PyroWave staging {fmt_tag} texture 1"))?,
                make(true).with_context(|| format!("allocate PyroWave staging {fmt_tag} texture 2"))?,
                make(true).with_context(|| format!("allocate PyroWave staging {fmt_tag} texture 3"))?,
            ];
            Some(PyroWaveCpuUpload {
                context,
                texture,
                staging,
                slice: 0,
            })
        } else {
            None
        };

        Ok(Self {
            codec,
            zerocopy,
            cpu_upload,
            width,
            height,
            chroma_444,
            streamed_fid: None,
            streamed_prep_us: 0,
        })
    }

    fn push_chunk(&mut self, frame_id: u32, data: &[u8]) -> Result<()> {
        if self.streamed_fid != Some(frame_id) {
            self.streamed_fid = Some(frame_id);
            self.streamed_prep_us = 0;
        }
        let t_prep = crate::net::now_us();
        self.codec.push_packet(data).context("PyroWave stream packet")?;
        self.streamed_prep_us = self
            .streamed_prep_us
            .saturating_add(crate::net::now_us().saturating_sub(t_prep));
        Ok(())
    }

    fn finish_streamed(&mut self, sample_time: i64) -> Result<Option<Decoded>> {
        let cpu_prep_us = self.streamed_prep_us;
        self.streamed_prep_us = 0;
        self.streamed_fid = None;
        self.finish_frame(sample_time, cpu_prep_us)
    }

    fn decode(&mut self, data: &[u8], sample_time: i64) -> Result<Option<Decoded>> {
        self.streamed_fid = None;
        self.streamed_prep_us = 0;
        let t_prep = crate::net::now_us();
        self.codec.push_packet(data).context("PyroWave packet")?;
        let cpu_prep_us = crate::net::now_us().saturating_sub(t_prep);
        self.finish_frame(sample_time, cpu_prep_us)
    }

    fn finish_frame(&mut self, sample_time: i64, cpu_prep_us: u64) -> Result<Option<Decoded>> {
        if let Some(zc) = self.zerocopy.as_mut() {
            if !self.codec.frame_ready(true) {
                return Ok(None);
            }
            if let Some(prev) = zc.prev_slot.take() {
                zc.d3d_val += 1;
                zc.d3d_to_vk.d3d_signal_and_flush(zc.d3d_val)?;
                zc.slot_d3d_done[prev] = zc.d3d_val;
            }
            let n = zc.slots.len();
            let mut idx = zc.cursor;
            for off in 0..n {
                let cand = (zc.cursor + off) % n;
                if Arc::strong_count(&zc.slot_keep[cand]) == 1 {
                    idx = cand;
                    break;
                }
            }
            zc.cursor = (idx + 1) % n;
            let acquire_sync = (zc.slot_d3d_done[idx] > 0)
                .then(|| zc.d3d_to_vk.vk_point(zc.slot_d3d_done[idx]));
            let acquire = zc.slots[idx].sync_op(acquire_sync);
            zc.vk_val += 1;
            let release = zc.slots[idx].sync_op(Some(zc.vk_to_d3d.vk_point(zc.vk_val)));
            let seq = self
                .codec
                .take_frame_gpu_rgba(
                    true,
                    &zc.slots[idx].view,
                    Some(&acquire),
                    Some(&release),
                )
                .context("PyroWave zero-copy decode")?;
            if seq.is_none() {
                zc.vk_val -= 1;
                return Ok(None);
            }
            zc.vk_to_d3d.d3d_wait(zc.vk_val)?;
            zc.prev_slot = Some(idx);
            let gpu_decode_us = self
                .codec
                .gpu_time_us()
                .filter(|&us| us > 0.0)
                .map(|us| us.round() as u64);
            return Ok(Some(Decoded {
                _keep: Keep::Pyro(zc.slot_keep[idx].clone()),
                texture: zc.slots[idx].d3d_tex.clone(),
                index: 0,
                sample_time: Some(sample_time),
                gpu_decode_us,
                cpu_prep_us,
            }));
        }

        let up = self.cpu_upload.as_mut().expect("cpu_upload initialized");
        let (w, h) = (self.width as usize, self.height as usize);
        let is_444 = self.chroma_444;
        let cw = w / 2;
        let ch = h / 2;
        let index = up.slice;
        let staging = &up.staging[index as usize];
        let ctx = &up.context;
        let dst_tex = &up.texture;

        let seq: Option<u8> = self
            .codec
            .take_frame_with(true, |[y_plane, cb_plane, cr_plane]| -> anyhow::Result<()> {
                unsafe {
                    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                    ctx.Map(staging, 0, D3D11_MAP_WRITE, 0, Some(&mut mapped))
                        .context("map PyroWave staging texture")?;
                    let pitch = mapped.RowPitch as usize;
                    let base = mapped.pData as *mut u8;
                    if is_444 {
                        for row in 0..h {
                            let dst =
                                std::slice::from_raw_parts_mut(base.add(row * pitch), w * 4);
                            let y_row = &y_plane[row * w..(row + 1) * w];
                            let cb_row = &cb_plane[row * w..(row + 1) * w];
                            let cr_row = &cr_plane[row * w..(row + 1) * w];
                            ycbcr444_to_rgba_row(y_row, cb_row, cr_row, dst);
                        }
                    } else {
                        if pitch == w {
                            std::ptr::copy_nonoverlapping(y_plane.as_ptr(), base, w * h);
                        } else {
                            for row in 0..h {
                                std::ptr::copy_nonoverlapping(
                                    y_plane[row * w..].as_ptr(),
                                    base.add(row * pitch),
                                    w,
                                );
                            }
                        }
                        let uv_base = base.add(pitch * h);
                        for row in 0..ch {
                            let dst = std::slice::from_raw_parts_mut(uv_base.add(row * pitch), w);
                            let cb_row = &cb_plane[row * cw..(row + 1) * cw];
                            let cr_row = &cr_plane[row * cw..(row + 1) * cw];
                            interleave_uv_row(cb_row, cr_row, dst);
                        }
                    }
                    ctx.Unmap(staging, 0);
                    ctx.CopySubresourceRegion(dst_tex, index, 0, 0, 0, staging, 0, None);
                }
                Ok(())
            })
            .context("PyroWave decode")?;
        if seq.is_none() {
            return Ok(None);
        }
        up.slice = (up.slice + 1) % 4;

        Ok(Some(Decoded {
            _keep: Keep::Pyro(Arc::new(())),
            texture: up.texture.clone(),
            index,
            sample_time: Some(sample_time),
            gpu_decode_us: None,
            cpu_prep_us: 0,
        }))
    }

    fn flush(&mut self) {
        self.streamed_fid = None;
        self.streamed_prep_us = 0;
        self.codec.reset();
    }
}

struct MfDecoder {
    mft: IMFTransform,
    _manager: IMFDXGIDeviceManager,
    frame_dur: i64,
    stream_changed: bool,
}

/// `UULAN_FORCE_D3D11VA=1`: decode HEVC with the built-in D3D11VA decoder even when Media
/// Foundation has one (for testing on a PC with the HEVC Video Extensions).
fn force_d3d11va() -> bool {
    std::env::var("UULAN_FORCE_D3D11VA").is_ok_and(|v| !v.is_empty() && v != "0")
}

unsafe fn activate_first(subtype: GUID) -> Option<IMFTransform> {
    let input = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: subtype,
    };
    let mut list: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut n = 0u32;
    let flags = MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT | MFT_ENUM_FLAG_SORTANDFILTER;
    if MFTEnumEx(
        MFT_CATEGORY_VIDEO_DECODER,
        flags,
        Some(&input),
        None,
        &mut list,
        &mut n,
    )
    .is_err()
        || list.is_null()
    {
        return None;
    }
    let mut found = None;
    for a in std::slice::from_raw_parts_mut(list, n as usize) {
        if let Some(a) = a.take() {
            if found.is_none() {
                found = a.ActivateObject::<IMFTransform>().ok();
            }
        }
    }
    CoTaskMemFree(Some(list as *const _));
    found
}

/// True if Decoder::new can get an HEVC decoder: a Media Foundation one (the Store "HEVC Video
/// Extensions", or a GPU vendor's MFT), or the GPU's HEVC hardware decoder through D3D11VA.
pub fn hevc_available() -> bool {
    mf_hevc_available() || super::d3d11va::hevc_supported()
}

/// True if the GPU supports HEVC Main 4:4:4 (8-bit, AYUV) hardware decoding via D3D11VA.
pub fn hevc_444_available() -> bool {
    super::d3d11va::hevc_444_supported()
}

fn mf_hevc_available() -> bool {
    let _com = super::ComGuard::init();
    let Ok(_mf) = super::MfGuard::startup() else {
        return false;
    };
    unsafe {
        activate_first(MFVideoFormat_HEVC).is_some()
            || CoCreateInstance::<_, IMFTransform>(
                &CLSID_MSH265DecoderMFT,
                None,
                CLSCTX_INPROC_SERVER,
            )
            .is_ok()
    }
}

unsafe fn set_nv12_output(mft: &IMFTransform) -> Result<()> {
    for i in 0.. {
        let t = mft
            .GetOutputAvailableType(0, i)
            .context("decoder offers no NV12 output")?;
        if t.GetGUID(&MF_MT_SUBTYPE)? == MFVideoFormat_NV12 {
            mft.SetOutputType(0, &t, 0)?;
            return Ok(());
        }
    }
    unreachable!()
}

/// Which decoder `Decoder::open` uses (the --decode-test compares the two).
#[derive(Clone, Copy, PartialEq)]
pub enum Backend {
    /// Media Foundation, or D3D11VA for HEVC when MF has none (or UULAN_FORCE_D3D11VA).
    Auto,
    Mf,
    D3d11va,
}

impl Decoder {
    /// HEVC: Media Foundation's decoder if there is one, else the built-in D3D11VA decoder.
    pub fn new(
        device: &ID3D11Device,
        hevc: bool,
        width: u32,
        height: u32,
        fps: u32,
    ) -> Result<Self> {
        Self::open(device, hevc, width, height, fps, Backend::Auto)
    }

    /// Native Rust PyroWave decoder: decodes to NV12 (4:2:0) or RGBA8 (4:4:4 / Vulkan zero-copy).
    pub fn new_pyrowave(
        device: &ID3D11Device,
        width: u32,
        height: u32,
        gpu: bool,
        chroma_444: bool,
    ) -> Result<Self> {
        let inner = PyroWaveDecoder::new(device, width, height, gpu, chroma_444)?;
        let name = match (inner.zerocopy.is_some(), inner.codec.backend_name() == "vulkan", chroma_444) {
            (true, _, true) => "PyroWave 4:4:4 (Vulkan, zero-copy)",
            (true, _, false) => "PyroWave (Vulkan, zero-copy)",
            (false, true, true) => "PyroWave 4:4:4 (Vulkan)",
            (false, true, false) => "PyroWave (Vulkan)",
            (false, false, true) => "PyroWave 4:4:4 (CPU)",
            (false, false, false) => "PyroWave (CPU)",
        };
        Ok(Decoder {
            inner: Inner::Pyro(inner),
            device: device.clone(),
            hevc: false,
            width,
            height,
            is_444: chroma_444,
            name,
            stream_changed: false,
        })
    }

    /// The decoder that gives each access unit's picture at once, in order: the built-in one for
    /// HEVC (Media Foundation's may hold pictures back). Media Foundation's does for H.264.
    pub fn prompt(device: &ID3D11Device, hevc: bool, width: u32, height: u32, fps: u32) -> Result<Self> {
        Self::open(device, hevc, width, height, fps, if hevc { Backend::D3d11va } else { Backend::Mf })
    }

    pub fn open(device: &ID3D11Device, hevc: bool, width: u32, height: u32, fps: u32, backend: Backend) -> Result<Self> {
        let va = |device: &ID3D11Device| -> Result<Self> {
            let d = VaDecoder::new(device, width, height)?;
            Ok(Decoder {
                inner: Inner::Va(d),
                device: device.clone(),
                hevc,
                width,
                height,
                is_444: false,
                name: "HEVC (D3D11VA)",
                stream_changed: false,
            })
        };
        if hevc && (backend == Backend::D3d11va || backend == Backend::Auto && force_d3d11va()) {
            if backend == Backend::Auto {
                super::log_crumb("UULAN_FORCE_D3D11VA: using the built-in HEVC decoder");
            }
            return va(device);
        }
        match MfDecoder::new(device, hevc, width, height, fps) {
            Ok(m) => Ok(Decoder {
                inner: Inner::Mf(m),
                device: device.clone(),
                hevc,
                width,
                height,
                is_444: false,
                name: if hevc { "HEVC (DXVA)" } else { "H.264 (DXVA)" },
                stream_changed: false,
            }),
            Err(mf) if hevc && backend == Backend::Auto => {
                super::log_crumb(&format!(
                    "no usable Media Foundation HEVC decoder ({mf:#}); using D3D11VA"
                ));
                va(device).map_err(|e| {
                    anyhow!(
                        "这台电脑不能解码 HEVC：显卡没有 HEVC 硬件解码（{e:#}），也没有安装「HEVC 视频扩展」。请把编码改为 H.264"
                    )
                })
            }
            Err(e) => Err(e),
        }
    }

    /// Feeds one access unit (Annex B) and returns the newest decoded picture, if any.
    pub fn decode(&mut self, data: &[u8], frame_id: u32) -> Result<Option<Decoded>> {
        if self.hevc {
            if let Some(sps_444) = detect_hevc_444_sps(data) {
                // Set first, so a failed switch below still counts as a 4:4:4 stream (is_444).
                self.is_444 = sps_444;
                if sps_444 && matches!(self.inner, Inner::Mf(_)) {
                    let va = VaDecoder::new_444(&self.device, self.width, self.height)
                        .context("切换 HEVC 4:4:4 硬件解码失败")?;
                    self.inner = Inner::Va(va);
                    self.stream_changed = true;
                }
                if matches!(self.inner, Inner::Va(_)) {
                    self.name = if sps_444 {
                        "HEVC 4:4:4 (D3D11VA)"
                    } else {
                        "HEVC (D3D11VA)"
                    };
                }
            }
        }
        let sample_time = (frame_id as i64) * 10_000;
        let r = match &mut self.inner {
            Inner::Mf(m) => {
                let r = m.decode(data, sample_time);
                self.stream_changed |= std::mem::take(&mut m.stream_changed);
                r
            }
            Inner::Va(v) => {
                let r = v.decode(data).map(|p| {
                    p.map(|p| Decoded {
                        _keep: Keep::Va(p.keep),
                        texture: p.texture,
                        index: p.index,
                        sample_time: Some(sample_time),
                        gpu_decode_us: None,
                        cpu_prep_us: 0,
                    })
                });
                self.stream_changed |= std::mem::take(&mut v.stream_changed);
                r
            }
            Inner::Pyro(p) => p.decode(data, sample_time),
        };
        r
    }

    /// Feeds one self-contained `U_PYRO_BLK` packet directly into the PyroWave decoder while the
    /// rest of the frame is still arriving on the wire (zero whole-frame reassembly).
    pub fn push_pyro_chunk(&mut self, frame_id: u32, data: &[u8]) -> Result<()> {
        match &mut self.inner {
            Inner::Pyro(p) => p.push_chunk(frame_id, data),
            _ => Ok(()),
        }
    }

    /// Triggers decode for a PyroWave frame whose packets were already pushed via `push_pyro_chunk`.
    pub fn finish_pyro_streamed(&mut self, frame_id: u32) -> Result<Option<Decoded>> {
        let sample_time = (frame_id as i64) * 10_000;
        match &mut self.inner {
            Inner::Pyro(p) => p.finish_streamed(sample_time),
            _ => Ok(None),
        }
    }

    /// The picture of this very access unit (a [`Self::prompt`] decoder's), or an error.
    pub fn picture(&mut self, data: &[u8], frame_id: u32) -> Result<Decoded> {
        let d = self.decode(data, frame_id)?.context("no picture came out of the decoder")?;
        if d.sample_time != Some(frame_id as i64 * 10_000) {
            bail!("the decoder gave an earlier picture");
        }
        Ok(d)
    }

    /// Discards everything queued inside the decoder (after loss, before a keyframe).
    pub fn flush(&mut self) {
        match &mut self.inner {
            Inner::Mf(m) => m.flush(),
            Inner::Va(v) => v.flush(),
            Inner::Pyro(p) => p.flush(),
        }
    }
}

impl Decoder {
    /// The newest parameter sets said 4:4:4.
    pub fn is_444(&self) -> bool {
        self.is_444
    }
}

fn detect_hevc_444_sps(data: &[u8]) -> Option<bool> {
    let mut found = None;
    for nal in super::hevc::nal_units(data) {
        if super::hevc::nal_type(nal) == super::hevc::NAL_SPS {
            if let Ok(sps) = super::hevc::Sps::parse(nal) {
                found = Some(sps.chroma_format_idc == 3);
            }
        }
    }
    found
}

impl MfDecoder {
    fn new(device: &ID3D11Device, hevc: bool, width: u32, height: u32, fps: u32) -> Result<Self> {
        unsafe {
            let mut token = 0u32;
            let mut manager = None;
            MFCreateDXGIDeviceManager(&mut token, &mut manager)?;
            let manager = manager.ok_or_else(|| anyhow!("no DXGI device manager"))?;
            manager.ResetDevice(device, token)?;

            let subtype = if hevc {
                MFVideoFormat_HEVC
            } else {
                MFVideoFormat_H264
            };
            let mft = match activate_first(subtype) {
                Some(m) => m,
                None => {
                    let clsid = if hevc {
                        CLSID_MSH265DecoderMFT
                    } else {
                        CLSID_MSH264DecoderMFT
                    };
                    CoCreateInstance(&clsid, None, CLSCTX_INPROC_SERVER).map_err(|e| {
                        anyhow!("no {} decoder: {e}", if hevc { "HEVC" } else { "H.264" })
                    })?
                }
            };

            let attrs = mft.GetAttributes()?;
            if attrs.GetUINT32(&MF_SA_D3D11_AWARE).unwrap_or(0) == 0 {
                bail!("the video decoder is not D3D11-aware (no hardware decoding available)");
            }
            // Output a frame as soon as its input is complete; no DPB look-ahead.
            attrs.SetUINT32(&MF_LOW_LATENCY, 1)?;
            mft.ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, manager.as_raw() as usize)
                .context(
                    "decoder rejected the D3D11 device (no DXVA support for this codec/size?)",
                )?;
            if let Ok(oa) = mft.GetOutputStreamAttributes(0) {
                // One surface is held for redraws, one may be in the video processor.
                let _ = oa.SetUINT32(&MF_SA_MINIMUM_OUTPUT_SAMPLE_COUNT, 6);
            }

            let t = MFCreateMediaType()?;
            t.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            t.SetGUID(&MF_MT_SUBTYPE, &subtype)?;
            t.SetUINT64(&MF_MT_FRAME_SIZE, ((width as u64) << 32) | height as u64)?;
            t.SetUINT64(&MF_MT_FRAME_RATE, ((fps.max(1) as u64) << 32) | 1)?;
            t.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
            mft.SetInputType(0, &t, 0)
                .context("decoder rejected the input type")?;
            set_nv12_output(&mft)?;

            let info = mft.GetOutputStreamInfo(0)?;
            let provides = (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0
                | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0) as u32;
            if info.dwFlags & provides == 0 {
                bail!("decoder does not allocate GPU output samples");
            }
            mft.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)?;
            mft.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)?;

            Ok(MfDecoder {
                mft,
                _manager: manager,
                frame_dur: 10_000_000 / fps.max(1) as i64,
                stream_changed: false,
            })
        }
    }

    unsafe fn make_sample(&mut self, data: &[u8], sample_time: i64) -> Result<IMFSample> {
        let buf = MFCreateMemoryBuffer(data.len() as u32)?;
        let mut p: *mut u8 = std::ptr::null_mut();
        buf.Lock(&mut p, None, None)?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
        buf.Unlock()?;
        buf.SetCurrentLength(data.len() as u32)?;
        let s = MFCreateSample()?;
        s.AddBuffer(&buf)?;
        s.SetSampleTime(sample_time)?;
        s.SetSampleDuration(self.frame_dur)?;
        Ok(s)
    }

    fn decode(&mut self, data: &[u8], sample_time: i64) -> Result<Option<Decoded>> {
        unsafe {
            let sample = self.make_sample(data, sample_time)?;
            let mut last = None;
            if let Err(e) = self.mft.ProcessInput(0, &sample, 0) {
                if e.code() != MF_E_NOTACCEPTING {
                    return Err(e).context("ProcessInput");
                }
                while let Some(d) = self.pull()? {
                    last = Some(d);
                }
                self.mft
                    .ProcessInput(0, &sample, 0)
                    .context("ProcessInput (retry)")?;
            }
            while let Some(d) = self.pull()? {
                last = Some(d);
            }
            Ok(last)
        }
    }

    unsafe fn pull(&mut self) -> Result<Option<Decoded>> {
        loop {
            let mut out = [MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: 0,
                pSample: ManuallyDrop::new(None),
                dwStatus: 0,
                pEvents: ManuallyDrop::new(None),
            }];
            let mut status = 0u32;
            let r = self.mft.ProcessOutput(0, &mut out, &mut status);
            let sample = ManuallyDrop::take(&mut out[0].pSample);
            drop(ManuallyDrop::take(&mut out[0].pEvents));
            match r {
                Ok(()) => {
                    let Some(s) = sample else { continue };
                    let sample_time = s.GetSampleTime().ok();
                    let buf = s.GetBufferByIndex(0)?;
                    let dxgi: IMFDXGIBuffer =
                        buf.cast().context("decoder output is not a GPU surface")?;
                    let mut raw = std::ptr::null_mut();
                    dxgi.GetResource(&ID3D11Texture2D::IID, &mut raw)?;
                    if raw.is_null() {
                        bail!("decoder returned null DXGI texture");
                    }
                    let texture = ID3D11Texture2D::from_raw(raw);
                    let index = dxgi.GetSubresourceIndex()?;
                    return Ok(Some(Decoded {
                        _keep: Keep::Mf(s),
                        texture,
                        index,
                        sample_time,
                        gpu_decode_us: None,
                        cpu_prep_us: 0,
                    }));
                }
                Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(None),
                Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                    set_nv12_output(&self.mft)?;
                    self.stream_changed = true;
                }
                Err(e) => return Err(e).context("ProcessOutput"),
            }
        }
    }

    fn flush(&mut self) {
        unsafe {
            let _ = self.mft.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uulan_pyrowave::{ChromaSubsampling, Plane, VideoInfo, YcbcrFrame};
    use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11CreateDevice, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_FORMAT_SUPPORT_TEXTURE2D,
        D3D11_SDK_VERSION,
    };

    #[test]
    fn pyrowave_decodes_and_uploads_nv12() {
        let _com = crate::win::ComGuard::init();
        let mut device = None;
        let mut context = None;
        let created = unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                None,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
        };
        if created.is_err() {
            return;
        }
        let device = device.unwrap();
        let Ok(support) = (unsafe { device.CheckFormatSupport(DXGI_FORMAT_NV12) }) else {
            return;
        };
        if support & D3D11_FORMAT_SUPPORT_TEXTURE2D.0 as u32 == 0 {
            return;
        }
        let width = 128usize;
        let height = 128usize;
        let info = VideoInfo::new(width as u32, height as u32, ChromaSubsampling::Chroma420);
        let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
        let mut y = Plane::new(width, height);
        let mut cb = Plane::new(width / 2, height / 2);
        let mut cr = Plane::new(width / 2, height / 2);
        for row in 0..height {
            for col in 0..width {
                y.data[row * width + col] = to_u8(0.5 + 0.4 * ((col + row) as f32 * 0.05).sin());
            }
        }
        for row in 0..height / 2 {
            for col in 0..width / 2 {
                cb.data[row * width / 2 + col] = to_u8(0.5 + 0.1 * (col as f32 * 0.1).sin());
                cr.data[row * width / 2 + col] = to_u8(0.5 + 0.1 * (row as f32 * 0.1).cos());
            }
        }
        let frame = YcbcrFrame::new(info, [y, cb, cr]).unwrap();
        for (enc_accel, dec_gpu, want_dec_name) in [
            (Acceleration::Auto, true, None),
            (Acceleration::Cpu, false, Some("PyroWave (CPU)")),
            (Acceleration::Auto, false, Some("PyroWave (CPU)")),
            (Acceleration::Cpu, true, None),
        ] {
            let mut encoder = uulan_pyrowave::Encoder::with_options(
                info,
                uulan_pyrowave::EncoderOptions {
                    acceleration: enc_accel,
                    ..Default::default()
                },
            )
            .unwrap();
            let encoded = encoder.encode(&frame, 4 << 20).unwrap();
            let mut decoder =
                Decoder::new_pyrowave(&device, width as u32, height as u32, dec_gpu, false)
                    .unwrap();
            if let Some(expected) = want_dec_name {
                assert_eq!(decoder.name, expected);
            } else {
                assert!(
                    matches!(
                        decoder.name,
                        "PyroWave (Vulkan, zero-copy)" | "PyroWave (Vulkan)" | "PyroWave (CPU)"
                    ),
                    "unexpected decoder name: {}",
                    decoder.name
                );
            }
            let decoded = decoder
                .decode(&encoded.to_bitstream(), 1)
                .unwrap()
                .expect("no picture");
            let mut desc = windows::Win32::Graphics::Direct3D11::D3D11_TEXTURE2D_DESC::default();
            unsafe { decoded.texture.GetDesc(&mut desc) };
            assert!(
                desc.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_NV12
                    || desc.Format
                        == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                "unexpected decoded format: {:?}",
                desc.Format
            );
            assert!(desc.ArraySize == 1 || desc.ArraySize == 4);
        }
    }

    #[test]
    fn pyrowave_host_encoder_to_viewer_decoder_full_pipeline() {
        use std::sync::atomic::AtomicU32;
        use std::sync::Mutex;
        use std::time::Instant;
        use windows::Win32::Graphics::Direct3D11::{D3D11_CPU_ACCESS_READ, D3D11_MAP_READ};

        let _com = crate::win::ComGuard::init();
        let mut device = None;
        let mut context = None;
        // Prefer the DXGI adapter matching Vulkan's default GPU so Session 0 multi-GPU hosts
        // (e.g. RTX + iGPU) test on the real discrete GPU too.
        let matched_adapter: Option<windows::Win32::Graphics::Dxgi::IDXGIAdapter1> = (|| unsafe {
            let vk_luid = uulan_pyrowave::gpu::GpuContext::shared()
                .ok()
                .and_then(|c| c.info().device_luid)?;
            let factory: windows::Win32::Graphics::Dxgi::IDXGIFactory1 =
                windows::Win32::Graphics::Dxgi::CreateDXGIFactory1().ok()?;
            for i in 0..16u32 {
                let Ok(a) = factory.EnumAdapters1(i) else { break };
                let Ok(d) = a.GetDesc1() else { continue };
                let mut luid = [0u8; 8];
                luid[..4].copy_from_slice(&d.AdapterLuid.LowPart.to_le_bytes());
                luid[4..].copy_from_slice(&d.AdapterLuid.HighPart.to_le_bytes());
                if luid == vk_luid {
                    return Some(a);
                }
            }
            None
        })();
        let created = unsafe {
            if let Some(ref adapter) = matched_adapter {
                D3D11CreateDevice(
                    adapter,
                    windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN,
                    None,
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                )
            } else {
                D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_HARDWARE,
                    None,
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                )
            }
        };
        if created.is_err() {
            return;
        }
        let device = device.unwrap();
        let context = context.unwrap();
        if let Ok(mt) = device.cast::<windows::Win32::Graphics::Direct3D11::ID3D11Multithread>() {
            unsafe { let _ = mt.SetMultithreadProtected(true); }
        }
        let Ok(support) = (unsafe { device.CheckFormatSupport(DXGI_FORMAT_NV12) }) else {
            return;
        };
        if support & D3D11_FORMAT_SUPPORT_TEXTURE2D.0 as u32 == 0 {
            return;
        }

        let cases = [
            (crate::config::CodecPref::PyroWaveGpu, false, 2560u32, 1440u32, 80_000u32),
            (crate::config::CodecPref::PyroWaveGpu, true, 2560u32, 1440u32, 100_000u32),
            (crate::config::CodecPref::PyroWave, false, 1920u32, 1080u32, 50_000u32),
            (crate::config::CodecPref::PyroWave, true, 1920u32, 1080u32, 60_000u32),
        ];

        for (pref, chroma_444, w, h, kbps) in cases {
            let mut settings = crate::config::Settings::default();
            settings.codec = pref;
            settings.chroma_444 = chroma_444;
            let params = settings.to_params("pw", 0, Some((w, h)), false);
            assert!(params.pyrowave);
            assert_eq!(params.chroma_444, chroma_444);
            assert_eq!(
                params.pyrowave_gpu,
                pref == crate::config::CodecPref::PyroWaveGpu
            );

            let packets = Arc::new(Mutex::new(Vec::<crate::host::encoder::Encoded>::new()));
            let packets_out = packets.clone();
            let out: crate::host::encoder::Output = Arc::new(move |e| {
                packets_out.lock().unwrap().push(e);
            });
            let enc = crate::host::encoder::Encoder::new(
                &device,
                0,
                w,
                h,
                60,
                kbps,
                false,
                params.chroma_444,
                params.pyrowave,
                params.pyrowave_gpu,
                !params.pyrowave_gpu,
                Arc::new(AtomicU32::new(1)),
                out,
                Arc::new(crate::host::encoder::EncStats::default()),
            )
            .unwrap();
            assert!(enc.pyrowave);
            assert_eq!(enc.chroma_444, chroma_444);
            let want_prefix = if chroma_444 { "PyroWave 4:4:4" } else { "PyroWave" };
            if pref == crate::config::CodecPref::PyroWave {
                assert!(!enc.pyrowave_gpu);
                assert!(enc.software);
                assert_eq!(enc.name, format!("{want_prefix} (CPU)"));
            } else if enc.pyrowave_gpu {
                assert!(!enc.software);
                assert!(enc.name.starts_with(&format!("{want_prefix} (Vulkan")), "{}", enc.name);
            }

            let mut decoder =
                Decoder::new_pyrowave(&device, w, h, params.pyrowave_gpu, params.chroma_444)
                    .unwrap();
            assert_eq!(decoder.is_444(), chroma_444);
            if pref == crate::config::CodecPref::PyroWave {
                assert_eq!(decoder.name, format!("{want_prefix} (CPU)"));
            }

            // Prepare a synthetic BGRA desktop frame and convert with the host's exact path.
            let mut bgra = vec![0u8; (w * h * 4) as usize];
            for row in 0..h as usize {
                for col in 0..w as usize {
                    let i = (row * w as usize + col) * 4;
                    bgra[i] = ((col * 255) / w as usize) as u8;
                    bgra[i + 1] = ((row * 255) / h as usize) as u8;
                    bgra[i + 2] = (((col + row) / 4) & 0xFF) as u8;
                    bgra[i + 3] = 255;
                }
            }
            let mut nv12 = Vec::new();
            let mut i444 = Vec::new();
            if chroma_444 {
                crate::pixels::bgra_to_i444(&bgra, (w * 4) as usize, (w, h), (w, h), &mut i444);
            } else {
                crate::pixels::bgra_to_nv12(&bgra, (w * 4) as usize, (w, h), (w, h), &mut nv12);
            }

            let t_enc = Instant::now();
            for frame_idx in 0..3u64 {
                let cap_us = 1000 + frame_idx * 16_667;
                if chroma_444 {
                    enc.submit_i444(&i444, cap_us, crate::net::now_us(), u32::MAX)
                        .unwrap();
                } else {
                    enc.submit_nv12(&nv12, cap_us, crate::net::now_us(), u32::MAX)
                        .unwrap();
                }
                assert!(
                    enc.wait_pyrowave_idle(std::time::Duration::from_secs(5)),
                    "async PyroWave encoder timed out"
                );
            }
            let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0 / 3.0;

            let emitted = std::mem::take(&mut *packets.lock().unwrap());
            assert_eq!(emitted.len(), 3);

            let t_dec = Instant::now();
            let mut last_decoded = None;
            let mut avg_bytes = 0usize;
            for (i, pkt) in emitted.iter().enumerate() {
                if i == 0 {
                    assert!(pkt.key);
                }
                assert!(!pkt.data.is_empty());
                avg_bytes += pkt.data.len();
                let dec = decoder.decode(&pkt.data, pkt.id).unwrap().expect("decoded frame");
                last_decoded = Some(dec);
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0 / 3.0;
            avg_bytes /= emitted.len();
            let decoded = last_decoded.unwrap();

            // Read back decoded D3D11 texture (RGBA8 for zero-copy, NV12 for staging/CPU) and verify PSNR.
            let mut dec_desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { decoded.texture.GetDesc(&mut dec_desc) };
            let readback_desc = D3D11_TEXTURE2D_DESC {
                Width: w,
                Height: h,
                MipLevels: 1,
                ArraySize: 1,
                Format: dec_desc.Format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut readback = None;
            unsafe {
                device
                    .CreateTexture2D(&readback_desc, None, Some(&mut readback))
                    .unwrap();
            }
            let readback = readback.unwrap();
            let psnr = unsafe {
                context.CopySubresourceRegion(&readback, 0, 0, 0, 0, &decoded.texture, decoded.index, None);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                context
                    .Map(&readback, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                    .unwrap();
                let pitch = mapped.RowPitch as usize;
                let base = mapped.pData as *const u8;
                let mut sse = 0.0f64;
                let samples = if dec_desc.Format
                    == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM
                {
                    for row in 0..h as usize {
                        let got =
                            std::slice::from_raw_parts(base.add(row * pitch), (w * 4) as usize);
                        let exp = &bgra[row * (w * 4) as usize..(row + 1) * (w * 4) as usize];
                        for col in 0..w as usize {
                            let gi = col * 4;
                            let dr = got[gi] as f64 - exp[gi + 2] as f64;
                            let dg = got[gi + 1] as f64 - exp[gi + 1] as f64;
                            let db = got[gi + 2] as f64 - exp[gi] as f64;
                            sse += dr * dr + dg * dg + db * db;
                        }
                    }
                    w as f64 * h as f64 * 3.0
                } else {
                    for row in 0..h as usize {
                        let got = std::slice::from_raw_parts(base.add(row * pitch), w as usize);
                        let exp = &nv12[row * w as usize..(row + 1) * w as usize];
                        for (&a, &b) in got.iter().zip(exp.iter()) {
                            let d = a as f64 - b as f64;
                            sse += d * d;
                        }
                    }
                    w as f64 * h as f64
                };
                context.Unmap(&readback, 0);
                let mse = sse / samples;
                if mse <= 1e-12 {
                    99.0
                } else {
                    10.0 * (255.0 * 255.0 / mse).log10()
                }
            };
            eprintln!(
                "pipeline {:?} 444={} {}x{}: enc={} ({:.2} ms/f, {} B/f) -> dec={} ({:.2} ms/f) | PSNR {:.2} dB",
                pref, chroma_444, w, h, enc.name, enc_ms, avg_bytes, decoder.name, dec_ms, psnr
            );
            assert!(psnr > 35.0, "unexpectedly low PSNR {psnr:.2} dB for {pref:?} 444={chroma_444}");
        }
    }

    #[test]
    fn interleave_uv_row_matches_scalar() {
        for cw in [0usize, 1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 960] {
            let cb: Vec<u8> = (0..cw).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
            let cr: Vec<u8> = (0..cw).map(|i| ((i * 53 + 29) & 0xff) as u8).collect();
            let mut got = vec![0u8; cw * 2];
            interleave_uv_row(&cb, &cr, &mut got);
            let mut exp = vec![0u8; cw * 2];
            for i in 0..cw {
                exp[i * 2] = cb[i];
                exp[i * 2 + 1] = cr[i];
            }
            assert_eq!(got, exp, "mismatch at cw={cw}");
        }
    }

    #[test]
    fn ycbcr444_to_rgba_row_matches_scalar_and_bt709() {
        for w in [0usize, 1, 7, 15, 16, 17, 31, 32, 65, 256] {
            let y: Vec<u8> = (0..w).map(|i| (16 + (i * 29) % 220) as u8).collect();
            let cb: Vec<u8> = (0..w).map(|i| (16 + (i * 43) % 225) as u8).collect();
            let cr: Vec<u8> = (0..w).map(|i| (16 + (i * 61) % 225) as u8).collect();
            let mut got = vec![0u8; w * 4];
            let mut exp = vec![0u8; w * 4];
            ycbcr444_to_rgba_row(&y, &cb, &cr, &mut got);
            ycbcr444_to_rgba_row_scalar(&y, &cb, &cr, &mut exp);
            for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    a.abs_diff(b) <= 2,
                    "w={w} byte {i}: avx2={a} vs scalar={b}"
                );
            }
        }
        // Pure white (235,128,128), black (16,128,128), red (63,102,240), blue (32,240,118).
        let mut rgba = vec![0u8; 16];
        ycbcr444_to_rgba_row(&[235, 16, 63, 32], &[128, 128, 102, 240], &[128, 128, 240, 118], &mut rgba);
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);
        assert_eq!(&rgba[4..8], &[0, 0, 0, 255]);
        assert!(rgba[8] >= 253 && rgba[9] <= 2 && rgba[10] <= 2 && rgba[11] == 255, "{:?}", &rgba[8..12]);
        assert!(rgba[12] <= 2 && rgba[13] <= 2 && rgba[14] >= 253 && rgba[15] == 255, "{:?}", &rgba[12..16]);
    }
}
