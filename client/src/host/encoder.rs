//! Hardware H.264/HEVC encoding through the GPU vendor's Media Foundation encoder (NVENC, AMF,
//! Quick Sync), fed with NV12 textures straight from the capture device.
//!
//! Without one (no graphics driver, VMs, or all of them busy) the Windows software H.264 encoder
//! takes NV12 pictures in memory instead (`submit_nv12`); UULAN_SOFTWARE_ENCODE=1 forces it.
//!
//! These encoders are asynchronous MFTs: they ask for input (METransformNeedInput) and announce
//! output (METransformHaveOutput) through events. An event thread pulls the output; the capture
//! thread only submits a frame when the encoder has asked for one, so it always gets the newest
//! picture instead of a queue of stale ones.

use super::worker::Worker;
use crate::net::now_us;
use crate::win::vk_interop::{self, SharedBgraInput, SharedFence};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use uulan_pyrowave::gpu::ScaledEncodeInfo;
use uulan_pyrowave::{
    Acceleration, ChromaSubsampling, Encoder as PyroWaveCodec, EncoderOptions, Precision, VideoInfo,
    YcbcrRange,
};
use windows::core::{Interface, GUID, PWSTR, VARIANT};
use windows::Win32::Foundation::BOOL;
use windows::Win32::Graphics::Direct3D11::{ID3D11Device, ID3D11Texture2D};
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::CoTaskMemFree;

pub struct Encoded {
    pub data: Vec<u8>,
    pub key: bool,
    pub capture_us: u64,
    pub id: u32,
    /// Full host encode stage duration (preprocess/convert + encode queue + GPU/CPU encode), in µs.
    pub encode_us: u32,
    /// Host monotonic timestamp (`now_us()`) when bitstream became ready for UDP send queue.
    pub enc_done_us: u64,
    /// Host pre-encode wait (`LastPresentTime -> enc_in_us`) in µs, or `u32::MAX` for static repeat frames.
    pub cap_wait_us: u32,
}

pub type Output = Arc<dyn Fn(Encoded) + Send + Sync>;

#[derive(Default)]
pub struct EncStats {
    pub frames: AtomicU64,
    pub keyframes: AtomicU64,
    pub encode_us_sum: AtomicU64,
}

/// Media Foundation objects are free-threaded (COM is initialised MTA on every thread here).
struct Com<T>(T);
unsafe impl<T> Send for Com<T> {}
unsafe impl<T> Sync for Com<T> {}
impl<T> std::ops::Deref for Com<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

struct Inner {
    mft: Com<IMFTransform>,
    codec: Option<Com<ICodecAPI>>,
    /// Serialises ProcessInput / ProcessOutput.
    call: Mutex<()>,
    credit: Mutex<u32>,
    cv: Condvar,
    provides_samples: bool,
    out_bytes: u32,
    hevc: bool,
    next_id: Arc<AtomicU32>,
    out: Output,
    frame_dur: AtomicI64,
    force_key: AtomicBool,
    /// Being torn down: what the encoder still returns is pulled and thrown away.
    draining: AtomicBool,
    stop: AtomicBool,
    last_time: AtomicI64,
    submits: Mutex<VecDeque<(i64, u64, u32)>>,
    stats: Arc<EncStats>,
}

enum Backend {
    Nvenc(Worker<super::nvenc::NvencEncoder, ID3D11Texture2D>),
    Qsv(Worker<super::qsv::QsvEncoder, ID3D11Texture2D>),
    Mft(MftEncoder),
    Soft(SoftEncoder),
    PyroWave(PyroWaveEncoder),
}

/// Smoothed actual inter-frame interval tracker for intra-frame PyroWave rate budgeting.
///
/// Dividing `kbps` rigidly by `target_fps` starves bitrate and locks out `RateControl` ramp-up
/// whenever the desktop refreshes slower than `target_fps` (e.g. 30–60 fps content on a 120 fps
/// setting). Tracking a clamped EMA of real inter-frame intervals keeps actual bitrate close to
/// target while bounding single-frame bursts.
struct FramePace {
    last: Option<Instant>,
    avg_interval_us: u64,
}

impl FramePace {
    fn new(fps: u32) -> Self {
        Self {
            last: None,
            avg_interval_us: 1_000_000 / fps.max(1) as u64,
        }
    }

    fn next_interval_us(&mut self, now: Instant, target_fps: u32) -> u64 {
        let base_us = 1_000_000 / target_fps.max(1) as u64;
        // Allow up to 2x base frame size (capped at 50 ms = 20 fps) so lower-fps content still uses
        // bitrate effectively without producing 500-packet bursts when motion resumes.
        let max_us = base_us.saturating_mul(2).min(50_000).max(base_us);
        if let Some(prev) = self.last {
            let dt_us = now.saturating_duration_since(prev).as_micros() as u64;
            let sample_us = dt_us.clamp(base_us, max_us);
            if sample_us < self.avg_interval_us {
                // Fast downward attack when FPS ramps up so single-frame bursts collapse quickly.
                self.avg_interval_us = (self.avg_interval_us + sample_us) / 2;
            } else {
                self.avg_interval_us = (self.avg_interval_us * 7 + sample_us) / 8;
            }
        }
        self.avg_interval_us = self.avg_interval_us.clamp(base_us, max_us);
        self.last = Some(now);
        self.avg_interval_us
    }
}

fn pyrowave_target_bytes_for_blocks(
    block_count: u64,
    kbps: u64,
    eff_interval_us: u64,
) -> usize {
    let raw_bytes =
        ((kbps as u128) * 1_000 / 8).saturating_mul(eff_interval_us as u128) / 1_000_000;
    // Match GpuEncoder::bitstream_capacity and GpuDecoder::payload_capacity (block_count * 2560,
    // min 1 MiB) and UDP's u16::MAX fragment ceiling (~76 MiB): this is the uncompressed-level
    // physical ceiling beyond which PyroWave emits zero extra bits, while imposing no artificial
    // bitrate cap (low or high).
    let codec_cap = block_count.saturating_mul(2560).max(1 << 20);
    let udp_cap = (u16::MAX as u64).saturating_mul(crate::proto::MAX_PAYLOAD as u64);
    let max_frame_bytes = codec_cap.min(udp_cap) as u128;
    // Minimum 8 bytes for PyroWave's SequenceHeader.
    raw_bytes.clamp(8, max_frame_bytes) as usize
}

#[cfg(test)]
fn pyrowave_target_bytes(
    w: u32,
    h: u32,
    chroma_444: bool,
    kbps: u64,
    eff_interval_us: u64,
) -> usize {
    let chroma = if chroma_444 {
        ChromaSubsampling::Chroma444
    } else {
        ChromaSubsampling::Chroma420
    };
    let block_count = uulan_pyrowave::Geometry::new(VideoInfo::new(w, h, chroma))
        .map(|g| g.block_count as u64)
        .unwrap_or(1);
    pyrowave_target_bytes_for_blocks(block_count, kbps, eff_interval_us)
}

const PYRO_GPU_RING: usize = 4;

enum PyroJob {
    Gpu {
        slot: usize,
        fence_val: u64,
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    },
    Cpu {
        nv12: Vec<u8>,
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    },
    CpuI444 {
        i444: Vec<u8>,
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    },
}

struct PyroMailbox {
    pending: Option<PyroJob>,
    in_vk_slot: Option<usize>,
    busy: bool,
    stop: bool,
    last_err: Option<String>,
    recycle_buf: Option<Vec<u8>>,
}

struct PyroShared {
    mailbox: Mutex<PyroMailbox>,
    cv_worker: Condvar,
    cv_idle: Condvar,
    fps: AtomicU32,
    kbps: AtomicU32,
    force_key: AtomicBool,
    tdc_enabled: AtomicBool,
    next_id: Arc<AtomicU32>,
    out: Output,
    stats: Arc<EncStats>,
}

struct PyroGpuProducer {
    d3d_slots: [Com<ID3D11Texture2D>; PYRO_GPU_RING],
    fence: Arc<SharedFence>,
    fence_val: AtomicU64,
    next_slot: AtomicU32,
}

/// Native Rust PyroWave intra encoder running on a dedicated high-priority worker thread
/// (`host-pyrowave-enc`) fed by a 1-slot latest-frame mailbox.
///
/// When D3D11 ↔ Vulkan interop is available, `submit_gpu` copies/blits directly into a 4-slot
/// shared BGRA8 texture ring and signals a shared `ID3D11Fence` (zero CPU readback, zero capture
/// stall), letting Vulkan perform RGB→YCbCr 4:2:0/4:4:4 + DWT + Quant + RDO + Pack in one submission.
/// Otherwise `submit_nv12` / `submit_i444` feed the same async worker thread with recycled CPU buffers.
struct PyroWaveEncoder {
    shared: Arc<PyroShared>,
    gpu: Option<PyroGpuProducer>,
    width: u32,
    height: u32,
    worker: Option<JoinHandle<()>>,
}

impl PyroWaveEncoder {
    fn check_err(mb: &mut PyroMailbox) -> Result<()> {
        if let Some(err) = mb.last_err.take() {
            bail!("PyroWave encoder thread failed: {err}");
        }
        Ok(())
    }

    fn submit_gpu(
        &self,
        cap: &mut super::capture::Capture,
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    ) -> Result<()> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| anyhow!("PyroWave GPU zero-copy not enabled"))?;
        let slot = {
            let mut mb = self.shared.mailbox.lock().unwrap();
            Self::check_err(&mut mb)?;
            let pending_slot = match &mb.pending {
                Some(PyroJob::Gpu { slot, .. }) => Some(*slot),
                _ => None,
            };
            let start = gpu.next_slot.fetch_add(1, Relaxed) as usize % PYRO_GPU_RING;
            let mut chosen = None;
            for off in 0..PYRO_GPU_RING {
                let cand = (start + off) % PYRO_GPU_RING;
                if Some(cand) != mb.in_vk_slot && Some(cand) != pending_slot {
                    chosen = Some(cand);
                    break;
                }
            }
            chosen.expect("4-slot GPU ring always has a free slot")
        };
        cap.copy_bgra_to(&gpu.d3d_slots[slot], self.width, self.height)?;
        let fence_val = gpu.fence_val.fetch_add(1, Relaxed) + 1;
        gpu.fence.d3d_signal_and_flush(fence_val)?;
        {
            let mut mb = self.shared.mailbox.lock().unwrap();
            Self::check_err(&mut mb)?;
            mb.pending = Some(PyroJob::Gpu {
                slot,
                fence_val,
                capture_us,
                enc_in_us,
                cap_wait_us,
            });
            self.shared.cv_worker.notify_one();
        }
        Ok(())
    }

    fn submit_nv12(
        &self,
        nv12: &[u8],
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    ) -> Result<()> {
        let (w, h) = (self.width as usize, self.height as usize);
        let luma_len = w * h;
        let chroma_len = w.div_ceil(2) * h.div_ceil(2) * 2;
        let need = luma_len + chroma_len;
        if nv12.len() < need {
            bail!(
                "PyroWave: NV12 buffer is {} bytes, need {}",
                nv12.len(),
                need
            );
        }
        let mut mb = self.shared.mailbox.lock().unwrap();
        Self::check_err(&mut mb)?;
        let mut buf = mb
            .recycle_buf
            .take()
            .unwrap_or_else(|| Vec::with_capacity(need));
        buf.clear();
        buf.extend_from_slice(&nv12[..need]);
        if let Some(old) = match mb.pending.replace(PyroJob::Cpu {
            nv12: buf,
            capture_us,
            enc_in_us,
            cap_wait_us,
        }) {
            Some(PyroJob::Cpu { nv12, .. }) => Some(nv12),
            Some(PyroJob::CpuI444 { i444, .. }) => Some(i444),
            _ => None,
        } {
            mb.recycle_buf = Some(old);
        }
        self.shared.cv_worker.notify_one();
        Ok(())
    }

    fn submit_i444(
        &self,
        i444: &[u8],
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    ) -> Result<()> {
        let (w, h) = (self.width as usize, self.height as usize);
        let need = w * h * 3;
        if i444.len() < need {
            bail!(
                "PyroWave 4:4:4: I444 buffer is {} bytes, need {}",
                i444.len(),
                need
            );
        }
        let mut mb = self.shared.mailbox.lock().unwrap();
        Self::check_err(&mut mb)?;
        let mut buf = mb
            .recycle_buf
            .take()
            .unwrap_or_else(|| Vec::with_capacity(need));
        buf.clear();
        buf.extend_from_slice(&i444[..need]);
        if let Some(old) = match mb.pending.replace(PyroJob::CpuI444 {
            i444: buf,
            capture_us,
            enc_in_us,
            cap_wait_us,
        }) {
            Some(PyroJob::Cpu { nv12, .. }) => Some(nv12),
            Some(PyroJob::CpuI444 { i444, .. }) => Some(i444),
            _ => None,
        } {
            mb.recycle_buf = Some(old);
        }
        self.shared.cv_worker.notify_one();
        Ok(())
    }

    fn wait_idle(&self, timeout: Duration) -> bool {
        let mb = self.shared.mailbox.lock().unwrap();
        let (mb, _) = self
            .shared
            .cv_idle
            .wait_timeout_while(mb, timeout, |m| {
                !m.stop && (m.busy || m.pending.is_some())
            })
            .unwrap();
        !mb.busy && mb.pending.is_none()
    }
}

impl Drop for PyroWaveEncoder {
    fn drop(&mut self) {
        {
            let mut mb = self.shared.mailbox.lock().unwrap();
            mb.stop = true;
            mb.pending = None;
            self.shared.cv_worker.notify_all();
            self.shared.cv_idle.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

struct PyroWorker {
    /// Declared FIRST so `GpuEncoder::drop()` waits all Vulkan fences before destroying external
    /// image views, external images, and timeline semaphores.
    codec: PyroWaveCodec,
    vk_slots: Option<Vec<SharedBgraInput>>,
    fence: Option<Arc<SharedFence>>,
    width: u32,
    height: u32,
    pace: FramePace,
    shared: Arc<PyroShared>,
}

impl PyroWorker {
    fn run(mut self) {
        unsafe {
            use windows::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
            };
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let luma_len = w * h;
        loop {
            let job = {
                let mut mb = self.shared.mailbox.lock().unwrap();
                while !mb.stop && mb.pending.is_none() {
                    mb = self.shared.cv_worker.wait(mb).unwrap();
                }
                if mb.stop {
                    break;
                }
                let job = mb.pending.take().unwrap();
                mb.busy = true;
                if let PyroJob::Gpu { slot, .. } = &job {
                    mb.in_vk_slot = Some(*slot);
                }
                job
            };

            let fps = self.shared.fps.load(Relaxed).max(1);
            let kbps = self.shared.kbps.load(Relaxed) as u64;
            let want_tdc = self.shared.tdc_enabled.load(Relaxed);
            self.codec.set_tdc_enabled(want_tdc);
            if self.shared.force_key.swap(false, Relaxed) {
                self.codec.force_keyframe();
            }
            let started = Instant::now();
            let eff_interval_us = self.pace.next_interval_us(started, fps);
            let block_count = self.codec.geometry().block_count as u64;
            let target_bytes = pyrowave_target_bytes_for_blocks(block_count, kbps, eff_interval_us);
            let mut data = Vec::new();

            let (res, capture_us, enc_in_us, cap_wait_us, recycled_buf) = match job {
                PyroJob::Gpu {
                    slot,
                    fence_val,
                    capture_us,
                    enc_in_us,
                    cap_wait_us,
                } => {
                    data.reserve(target_bytes.min(1024 * 1024));
                    let vk_slot = &self.vk_slots.as_ref().expect("vk_slots")[slot];
                    let fence = self.fence.as_ref().expect("fence");
                    let acquire = vk_slot.sync_op(Some(fence.vk_point(fence_val)));
                    let release = vk_slot.sync_op(None);
                    let scale_info = ScaledEncodeInfo {
                        ycbcr_range: YcbcrRange::Limited,
                        ycbcr_range_bit_depth: 8,
                        ycbcr_chroma_midpoint: 128.0 / 255.0,
                        ..Default::default()
                    };
                    let r = self
                        .codec
                        .encode_gpu_scaled_into(
                            &vk_slot.view,
                            &scale_info,
                            Some(&acquire),
                            Some(&release),
                            target_bytes,
                            &mut data,
                        )
                        .context("PyroWave GPU zero-copy encode");
                    (r, capture_us, enc_in_us, cap_wait_us, None)
                }
                PyroJob::Cpu {
                    nv12,
                    capture_us,
                    enc_in_us,
                    cap_wait_us,
                } => {
                    data.reserve(target_bytes.min(1024 * 1024));
                    let r = self
                        .codec
                        .encode_nv12_into(
                            &nv12[..luma_len],
                            w,
                            &nv12[luma_len..],
                            w,
                            target_bytes,
                            &mut data,
                        )
                        .context("PyroWave encode");
                    (r, capture_us, enc_in_us, cap_wait_us, Some(nv12))
                }
                PyroJob::CpuI444 {
                    i444,
                    capture_us,
                    enc_in_us,
                    cap_wait_us,
                } => {
                    data.reserve(target_bytes.min(1024 * 1024));
                    let r = self
                        .codec
                        .encode_planes_into(
                            [
                                &i444[..luma_len],
                                &i444[luma_len..luma_len * 2],
                                &i444[luma_len * 2..luma_len * 3],
                            ],
                            [w, w, w],
                            target_bytes,
                            &mut data,
                        )
                        .context("PyroWave 4:4:4 encode");
                    (r, capture_us, enc_in_us, cap_wait_us, Some(i444))
                }
            };

            match res {
                Ok(hdr) => {
                    let key = !hdr.tdc;
                    let enc_done_us = now_us();
                    let encode_us = enc_done_us.saturating_sub(enc_in_us);
                    let id = self.shared.next_id.fetch_add(1, Relaxed);
                    self.shared.stats.frames.fetch_add(1, Relaxed);
                    if key {
                        self.shared.stats.keyframes.fetch_add(1, Relaxed);
                    }
                    self.shared
                        .stats
                        .encode_us_sum
                        .fetch_add(encode_us, Relaxed);
                    (self.shared.out)(Encoded {
                        data,
                        key,
                        capture_us,
                        id,
                        encode_us: encode_us.min(u32::MAX as u64) as u32,
                        enc_done_us,
                        cap_wait_us,
                    });
                }
                Err(e) => {
                    super::log(format!("pyrowave worker: {e:#}"));
                    let mut mb = self.shared.mailbox.lock().unwrap();
                    if mb.last_err.is_none() {
                        mb.last_err = Some(format!("{e:#}"));
                    }
                }
            }

            {
                let mut mb = self.shared.mailbox.lock().unwrap();
                mb.in_vk_slot = None;
                mb.busy = false;
                if let Some(buf) = recycled_buf {
                    mb.recycle_buf = Some(buf);
                }
                if mb.pending.is_none() {
                    self.shared.cv_idle.notify_all();
                }
            }
        }
    }
}

/// A synchronous software MFT (the Microsoft H.264 encoder): each picture is encoded on the
/// capture thread inside `submit_nv12`.
struct SoftEncoder {
    mft: Com<IMFTransform>,
    codec: Option<Com<ICodecAPI>>,
    activate: Com<IMFActivate>,
    provides_samples: bool,
    out_bytes: u32,
    frame_dur: AtomicI64,
    force_key: AtomicBool,
    last_time: AtomicI64,
    next_id: Arc<AtomicU32>,
    out: Output,
    stats: Arc<EncStats>,
}

struct MftEncoder {
    inner: Arc<Inner>,
    /// Disconnected once the event thread has exited and let go of the MFT.
    events_done: mpsc::Receiver<()>,
    /// The hardware MFT's activation object: ShutdownObject ends the encoder session.
    activate: Com<IMFActivate>,
    _manager: Com<IMFDXGIDeviceManager>,
}

#[allow(dead_code)]
pub struct Encoder {
    backend: Backend,
    pub width: u32,
    pub height: u32,
    pub hevc: bool,
    pub chroma_444: bool,
    /// The software encoder: give it `submit_nv12` pictures from Capture::convert_cpu.
    pub software: bool,
    pub pyrowave: bool,
    pub pyrowave_gpu: bool,
    pub name: String,
}

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

fn force_mft() -> bool {
    env_on("UULAN_FORCE_MFT")
}


/// CPU conversion and the software encoder even with a GPU (to try what PCs without one get).
pub fn software_forced() -> bool {
    env_on("UULAN_SOFTWARE_ENCODE")
}

/// Intel graphics up to the 10th generation Core (Skylake to Comet Lake, UHD 630 and the like)
/// and older, by PCI device id. Their HEVC encoder runs its motion search as shader kernels on the
/// same execution units that draw the desktop (Ice Lake brought the fixed-function one), while
/// H.264 has its own hardware. A user's UHD 630 (#4) took 31–125 ms for a 2304×1440 HEVC picture
/// against a steady 20 ms for H.264, and the desktop itself refreshed less while HEVC ran.
fn old_intel_igpu(vendor: u32, device: u32) -> bool {
    if env_on("UULAN_OLD_IGPU") {
        return true;
    }
    vendor == 0x8086
        && matches!(
            device >> 8,
            // Ivy Bridge, Haswell, Bay Trail, Broadwell, Cherry Trail: no HEVC encoder at all.
            0x01 | 0x04 | 0x0A | 0x0C | 0x0D | 0x0F | 0x16 | 0x22
            // Skylake, Apollo Lake, Gemini Lake, Coffee/Whiskey Lake, Kaby Lake, Amber Lake, Comet
            // Lake (0x9B; Tiger Lake is 0x9A and has the fixed-function encoder).
            | 0x19 | 0x1A | 0x5A | 0x31 | 0x3E | 0x59 | 0x87 | 0x9B
        )
}

/// Whether this GPU had better encode H.264 when the viewer takes either ("automatic").
pub fn slow_hevc(device: &ID3D11Device, vendor: u32) -> bool {
    old_intel_igpu(vendor, unsafe { device_id(device) })
}

/// The PCI device id of the GPU behind `device`.
unsafe fn device_id(device: &ID3D11Device) -> u32 {
    device
        .cast::<IDXGIDevice>()
        .and_then(|d| d.GetAdapter())
        .and_then(|a| a.GetDesc())
        .map(|d| d.DeviceId)
        .unwrap_or(0)
}

unsafe fn enum_hw(subtype: GUID) -> Vec<IMFActivate> {
    enum_mft(
        subtype,
        MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER,
    )
}

/// Software (synchronous) encoders, the Microsoft H.264 encoder among them.
unsafe fn enum_sw(subtype: GUID) -> Vec<IMFActivate> {
    enum_mft(
        subtype,
        MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT | MFT_ENUM_FLAG_SORTANDFILTER,
    )
}

unsafe fn enum_mft(subtype: GUID, flags: MFT_ENUM_FLAG) -> Vec<IMFActivate> {
    let input = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: MFVideoFormat_NV12,
    };
    let output = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: subtype,
    };
    let mut list: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut n = 0u32;
    if MFTEnumEx(
        MFT_CATEGORY_VIDEO_ENCODER,
        flags,
        Some(&input),
        Some(&output),
        &mut list,
        &mut n,
    )
    .is_err()
        || list.is_null()
    {
        return Vec::new();
    }
    let v = std::slice::from_raw_parts_mut(list, n as usize)
        .iter_mut()
        .filter_map(|a| a.take())
        .collect();
    CoTaskMemFree(Some(list as *const _));
    v
}

unsafe fn attr_string(a: &IMFActivate, key: &GUID) -> String {
    let mut p = PWSTR::null();
    let mut len = 0u32;
    if a.GetAllocatedString(key, &mut p, &mut len).is_err() || p.is_null() {
        return String::new();
    }
    let s = p.to_string().unwrap_or_default();
    CoTaskMemFree(Some(p.0 as *const _));
    s
}

/// Lists the hardware encoders (for --host-probe).
pub fn describe() -> Vec<String> {
    let mut out = super::nvenc::describe();
    out.extend(super::qsv::describe());
    unsafe {
        for (name, sub) in [("H.264", MFVideoFormat_H264), ("HEVC", MFVideoFormat_HEVC)] {
            for a in enum_hw(sub) {
                out.push(format!(
                    "{name}: {} ({})",
                    attr_string(&a, &MFT_FRIENDLY_NAME_Attribute),
                    attr_string(&a, &MFT_ENUM_HARDWARE_VENDOR_ID_Attribute)
                ));
            }
        }
        for a in enum_sw(MFVideoFormat_H264) {
            out.push(format!(
                "H.264 software: {}",
                attr_string(&a, &MFT_FRIENDLY_NAME_Attribute)
            ));
        }
    }
    out
}

fn debug() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var_os("UULAN_ENC_DEBUG").is_some())
}

/// `fast`: the encoder's fastest preset. Quick Sync defaults to a balanced one, which on the older
/// iGPUs (UHD 630) takes 20 ms for a 2304x1440 H.264 picture and 35 ms for an HEVC one: too slow
/// for 60 fps, and at LAN bitrates the preset makes no visible difference.
unsafe fn configure(c: &ICodecAPI, fps: u32, kbps: u32, fast: bool) {
    let set = |g: &GUID, v: VARIANT| {
        let r = c.SetValue(g, &v);
        if debug() {
            let back = c
                .GetValue(g)
                .map(|v| format!("{v:?}"))
                .unwrap_or_else(|e| format!("get {e}"));
            super::log(format!(
                "codecapi {g:?} set={:?} now={back}",
                r.err().map(|e| e.code())
            ));
        }
    };
    set(&CODECAPI_AVLowLatencyMode, VARIANT::from(true));
    set(
        &CODECAPI_AVEncCommonRateControlMode,
        VARIANT::from(eAVEncCommonRateControlMode_CBR.0 as u32),
    );
    set(
        &CODECAPI_AVEncCommonMeanBitRate,
        VARIANT::from(kbps.saturating_mul(1000)),
    );
    // Keyframes only on request (loss, new viewer): an endless GOP.
    set(&CODECAPI_AVEncMPVGOPSize, VARIANT::from(fps.max(1) * 600));
    set(&CODECAPI_AVEncMPVDefaultBPictureCount, VARIANT::from(0u32));
    if fast {
        set(&CODECAPI_AVEncCommonQualityVsSpeed, VARIANT::from(0u32));
    }
}

unsafe fn video_type(subtype: &GUID, w: u32, h: u32, fps: u32) -> Result<IMFMediaType> {
    let t = MFCreateMediaType()?;
    t.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
    t.SetGUID(&MF_MT_SUBTYPE, subtype)?;
    t.SetUINT64(&MF_MT_FRAME_SIZE, ((w as u64) << 32) | h as u64)?;
    t.SetUINT64(&MF_MT_FRAME_RATE, ((fps.max(1) as u64) << 32) | 1)?;
    t.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, (1u64 << 32) | 1)?;
    t.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
    let _ = t.SetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235.0 as u32);
    let _ = t.SetUINT32(&MF_MT_YUV_MATRIX, MFVideoTransferMatrix_BT709.0 as u32);
    let _ = t.SetUINT32(&MF_MT_VIDEO_PRIMARIES, MFVideoPrimaries_BT709.0 as u32);
    let _ = t.SetUINT32(&MF_MT_TRANSFER_FUNCTION, MFVideoTransFunc_709.0 as u32);
    Ok(t)
}

unsafe fn setup(
    a: &IMFActivate,
    manager: &IMFDXGIDeviceManager,
    w: u32,
    h: u32,
    fps: u32,
    kbps: u32,
    hevc: bool,
) -> Result<IMFTransform> {
    let mft: IMFTransform = a.ActivateObject()?;
    let r = (|| -> Result<()> {
        let attrs = mft.GetAttributes()?;
        if attrs.GetUINT32(&MF_TRANSFORM_ASYNC).unwrap_or(0) == 0 {
            bail!("not an asynchronous MFT");
        }
        attrs.SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1)?;
        let _ = attrs.SetUINT32(&MF_LOW_LATENCY, 1);
        mft.ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, manager.as_raw() as usize)
            .context("encoder rejected the capture device")?;
        let codec: Option<ICodecAPI> = mft.cast().ok();
        let intel = attr_string(a, &MFT_ENUM_HARDWARE_VENDOR_ID_Attribute) == "VEN_8086";
        if let Some(c) = &codec {
            configure(c, fps, kbps, intel);
        }
        let subtype = if hevc {
            MFVideoFormat_HEVC
        } else {
            MFVideoFormat_H264
        };
        let ot = video_type(&subtype, w, h, fps)?;
        ot.SetUINT32(&MF_MT_AVG_BITRATE, kbps.saturating_mul(1000))?;
        let profile = if hevc {
            eAVEncH265VProfile_Main_420_8.0
        } else {
            eAVEncH264VProfile_High.0
        };
        ot.SetUINT32(&MF_MT_MPEG2_PROFILE, profile as u32)?;
        mft.SetOutputType(0, &ot, 0).context("SetOutputType")?;
        let it = video_type(&MFVideoFormat_NV12, w, h, fps)?;
        mft.SetInputType(0, &it, 0).context("SetInputType (NV12)")?;
        if let Some(c) = &codec {
            configure(c, fps, kbps, intel);
        }
        mft.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)?;
        mft.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)?;
        Ok(())
    })();
    if let Err(e) = r {
        let _ = a.ShutdownObject();
        return Err(e);
    }
    Ok(mft)
}

/// Opens a software H.264 encoder: synchronous, NV12 in system memory.
unsafe fn setup_sw(a: &IMFActivate, w: u32, h: u32, fps: u32, kbps: u32) -> Result<IMFTransform> {
    let mft: IMFTransform = a.ActivateObject()?;
    let r = (|| -> Result<()> {
        if let Ok(attrs) = mft.GetAttributes() {
            let _ = attrs.SetUINT32(&MF_LOW_LATENCY, 1);
        }
        let codec: Option<ICodecAPI> = mft.cast().ok();
        // As fast as it goes: the CPU also captures and converts every picture.
        if let Some(c) = &codec {
            configure(c, fps, kbps, true);
        }
        // The output type goes first with this encoder.
        let ot = video_type(&MFVideoFormat_H264, w, h, fps)?;
        ot.SetUINT32(&MF_MT_AVG_BITRATE, kbps.saturating_mul(1000))?;
        // Baseline: CAVLC and no B-frames, the least CPU per picture.
        ot.SetUINT32(&MF_MT_MPEG2_PROFILE, eAVEncH264VProfile_Base.0 as u32)?;
        mft.SetOutputType(0, &ot, 0).context("SetOutputType")?;
        let it = video_type(&MFVideoFormat_NV12, w, h, fps)?;
        let _ = it.SetUINT32(&MF_MT_DEFAULT_STRIDE, w);
        mft.SetInputType(0, &it, 0).context("SetInputType (NV12)")?;
        if let Some(c) = &codec {
            configure(c, fps, kbps, true);
        }
        mft.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)?;
        mft.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)?;
        Ok(())
    })();
    if let Err(e) = r {
        let _ = a.ShutdownObject();
        return Err(e);
    }
    Ok(mft)
}

impl Encoder {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ID3D11Device,
        vendor: u32,
        w: u32,
        h: u32,
        fps: u32,
        kbps: u32,
        want_hevc: bool,
        want_444: bool,
        want_pyrowave: bool,
        want_pyrowave_gpu: bool,
        software: bool,
        next_id: Arc<AtomicU32>,
        out: Output,
        stats: Arc<EncStats>,
    ) -> Result<Encoder> {
        if want_pyrowave {
            return Self::pyrowave(
                device,
                w,
                h,
                fps,
                kbps,
                want_444,
                want_pyrowave_gpu,
                next_id,
                out,
                stats,
            );
        }
        if software || software_forced() {
            return Self::software(w, h, fps, kbps, next_id, out, stats);
        }
        // NVIDIA: the native NVENC session (4:2:0 and 4:4:4). At 4K 120 fps it beats the MFT:
        // 5.2 vs 7.6 ms per picture, 8.5 vs 13.5 ms from capture to send (RTX 4060 Laptop).
        // UULAN_FORCE_MFT=1 for the MFT.
        if vendor == 0x10DE && !force_mft() && super::nvenc::usable() {
            match super::nvenc::NvencEncoder::new(
                device,
                w,
                h,
                fps,
                kbps,
                want_hevc,
                want_444,
                next_id.clone(),
                out.clone(),
                stats.clone(),
            ) {
                Ok(nv) => {
                    let hevc = nv.hevc;
                    let chroma_444 = nv.chroma_444;
                    let name = nv.name.clone();
                    return Ok(Encoder {
                        backend: Backend::Nvenc(Worker::new(nv, "host-nvenc")?),
                        width: w,
                        height: h,
                        hevc,
                        chroma_444,
                        software: false,
                        pyrowave: false,
                        pyrowave_gpu: false,
                        name,
                    });
                }
                Err(e) => {
                    super::log(format!("nvenc 不可用，回退至 Media Foundation MFT: {e:#}"));
                }
            }
        }
        let dev_id = unsafe { device_id(device) };
        let old_igpu = old_intel_igpu(vendor, dev_id);
        unsafe {
            let mut token = 0u32;
            let mut manager = None;
            MFCreateDXGIDeviceManager(&mut token, &mut manager)?;
            let manager = manager.ok_or_else(|| anyhow!("no DXGI device manager"))?;
            manager.ResetDevice(device, token)?;
            let vendor_id = format!("VEN_{vendor:04X}");
            let mut errors = Vec::new();
            // The viewer already chose a codec (including Auto). Try all backends for that
            // codec before falling back: QSV H.264 must not preempt a working HEVC MFT.
            let codecs: &[bool] = if want_hevc { &[true, false] } else { &[false] };
            for &hevc in codecs {
                // Keep shader-assisted HEVC on the MFT for older Intel GPUs to limit 3D load.
                // Their H.264 path still uses the dedicated low-power QSV encoder.
                if vendor == 0x8086 && !want_444 && !(old_igpu && hevc) && super::qsv::enabled() {
                    match super::qsv::QsvEncoder::new(
                        device,
                        dev_id,
                        old_igpu,
                        w,
                        h,
                        fps,
                        kbps,
                        &[hevc],
                        next_id.clone(),
                        out.clone(),
                        stats.clone(),
                    ) {
                        Ok(q) => {
                            let hevc = q.hevc;
                            let name = q.name.clone();
                            return Ok(Encoder {
                                backend: Backend::Qsv(Worker::new(q, "host-qsv")?),
                                width: w,
                                height: h,
                                hevc,
                                chroma_444: false,
                                software: false,
                                pyrowave: false,
                                pyrowave_gpu: false,
                                name,
                            });
                        }
                        Err(e) => {
                            let error = format!("QSV {}: {e:#}", if hevc { "HEVC" } else { "H.264" });
                            super::log(format!("{error}，改用 Media Foundation MFT"));
                            errors.push(error);
                        }
                    }
                }
                let mut list = enum_hw(if hevc { MFVideoFormat_HEVC } else { MFVideoFormat_H264 });
                // The encoder of the GPU that owns the capture device first.
                list.sort_by_key(|a| {
                    attr_string(a, &MFT_ENUM_HARDWARE_VENDOR_ID_Attribute) != vendor_id
                });
                for a in list {
                    let name = attr_string(&a, &MFT_FRIENDLY_NAME_Attribute);
                    match setup(&a, &manager, w, h, fps, kbps, hevc) {
                        Ok(mft) => {
                            return Self::start(
                                mft, a, manager, name, w, h, fps, hevc, next_id, out, stats,
                            )
                        }
                        Err(e) => errors.push(format!("{name}: {e:#}")),
                    }
                }
                if hevc {
                    let why = if errors.is_empty() { "none installed".to_string() } else { errors.join("; ") };
                    super::log(format!("HEVC encoder unavailable ({why}): trying H.264"));
                }
            }
            // Better a slow picture than none: the CPU encodes (Capture::convert_cpu feeds it).
            let hw = if errors.is_empty() {
                "none installed".to_string()
            } else {
                errors.join("; ")
            };
            super::log(format!(
                "no hardware encoder ({hw}): using the software H.264 encoder"
            ));
            Self::software(w, h, fps, kbps, next_id, out, stats).map_err(|e| {
                super::log(format!("software encoder: {e:#}"));
                if errors.is_empty() {
                    super::reason::err(super::reason::NO_ENCODER)
                } else {
                    super::reason::encoders_failed(&errors.join("; "))
                }
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pyrowave(
        device: &ID3D11Device,
        w: u32,
        h: u32,
        fps: u32,
        kbps: u32,
        want_444: bool,
        want_gpu: bool,
        next_id: Arc<AtomicU32>,
        out: Output,
        stats: Arc<EncStats>,
    ) -> Result<Encoder> {
        let chroma = if want_444 {
            ChromaSubsampling::Chroma444
        } else {
            ChromaSubsampling::Chroma420
        };
        let mut info = VideoInfo::new(w, h, chroma);
        info.ycbcr_range = YcbcrRange::Limited;
        // GPU 选项优先使用 Vulkan（无 Vulkan 时回退 CPU）；CPU 选项或 UULAN_PYROWAVE_CPU=1 强制 CPU。
        let acceleration = if !want_gpu || env_on("UULAN_PYROWAVE_CPU") {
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
            EncoderOptions {
                acceleration,
                precision: Precision::from_env(),
                device_luid,
                ..Default::default()
            },
        )
        .context("PyroWave encoder")?;
        let gpu = codec.backend_name() == "vulkan";

        let mut gpu_producer: Option<PyroGpuProducer> = None;
        let mut vk_slots_opt: Option<Vec<SharedBgraInput>> = None;
        let mut fence_opt: Option<Arc<SharedFence>> = None;

        if gpu {
            if let Some(vk_ctx) = codec.gpu_context() {
                if vk_interop::zerocopy_allowed(device, &vk_ctx) {
                    let setup_zc = (|| -> Result<(PyroGpuProducer, Vec<SharedBgraInput>, Arc<SharedFence>)> {
                        let d3d_ctx = unsafe { device.GetImmediateContext()? };
                        let fence = Arc::new(SharedFence::new(device, &d3d_ctx, vk_ctx.clone())?);
                        let mut vk_slots = Vec::with_capacity(PYRO_GPU_RING);
                        let mut d3d_slots = Vec::with_capacity(PYRO_GPU_RING);
                        for _ in 0..PYRO_GPU_RING {
                            let slot = SharedBgraInput::new(device, vk_ctx.clone(), w, h)?;
                            d3d_slots.push(Com(slot.d3d_tex.clone()));
                            vk_slots.push(slot);
                        }
                        let d3d_slots: [Com<ID3D11Texture2D>; PYRO_GPU_RING] =
                            d3d_slots.try_into().ok().expect("4 shared BGRA8 slots");
                        Ok((
                            PyroGpuProducer {
                                d3d_slots,
                                fence: fence.clone(),
                                fence_val: AtomicU64::new(0),
                                next_slot: AtomicU32::new(0),
                            },
                            vk_slots,
                            fence,
                        ))
                    })();
                    match setup_zc {
                        Ok((prod, vk_slots, fence)) => {
                            gpu_producer = Some(prod);
                            vk_slots_opt = Some(vk_slots);
                            fence_opt = Some(fence);
                        }
                        Err(e) => {
                            super::log(format!(
                                "pyrowave: D3D11→Vulkan 零拷贝初始化失败，回退异步 NV12 路径: {e:#}"
                            ));
                        }
                    }
                }
            }
        }

        let zc = gpu_producer.is_some();
        let tag = if want_444 { "PyroWave 4:4:4" } else { "PyroWave" };
        let name = if gpu {
            let suffix = if zc { ", zero-copy" } else { "" };
            match codec.gpu_name() {
                Some(device) => format!("{tag} (Vulkan, {device}{suffix})"),
                None => format!("{tag} (Vulkan{suffix})"),
            }
        } else {
            if let Some(error) = codec.gpu_error() {
                super::log(format!("pyrowave: Vulkan 不可用，回退 CPU: {error}"));
            }
            format!("{tag} (CPU)")
        };
        super::log(format!("encoder: {name} {w}x{h}@{fps}"));

        let shared = Arc::new(PyroShared {
            mailbox: Mutex::new(PyroMailbox {
                pending: None,
                in_vk_slot: None,
                busy: false,
                stop: false,
                last_err: None,
                recycle_buf: None,
            }),
            cv_worker: Condvar::new(),
            cv_idle: Condvar::new(),
            fps: AtomicU32::new(fps.max(1)),
            kbps: AtomicU32::new(kbps),
            force_key: AtomicBool::new(true),
            tdc_enabled: AtomicBool::new(false),
            next_id,
            out,
            stats,
        });
        let worker_state = PyroWorker {
            codec,
            vk_slots: vk_slots_opt,
            fence: fence_opt,
            width: w,
            height: h,
            pace: FramePace::new(fps.max(1)),
            shared: shared.clone(),
        };
        let worker = std::thread::Builder::new()
            .name("host-pyrowave-enc".into())
            .spawn(move || worker_state.run())
            .context("spawn host-pyrowave-enc")?;

        Ok(Encoder {
            backend: Backend::PyroWave(PyroWaveEncoder {
                shared,
                gpu: gpu_producer,
                width: w,
                height: h,
                worker: Some(worker),
            }),
            width: w,
            height: h,
            hevc: false,
            chroma_444: want_444,
            software: !gpu,
            pyrowave: true,
            pyrowave_gpu: gpu,
            name,
        })
    }

    fn software(
        w: u32,
        h: u32,
        fps: u32,
        kbps: u32,
        next_id: Arc<AtomicU32>,
        out: Output,
        stats: Arc<EncStats>,
    ) -> Result<Encoder> {
        unsafe {
            let mut errors = Vec::new();
            for a in enum_sw(MFVideoFormat_H264) {
                let name = attr_string(&a, &MFT_FRIENDLY_NAME_Attribute);
                let mft = match setup_sw(&a, w, h, fps, kbps) {
                    Ok(m) => m,
                    Err(e) => {
                        errors.push(format!("{name}: {e:#}"));
                        continue;
                    }
                };
                let info = mft.GetOutputStreamInfo(0)?;
                let provides = (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0
                    | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0)
                    as u32;
                let codec = mft.cast::<ICodecAPI>().ok().map(Com);
                let soft = SoftEncoder {
                    mft: Com(mft),
                    codec,
                    activate: Com(a),
                    provides_samples: info.dwFlags & provides != 0,
                    out_bytes: info.cbSize.max(w * h * 3 / 2),
                    frame_dur: AtomicI64::new(10_000_000 / fps.max(1) as i64),
                    force_key: AtomicBool::new(true),
                    last_time: AtomicI64::new(0),
                    next_id,
                    out,
                    stats,
                };
                let name = format!(
                    "{} (软件编码)",
                    if name.is_empty() { "H.264" } else { &name }
                );
                super::log(format!("encoder: {name} H.264 {w}x{h}@{fps}"));
                return Ok(Encoder {
                    backend: Backend::Soft(soft),
                    width: w,
                    height: h,
                    hevc: false,
                    chroma_444: false,
                    software: true,
                    pyrowave: false,
                    pyrowave_gpu: false,
                    name,
                });
            }
            if errors.is_empty() {
                bail!("no software H.264 encoder installed");
            }
            bail!("{}", errors.join("; "))
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn start(
        mft: IMFTransform,
        activate: IMFActivate,
        manager: IMFDXGIDeviceManager,
        name: String,
        w: u32,
        h: u32,
        fps: u32,
        hevc: bool,
        next_id: Arc<AtomicU32>,
        out: Output,
        stats: Arc<EncStats>,
    ) -> Result<Encoder> {
        let info = mft.GetOutputStreamInfo(0)?;
        let provides =
            (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0) as u32;
        let gen: IMFMediaEventGenerator = mft.cast().context("encoder has no event generator")?;
        let codec = mft.cast::<ICodecAPI>().ok().map(Com);
        let inner = Arc::new(Inner {
            mft: Com(mft),
            codec,
            call: Mutex::new(()),
            credit: Mutex::new(0),
            cv: Condvar::new(),
            provides_samples: info.dwFlags & provides != 0,
            out_bytes: info.cbSize.max(w * h * 3 / 2),
            hevc,
            next_id,
            out,
            frame_dur: AtomicI64::new(10_000_000 / fps.max(1) as i64),
            force_key: AtomicBool::new(true),
            draining: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            last_time: AtomicI64::new(0),
            submits: Mutex::new(VecDeque::new()),
            stats,
        });
        let i2 = inner.clone();
        let gen = Com(gen);
        let (done_tx, events_done) = mpsc::channel::<()>();
        let spawned = std::thread::Builder::new()
            .name("host-enc-events".into())
            .spawn(move || {
                let _com = crate::win::ComGuard::init();
                event_loop(&i2, &gen);
                // Our references go before Drop is told we are gone, so it releases the last one.
                drop(gen);
                drop(i2);
                drop(done_tx);
            });
        let enc = Encoder {
            backend: Backend::Mft(MftEncoder {
                inner,
                events_done,
                activate: Com(activate),
                _manager: Com(manager),
            }),
            width: w,
            height: h,
            hevc,
            chroma_444: false,
            software: false,
            pyrowave: false,
            pyrowave_gpu: false,
            name,
        };
        // On failure the encoder is dropped here, which shuts the MFT down properly.
        spawned.context("encoder thread")?;
        super::log(format!(
            "encoder: {} {} {w}x{h}@{fps}",
            enc.name,
            if hevc { "HEVC" } else { "H.264" }
        ));
        Ok(enc)
    }

    /// Waits until the encoder asks for a frame.
    pub fn wait_ready(&self, d: Duration) -> bool {
        match &self.backend {
            Backend::Nvenc(n) => n.wait_ready(d),
            Backend::Qsv(q) => q.wait_ready(d),
            Backend::Soft(_) | Backend::PyroWave(_) => true,
            Backend::Mft(m) => {
                let c = m.inner.credit.lock().unwrap();
                if *c > 0 {
                    return true;
                }
                let (c, _) = m.inner.cv.wait_timeout(c, d).unwrap();
                *c > 0
            }
        }
    }

    /// Encoding through a vendor runtime (Quick Sync, NVENC): if it fails mid-stream, the video
    /// loop calls `give_up` and opens the MFT instead.
    pub fn falls_back(&self) -> bool {
        matches!(self.backend, Backend::Qsv(_) | Backend::Nvenc(_))
    }

    /// This process stops using the runtime that failed.
    pub fn give_up(&self) {
        match self.backend {
            Backend::Qsv(_) => super::qsv::mark_broken(),
            Backend::Nvenc(_) => super::nvenc::mark_broken(),
            _ => {}
        }
    }

    pub fn request_keyframe(&self) {
        match &self.backend {
            Backend::Nvenc(n) => n.enc.request_keyframe(),
            Backend::Qsv(q) => q.enc.request_keyframe(),
            Backend::Mft(m) => m.inner.force_key.store(true, Relaxed),
            Backend::Soft(s) => s.force_key.store(true, Relaxed),
            Backend::PyroWave(p) => p.shared.force_key.store(true, Relaxed),
        }
    }

    pub fn set_pyrowave_tdc(&self, enabled: bool) {
        if let Backend::PyroWave(p) = &self.backend {
            let allow = !std::env::var("UULAN_PYROWAVE_TDC").is_ok_and(|v| v == "0");
            let effective = enabled && allow;
            let prev = p.shared.tdc_enabled.swap(effective, Relaxed);
            if prev != effective {
                p.shared.force_key.store(true, Relaxed);
                super::log(format!("pyrowave: TDC {}", if effective { "enabled" } else { "disabled" }));
            }
        }
    }

    pub fn set_rate(&self, fps: u32, kbps: u32) {
        match &self.backend {
            Backend::Nvenc(n) => n.enc.set_rate(fps, kbps),
            Backend::Qsv(q) => q.enc.set_rate(fps, kbps),
            Backend::Mft(m) => {
                m.inner
                    .frame_dur
                    .store(10_000_000 / fps.max(1) as i64, Relaxed);
                if let Some(c) = &m.inner.codec {
                    unsafe {
                        let _ = c.SetValue(
                            &CODECAPI_AVEncCommonMeanBitRate,
                            &VARIANT::from(kbps.saturating_mul(1000)),
                        );
                    }
                }
            }
            Backend::Soft(s) => {
                s.frame_dur.store(10_000_000 / fps.max(1) as i64, Relaxed);
                if let Some(c) = &s.codec {
                    unsafe {
                        let _ = c.SetValue(
                            &CODECAPI_AVEncCommonMeanBitRate,
                            &VARIANT::from(kbps.saturating_mul(1000)),
                        );
                    }
                }
            }
            Backend::PyroWave(p) => {
                p.shared.fps.store(fps.max(1), Relaxed);
                p.shared.kbps.store(kbps, Relaxed);
            }
        }
    }

    /// True if PyroWave is using the D3D11 → Vulkan zero-copy GPU input ring.
    pub fn pyrowave_zerocopy(&self) -> bool {
        matches!(&self.backend, Backend::PyroWave(p) if p.gpu.is_some())
    }

    /// True if the async PyroWave worker is currently encoding or already has a pending frame.
    pub fn pyrowave_busy(&self) -> bool {
        match &self.backend {
            Backend::PyroWave(p) => {
                let mb = p.shared.mailbox.lock().unwrap();
                mb.busy || mb.pending.is_some()
            }
            _ => false,
        }
    }

    /// Waits for async PyroWave encoding to drain (mainly for deterministic tests/benchmarks).
    #[allow(dead_code)]
    pub fn wait_pyrowave_idle(&self, timeout: Duration) -> bool {
        match &self.backend {
            Backend::PyroWave(p) => p.wait_idle(timeout),
            _ => true,
        }
    }

    /// Blits the newest captured desktop frame straight into a shared D3D11 NV12 texture and
    /// hands it off to the async Vulkan PyroWave encoder thread with zero CPU pixel copies.
    pub fn submit_pyrowave_gpu(
        &self,
        cap: &mut super::capture::Capture,
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    ) -> Result<()> {
        match &self.backend {
            Backend::PyroWave(p) => p.submit_gpu(cap, capture_us, enc_in_us, cap_wait_us),
            _ => bail!("submit_pyrowave_gpu requires PyroWave encoder"),
        }
    }

    /// Encodes an NV12 picture in memory (the software encoder or PyroWave 4:2:0 fallback; see `software`).
    pub fn submit_nv12(
        &self,
        nv12: &[u8],
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    ) -> Result<()> {
        match &self.backend {
            Backend::Soft(s) => unsafe { s.encode(nv12, capture_us, enc_in_us, cap_wait_us) },
            Backend::PyroWave(p) => p.submit_nv12(nv12, capture_us, enc_in_us, cap_wait_us),
            _ => bail!("the hardware encoder takes GPU textures"),
        }
    }

    /// Encodes a planar YCbCr 4:4:4 (`[Y, Cb, Cr]`) picture in memory (PyroWave 4:4:4 CPU/fallback).
    pub fn submit_i444(
        &self,
        i444: &[u8],
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    ) -> Result<()> {
        match &self.backend {
            Backend::PyroWave(p) => p.submit_i444(i444, capture_us, enc_in_us, cap_wait_us),
            _ => bail!("submit_i444 requires PyroWave encoder"),
        }
    }

    pub fn submit(
        &self,
        tex: &ID3D11Texture2D,
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    ) -> Result<()> {
        let inner = match &self.backend {
            Backend::Nvenc(n) => return n.submit(tex, capture_us, enc_in_us, cap_wait_us),
            Backend::Qsv(q) => return q.submit(tex, capture_us, enc_in_us, cap_wait_us),
            Backend::Mft(m) => &m.inner,
            Backend::Soft(_) | Backend::PyroWave(_) => {
                bail!("the software encoder takes NV12 pictures in memory")
            }
        };
        unsafe {
            let buf = MFCreateDXGISurfaceBuffer(&ID3D11Texture2D::IID, tex, 0, BOOL(0))?;
            if let Ok(b2) = buf.cast::<IMF2DBuffer>() {
                if let Ok(n) = b2.GetContiguousLength() {
                    let _ = buf.SetCurrentLength(n);
                }
            }
            let s = MFCreateSample()?;
            s.AddBuffer(&buf)?;
            // Sample time carries the capture time (100 ns units) through the encoder; keep it increasing.
            let mut t = capture_us as i64 * 10;
            let last = inner.last_time.load(Relaxed);
            if t <= last {
                t = last + 1;
            }
            inner.last_time.store(t, Relaxed);
            s.SetSampleTime(t)?;
            s.SetSampleDuration(inner.frame_dur.load(Relaxed))?;
            if inner.force_key.swap(false, Relaxed) {
                if let Some(c) = &inner.codec {
                    let _ = c.SetValue(&CODECAPI_AVEncVideoForceKeyFrame, &VARIANT::from(1u32));
                }
            }
            {
                let mut c = inner.credit.lock().unwrap();
                if *c == 0 {
                    bail!("encoder did not ask for input");
                }
                *c -= 1;
            }
            {
                let mut q = inner.submits.lock().unwrap();
                q.push_back((t, enc_in_us, cap_wait_us));
                if q.len() > 32 {
                    q.pop_front();
                }
            }
            let _g = inner.call.lock().unwrap();
            if debug() {
                super::log(format!("enc submit t={t} at {}", now_us()));
            }
            inner
                .mft
                .ProcessInput(0, &s, 0)
                .context("encoder ProcessInput")
        }
    }
}

impl MftEncoder {
    /// Waits until the event thread has exited (Disconnected) or `d` passes.
    fn wait_events_done(&self, d: Duration) -> bool {
        matches!(
            self.events_done.recv_timeout(d),
            Err(RecvTimeoutError::Disconnected)
        )
    }
}

/// Tears the asynchronous MFT down in the order Media Foundation asks for: drain (the MFT
/// finishes the frames it holds and says METransformDrainComplete), end streaming, shut it down
/// (event queue and hardware session), and release it only after the event thread is gone.
/// Releasing it with work still queued crashes the NVIDIA encoder on its work-queue thread
/// (heap corruption in nvEncMFThevcx.dll), which killed the host when switching displays.
impl Drop for MftEncoder {
    fn drop(&mut self) {
        let t0 = Instant::now();
        let inner = &self.inner;
        inner.draining.store(true, Relaxed);
        inner.cv.notify_all();
        unsafe {
            let drain = {
                let _g = inner.call.lock().unwrap();
                let _ = inner
                    .mft
                    .ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
                inner.mft.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0)
            };
            // The event thread pulls what is left and exits on METransformDrainComplete.
            let drained = drain.is_ok() && self.wait_events_done(Duration::from_millis(500));
            inner.stop.store(true, Relaxed);
            {
                let _g = inner.call.lock().unwrap();
                let _ = inner
                    .mft
                    .ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
            }
            // Shuts the event queue down too: a GetEvent still waiting returns MF_E_SHUTDOWN.
            if let Ok(s) = inner.mft.cast::<IMFShutdown>() {
                let _ = s.Shutdown();
            }
            let exited = drained || self.wait_events_done(Duration::from_secs(2));
            let _ = self.activate.ShutdownObject();
            let ms = t0.elapsed().as_millis();
            if !drained || !exited || ms > 200 {
                super::log(format!(
                    "encoder closed in {ms} ms (drain {}, event thread {})",
                    match drain {
                        Ok(()) if drained => "done".to_string(),
                        Ok(()) => "timed out".to_string(),
                        Err(e) => format!("refused: {e}"),
                    },
                    if exited { "exited" } else { "still running" }
                ));
            }
        }
    }
}

fn event_loop(inner: &Inner, gen: &IMFMediaEventGenerator) {
    loop {
        let ev = match unsafe { gen.GetEvent(MEDIA_EVENT_GENERATOR_GET_EVENT_FLAGS(0)) } {
            Ok(e) => e,
            Err(_) => break,
        };
        if inner.stop.load(Relaxed) {
            break;
        }
        let ty = unsafe { ev.GetType() }.unwrap_or(0);
        if debug() {
            super::log(format!("enc event {ty} at {}", now_us()));
        }
        if ty == METransformNeedInput.0 as u32 {
            if !inner.draining.load(Relaxed) {
                *inner.credit.lock().unwrap() += 1;
                inner.cv.notify_all();
            }
        } else if ty == METransformHaveOutput.0 as u32 {
            if let Err(e) = unsafe { inner.pull() } {
                if !inner.draining.load(Relaxed) {
                    super::log(format!("encoder output: {e:#}"));
                }
            }
        } else if ty == METransformDrainComplete.0 as u32 {
            break;
        }
    }
}

/// An encoded sample's Annex-B bytes (with the parameter sets in front of keyframes), whether it
/// is a keyframe, and its sample time. None when empty.
unsafe fn read_sample(
    mft: &IMFTransform,
    s: &IMFSample,
    hevc: bool,
) -> Result<Option<(Vec<u8>, bool, i64)>> {
    let t = s.GetSampleTime().unwrap_or(0);
    let buf = s.ConvertToContiguousBuffer()?;
    let mut p: *mut u8 = std::ptr::null_mut();
    let mut len = 0u32;
    buf.Lock(&mut p, None, Some(&mut len))?;
    let mut data = std::slice::from_raw_parts(p, len as usize).to_vec();
    let _ = buf.Unlock();
    if data.is_empty() {
        return Ok(None);
    }
    let key = s
        .GetUINT32(&MFSampleExtension_CleanPoint)
        .map(|v| v != 0)
        .unwrap_or(false)
        || nal_types(&data, hevc).any(|n| if hevc { (16..=21).contains(&n) } else { n == 5 });
    if key && !nal_types(&data, hevc).any(|n| if hevc { n == 33 } else { n == 7 }) {
        // The client needs the parameter sets in every keyframe.
        if let Ok(ty) = mft.GetOutputCurrentType(0) {
            if let Ok(n) = ty.GetBlobSize(&MF_MT_MPEG_SEQUENCE_HEADER) {
                let mut hdr = vec![0u8; n as usize];
                if ty
                    .GetBlob(&MF_MT_MPEG_SEQUENCE_HEADER, &mut hdr, None)
                    .is_ok()
                {
                    hdr.extend_from_slice(&data);
                    data = hdr;
                }
            }
        }
    }
    Ok(Some((data, key, t)))
}

impl SoftEncoder {
    unsafe fn encode(
        &self,
        nv12: &[u8],
        capture_us: u64,
        enc_in_us: u64,
        cap_wait_us: u32,
    ) -> Result<()> {
        let buf = MFCreateMemoryBuffer(nv12.len() as u32)?;
        let mut p: *mut u8 = std::ptr::null_mut();
        buf.Lock(&mut p, None, None)?;
        std::ptr::copy_nonoverlapping(nv12.as_ptr(), p, nv12.len());
        let _ = buf.Unlock();
        buf.SetCurrentLength(nv12.len() as u32)?;
        let s = MFCreateSample()?;
        s.AddBuffer(&buf)?;
        // Sample time carries the capture time (100 ns units) through the encoder; keep it increasing.
        let mut t = capture_us as i64 * 10;
        let last = self.last_time.load(Relaxed);
        if t <= last {
            t = last + 1;
        }
        self.last_time.store(t, Relaxed);
        s.SetSampleTime(t)?;
        s.SetSampleDuration(self.frame_dur.load(Relaxed))?;
        if self.force_key.swap(false, Relaxed) {
            if let Some(c) = &self.codec {
                let _ = c.SetValue(&CODECAPI_AVEncVideoForceKeyFrame, &VARIANT::from(1u32));
            }
        }
        match self.mft.ProcessInput(0, &s, 0) {
            Err(e) if e.code() == MF_E_NOTACCEPTING => {
                self.pull_all(enc_in_us, cap_wait_us)?;
                self.mft
                    .ProcessInput(0, &s, 0)
                    .context("encoder ProcessInput")?;
            }
            r => r.context("encoder ProcessInput")?,
        }
        self.pull_all(enc_in_us, cap_wait_us)
    }

    /// Takes every encoded picture the encoder has.
    unsafe fn pull_all(&self, enc_in_us: u64, cap_wait_us: u32) -> Result<()> {
        // One picture in gives one out in low-latency mode; the bound only guards against a
        // misbehaving encoder that never says it needs more input.
        for _ in 0..16 {
            let sample = if self.provides_samples {
                None
            } else {
                let s = MFCreateSample()?;
                s.AddBuffer(&MFCreateMemoryBuffer(self.out_bytes)?)?;
                Some(s)
            };
            let mut out = [MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: 0,
                pSample: ManuallyDrop::new(sample),
                dwStatus: 0,
                pEvents: ManuallyDrop::new(None),
            }];
            let mut status = 0u32;
            let r = self.mft.ProcessOutput(0, &mut out, &mut status);
            let sample = ManuallyDrop::take(&mut out[0].pSample);
            drop(ManuallyDrop::take(&mut out[0].pEvents));
            match r {
                Ok(()) => {}
                Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(()),
                Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                    let t = self.mft.GetOutputAvailableType(0, 0)?;
                    self.mft.SetOutputType(0, &t, 0)?;
                    continue;
                }
                Err(e) => return Err(e).context("ProcessOutput"),
            }
            let Some(s) = sample else { continue };
            let Some((data, key, t)) = read_sample(&self.mft, &s, false)? else {
                continue;
            };
            let enc_done_us = now_us();
            let encode_us = enc_done_us.saturating_sub(enc_in_us);
            self.stats.frames.fetch_add(1, Relaxed);
            if key {
                self.stats.keyframes.fetch_add(1, Relaxed);
            }
            self.stats.encode_us_sum.fetch_add(encode_us, Relaxed);
            let id = self.next_id.fetch_add(1, Relaxed);
            (self.out)(Encoded {
                data,
                key,
                capture_us: (t / 10).max(0) as u64,
                id,
                encode_us: encode_us.min(u32::MAX as u64) as u32,
                enc_done_us,
                cap_wait_us,
            });
        }
        Ok(())
    }
}

impl Drop for SoftEncoder {
    fn drop(&mut self) {
        unsafe {
            let _ = self.mft.ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
            let _ = self.mft.ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
            let _ = self.activate.ShutdownObject();
        }
    }
}

/// NAL unit types in an Annex-B access unit.
fn nal_types(d: &[u8], hevc: bool) -> impl Iterator<Item = u8> + '_ {
    let mut i = 0usize;
    std::iter::from_fn(move || {
        while i + 3 < d.len() {
            if d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1 {
                let b = d[i + 3];
                i += 3;
                return Some(if hevc { (b >> 1) & 0x3F } else { b & 0x1F });
            }
            i += 1;
        }
        None
    })
}

impl Inner {
    unsafe fn pull(&self) -> Result<()> {
        let sample = if self.provides_samples {
            None
        } else {
            let s = MFCreateSample()?;
            s.AddBuffer(&MFCreateMemoryBuffer(self.out_bytes)?)?;
            Some(s)
        };
        let mut out = [MFT_OUTPUT_DATA_BUFFER {
            dwStreamID: 0,
            pSample: ManuallyDrop::new(sample),
            dwStatus: 0,
            pEvents: ManuallyDrop::new(None),
        }];
        let mut status = 0u32;
        let r = {
            let _g = self.call.lock().unwrap();
            self.mft.ProcessOutput(0, &mut out, &mut status)
        };
        let sample = ManuallyDrop::take(&mut out[0].pSample);
        drop(ManuallyDrop::take(&mut out[0].pEvents));
        match r {
            Ok(()) => {}
            Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(()),
            Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                let t = self.mft.GetOutputAvailableType(0, 0)?;
                self.mft.SetOutputType(0, &t, 0)?;
                return Ok(());
            }
            Err(e) => return Err(e).context("ProcessOutput"),
        }
        let Some(s) = sample else { return Ok(()) };
        if self.draining.load(Relaxed) {
            return Ok(()); // the session moved on: no frame ids for what the old encoder held
        }
        let Some((data, key, t)) = read_sample(&self.mft, &s, self.hevc)? else {
            return Ok(());
        };
        let done = now_us();
        let submitted = {
            let mut q = self.submits.lock().unwrap();
            while q.front().is_some_and(|(st, _, _)| *st < t) {
                q.pop_front();
            }
            if q.front().is_some_and(|(st, _, _)| *st == t) {
                q.pop_front().map(|(_, us, cw)| (us, cw))
            } else {
                None
            }
        };
        self.stats.frames.fetch_add(1, Relaxed);
        if key {
            self.stats.keyframes.fetch_add(1, Relaxed);
        }
        let (encode_us, cap_wait_us) = match submitted {
            Some((us, cw)) => {
                let dur = done.saturating_sub(us);
                self.stats.encode_us_sum.fetch_add(dur, Relaxed);
                (dur.min(u32::MAX as u64) as u32, cw)
            }
            None => (0, u32::MAX),
        };
        let id = self.next_id.fetch_add(1, Relaxed);
        (self.out)(Encoded {
            data,
            key,
            capture_us: (t / 10).max(0) as u64,
            id,
            encode_us,
            enc_done_us: done,
            cap_wait_us,
        });
        Ok(())
    }
}

#[cfg(test)]
mod pyrowave_pace_tests {
    use super::*;

    #[test]
    fn frame_pace_adapts_to_actual_fps_and_bounds_bursts() {
        let mut p = FramePace::new(120);
        let t0 = Instant::now();
        // Initial frame uses base interval (~8333 us for 120 fps).
        assert_eq!(p.next_interval_us(t0, 120), 8_333);
        // Sustained 30 fps feed on a 120 fps setting converges toward 2x base (~16.7 ms),
        // giving slower content extra headroom without 500-packet bursts.
        let mut t = t0;
        let mut iv = 0;
        for _ in 0..32 {
            t += Duration::from_micros(33_333);
            iv = p.next_interval_us(t, 120);
        }
        assert!(iv >= 16_000 && iv <= 16_666, "expected ~16.7 ms, got {iv} us");
        // Budget at 100 Mbps and 16.7 ms is ~208 KB (capped safely below decoder capacity).
        let bytes = pyrowave_target_bytes(1920, 1080, false, 100_000, iv);
        assert!(bytes >= 200_000 && bytes <= 215_000, "got {bytes} B");
        // Very long idle pause (2 s) is clamped and smoothed, never blowing up single-frame size.
        t += Duration::from_secs(2);
        let after_idle = p.next_interval_us(t, 120);
        assert!(after_idle <= 16_666, "got {after_idle} us");
        // Fast downward attack when motion resumes at 120 fps: snaps within 15% of base in 3 frames.
        for _ in 0..3 {
            t += Duration::from_micros(8_333);
            iv = p.next_interval_us(t, 120);
        }
        assert!(iv <= 9_600, "expected fast downward tracking to <= 9.6 ms, got {iv} us");
        // High-bitrate 4K frame is no longer artificially capped at 900 KiB.
        let high = pyrowave_target_bytes(3840, 2160, false, 2_000_000, 16_667);
        assert!(high > 3_500_000, "expected unlocked >3.5 MB frame, got {high} B");
        // Extremely low bitrate only respects the 8-byte SequenceHeader floor.
        assert_eq!(pyrowave_target_bytes(1920, 1080, false, 1, 8_333), 8);
        // Extremely huge bitrate does not overflow and stays within codec/UDP physical buffer cap;
        // 4:4:4 has twice the total block count of 4:2:0 so its physical cap is strictly higher.
        let huge_420 = pyrowave_target_bytes(2560, 1440, false, u32::MAX as u64, 16_667);
        let huge_444 = pyrowave_target_bytes(2560, 1440, true, u32::MAX as u64, 16_667);
        assert!(huge_420 > 5_000_000 && huge_420 <= 25_000_000, "got {huge_420} B");
        assert!(huge_444 > huge_420 && huge_444 <= 50_000_000, "got {huge_444} B");
    }
}
