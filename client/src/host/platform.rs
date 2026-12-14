//! The Windows host's adapters for the shared engine (crates/host-core): Desktop Duplication +
//! Media Foundation / NVENC for video, SendInput, the cursor and audio threads, the clipboard
//! window, the privacy overlay and 熄屏 (displays off), virtual displays and keep-awake. No
//! protocol and no policy here: what to do when is written once in host-core.

use super::capture::{Capture, SecureDesktop};
use super::clipboard::{self, Clipboard};
use super::displays::{self, Display};
use super::encoder::{EncStats, Encoded, Encoder, Output};
use super::input::Injector;
use super::{log, reason};
use crate::files::{Browse, ClipFiles};
use crate::net::now_us;
use crate::proto::*;
use anyhow::Result;
use std::any::Any;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use uulan_host_core::stats::StageSampler;
use uulan_host_core::stream::{base_size, effective_kbps_for, window_size};
use uulan_host_core::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_AYUV;

pub struct WinHost {
    pub name: String,
}

impl Host for WinHost {
    fn os(&self) -> u8 {
        OS_WINDOWS
    }

    fn caps(&self) -> u32 {
        legacy_caps(OS_WINDOWS)
    }

    fn name(&self) -> String {
        self.name.clone()
    }

    fn displays(&self) -> Vec<DisplayInfo> {
        displays::infos(&displays::all())
    }

    fn files(&self) -> Option<Arc<dyn Files>> {
        Some(Arc::new(WinFiles))
    }

    fn explain(&self, e: &anyhow::Error, when: &str) -> String {
        reason::for_viewer(e, when)
    }

    fn open(&self, req: &DisplayRequest, link: Arc<SessionLink>) -> Result<Box<dyn HostSession>, Refusal> {
        let want = super::vdisplay::Spec::new(req.screen, req.req, req.fps);
        // Monitors that idle turned off come back on, and stay on while the session runs
        // (power.rs): one in deep standby may have dropped off the desktop, leaving nothing.
        let awake = super::power::Awake::hold();
        super::power::wake_monitors();
        let mut all = displays::all();
        if all.iter().all(|d| d.virt) {
            match super::power::wait_for_monitor(|| displays::all().iter().any(|d| !d.virt)) {
                Some(t) => {
                    log(format!("a monitor came on {} ms after waking", t.as_millis()));
                    all = displays::all();
                }
                None => log("no monitor came on after waking"),
            }
        }
        // No monitor of its own (off and dropped off, or unplugged): a virtual one the size of
        // the viewer's screen (vdisplay.rs).
        let mut virtual_display = None;
        if all.iter().all(|d| d.virt) || super::vdisplay::forced() {
            match super::vdisplay::acquire(want) {
                Ok(h) => {
                    virtual_display = Some(h);
                    all = displays::all();
                }
                Err(e) => log(format!("no monitor, and no virtual one: {e:#}")),
            }
        }
        let chosen = match &virtual_display {
            Some(_) => all.iter().find(|d| d.virt).cloned(),
            None => None,
        }
        .or_else(|| displays::choose(&all, req.display_id));
        let Some(display) = chosen else {
            log("no display to capture");
            return Err(Refusal { status: 3, why: reason::NO_DISPLAY.into() });
        };
        let l = link.clone();
        let inj = Arc::new(Injector::new(display.rect, Box::new(move |app: Option<&str>| l.input_blocked(app))));
        Ok(Box::new(WinSession {
            link,
            all,
            home: display,
            want,
            input: inj,
            video: Mutex::new(None),
            virtual_display: Mutex::new(virtual_display),
            awake: Mutex::new(awake),
        }))
    }
}

struct WinFiles;

impl Files for WinFiles {
    fn save_dir(&self) -> PathBuf {
        super::user_save_dir()
    }
    fn stage_dir(&self) -> PathBuf {
        super::user_stage()
    }
    fn browse(&self) -> Arc<Browse> {
        super::browse()
    }
    fn reveal(&self, p: &Path) {
        super::reveal(p)
    }
    fn as_user(&self) -> Box<dyn Any> {
        Box::new(super::as_user())
    }
}

struct WinSession {
    link: Arc<SessionLink>,
    all: Vec<Display>,
    /// The monitor picked at Hello, streamed again when 熄屏 ends.
    home: Display,
    /// The virtual monitor this viewer wants (its screen).
    want: super::vdisplay::Spec,
    input: Arc<Injector>,
    video: Mutex<Option<Arc<VideoCtl>>>,
    /// The virtual monitor this session streams, let go when it stops.
    virtual_display: Mutex<Option<super::vdisplay::Hold>>,
    /// Keeps the monitors and the PC on, let go when it stops.
    awake: Mutex<Option<super::power::Awake>>,
}

impl HostSession for WinSession {
    fn displays(&self) -> Vec<DisplayInfo> {
        displays::infos(&self.all)
    }

    fn display(&self) -> (u32, String) {
        (self.home.id, self.home.name.clone())
    }

    fn blocks_display_setup(&self, req: &DisplayRequest) -> bool {
        self.virtual_display.lock().unwrap().is_some() && self.want != super::vdisplay::Spec::new(req.screen, req.req, req.fps)
    }

    fn start_video(&self, spec: VideoSpec, out: FrameOut) -> Result<Arc<dyn Video>> {
        let ctl = Arc::new(VideoCtl {
            link: self.link.clone(),
            stop: AtomicBool::new(false),
            keyframe: AtomicBool::new(false),
            pyro_tdc: AtomicBool::new(false),
            fps: AtomicU32::new(30),
            kbps: AtomicU32::new(10_000),
            rate_changed: AtomicBool::new(false),
            resize: Mutex::new(None),
            switch_to: Mutex::new(None),
            info: Mutex::new(VideoInfo::default()),
            enc_stats: Arc::new(EncStats::default()),
            captured: AtomicU64::new(0),
            superseded: AtomicU64::new(0),
            desktop: AtomicU64::new(0),
            enc_queue: Mutex::new(StageSampler::new(256)),
            base: Mutex::new([0; 6]),
        });
        let (tx, rx) = sync_channel(1);
        {
            let (ctl, display) = (ctl.clone(), self.home.clone());
            std::thread::Builder::new()
                .name("host-video".into())
                .spawn(move || video_main(ctl, display, spec, out, tx))?;
        }
        rx.recv().unwrap_or_else(|_| Err(reason::err(reason::VIDEO_THREAD_DIED))).map_err(|e| {
            if e.is::<SecureDesktop>() {
                anyhow::Error::new(NeedsService)
            } else {
                e
            }
        })?;
        *self.video.lock().unwrap() = Some(ctl.clone());
        Ok(Arc::new(WinVideo(ctl)))
    }

    fn input(&self) -> Option<Arc<dyn Input>> {
        Some(Arc::new(WinInput(self.input.clone())))
    }

    fn start_cursor(&self) -> Option<Box<dyn Cursor>> {
        let c = WinCursor { stop: Arc::new(AtomicBool::new(false)), scale: Arc::new(AtomicU32::new(1f32.to_bits())) };
        let (stop, scale, link) = (c.stop.clone(), c.scale.clone(), self.link.clone());
        std::thread::Builder::new()
            .name("host-cursor".into())
            .spawn(move || {
                super::cursor::run(&stop, &scale, |t, p| {
                    link.send(t, &p);
                })
            })
            .ok()?;
        Some(Box::new(c))
    }

    fn start_audio(&self, out: FrameOut) -> Option<Box<dyn Service>> {
        let stop = Arc::new(AtomicBool::new(false));
        let s = stop.clone();
        std::thread::Builder::new()
            .name("host-audio".into())
            .spawn(move || super::audio::run(&s, |pcm, us| out.send_audio(pcm, 2, 48_000, us)))
            .ok()?;
        Some(Box::new(StopFlag(stop)))
    }

    fn start_clipboard(&self, files: bool) -> Option<Arc<dyn uulan_host_core::Clipboard>> {
        let link = self.link.clone();
        Some(Arc::new(WinClipboard(clipboard::start(files, move |c| link.copied(c)))))
    }

    fn privacy(&self) -> Option<Box<dyn Privacy>> {
        Some(Box::new(WinPrivacy {
            overlay: None,
            dark: None,
            home: self.home.clone(),
            want: self.want,
            input: self.input.clone(),
            video: self.video.lock().unwrap().clone(),
        }))
    }

    fn copied_files(&self) -> Result<Vec<PathBuf>, String> {
        super::copied_files()
    }

    fn stop(&self) {
        if let Some(v) = self.video.lock().unwrap().as_ref() {
            v.stop.store(true, Relaxed);
        }
        drop(self.virtual_display.lock().unwrap().take());
        drop(self.awake.lock().unwrap().take());
    }
}

struct WinInput(Arc<Injector>);

impl Input for WinInput {
    fn key(&self, scancode: u16, down: bool, _repeat: bool) {
        self.0.key(scancode, down);
    }
    fn button(&self, b: u8, down: bool, x: u16, y: u16, at_current: bool) {
        self.0.button(b, down, x, y, at_current);
    }
    fn scroll(&self, dx: i16, dy: i16) {
        self.0.scroll(dx, dy);
    }
    fn mouse_move(&self, x: u16, y: u16) {
        self.0.mouse_move(x, y);
    }
    fn mouse_rel(&self, dx: i16, dy: i16) {
        self.0.mouse_rel(dx, dy);
    }
    fn release_all(&self) {
        self.0.release_all();
    }
    fn paste(&self) {
        self.0.paste();
    }
}

struct WinCursor {
    stop: Arc<AtomicBool>,
    scale: Arc<AtomicU32>,
}

impl Cursor for WinCursor {
    fn set_scale(&self, s: f32) {
        self.scale.store(s.to_bits(), Relaxed);
    }
    fn stop(&self) {
        self.stop.store(true, Relaxed);
    }
}

struct StopFlag(Arc<AtomicBool>);

impl Service for StopFlag {
    fn stop(&self) {
        self.0.store(true, Relaxed);
    }
}

struct WinClipboard(Arc<Clipboard>);

impl uulan_host_core::Clipboard for WinClipboard {
    fn apply_text(&self, text: String) {
        self.0.apply(text);
    }
    fn offer_files(&self, clip: ClipFiles, link: LinkSource) {
        self.0.offer_files(clip, crate::win::clipfiles::ClipLink::Dynamic(link));
    }
    fn withdraw_files(&self) {
        self.0.withdraw_files();
    }
    fn begin_image(&self) -> u64 {
        self.0.begin_image()
    }
    fn apply_image(&self, gen: u64, png: Vec<u8>) {
        self.0.apply_image(gen, png);
    }
    fn paste_files(&self, items: Vec<PathBuf>, then: Box<dyn FnOnce() + Send>) {
        self.0.paste_files(items, then);
    }
    fn stop(&self) {
        self.0.stop();
    }
}

/// The privacy overlay (windows Desktop Duplication leaves out) and 熄屏: the monitors' outputs
/// off, the session moved to a virtual monitor (display_off.rs).
struct WinPrivacy {
    overlay: Option<super::privacy::Overlay>,
    dark: Option<super::display_off::Dark>,
    home: Display,
    want: super::vdisplay::Spec,
    input: Arc<Injector>,
    video: Option<Arc<VideoCtl>>,
}

impl WinPrivacy {
    /// The session goes on with monitor `d`: input lands on it, the video thread captures it.
    fn switch_display(&self, d: Display) {
        self.input.set_rect(d.rect);
        if let Some(v) = &self.video {
            *v.switch_to.lock().unwrap() = Some(d);
        }
    }
}

impl Privacy for WinPrivacy {
    fn cover(&mut self, image: Option<Vec<u8>>, on_hotkey: Box<dyn Fn() + Send + Sync>) -> Result<String> {
        if self.overlay.is_none() {
            self.overlay = Some(super::privacy::Overlay::start(super::privacy::Options { image, on_hotkey })?);
        }
        Ok(self.overlay.as_ref().map(|o| o.how()).unwrap_or_default())
    }

    fn uncover(&mut self) {
        self.overlay = None;
    }

    fn set_image(&mut self, image: Option<Vec<u8>>) {
        if let Some(o) = &self.overlay {
            o.set_image(image);
        }
    }

    fn displays_off(&mut self, screen: Option<(u16, u16, u16)>) -> Result<()> {
        let spec = match screen {
            Some(s) => super::vdisplay::Spec::new(Some(s), (0, 0), self.want.hz),
            None => self.want,
        };
        let (d, virt) = super::display_off::Dark::start(spec)?;
        self.dark = Some(d);
        self.switch_display(virt);
        Ok(())
    }

    fn displays_on(&mut self) {
        if let Some(d) = self.dark.take() {
            if let Some(back) = d.end(&self.home) {
                self.switch_display(back);
            }
        }
    }
}

/// One capture -> encode pipeline at a time. Switching displays replaces the session, and the
/// new one's video thread waits here until the old one has closed its encoder and released
/// Desktop Duplication: NVENC crashed when one encoder was torn down while the next was being
/// created, and two duplications of the same monitor can fail.
static PIPELINE_BUSY: Mutex<bool> = Mutex::new(false);
static PIPELINE_FREE: Condvar = Condvar::new();

struct PipelineGate;

impl PipelineGate {
    /// Waits for the previous pipeline (at most `d`; a wedged one must not block every new
    /// session). Returns the gate and how long it waited.
    fn acquire(d: Duration) -> (PipelineGate, Duration) {
        let t0 = Instant::now();
        let busy = PIPELINE_BUSY.lock().unwrap();
        let (mut busy, timeout) = PIPELINE_FREE.wait_timeout_while(busy, d, |b| *b).unwrap();
        if timeout.timed_out() {
            log("previous video pipeline still closing after 3 s; starting anyway");
        }
        *busy = true;
        (PipelineGate, t0.elapsed())
    }
}

impl Drop for PipelineGate {
    fn drop(&mut self) {
        *PIPELINE_BUSY.lock().unwrap() = false;
        PIPELINE_FREE.notify_all();
    }
}

struct Resize {
    size: (u32, u32),
    fps: u32,
    kbps: u32,
    announce: Box<dyn FnOnce(u32, bool) + Send>,
    done: SyncSender<Result<()>>,
}

/// Shared by the engine (WinVideo) and the video thread.
struct VideoCtl {
    link: Arc<SessionLink>,
    stop: AtomicBool,
    keyframe: AtomicBool,
    pyro_tdc: AtomicBool,
    fps: AtomicU32,
    kbps: AtomicU32,
    rate_changed: AtomicBool,
    resize: Mutex<Option<Resize>>,
    /// 熄屏 moved the session to another monitor: the video thread rebuilds its pipeline on it.
    switch_to: Mutex<Option<Display>>,
    info: Mutex<VideoInfo>,
    enc_stats: Arc<EncStats>,
    /// Pictures offered to the encoder at the stream's frame rate: the ones it took, and the
    /// superseded ones. Desktop Duplication isn't paced to that rate (a 144 Hz display gives up
    /// to 144 a second), so the pictures the frame-rate limit skips count as neither.
    captured: AtomicU64,
    /// Pictures that were due but replaced by a newer one while the encoder had no room.
    superseded: AtomicU64,
    /// Times the desktop changed (Desktop Duplication's accumulated frames): whether a low frame
    /// rate is the screen not changing or the pipeline not keeping up.
    desktop: AtomicU64,
    enc_queue: Mutex<StageSampler>,
    /// Counters at the last take_stats: captured, superseded, encoded, keyframes, encode µs, desktop.
    base: Mutex<[u64; 6]>,
}

impl VideoCtl {
    fn stopped(&self) -> bool {
        self.stop.load(Relaxed) || self.link.stopped()
    }
}

struct WinVideo(Arc<VideoCtl>);

impl Video for WinVideo {
    fn info(&self) -> VideoInfo {
        self.0.info.lock().unwrap().clone()
    }

    fn set_rate(&self, fps: u32, kbps: u32) {
        self.0.fps.store(fps.max(1), Relaxed);
        self.0.kbps.store(kbps, Relaxed);
        self.0.rate_changed.store(true, Relaxed);
    }

    fn resize(&self, size: (u32, u32), fps: u32, kbps: u32, announce: Box<dyn FnOnce(u32, bool) + Send>) -> Result<()> {
        let (done, rx) = sync_channel(1);
        *self.0.resize.lock().unwrap() = Some(Resize { size, fps, kbps, announce, done });
        rx.recv_timeout(Duration::from_secs(10)).unwrap_or_else(|_| Err(anyhow::anyhow!("the video thread did not answer")))
    }

    fn request_keyframe(&self) {
        self.0.keyframe.store(true, Relaxed);
    }

    fn set_pyrowave_tdc(&self, enabled: bool) {
        self.0.pyro_tdc.store(enabled, Relaxed);
    }

    fn take_stats(&self) -> VideoStats {
        let c = &self.0;
        let s = &c.enc_stats;
        let now = [
            c.captured.load(Relaxed),
            c.superseded.load(Relaxed),
            s.frames.load(Relaxed),
            s.keyframes.load(Relaxed),
            s.encode_us_sum.load(Relaxed),
            c.desktop.load(Relaxed),
        ];
        let mut base = c.base.lock().unwrap();
        let d: Vec<u64> = now.iter().zip(base.iter()).map(|(a, b)| a.wrapping_sub(*b)).collect();
        *base = now;
        drop(base);
        // The encoder keeps a running sum of its time: an average per tick, no percentile.
        let enc_sum = d[4];
        VideoStats {
            captured: d[0] as u32,
            superseded: d[1] as u32,
            encoded: d[2] as u32,
            keyframes: d[3] as u32,
            dropped: 0,
            desktop: Some(d[5] as u32),
            enc_queue: c.enc_queue.lock().unwrap().take(),
            encode: uulan_host_core::stats::StageSummary::from_sum(d[2], enc_sum, 0),
            capture_delay: Default::default(),
        }
    }

    fn stop(&self) {
        self.0.stop.store(true, Relaxed);
    }
}

/// Constant-frame-rate (CFR) pacing with credit-preserving preemption for fresh desktop updates.
///
/// Even when the desktop is completely static (Desktop Duplication yields no new frames),
/// the host repeats the latest desktop image at the target `fps` so LAN streaming stays locked
/// at maximum FPS and keeps the encode/UDP/decode pipeline warm with minimum latency.
struct FramePacer {
    next_due: Instant,
    last_submit: Option<Instant>,
    consecutive_repeats: u32,
}

impl FramePacer {
    fn new(now: Instant) -> Self {
        Self {
            next_due: now,
            last_submit: None,
            consecutive_repeats: 0,
        }
    }

    /// Earliest instant at which a real (fresh) frame may be submitted.
    fn fresh_due(&self, interval: Duration, now: Instant) -> Instant {
        let slack = (interval / 8).min(Duration::from_millis(1));
        let base_due = self.next_due.checked_sub(slack).unwrap_or(now);
        if self.consecutive_repeats >= 2 {
            now.min(base_due)
        } else if self.consecutive_repeats == 1 {
            let half = self.last_submit.map_or(now, |ls| ls + interval / 2);
            half.min(base_due)
        } else {
            base_due
        }
    }

    /// How long `cap.acquire` should wait before returning to submit a fresh or repeat frame.
    fn acquire_timeout(
        &self,
        now: Instant,
        interval: Duration,
        has_pending: bool,
        can_repeat: bool,
    ) -> Duration {
        let target = if has_pending {
            self.fresh_due(interval, now)
        } else if can_repeat {
            self.next_due
        } else {
            return Duration::from_millis(16);
        };
        target
            .saturating_duration_since(now)
            .min(Duration::from_millis(16))
    }

    fn should_submit_fresh(&self, now: Instant, interval: Duration) -> bool {
        now >= self.fresh_due(interval, now)
    }

    fn should_submit_repeat(&self, now: Instant) -> bool {
        now >= self.next_due
    }

    /// Briefly defers a skipped repeat frame (e.g. under transient encoder/UDP backpressure)
    /// so `video_loop` yields to `acquire` instead of tight-spinning on an expired deadline.
    fn defer_repeat(&mut self, now: Instant, interval: Duration) {
        let step = (interval / 4).clamp(Duration::from_micros(500), Duration::from_millis(2));
        self.next_due = now + step;
    }

    /// Records a frame submission and advances the pacing deadline without cumulative drift
    /// or beat-frequency overshooting.
    fn on_submit(&mut self, submit_start: Instant, interval: Duration, repeat: bool) {
        self.last_submit = Some(submit_start);
        if repeat {
            self.consecutive_repeats = self.consecutive_repeats.saturating_add(1);
        } else {
            self.consecutive_repeats = 0;
        }
        let stepped = self.next_due + interval;
        if stepped <= submit_start {
            self.next_due = submit_start + interval;
        } else {
            self.next_due = stepped;
        }
    }
}

/// The capture, the encoder, the session and stream sizes, and how long each took to open.
type Pipeline = (Capture, Encoder, (u32, u32), (u32, u32), [u128; 2]);

struct Setup<'a> {
    ctl: &'a VideoCtl,
    spec: &'a VideoSpec,
    next_id: Arc<AtomicU32>,
    out: Output,
}

impl Setup<'_> {
    /// Opens capture and an encoder for `display`. `rate`: frame rate and bitrate to use, None
    /// for the session's starting ones.
    fn open(&self, display: &Display, viewport: Option<(u32, u32)>, rate: Option<(u32, u32)>) -> Result<Pipeline> {
        let t0 = Instant::now();
        let mut cap = Capture::new(display)?;
        cap.cursor_in_video = self.spec.cursor_in_video;
        let t1 = Instant::now();
        let mut software = cap.software && !self.spec.pyrowave;
        let mut want_pyrowave_gpu = self.spec.pyrowave_gpu && !cap.software;
        loop {
            let mut base = base_size(cap.native, self.spec.req, self.spec.hevc || self.spec.pyrowave, software);
            let mut size = window_size(cap.native, base, viewport, 0);
            if self.spec.pyrowave {
                size = (size.0.max(2) & !1, size.1.max(2) & !1);
                base = (base.0.max(2) & !1, base.1.max(2) & !1);
            }
            let (fps, kbps) = match rate {
                Some((fps, kbps)) => (fps, effective_kbps_for(kbps, base, size, self.spec.pyrowave)),
                None => (self.spec.rates)(base, size),
            };
            let mut want_444 = (self.spec.pyrowave || self.spec.hevc) && self.spec.chroma_444;
            if want_444 && !self.spec.pyrowave && !cap.can_output(DXGI_FORMAT_AYUV, size) {
                log("4:4:4: the GPU can't convert the desktop to AYUV, streaming 4:2:0");
                want_444 = false;
            }
            let enc = Encoder::new(
                &cap.device,
                cap.vendor,
                size.0,
                size.1,
                fps,
                kbps,
                self.spec.hevc,
                want_444,
                self.spec.pyrowave,
                want_pyrowave_gpu,
                software,
                self.next_id.clone(),
                self.out.clone(),
                self.ctl.enc_stats.clone(),
            )?;
            // No hardware encoder opened and the CPU H.264 encoder took over: at about 1080p.
            if enc.software
                && !enc.pyrowave
                && !software
                && base_size(cap.native, self.spec.req, self.spec.hevc, true) != base
            {
                drop(enc);
                software = true;
                want_pyrowave_gpu = false;
                continue;
            }
            self.ctl.fps.store(fps, Relaxed);
            self.ctl.kbps.store(kbps, Relaxed);
            return Ok((cap, enc, base, size, [(t1 - t0).as_millis(), t1.elapsed().as_millis()]));
        }
    }
}

fn info_of(cap: &Capture, enc: &Encoder, base: (u32, u32), size: (u32, u32)) -> VideoInfo {
    VideoInfo {
        native: cap.native,
        base,
        size,
        hevc: enc.hevc,
        pyrowave: enc.pyrowave,
        pyrowave_gpu: enc.pyrowave_gpu,
        chroma_444: enc.chroma_444,
        encoder: enc.name.clone(),
        adapter: cap.adapter.clone(),
    }
}

fn video_main(ctl: Arc<VideoCtl>, display: Display, spec: VideoSpec, frames: FrameOut, init: SyncSender<Result<()>>) {
    // Declared first, so it is released last: after the encoder and the capture below.
    let (_gate, waited) = PipelineGate::acquire(Duration::from_secs(3));
    let _com = crate::win::ComGuard::init();
    let _mf = match crate::win::MfGuard::startup() {
        Ok(m) => m,
        Err(e) => {
            let _ = init.send(Err(e.context(reason::ForViewer(reason::NO_MEDIA_FEATURES.into()))));
            return;
        }
    };
    if ctl.stopped() {
        let _ = init.send(Err(reason::err(reason::REPLACED_WHILE_STARTING)));
        return;
    }
    uulan_host_core::udp::raise_priority();
    let next_id = Arc::new(AtomicU32::new(1));
    let frames_out = frames.clone();
    let out: Output = Arc::new(move |e: Encoded| {
        frames_out.send_frame_timed(
            e.data,
            e.key,
            e.capture_us,
            e.enc_done_us,
            e.id,
            e.encode_us,
            e.cap_wait_us,
        )
    });
    let setup = Setup { ctl: &ctl, spec: &spec, next_id: next_id.clone(), out };
    let (cap, enc, base, cur, ms) = match setup.open(&display, spec.viewport, None) {
        Ok(x) => x,
        Err(e) => {
            let _ = init.send(Err(e));
            return;
        }
    };
    log(format!(
        "pipeline ready: waited {} ms for the previous one, capture {} ms ({}), encoder {} ms",
        waited.as_millis(),
        ms[0],
        cap.setup,
        ms[1]
    ));
    *ctl.info.lock().unwrap() = info_of(&cap, &enc, base, cur);
    let _ = init.send(Ok(()));
    let mut cap = Some(cap);
    let mut enc = Some(enc);
    let mut cur = cur;
    let mut current = (display.device.clone(), display.virt);
    loop {
        let c = cap.as_mut().unwrap();
        let mut to = match video_loop(&ctl, &frames, c, &mut enc, &mut cur, &setup) {
            Ok(None) => break,
            Ok(Some(d)) => d,
            Err(e) => {
                log(format!("video pipeline stopped: {e:#}"));
                ctl.link.fail(format!("video pipeline: {e:#}"), reason::for_viewer(&e, "推流中途"));
                break;
            }
        };
        // The same monitor (same GDI name, virtual flag and size): capture picks it up again.
        if to.device == current.0 && to.virt == current.1 && (to.width(), to.height()) == c.native {
            continue;
        }
        current = (to.device.clone(), to.virt);
        // 熄屏 moved the session to another monitor: close the old pipeline first, then open one
        // for the new monitor, frame ids going on. Right after a display topology change, Desktop
        // Duplication can briefly return E_ACCESSDENIED while DWM finishes switching modes: retry.
        let prev_444 = enc.as_ref().is_some_and(|e| e.chroma_444);
        enc = None;
        cap = None;
        let rate = Some((ctl.fps.load(Relaxed), ctl.kbps.load(Relaxed)));
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut tries = 0u32;
        let switched = loop {
            tries += 1;
            match setup.open(&to, None, rate) {
                Ok(x) => break Ok(x),
                Err(e) if !ctl.stopped() && Instant::now() < deadline => {
                    if tries == 1 {
                        log(format!("video pipeline for {} waiting for display ({e:#})", to.name));
                    }
                    std::thread::sleep(Duration::from_millis(250));
                    if let Some(newer) = ctl.switch_to.lock().unwrap().take() {
                        to = newer;
                        current = (to.device.clone(), to.virt);
                    }
                }
                Err(e) => break Err(e),
            }
        };
        if ctl.stopped() {
            break;
        }
        match switched {
            Ok((c, e, b, s, _)) => {
                let info = info_of(&c, &e, b, s);
                *ctl.info.lock().unwrap() = info.clone();
                let changed = e.chroma_444 != prev_444;
                cap = Some(c);
                enc = Some(e);
                cur = s;
                log(format!("streaming {} now", to.name));
                ctl.link.video_switched(info, next_id.load(Relaxed), changed);
            }
            Err(e) => {
                log(format!("video pipeline for {} failed: {e:#}", to.name));
                ctl.link.fail(format!("video pipeline: {e:#}"), reason::for_viewer(&e, "切换显示器时"));
                break;
            }
        }
    }
    // A resize waiting for this thread gets its answer now: no pipeline any more.
    drop(ctl.resize.lock().unwrap().take());
    let t = Instant::now();
    drop(enc);
    drop(cap);
    if t.elapsed() > Duration::from_millis(100) {
        log(format!("video pipeline closed in {} ms", t.elapsed().as_millis()));
    }
}

/// Captures and encodes until stopped (None) or until 熄屏 moves the session (the display).
fn video_loop(
    ctl: &VideoCtl,
    frames: &FrameOut,
    cap: &mut Capture,
    enc_slot: &mut Option<Encoder>,
    cur: &mut (u32, u32),
    setup: &Setup,
) -> Result<Option<Display>> {
    let mut pending: Option<u64> = None;
    // The pending picture was due, but the encoder had no room for it.
    let mut pending_blocked = false;
    let mut pacer = FramePacer::new(Instant::now());
    let mut cold_snapshot_tried = false;
    while !ctl.stopped() {
        if let Some(d) = ctl.switch_to.lock().unwrap().take() {
            return Ok(Some(d));
        }
        let (hevc, software, pyrowave, pyrowave_gpu) = enc_slot.as_ref().map_or(
            (false, cap.software, false, false),
            |e| (e.hevc, e.software || cap.software, e.pyrowave, e.pyrowave_gpu),
        );
        // The engine resized the stream: re-create the encoder at the new size, frame ids going on.
        let resize = ctl.resize.lock().unwrap().take();
        if let Some(r) = resize {
            let chroma_444 = enc_slot.as_ref().is_some_and(|e| e.chroma_444);
            *enc_slot = None; // drained and shut down: no more ids from the old size
            let first = setup.next_id.load(Relaxed);
            let target_size = if pyrowave {
                (r.size.0.max(2) & !1, r.size.1.max(2) & !1)
            } else {
                r.size
            };
            let want_444 = chroma_444 && (pyrowave || cap.can_output(DXGI_FORMAT_AYUV, target_size));
            if chroma_444 && !want_444 {
                log("4:4:4: the GPU can't convert the desktop to AYUV at this size, switching to 4:2:0");
            }
            let made = Encoder::new(
                &cap.device,
                cap.vendor,
                target_size.0,
                target_size.1,
                r.fps,
                r.kbps,
                hevc,
                want_444,
                pyrowave,
                pyrowave_gpu,
                software,
                setup.next_id.clone(),
                setup.out.clone(),
                ctl.enc_stats.clone(),
            );
            match made {
                Ok(e) => {
                    // The engine tells the viewer the size and, if it changed, the chroma.
                    (r.announce)(first, e.chroma_444);
                    ctl.fps.store(r.fps.max(1), Relaxed);
                    ctl.kbps.store(r.kbps, Relaxed);
                    ctl.info.lock().unwrap().size = target_size;
                    ctl.info.lock().unwrap().chroma_444 = e.chroma_444;
                    *cur = target_size;
                    *enc_slot = Some(e);
                    let _ = r.done.send(Ok(()));
                    if cap.has_image() {
                        pending = Some(now_us());
                        pending_blocked = false;
                    }
                }
                Err(e) => {
                    let _ = r.done.send(Err(e));
                    return Ok(None);
                }
            }
        }
        let enc = enc_slot.as_ref().unwrap();
        let fps = ctl.fps.load(Relaxed).max(1);
        if ctl.rate_changed.swap(false, Relaxed) {
            enc.set_rate(fps, ctl.kbps.load(Relaxed));
        }
        let pyro_tdc = ctl.pyro_tdc.load(Relaxed);
        if enc.pyrowave {
            enc.set_pyrowave_tdc(pyro_tdc);
        }
        let interval = Duration::from_secs_f64(1.0 / fps as f64);
        // Pure intra PyroWave doesn't benefit from idle repeats; with TDC enabled, send up to 6
        // refinement repeats after desktop updates stop so static text converges to sharp quality,
        // then stay idle to save GPU/LAN power.
        let can_repeat = if enc.pyrowave {
            pyro_tdc && fps > HIDDEN_FPS && cap.has_image() && pacer.consecutive_repeats < 6
        } else {
            fps > HIDDEN_FPS && cap.has_image()
        };
        let timeout = pacer.acquire_timeout(Instant::now(), interval, pending.is_some(), can_repeat);
        let got = cap.acquire(timeout)?;
        ctl.desktop.fetch_add(std::mem::take(&mut cap.updates), Relaxed);
        ctl.link.secure_desktop(cap.secure_desktop);
        if let Some(t) = got {
            // Only a picture the encoder had no room for is superseded. One replaced before it
            // was due is the frame-rate limit thinning a display that refreshes faster than the
            // stream: counting those read as encoder trouble and walked the frame rate down.
            if pending.is_some() && pending_blocked {
                ctl.superseded.fetch_add(1, Relaxed);
                ctl.captured.fetch_add(1, Relaxed);
            }
            pending = Some(t);
            pending_blocked = false;
        } else if !cap.has_image() && !cold_snapshot_tried {
            cold_snapshot_tried = true;
            // GDI reads this thread's desktop: be on the input one (the lock screen, a UAC
            // prompt) so the first picture is what the screen shows.
            super::desktop::follow();
            match cap.snapshot() {
                Ok(Some(t)) => {
                    pending = Some(t);
                    log("capture: cold-start GDI snapshot captured");
                }
                Ok(None) => {}
                Err(e) => log(format!("capture: cold-start GDI snapshot skipped: {e:#}")),
            }
        }
        // The pointer moved over a still desktop: a new picture with it in its new place.
        if pending.is_none() && cap.pointer_moved() {
            pending = Some(now_us());
        }
        if ctl.keyframe.swap(false, Relaxed) {
            enc.request_keyframe();
            // A still screen produces no new frames: re-send the last picture as the keyframe.
            if pending.is_none() && cap.has_image() {
                pending = Some(now_us());
            }
        }
        let now = Instant::now();
        let submit = if let Some(t) = pending {
            if pacer.should_submit_fresh(now, interval) {
                Some((t, false))
            } else {
                None
            }
        } else if can_repeat && pacer.should_submit_repeat(now) {
            // Static desktop CFR keep-hot: keep fixed maximum FPS for minimum latency on LAN,
            // skipping only if the async encoder or UDP pacer already has a full frame queued.
            let max_backlog_us = (interval.as_micros() as u64).max(1_000);
            if enc.pyrowave_busy() || frames.backlog_us() >= max_backlog_us {
                pacer.defer_repeat(now, interval);
                None
            } else {
                Some((now_us(), true))
            }
        } else {
            None
        };
        if let Some((t, is_repeat)) = submit {
            let ready_wait = if is_repeat {
                Duration::ZERO
            } else {
                Duration::from_millis(2)
            };
            if !enc.wait_ready(ready_wait) {
                if is_repeat {
                    pacer.defer_repeat(now, interval);
                } else {
                    pending_blocked = true;
                }
            } else {
                // Anchor the next frame deadline BEFORE conversion/encoding so
                // encode time isn't added on top of the frame interval.
                let submit_start = Instant::now();
                let enc_in_us = now_us();
                let cap_wait_us = if is_repeat {
                    u32::MAX
                } else {
                    enc_in_us.saturating_sub(t).min(u32::MAX as u64 - 1) as u32
                };
                if !is_repeat {
                    ctl.enc_queue.lock().unwrap().record(enc_in_us.saturating_sub(t));
                }
                if enc.pyrowave_zerocopy() && cap.can_copy_bgra(cur.0, cur.1) {
                    enc.submit_pyrowave_gpu(cap, t, enc_in_us, cap_wait_us)?;
                } else {
                    // No GPU video processor or encoder (or PyroWave CPU/fallback feed): read back NV12 on CPU.
                    let converted = if enc.software || enc.pyrowave {
                        None
                    } else {
                        Some(cap.convert(cur.0, cur.1, enc.chroma_444))
                    };
                    let tex = match converted {
                        None => None,
                        Some(Ok(tex)) => Some(tex),
                        // 4:4:4 conversion failed after all: carry on in 4:2:0 (the viewer follows the
                        // SPS of the next keyframe) rather than ending the session.
                        Some(Err(e)) if enc.chroma_444 => {
                            log(format!("4:4:4: conversion failed ({e:#}), switching to 4:2:0"));
                            *enc_slot = None;
                            *enc_slot = Some(Encoder::new(
                                &cap.device,
                                cap.vendor,
                                cur.0,
                                cur.1,
                                fps,
                                ctl.kbps.load(Relaxed),
                                hevc,
                                false,
                                pyrowave,
                                pyrowave_gpu,
                                software,
                                setup.next_id.clone(),
                                setup.out.clone(),
                                ctl.enc_stats.clone(),
                            )?);
                            ctl.info.lock().unwrap().chroma_444 = false;
                            ctl.link.chroma(false);
                            continue;
                        }
                        Some(Err(e)) => return Err(e),
                    };
                    match tex {
                        Some(tex) => {
                            if let Err(e) = enc.submit(&tex, t, enc_in_us, cap_wait_us) {
                                if !enc.is_qsv() {
                                    return Err(e);
                                }
                                // Quick Sync failed mid-stream: the MFT takes over in the same codec
                                // (its first picture is a keyframe), this picture goes again.
                                log(format!("qsv: 编码出错（{e:#}），改用 Media Foundation MFT"));
                                super::qsv::mark_broken();
                                *enc_slot = None;
                                *enc_slot = Some(Encoder::new(
                                    &cap.device,
                                    cap.vendor,
                                    cur.0,
                                    cur.1,
                                    fps,
                                    ctl.kbps.load(Relaxed),
                                    hevc,
                                    false,
                                    pyrowave,
                                    pyrowave_gpu,
                                    software,
                                    setup.next_id.clone(),
                                    setup.out.clone(),
                                    ctl.enc_stats.clone(),
                                )?);
                                continue;
                            }
                        }
                        None if enc.pyrowave && enc.chroma_444 => enc.submit_i444(
                            cap.convert_cpu_i444(cur.0, cur.1)?,
                            t,
                            enc_in_us,
                            cap_wait_us,
                        )?,
                        None => enc.submit_nv12(
                            cap.convert_cpu(cur.0, cur.1)?,
                            t,
                            enc_in_us,
                            cap_wait_us,
                        )?,
                    }
                }
                ctl.captured.fetch_add(1, Relaxed);
                if !is_repeat {
                    pending = None;
                    pending_blocked = false;
                }
                pacer.on_submit(submit_start, interval, is_repeat);
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacer_holds_fixed_fps_on_static_desktop() {
        for fps in [60u32, 120, 240] {
            let interval = Duration::from_secs_f64(1.0 / fps as f64);
            let t0 = Instant::now();
            let mut pacer = FramePacer::new(t0);
            let mut now = t0;
            let end = t0 + Duration::from_secs(2);
            let mut sent = 0u32;
            while now < end {
                let wait = pacer.acquire_timeout(now, interval, false, true);
                now += wait;
                if pacer.should_submit_repeat(now) {
                    sent += 1;
                    pacer.on_submit(now, interval, true);
                    now += Duration::from_micros(300);
                }
            }
            let actual_fps = sent as f64 / 2.0;
            assert!(
                (actual_fps - fps as f64).abs() <= 1.5,
                "static desktop target {fps} fps got {actual_fps:.1} fps"
            );
        }
    }

    #[test]
    fn pacer_preempts_repeat_and_avoids_drift_or_beat_doubling() {
        let interval = Duration::from_secs_f64(1.0 / 120.0);
        let t0 = Instant::now();

        let mut pacer = FramePacer::new(t0);
        pacer.on_submit(t0, interval, true);
        pacer.on_submit(t0 + interval, interval, true);
        let wake = t0 + interval + Duration::from_millis(1);
        assert!(pacer.should_submit_fresh(wake, interval));
        assert_eq!(pacer.acquire_timeout(wake, interval, true, true), Duration::ZERO);

        let mut pacer = FramePacer::new(t0);
        let mut now = t0;
        let mut next_content = t0;
        let content_step = Duration::from_secs_f64(1.0 / 180.0);
        let mut pending = false;
        let mut sent = 0u32;
        while now < t0 + Duration::from_secs(2) {
            let wait = pacer.acquire_timeout(now, interval, pending, true);
            let deadline = now + wait;
            if next_content <= deadline {
                now = next_content;
                next_content += content_step;
                pending = true;
            } else {
                now = deadline;
            }
            if pending && pacer.should_submit_fresh(now, interval) {
                sent += 1;
                pending = false;
                pacer.on_submit(now, interval, false);
            } else if !pending && pacer.should_submit_repeat(now) {
                sent += 1;
                pacer.on_submit(now, interval, true);
            }
        }
        let fps_180 = sent as f64 / 2.0;
        assert!(
            (118.0..=123.0).contains(&fps_180),
            "180 Hz content @ 120 cap drifted to {fps_180:.1} fps"
        );
    }
}
