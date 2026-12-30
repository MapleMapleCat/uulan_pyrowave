//! One viewer's session, written once: Hello/HelloAck, the control messages, the 500 ms control
//! loop (adaptation, window-sized stream, minimized viewer), privacy screen, clipboard and the
//! file connection. The platform only opens capture/encode, injects input and reads/writes its
//! clipboard (platform.rs).

use crate::adapt::far::Train;
use crate::adapt::{Action, Adaptation, AdaptiveController, HostInterval, PaceController};
use crate::hello::{self, Hello, HelloAck, HelloError};
use crate::inject::InputQueue;
use crate::platform::*;
use crate::privacy::PrivacyCtl;
use crate::regions::pace::Motion;
use crate::second_screen::SecondScreen;
use crate::server::{is_public, Server, Status, Through};
use crate::stream::{
    effective_kbps_for, hidden_kbps_for, sharp_pointer_scale, window_size, Geometry, RegionRates,
};
use crate::telemetry::{TelemetryDelta, TelemetryInbox};
use crate::telemetry_log::{self, TelemetryLog};
use serde_json::json;
use crate::udp::{Handlers, Udp};
use crate::{log, reason};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};
use uulan_core::files::{ClipFiles, Dir, EventFn, FileEvent, FileLink, Purpose, Shelf};
use uulan_core::net::{now_us, read_msg, write_msg};
use uulan_core::proto::*;
use uulan_core::second_screen::{Shown, Side};
use uulan_core::secure::{self, FileNonce, Half, Keys};
use uulan_core::wire::{MsgIn, MsgOut};

/// A viewer that went away without closing the connection (it slept, lost the network) would
/// otherwise keep the session, and the displays awake, forever.
const CLIENT_SILENCE_LIMIT_US: u64 = 20_000_000;
const TICK: Duration = Duration::from_millis(500);

/// Where encoded frames and audio go: the session's UDP peer.
#[derive(Clone)]
pub struct FrameOut {
    udp: Arc<Udp>,
    token: u32,
}

impl FrameOut {
    pub fn new(udp: Arc<Udp>, token: u32) -> Self {
        FrameOut { udp, token }
    }

    /// One access unit. `capture_us`/`encode_done_us`: `uulan_core::net::now_us` time (0: unknown).
    pub fn send_frame(&self, data: Vec<u8>, key: bool, capture_us: u64, encode_done_us: u64, frame_id: u32) {
        let flags = if key { VIDEO_F_KEY } else { 0 };
        self.udp.send_frame(data, flags, capture_us, encode_done_us, frame_id, self.token);
    }

    /// A region packet (`regions::RegionCoder::finish`; only once `VideoSpec::regions` is set).
    pub fn send_region(&self, data: Vec<u8>, capture_us: u64, encode_done_us: u64, frame_id: u32) {
        self.udp.send_frame(data, VIDEO_F_REGION, capture_us, encode_done_us, frame_id, self.token);
    }

    /// Like [`send_frame`], additionally carrying host-side `encode_us` and `cap_wait_us` for `HB_F_TIMING`.
    #[allow(clippy::too_many_arguments)]
    pub fn send_frame_timed(
        &self,
        data: Vec<u8>,
        key: bool,
        capture_us: u64,
        encode_done_us: u64,
        frame_id: u32,
        encode_us: u32,
        cap_wait_us: u32,
    ) {
        let flags = if key { VIDEO_F_KEY } else { 0 };
        self.udp.send_frame_timed(
            data,
            flags,
            capture_us,
            encode_done_us,
            frame_id,
            self.token,
            encode_us,
            cap_wait_us,
        );
    }

    /// Interleaved s16 PCM.
    pub fn send_audio(&self, pcm: &[i16], channels: u8, rate: u32, capture_us: u64) {
        self.udp.send_audio(pcm, channels, rate, capture_us, self.token);
    }

    /// How long the video still waiting to be sent takes at the pacing rate.
    pub fn backlog_us(&self) -> u64 {
        self.udp.backlog_us()
    }
}

enum Cmd {
    Viewport(u32, u32),
    Visible(bool),
    Switched(VideoInfo),
    /// The second screen was moved.
    Side(Option<Side>),
    /// How a train of packets arrived.
    Train(Train),
    Stop,
}

/// The session as the platform's adapters reach it: messages to the viewer and events.
pub struct SessionLink {
    token: u32,
    tcp: Arc<Mutex<MsgOut>>,
    /// The viewer behind a tunnel (`Server::tunnel`): its address, and a socket on the way there.
    behind: Option<(SocketAddr, UdpSocket)>,
    hello_sent: AtomicBool,
    stopped: AtomicBool,
    last_keyframe_us: AtomicU64,
    keyframe_gap_us: AtomicU64,
    video: Mutex<Option<Arc<dyn Video>>>,
    cursor_scale: AtomicU32,
    /// The viewer wants the pointer in full detail: the display's width in its pixels (else 0).
    sharp_pointer: AtomicBool,
    pointer_display_w: AtomicU32,
    secure_desktop: AtomicBool,
    /// Why the session failed, and whether the viewer reconnects.
    fail: Mutex<Option<(String, bool)>>,
    ctl: Mutex<Option<Sender<Cmd>>>,
    session: OnceLock<Weak<Session>>,
}

impl SessionLink {
    pub(crate) fn new(tcp: Arc<Mutex<MsgOut>>, token: u32, behind: Option<SocketAddr>) -> Arc<Self> {
        Arc::new(SessionLink {
            token,
            tcp,
            behind: behind.and_then(|to| {
                let any: IpAddr = if to.is_ipv4() { Ipv4Addr::UNSPECIFIED.into() } else { Ipv6Addr::UNSPECIFIED.into() };
                let s = UdpSocket::bind((any, 0)).ok()?;
                s.connect(to).ok()?;
                Some((to, s))
            }),
            hello_sent: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
            last_keyframe_us: AtomicU64::new(0),
            keyframe_gap_us: AtomicU64::new(0),
            video: Mutex::new(None),
            cursor_scale: AtomicU32::new(1f32.to_bits()),
            sharp_pointer: AtomicBool::new(false),
            pointer_display_w: AtomicU32::new(0),
            secure_desktop: AtomicBool::new(false),
            fail: Mutex::new(None),
            ctl: Mutex::new(None),
            session: OnceLock::new(),
        })
    }

    pub fn token(&self) -> u32 {
        self.token
    }

    /// The session has ended: adapters stop their threads.
    pub fn stopped(&self) -> bool {
        self.stopped.load(Relaxed)
    }

    /// A message to the viewer on the control connection.
    pub fn send(&self, ty: u8, payload: &[u8]) -> bool {
        let display_w = self.pointer_display_w.load(Relaxed);
        let mut s = self.tcp.lock().unwrap();
        if ty == T_CURSOR_SHAPE && display_w != 0 {
            return s.send(ty, &[payload, &display_w.to_le_bytes()].concat()).is_ok();
        }
        s.send(ty, payload).is_ok()
    }

    /// The pointer's pixels per display pixel: the stream's, or more for a viewer that asked.
    pub fn cursor_scale(&self) -> f32 {
        f32::from_bits(self.cursor_scale.load(Relaxed))
    }

    fn set_cursor_scale(&self, g: &Geometry) -> f32 {
        let sharp = self.sharp_pointer.load(Relaxed);
        let s = if sharp { sharp_pointer_scale(g.native.0) } else { g.cursor_scale() };
        self.pointer_display_w.store(if sharp { (g.native.0 as f32 * s).round() as u32 } else { 0 }, Relaxed);
        self.cursor_scale.store(s.to_bits(), Relaxed);
        s
    }

    /// A keyframe for the viewer; at most one forced keyframe per 400 ms (they are large, and
    /// on a lossy link back-to-back ones pile up and make the loss worse); fewer over a full link.
    pub fn request_keyframe(&self) {
        let now = now_us();
        let last = self.last_keyframe_us.load(Relaxed);
        if last != 0 && now.saturating_sub(last) < self.keyframe_gap_us.load(Relaxed).max(400_000) {
            return;
        }
        self.last_keyframe_us.store(now, Relaxed);
        let v = self.video.lock().unwrap().clone();
        if let Some(v) = v {
            v.request_keyframe();
        }
    }

    /// Propagate viewer-advertised PyroWave TDC support (`U_HELLO_F_PYROWAVE_TDC`) to the encoder.
    pub fn set_pyrowave_tdc(&self, enabled: bool) {
        let v = self.video.lock().unwrap().clone();
        if let Some(v) = v {
            v.set_pyrowave_tdc(enabled);
        }
    }

    /// The lock screen or an elevation prompt is up (or gone): the viewer says it can't be seen.
    pub fn secure_desktop(&self, on: bool) {
        if !self.hello_sent.load(Relaxed) || self.secure_desktop.swap(on, Relaxed) == on {
            return;
        }
        self.send(T_SECURE_DESKTOP, &[on as u8]);
        log(if on { "lock screen / elevation prompt up: the viewer can't see it" } else { "back on the desktop" });
    }

    /// Injected input goes nowhere: `app` (an elevated window) has the focus. None: it works again.
    pub fn input_blocked(&self, app: Option<&str>) {
        let mut b = vec![app.is_some() as u8];
        b.extend_from_slice(app.unwrap_or("").as_bytes());
        self.send(T_INPUT_BLOCKED, &b);
    }

    /// Ends the session from a worker thread: the viewer is told why (worth a reconnect), then
    /// the control thread sees the connection close.
    pub fn fail(&self, why: String, for_viewer: String) {
        self.fail_with(why, for_viewer, true);
    }

    /// `fail`; `retry`: whether the viewer should offer to reconnect (not when the person at the
    /// host stopped the sharing on purpose).
    pub fn fail_with(&self, why: String, for_viewer: String, retry: bool) {
        *self.fail.lock().unwrap() = Some((why, retry));
        if self.hello_sent.load(Relaxed) {
            let mut b = vec![if retry { HOST_ERROR_RETRY } else { 0 }];
            b.extend_from_slice(for_viewer.as_bytes());
            self.send(T_HOST_ERROR, &b);
        }
        self.tcp.lock().unwrap().shutdown(Shutdown::Both);
    }

    /// The platform moved the stream to another display (熄屏, or back) with `first_id` the
    /// first frame of it. Call before that frame is sent.
    pub fn video_switched(&self, info: VideoInfo, first_id: u32, chroma_changed: bool) {
        self.announce_size(info.size, first_id);
        if chroma_changed {
            self.send(T_CHROMA, &[info.chroma_444 as u8]);
        }
        log(format!("streaming another display now, {}x{}", info.size.0, info.size.1));
        if let Some(tx) = self.ctl.lock().unwrap().as_ref() {
            let _ = tx.send(Cmd::Switched(info));
        }
        self.last_keyframe_us.store(0, Relaxed);
        self.request_keyframe();
    }

    /// The displays may have changed (the capture was cut off, or is back): the engine looks at them
    /// (`HostSession::look`) now rather than within a second.
    pub fn displays_changed(&self) {
        if let Some(p) = self.session.get().and_then(Weak::upgrade).as_ref().and_then(|s| s.privacy.get()) {
            p.look_now();
        }
    }

    /// The encoder fell back to 4:2:0 (or got 4:4:4) mid-stream.
    pub fn chroma(&self, on: bool) {
        self.send(T_CHROMA, &[on as u8]);
    }

    /// The viewer's address.
    pub fn peer(&self) -> Option<SocketAddr> {
        match &self.behind {
            Some((viewer, _)) => Some(*viewer),
            None => self.tcp.lock().unwrap().peer_addr().ok(),
        }
    }

    /// A socket connected to the viewer, for the platform to look at its interface.
    #[cfg(unix)]
    pub fn raw_fd(&self) -> i32 {
        use std::os::fd::AsRawFd;
        match &self.behind {
            Some((_, s)) => s.as_raw_fd(),
            None => self.tcp.lock().unwrap().sock().as_raw_fd(),
        }
    }

    /// The session's file connection, waiting up to `timeout` for the viewer to open it.
    pub fn file_link(&self, timeout: Duration) -> Option<FileLink> {
        self.session.get().and_then(Weak::upgrade)?.wait_file_link(timeout)
    }

    /// A message the viewer shows as a toast (over the file connection; dropped without one).
    pub fn notice(&self, text: &str) {
        if let Some(l) = self.file_link(Duration::ZERO) {
            l.notice(text);
        }
    }

    /// Something was copied on the host.
    pub fn copied(&self, c: Copied) {
        let Some(s) = self.session.get().and_then(Weak::upgrade) else { return };
        s.copied(c);
    }

    fn announce_size(&self, size: (u32, u32), first_id: u32) {
        let mut w = Writer::with_capacity(8);
        w.u16(size.0 as u16).u16(size.1 as u16).u32(first_id);
        self.send(T_STREAM_SIZE, &w.0);
    }
}

pub struct Session {
    pub link: Arc<SessionLink>,
    pub(crate) ip: Ipv4Addr,
    /// Its viewer comes over the internet, at the time.
    outside: Arc<AtomicBool>,
    /// An encrypted session's.
    keys: Option<Keys>,
    /// The file connections it has had (each FILE_HELLO is good for one).
    file_hellos: Mutex<Vec<FileNonce>>,
    host: Arc<dyn Host>,
    server: Weak<Server>,
    udp: Arc<Udp>,
    platform: OnceLock<Arc<dyn HostSession>>,
    req: DisplayRequest,
    second_screen: OnceLock<Arc<SecondScreen>>,
    files: Mutex<Option<FileLink>>,
    files_cv: Condvar,
    /// Files copied here, for the viewer to paste.
    shelf: Arc<Shelf>,
    file_clip_bidir: AtomicBool,
    input: Mutex<Option<Arc<Watched>>>,
    clipboard: Mutex<Option<Arc<dyn Clipboard>>>,
    cursor: Mutex<Option<Box<dyn Cursor>>>,
    audio: Mutex<Option<Box<dyn Service>>>,
    privacy: OnceLock<Arc<PrivacyCtl>>,
    inbox: Mutex<TelemetryInbox>,
    pub(crate) started: AtomicBool,
    pub(crate) stopped: AtomicBool,
    stage: Mutex<Stage>,
    /// It has let go of the displays: the next session can have them.
    pub(crate) over: Arc<Over>,
}

/// Who lets go of what the platform opened for a session.
enum Stage {
    /// `Host::open` is still at it.
    Opening,
    /// Stopped meanwhile (true: its viewer is coming back): `run` does once that is done.
    Overtaken(bool),
    /// `Session::stop` does.
    Open,
}

/// Something others wait for, but not forever.
#[derive(Default)]
pub(crate) struct Over(Mutex<OverState>, Condvar);

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum OverState {
    #[default]
    NotYet,
    Yes,
    /// Nobody waits for it any more.
    GivenUp,
}

impl Over {
    pub fn set(&self) {
        let mut s = self.0.lock().unwrap();
        if *s == OverState::NotYet {
            *s = OverState::Yes;
        }
        self.1.notify_all();
    }

    /// False: it took too long.
    pub fn wait(&self, timeout: Duration) -> bool {
        let mut s = self.1.wait_timeout_while(self.0.lock().unwrap(), timeout, |s| *s == OverState::NotYet).unwrap().0;
        if *s == OverState::NotYet {
            *s = OverState::GivenUp;
        }
        *s == OverState::Yes
    }

    pub fn given_up(&self) -> bool {
        *self.0.lock().unwrap() == OverState::GivenUp
    }
}

/// Runs its function once both parties are done, on the thread of the second.
struct AfterBoth(Mutex<(u8, Option<Box<dyn FnOnce() + Send>>)>);

impl AfterBoth {
    fn new(f: impl FnOnce() + Send + 'static) -> Self {
        AfterBoth(Mutex::new((2, Some(Box::new(f)))))
    }

    fn done(&self) {
        let f = {
            let mut g = self.0.lock().unwrap();
            g.0 = g.0.saturating_sub(1);
            if g.0 == 0 {
                g.1.take()
            } else {
                None
            }
        };
        if let Some(f) = f {
            f();
        }
    }
}

impl Session {
    pub fn token(&self) -> u32 {
        self.link.token
    }

    /// Another session takes over: a second screen's display stays only for the same device.
    pub(crate) fn makes_way_for(&self, next: &Session) {
        let id = |s: &Session| s.req.second_screen.as_ref().map(|d| d.id.clone());
        if id(self) != id(next) {
            self.end_second_screen();
        }
    }

    /// The person ended it, here or there: its display goes with the session.
    pub(crate) fn end_second_screen(&self) {
        if let Some(s) = self.second_screen.get() {
            s.leave();
        }
    }

    /// Off this thread: the displays take a moment to settle.
    pub(crate) fn move_second_screen(self: &Arc<Self>, side: Side) {
        let Some(screen) = self.second_screen.get().cloned() else { return };
        let me = self.clone();
        let _ = std::thread::Builder::new().name("host-screen-move".into()).spawn(move || {
            let now = screen.move_to(side);
            if me.stopped.load(Relaxed) {
                return;
            }
            me.link.send(T_SECOND_SCREEN, &[now.map_or(0, Side::code)]);
            if let Some(tx) = me.link.ctl.lock().unwrap().as_ref() {
                let _ = tx.send(Cmd::Side(now));
            }
        });
    }
    fn wait_file_link(&self, timeout: Duration) -> Option<FileLink> {
        let deadline = Instant::now() + timeout;
        let mut g = self.files.lock().unwrap();
        loop {
            if self.stopped.load(Relaxed) {
                return None;
            }
            if let Some(l) = g.as_ref().filter(|l| !l.is_closed()) {
                return Some(l.clone());
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return None;
            }
            g = self.files_cv.wait_timeout(g, rem).unwrap().0;
        }
    }

    fn link_source(self: &Arc<Self>) -> LinkSource {
        let weak = Arc::downgrade(self);
        Arc::new(move |t| weak.upgrade().and_then(|s| s.wait_file_link(t)))
    }

    /// `Host::open` is done, and `stop` lets go of what it opened from now on. Some: the session was
    /// stopped meanwhile (true: its viewer is coming back), so the caller does.
    fn opened(&self) -> Option<bool> {
        let mut stage = self.stage.lock().unwrap();
        if let Stage::Overtaken(keep) = *stage {
            return Some(keep);
        }
        *stage = Stage::Open;
        None
    }

    /// The displays come back on if they were dark (熄屏) and the cover comes down, or (`keep`) the
    /// server gets both for the next session; then `then`.
    fn end_privacy(&self, wait: bool, keep: bool, then: impl FnOnce() + Send + 'static) {
        let Some(p) = self.privacy.get() else { return then() };
        let (server, over) = (self.server.upgrade(), self.over.clone());
        p.end(
            wait,
            keep,
            Box::new(move |left| {
                if let (Some(left), Some(server)) = (left, server) {
                    server.hold(left, &over);
                }
                then();
            }),
        );
    }

    /// `keep`: the viewer is coming back (or connected again already): its privacy screen stays.
    pub fn stop(&self, why: &str, bye: u8, keep: bool) {
        if self.stopped.swap(true, Relaxed) {
            return;
        }
        self.link.stopped.store(true, Relaxed);
        if let Some(s) = self.second_screen.get() {
            s.end();
        }
        if let Some(tx) = self.link.ctl.lock().unwrap().take() {
            let _ = tx.send(Cmd::Stop);
        }
        self.files_cv.notify_all();
        self.shelf.clear();
        self.udp.end_session(self.link.token);
        let input = self.input.lock().unwrap().take();
        if let Some(i) = input {
            i.input.end();
        }
        let open = {
            let mut stage = self.stage.lock().unwrap();
            let open = matches!(*stage, Stage::Open);
            if !open {
                *stage = Stage::Overtaken(keep);
            }
            open
        };
        // If the cover is still going up on its thread and this thread may not wait for it (a Mac's
        // main thread: the cover needs it), it comes down there after; the platform's session,
        // which it needs till then, goes last either way.
        let let_go = self.platform.get().filter(|_| open).cloned().map(|platform| {
            let (may_wait, over) = (platform.may_wait_here(), self.over.clone());
            let let_go = Arc::new(AfterBoth::new(move || {
                platform.stop();
                over.set();
            }));
            let privacy_down = let_go.clone();
            self.end_privacy(may_wait, keep, move || privacy_down.done());
            let_go
        });
        if let Some(f) = self.files.lock().unwrap().take() {
            f.close();
        }
        if let Some(c) = self.clipboard.lock().unwrap().take() {
            c.stop();
        }
        if let Some(c) = self.cursor.lock().unwrap().take() {
            c.stop();
        }
        if let Some(a) = self.audio.lock().unwrap().take() {
            a.stop();
        }
        if let Some(v) = self.link.video.lock().unwrap().take() {
            v.stop();
        }
        if let Some(l) = let_go {
            l.done();
        }
        let started = self.started.load(Relaxed);
        if bye != 0 && started {
            self.link.send(T_BYE, &[bye]);
        }
        self.link.tcp.lock().unwrap().shutdown(Shutdown::Both);
        if started {
            log(format!("session ended ({why})"));
            if let Some(t) = self.server.upgrade().and_then(|s| s.tlog.clone()) {
                t.event("session_end", json!({ "reason": why }));
                t.flush();
            }
        }
        // Over now, not when the reader sees the connection close: on Windows a shutdown doesn't
        // wake a blocked recv, so that waits for the viewer to close its end.
        if let Some(s) = self.server.upgrade() {
            s.finished(self);
        }
    }

    /// `stop` ran while the session was starting: stop what was started after it.
    fn stop_late(&self) {
        if let Some(c) = self.clipboard.lock().unwrap().take() {
            c.stop();
        }
        if let Some(c) = self.cursor.lock().unwrap().take() {
            c.stop();
        }
        if let Some(a) = self.audio.lock().unwrap().take() {
            a.stop();
        }
        if let Some(v) = self.link.video.lock().unwrap().take() {
            v.stop();
        }
        if let Some(tx) = self.link.ctl.lock().unwrap().take() {
            let _ = tx.send(Cmd::Stop);
        }
    }

    fn copied(&self, c: Copied) {
        let send = |b: &[u8]| self.link.send(T_CLIPBOARD, b);
        match c {
            Copied::Text(text) => {
                // The files copied before are not on the clipboard any more: not fetched from now on.
                self.shelf.clear();
                let mut w = Writer::with_capacity(text.len() + 1);
                w.u8(CLIP_TEXT).bytes(text.as_bytes());
                send(&w.0);
            }
            Copied::Files(paths) => {
                let clip = {
                    // Counted as the user who copied them (the files are sent that way too).
                    let _user = self.host.files().map(|f| f.as_user());
                    self.shelf.offer(paths)
                };
                log(format!("copied here: {} ({:?} files, {:?} bytes), clip {}", clip.label(), clip.files, clip.total, clip.id));
                send(&clip.encode());
            }
            Copied::Image(png) => match self.shelf.offer_image(&png) {
                Some(clip) => {
                    log(format!("copied here: a picture ({} bytes), clip {}", png.len(), clip.id));
                    send(&clip.encode());
                }
                None => {
                    send(&ClipFiles::empty().encode());
                }
            },
            Copied::ClearFiles => {
                self.shelf.clear();
                send(&ClipFiles::empty().encode());
            }
        }
    }

    fn dispatch(self: &Arc<Self>, ty: u8, body: &[u8]) {
        let mut r = Reader::new(body);
        let input = || self.input.lock().unwrap().clone();
        let cmd = |c: Cmd| {
            if let Some(tx) = self.link.ctl.lock().unwrap().as_ref() {
                let _ = tx.send(c);
            }
        };
        match ty {
            T_KEY => {
                if let (Some(sc), Some(f), Some(i)) = (r.u16(), r.u8(), input()) {
                    i.key(sc, f & 1 != 0, f & 2 != 0);
                }
            }
            T_MOUSE_BUTTON => {
                if let (Some(b), Some(f), Some(x), Some(y), Some(i)) = (r.u8(), r.u8(), r.u16(), r.u16(), input()) {
                    i.button(b, f & 1 != 0, x, y, f & 2 != 0);
                }
            }
            T_SCROLL => {
                if let (Some(dx), Some(dy), Some(i)) = (r.u16(), r.u16(), input()) {
                    // Viewers before the flag: a wheel sends whole notches (120), a trackpad or a
                    // finger drag anything in between.
                    let kind = match r.u8() {
                        Some(f) => ScrollKind::from_flags(f),
                        None if dx as i16 % 120 != 0 || dy as i16 % 120 != 0 => ScrollKind::Fingers,
                        None => ScrollKind::Wheel,
                    };
                    i.scroll(dx as i16, dy as i16, kind);
                }
            }
            T_RELEASE_ALL => {
                if let Some(i) = input() {
                    i.release_all();
                }
            }
            T_REQUEST_KEYFRAME => self.link.request_keyframe(),
            T_SMALL_PACKETS => {
                let on = r.u8() == Some(1);
                log(format!("viewer asked for {} video packets", if on { "small" } else { "full-size" }));
                self.udp.set_small_packets(self.link.token, on);
                self.link.request_keyframe();
            }
            T_VIEWPORT => {
                if let (Some(w), Some(h)) = (r.u16(), r.u16()) {
                    cmd(Cmd::Viewport(w as u32, h as u32));
                }
            }
            T_VISIBILITY => {
                if let Some(v) = r.u8() {
                    cmd(Cmd::Visible(v != 0));
                }
            }
            T_FILE_PULL => {
                // Off this thread: the clipboard may be busy for a moment, and the viewer asks as
                // soon as its file connection is answered, which can be just before it is in place.
                let weak = Arc::downgrade(self);
                let _ = std::thread::Builder::new().name("host-file-pull".into()).spawn(move || {
                    let Some(s) = weak.upgrade() else { return };
                    let Some(link) = s.wait_file_link(Duration::from_secs(5)) else {
                        return log("file pull without a file connection");
                    };
                    let copied = match s.platform.get() {
                        Some(p) => p.copied_files(),
                        None => Err(String::new()),
                    };
                    match copied {
                        Ok(paths) => {
                            log(format!("sending {} copied item(s) to the viewer", paths.len()));
                            link.send(paths);
                        }
                        Err(why) => link.notice(&why),
                    }
                });
            }
            T_SECOND_SCREEN => match r.u8() {
                Some(0) if self.second_screen.get().is_some() => {
                    self.end_second_screen();
                    self.stop("ended at the second screen", 0, false);
                }
                Some(c) => {
                    if let Some(side) = Side::from_code(c) {
                        self.move_second_screen(side);
                    }
                }
                None => {}
            },
            T_PRIVACY => {
                let mode = r.u8().unwrap_or(PRIVACY_MODE_OFF);
                let screen = match (r.u16(), r.u16(), r.u16()) {
                    (Some(w), Some(h), Some(s)) if w > 0 && h > 0 => Some((w, h, s)),
                    // 超级屏 the size of the viewer's own screen.
                    (Some(_), Some(_), Some(_)) => Some(OWN_SCREEN),
                    _ => None,
                };
                if let Some(p) = self.privacy.get() {
                    p.request(mode, screen);
                }
            }
            T_PRIVACY_IMAGE => {
                if let Some(p) = self.privacy.get() {
                    p.image_chunk(&mut r);
                }
            }
            T_CLIPBOARD => {
                let Some(cb) = self.clipboard.lock().unwrap().clone() else { return };
                let bidir = self.file_clip_bidir.load(Relaxed);
                match r.u8() {
                    Some(CLIP_TEXT) => {
                        if let Ok(text) = String::from_utf8(r.rest().to_vec()) {
                            cb.apply_text(text);
                        }
                    }
                    Some(CLIP_FILES) if bidir => {
                        if let Some(clip) = ClipFiles::decode(r.rest()) {
                            if clip.tops.is_empty() {
                                cb.withdraw_files();
                            } else {
                                cb.offer_files(clip, self.link_source());
                            }
                        }
                    }
                    Some(f @ CLIP_IMAGE) if bidir => {
                        let Some(clip) = ClipFiles::decode_msg(&[&[f][..], r.rest()].concat()) else { return };
                        let gen = cb.begin_image();
                        let source = self.link_source();
                        let _ = std::thread::Builder::new().name("host-clip-image".into()).spawn(move || {
                            let png = source(Duration::from_secs(5))
                                .ok_or_else(|| "no file connection".to_string())
                                .and_then(|link| link.fetch_clip(clip.id).recv().unwrap_or_else(|_| Err("connection closed".into())))
                                .and_then(|paths| {
                                    let p = paths.first().ok_or("nothing came")?;
                                    let b = std::fs::read(p).map_err(|e| e.to_string());
                                    let _ = std::fs::remove_file(p);
                                    b
                                });
                            match png {
                                Ok(png) => cb.apply_image(gen, png),
                                Err(e) => log(format!("picture copied on the viewer: {e}")),
                            }
                        });
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

/// A connection while the host takes none: read the viewer's first message, then say why.
pub(crate) fn refuse_off(mut stream: TcpStream, why: &str) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    if let Ok((T_HELLO | T_SECURE, _)) = read_msg(&mut stream) {
        let _ = write_msg(&mut stream, T_HELLO_ACK, &hello::refusal(3, why));
    }
}

fn codec_name(info: &VideoInfo) -> String {
    if info.pyrowave {
        format!(
            "{}{}",
            if info.pyrowave_gpu { "PyroWave (GPU)" } else { "PyroWave (CPU)" },
            if info.chroma_444 { " 4:4:4" } else { "" }
        )
    } else {
        uulan_core::net::stream_name(info.hevc, info.chroma_444, info.regions)
    }
}

/// For telemetry: "HEVC_444_REGIONS".
fn codec_id(info: &VideoInfo) -> String {
    if info.pyrowave {
        return if info.pyrowave_gpu { "PYROWAVE_GPU" } else { "PYROWAVE_CPU" }.into();
    }
    codec_name(info).to_uppercase().replace(['.', ':'], "").replace(' ', "_")
}

fn random_token() -> u32 {
    u32::from_le_bytes(uulan_core::secure::random()).max(1)
}

/// One control connection, from its first message to its end. `waiting`: until it is known whose it is.
pub(crate) fn run(server: Arc<Server>, stream: TcpStream, waiting: crate::server::Waiting) {
    let Ok(peer) = stream.peer_addr() else { return };
    let IpAddr::V4(ip) = peer.ip() else { return };
    let _ = stream.set_nodelay(true);
    let behind = server.behind(peer);
    let through = behind.as_ref().map(|b| b.how);
    let door = through == Some(Through::Door);
    // Whom it is for: in the log and to the person at the host.
    let viewer = match &behind {
        Some(v) => format!("{}（{}）", v.at.ip(), if door { "外网直连" } else { "网页" }),
        None => ip.to_string(),
    };
    log(format!("TCP connection from {peer}{}", behind.as_ref().map(|v| format!(", {} at {}", if door { "through the door, a viewer" } else { "a web page" }, v.at)).unwrap_or_default()));
    let Ok(rd) = stream.try_clone() else { return };
    let mut rd = MsgIn::new(rd, None);
    let _ = rd.sock().set_read_timeout(Some(Duration::from_secs(10)));
    let Ok((ty, mut body)) = rd.recv() else { return };
    if ty == FILE_HELLO {
        let _ = rd.sock().set_read_timeout(None);
        return files_connect(&server, stream, ip, &body);
    }
    if ty != T_HELLO && ty != T_SECURE {
        return;
    }
    let host = server.host.clone();
    let who = host.who();
    let out = Arc::new(Mutex::new(MsgOut::new(stream, None)));
    let refuse = |status: u8, why: &str| {
        let _ = out.lock().unwrap().send(T_HELLO_ACK, &hello::refusal(status, why));
    };
    let at = behind.as_ref().map(|v| v.at);
    let from = at.unwrap_or(peer).ip();
    let public = door || is_public(from);
    let outside = behind.map_or_else(|| Arc::new(AtomicBool::new(public || server.opts.outside)), |v| v.outside);
    if ty == T_HELLO && public && through != Some(Through::Web) {
        log("not encrypted, from the open internet: rejected");
        return refuse(2, &reason::not_encrypted(who));
    }
    // (The person was told on turning the door on, and asked for a better one. Said before it is
    // tried: nobody out there gets to guess it.)
    if door && !server.password_is_good() {
        log(format!("the password is too easy for 外网直连: {viewer} turned away"));
        return refuse(1, &reason::easy_password(who));
    }
    if let Err(wait) = server.guesses.lock().unwrap().begin(from, public, Instant::now()) {
        log(format!("too many wrong passwords from {viewer}: {} s to wait", wait.as_secs()));
        return refuse(1, &reason::too_many_guesses(who, wait));
    }
    let mut keys = None;
    // The first round trip to the viewer (0: not known).
    let mut first_rtt = 0;
    if ty == T_SECURE {
        let half = Half::new(&server.password(), true);
        let mine = half.message().to_vec();
        let Some(k) = half.finish(&body) else {
            return refuse(2, &reason::bad_hello(who));
        };
        if out.lock().unwrap().send(T_SECURE, &mine).is_err() {
            return;
        }
        let asked = Instant::now();
        let (seal, open) = k.control(secure::Side::Host);
        rd.open_with(open);
        body = match rd.recv() {
            Ok((T_HELLO, b)) => b,
            // It has the other password.
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                log(format!("wrong password from {viewer}"));
                return refuse(1, "");
            }
            _ => return,
        };
        // (A lost packet can make it long too; the viewer's reports then say so.)
        first_rtt = asked.elapsed().as_micros() as u64;
        out.lock().unwrap().seal_with(seal);
        keys = Some(k);
    }
    let _ = rd.sock().set_read_timeout(None);
    let hello = match Hello::parse(&body) {
        Ok(h) => h,
        Err(HelloError::Version(v)) => {
            log(format!("client protocol v{v}, host v{VERSION}: rejected"));
            return refuse(2, &reason::version_mismatch(who, v));
        }
        Err(HelloError::Malformed) => {
            log("malformed Hello: rejected");
            return refuse(3, &reason::bad_hello(who));
        }
    };
    if keys.is_none() && !server.password_matches(&hello.password) {
        log(format!("wrong password from {viewer}"));
        return refuse(1, "");
    }
    server.guesses.lock().unwrap().right(from, public);
    drop(waiting);
    // A viewer whose network died must not hold the send lock (and so the disconnect) for long.
    let _ = rd.sock().set_write_timeout(Some(Duration::from_secs(2)));
    let fps = hello.fps.clamp(10, server.opts.max_fps);
    let kbps = if hello.pyrowave {
        hello.kbps.max(1)
    } else {
        hello.kbps.clamp(2_000, server.opts.max_kbps)
    };
    let device = hello.second_screen.clone();
    if device.is_some() && host.caps() & CAP_SECOND_SCREEN == 0 {
        return refuse(3, &reason::no_second_screen(who));
    }
    let req = DisplayRequest { display_id: hello.display_id, req: hello.req, fps, screen: hello.screen, second_screen: device.clone() };

    let mut granted = hello::grant(hello.flags, host.files().is_some());
    let telemetry = granted & F_TELEMETRY != 0;
    let cursor_in_video = granted & F_CURSOR_IN_VIDEO != 0;
    let token = random_token();
    let link = SessionLink::new(out.clone(), token, at);
    let session = Arc::new(Session {
        link: link.clone(),
        ip,
        outside: outside.clone(),
        keys: keys.clone(),
        file_hellos: Mutex::default(),
        host: host.clone(),
        server: Arc::downgrade(&server),
        udp: server.udp.clone(),
        platform: OnceLock::new(),
        req: req.clone(),
        second_screen: OnceLock::new(),
        files: Mutex::new(None),
        files_cv: Condvar::new(),
        shelf: Arc::new(Shelf::default()),
        file_clip_bidir: AtomicBool::new(granted & F_FILE_CLIP_BIDIR != 0),
        input: Mutex::new(None),
        clipboard: Mutex::new(None),
        cursor: Mutex::new(None),
        audio: Mutex::new(None),
        privacy: OnceLock::new(),
        inbox: Mutex::new(TelemetryInbox::default()),
        started: AtomicBool::new(false),
        stopped: AtomicBool::new(false),
        stage: Mutex::new(Stage::Opening),
        over: Arc::default(),
    });
    let _ = link.session.set(Arc::downgrade(&session));
    // The old session ends first: this one may need the displays it has (dark, or a virtual one).
    let (kept, on) = server.take_over(&session, hello.resume_privacy()).map_or((None, None), |l| (Some(l.kept), Some(l.on)));

    let end = |session: &Arc<Session>, why: &str, keep: bool| {
        session.stop(why, 0, keep);
        server.finished(session);
    };
    let platform: Arc<dyn HostSession> = match host.open(&req, link.clone(), kept) {
        Ok(p) => Arc::from(p),
        Err(r) => {
            log(format!("failed to start: {}", r.why));
            session.over.set();
            refuse(r.status, &r.why);
            return end(&session, "start failed", false);
        }
    };
    // (A second screen has no business with the real displays.)
    let privacy = platform.privacy().filter(|_| device.is_none());
    let _ = session.privacy.set(PrivacyCtl::new(privacy, on, &link));
    let _ = session.platform.set(platform.clone());
    if let Some(keep) = session.opened() {
        session.end_privacy(true, keep, || {});
        platform.stop();
        session.over.set();
        return refuse(3, &reason::replaced(who));
    }
    // In its place before the capture starts on it.
    let second_screen = device.map(|d| {
        let s = Arc::new(SecondScreen::new(d, platform.clone(), server.opts.second_screens.clone()));
        let side = s.arrange();
        let _ = session.second_screen.set(s.clone());
        (s, side)
    });
    let motion = Arc::new(Motion::default());
    let input = platform.input().map(|i| Arc::new(Watched { input: InputQueue::new(i), motion: motion.clone() }));
    *session.input.lock().unwrap() = input.clone();
    {
        let (i1, i2) = (input.clone(), input.clone());
        let (l, l_caps, l2, s) = (
            Arc::downgrade(&link),
            Arc::downgrade(&link),
            Arc::downgrade(&link),
            Arc::downgrade(&session),
        );
        server.udp.begin_session(
            token,
            ip,
            telemetry,
            hello.pyrowave,
            keys.as_ref().map(|k| k.packets(secure::Side::Host)),
            Handlers {
                mouse_move: Box::new(move |x, y| {
                    if let Some(i) = &i1 {
                        i.mouse_move(x, y)
                    }
                }),
                mouse_rel: Box::new(move |dx, dy| {
                    if let Some(i) = &i2 {
                        i.mouse_rel(dx, dy)
                    }
                }),
                ready: Box::new(move || {
                    if let Some(l) = l.upgrade() {
                        l.request_keyframe()
                    }
                }),
                on_caps: Box::new(move |flags| {
                    if let Some(l) = l_caps.upgrade() {
                        l.set_pyrowave_tdc((flags & U_HELLO_F_PYROWAVE_TDC) != 0);
                    }
                }),
                telemetry: Box::new(move |t| {
                    if let Some(s) = s.upgrade() {
                        s.inbox.lock().unwrap().push(t, now_us());
                    }
                }),
                train: Box::new(move |t| {
                    if let Some(ctl) = l2.upgrade().and_then(|l| l.ctl.lock().unwrap().clone()) {
                        let _ = ctl.send(Cmd::Train(t));
                    }
                }),
            },
        );
    }

    let req_fps = hello.fps;
    let hello_pyrowave = hello.pyrowave;
    let stream = if hello_pyrowave { 0 } else { hello.grant_stream(host.caps()) };
    // (It has the viewer's part of the password exchange in it, a few ms on a phone.)
    let far_rtt = Some(first_rtt).filter(|rtt| outside.load(Relaxed) || *rtt > FAR_RTT_US + 5_000);
    let controller = move |base: (u32, u32), now: u64| {
        let mut c = if hello_pyrowave {
            AdaptiveController::new_pyrowave(base.0, base.1, req_fps, fps, kbps, now)
        } else {
            AdaptiveController::new(base.0, base.1, req_fps, fps, kbps, now)
        };
        if far_rtt.is_some() {
            c.go_far(crate::adapt::far::START_KBPS);
        }
        c
    };
    let spec = VideoSpec {
        req: hello.req,
        regions: stream,
        viewport: hello.viewport,
        hevc: hello.hevc,
        hevc_optional: hello.hevc_optional,
        h264_regions: hello.h264_regions(),
        pyrowave: hello.pyrowave,
        pyrowave_gpu: hello.pyrowave_gpu,
        // Region updates pack it into 4:2:0 pictures; PyroWave handles 4:4:4 natively; plain video needs HEVC.
        chroma_444: hello.flags & F_CHROMA_444 != 0
            && (hello.hevc || hello.pyrowave || stream & uulan_core::regions::CAP_444 != 0),
        cursor_in_video,
        audio: granted & F_AUDIO != 0,
        rates: Box::new(move |base, size| {
            let c = controller(base, 0);
            (c.fps(), effective_kbps_for(c.kbps(), base, size, hello_pyrowave))
        }),
        motion,
    };
    let video = match platform.start_video(spec, FrameOut::new(server.udp.clone(), token)) {
        Ok(v) => v,
        Err(e) => {
            log(format!("failed to start: {e:#}"));
            if e.downcast_ref::<NeedsService>().is_some() || e.chain().any(|c| c.is::<NeedsService>()) {
                refuse(4, "");
            } else {
                refuse(3, &host.explain(&e, "开始推流时"));
            }
            return end(&session, "start failed", false);
        }
    };
    if session.stopped.load(Relaxed) {
        video.stop();
        refuse(3, &reason::replaced(who));
        return end(&session, "replaced while starting", false);
    }
    *link.video.lock().unwrap() = Some(video.clone());
    let info = video.info();
    if info.chroma_444 {
        granted |= F_CHROMA_444;
    }
    let mut ctrl = controller(info.base, now_us());
    ctrl.codec(info.hevc);
    let env_pace_mbps = std::env::var("UULAN_PACE_MBPS")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok());
    let pace = if let Some(p) = env_pace_mbps.filter(|&p| p > 0) {
        PaceController::new_with_start(p, p)
    } else if info.pyrowave && server.opts.pace_max_mbps >= crate::adapt::pace::MAX_MBPS {
        PaceController::new_with_start(
            crate::adapt::pace::PYROWAVE_START_MBPS,
            crate::adapt::pace::PYROWAVE_MAX_MBPS,
        )
    } else {
        PaceController::new(server.opts.pace_max_mbps)
    };
    let unpaced = env_pace_mbps == Some(0);
    let mut adapt = Adaptation::new(ctrl, pace, telemetry);
    adapt.first_rtt(first_rtt);
    if let Some(rtt) = far_rtt {
        adapt.go_far(rtt, now_us());
        server.udp.set_far(rtt.max(1), 0.01, 0.0, false, crate::adapt::far::START_KBPS);
        log(format!("the viewer is {}: {} ms", if outside.load(Relaxed) { "on the internet" } else { "far away" }, rtt / 1000));
    }
    if door {
        // (The viewer asks for them too, but the first frame shouldn't be lost over it.)
        server.udp.set_small_packets(token, true);
    }
    server.udp.set_fec(hello.stream.unwrap_or(0) & CAP_FEC != 0);
    server.udp.set_opus(hello.stream.unwrap_or(0) & CAP_OPUS != 0);
    if unpaced && adapt.far().is_none() {
        server.udp.set_pace_mbps(0);
    } else {
        server.udp.set_pace_mbps(adapt.pace_mbps() as u64);
    }
    let ctrl = &adapt.ctrl;
    let (display_id, display_name) = platform.display();
    let ack = HelloAck {
        token,
        udp_port: server.udp.port,
        size: info.size,
        fps: ctrl.fps(),
        kbps: ctrl.kbps(),
        hevc: info.hevc,
        pyrowave: info.pyrowave,
        pyrowave_gpu: info.pyrowave_gpu,
        granted,
        display_id,
        // A second screen has the one display that is it.
        displays: platform.displays().into_iter().filter(|d| second_screen.is_none() || d.id == display_id).collect(),
        name: host.name(),
        os: host.os(),
        caps: host.caps(),
        stream: hello.stream.map(|_| if info.regions { stream } else { 0 }),
        device_id: uulan_core::device::id().to_string(),
        far: uulan_core::discovery::overlay_address().into_iter().collect(),
        door: server.doorway.at(),
    };
    let geometry = Geometry::new(info.native, info.base, info.size, hello.viewport);
    link.sharp_pointer.store(hello.stream.unwrap_or(0) & uulan_core::regions::CAP_SHARP_POINTER != 0, Relaxed);
    let pointer_scale = link.set_cursor_scale(&geometry);
    link.send(T_HELLO_ACK, &ack.encode());
    if telemetry {
        link.send(T_STREAM_TARGETS, &hello::stream_targets(REASON_INIT, ctrl.fps(), ctrl.kbps(), ctrl.revision()));
    }
    if let Some((_, side)) = &second_screen {
        link.send(T_SECOND_SCREEN, &[side.map_or(0, Side::code)]);
    }
    link.hello_sent.store(true, Relaxed);
    session.started.store(true, Relaxed);
    let status = Status {
        peer: viewer.clone(),
        size: info.size,
        fps: ctrl.fps(),
        kbps: ctrl.kbps(),
        hevc: info.hevc,
        display: display_name.clone(),
        audio: granted & F_AUDIO != 0,
        second_screen: second_screen
            .as_ref()
            .map(|(s, side)| Shown { name: s.device.name.clone(), side: *side, width: info.size.0, height: info.size.1 }),
    };
    log(format!(
        "{} started for {viewer}{}: {display_name} {}x{}@{} {} kbps (cap {fps} fps, {kbps} kbps) {} via {} on {} audio={} clipboard={} file_clip={} bidir={} cursor_in_video={cursor_in_video} telemetry={telemetry}",
        if second_screen.is_some() { "second screen" } else { "session" },
        if keys.is_some() { " (encrypted)" } else { "" },
        info.size.0,
        info.size.1,
        ctrl.fps(),
        ctrl.kbps(),
        codec_name(&info),
        info.encoder,
        info.adapter,
        granted & F_AUDIO != 0,
        granted & F_CLIPBOARD != 0,
        granted & F_FILE_CLIP != 0,
        granted & F_FILE_CLIP_BIDIR != 0,
    ));
    server.status(Some(status.clone()));
    if let Some(t) = &server.tlog {
        t.event(
            "session_start",
            json!({
                "peer": viewer,
                "display": display_name,
                "width": info.size.0,
                "height": info.size.1,
                "codec": codec_id(&info),
                "chroma_444": info.chroma_444,
                "negotiated_fps": fps,
                "negotiated_kbps": kbps,
                "target_fps": ctrl.fps(),
                "target_kbps": ctrl.kbps(),
                "telemetry_enabled": telemetry,
                "host_os": host.os(),
            }),
        );
    }

    // Messages the adapters send (pointer shapes, clipboard) only after HelloAck is on the wire.
    if let Some(p) = session.privacy.get() {
        p.begin(Some(platform.clone()));
    }
    if !cursor_in_video {
        if let Some(c) = platform.start_cursor() {
            c.set_scale(pointer_scale);
            *session.cursor.lock().unwrap() = Some(c);
        }
    }
    if granted & F_AUDIO != 0 {
        *session.audio.lock().unwrap() = platform.start_audio(FrameOut::new(server.udp.clone(), token));
    }
    if granted & F_CLIPBOARD != 0 {
        *session.clipboard.lock().unwrap() = platform.start_clipboard(granted & F_FILE_CLIP != 0);
    }
    let (tx, rx) = channel();
    *link.ctl.lock().unwrap() = Some(tx);
    {
        let control = Control {
            session: session.clone(),
            video,
            regions: RegionRates::new(adapt.ctrl.fps()),
            adapt,
            geometry,
            pyrowave: info.pyrowave,
            unpaced,
            hidden: false,
            resize_due: false,
            telemetry,
            status,
            ticks: 0,
            five: FiveSec::default(),
            tlog: server.tlog.clone(),
        };
        let _ = std::thread::Builder::new().name("host-control".into()).spawn(move || control.run(rx));
    }
    // Stopped while starting (replaced): don't leave the adapters running.
    if session.stopped.load(Relaxed) {
        session.stop_late();
    }

    let (why, keep) = loop {
        match rd.recv() {
            Ok((T_BYE, body)) if body.first() == Some(&BYE_COMING_BACK) => break ("the viewer is connecting again".into(), true),
            Ok((ty, body)) => session.dispatch(ty, &body),
            Err(e) => break link.fail.lock().unwrap().take().unwrap_or_else(|| ("connection closed".into(), network_gone(&e))),
        }
    };
    end(&session, &why, keep);
}

/// The network broke (the viewer tries to come back), rather than that the viewer closed the
/// connection: a reset is that as well, with something still on the way to it.
fn network_gone(e: &std::io::Error) -> bool {
    use std::io::ErrorKind::*;
    matches!(e.kind(), TimedOut | HostUnreachable | NetworkUnreachable | NetworkDown | ConnectionAborted)
}

/// The 5 s log line's sums.
#[derive(Default)]
struct FiveSec {
    /// Screen changes, when the platform counts them.
    desktop: Option<u64>,
    cap: u64,
    enc: u64,
    enc_sum_us: u64,
    enc_max_us: u64,
    dropped: u64,
    keys: u64,
    bytes: u64,
    retx: u64,
    errors: u64,
    c2t_sum_us: u64,
    c2t_n: u64,
    e2e_p95: u32,
    dec_p95: u32,
    pres_p95: u32,
    client: bool,
}

/// The session's control loop: owns the adaptation and the stream geometry.
struct Control {
    session: Arc<Session>,
    video: Arc<dyn Video>,
    adapt: Adaptation,
    regions: RegionRates,
    geometry: Geometry,
    pyrowave: bool,
    unpaced: bool,
    hidden: bool,
    resize_due: bool,
    telemetry: bool,
    status: Status,
    ticks: u64,
    five: FiveSec,
    tlog: Option<Arc<TelemetryLog>>,
}

impl Control {
    fn run(mut self, rx: Receiver<Cmd>) {
        self.probe();
        let mut next = Instant::now() + TICK;
        loop {
            match rx.recv_timeout(next.saturating_duration_since(Instant::now())) {
                Ok(Cmd::Stop) | Err(RecvTimeoutError::Disconnected) => return,
                Ok(Cmd::Viewport(w, h)) => {
                    self.geometry.viewport = Some((w, h));
                    self.resize_due = true;
                    self.try_resize("window");
                }
                Ok(Cmd::Visible(v)) => self.set_hidden(!v),
                Ok(Cmd::Switched(info)) => {
                    // The size the stream has now, not the one it opened at: a resize this thread
                    // asked for before it heard of the switch (sized for the old display) may
                    // have been done on the new one since.
                    let size = self.video.info().size;
                    self.geometry = Geometry::new(info.native, info.base, size, self.geometry.viewport);
                    self.adapt.full_resolution();
                    self.cursor_scale();
                    self.resize_due = true;
                    if self.status.size != size {
                        self.status.size = size;
                        self.publish();
                    }
                }
                Ok(Cmd::Side(side)) => {
                    if let Some(s) = &mut self.status.second_screen {
                        s.side = side;
                        self.publish();
                    }
                }
                Ok(Cmd::Train(t)) => self.on_train(&t),
                Err(RecvTimeoutError::Timeout) => {
                    self.tick();
                    self.probe();
                    next += TICK;
                    if next < Instant::now() {
                        next = Instant::now() + TICK;
                    }
                }
            }
            if self.session.stopped.load(Relaxed) {
                return;
            }
        }
    }

    /// Sends a train of packets when it is time for one. (Nobody looks at a minimized viewer.)
    fn probe(&mut self) {
        let udp = &self.session.udp;
        if self.telemetry && !self.hidden && udp.sends_repair() {
            if let Some((id, kbps)) = self.adapt.probe(now_us()) {
                udp.send_train(id, kbps);
            }
        }
    }

    fn on_train(&mut self, t: &Train) {
        let before = self.adapt.ctrl.net_cap_kbps();
        let mut reason = None;
        for act in self.adapt.on_train(t, self.regions.active(), now_us()) {
            match act {
                Action::Pace { new, .. } => self.session.udp.set_pace_mbps(new as u64),
                Action::Rate(c) => {
                    self.regions.changed(&c);
                    reason = Some(c.reason);
                    if c.net_cap_kbps.abs_diff(before) * 10 > before {
                        log(format!("the link carries more or less than thought: {before} -> {} kbps", c.net_cap_kbps));
                    }
                    if let Some(t) = &self.tlog {
                        t.event("rate_change", telemetry_log::rate_change(&c));
                    }
                }
                Action::Congest { .. } => {}
            }
        }
        self.retarget(reason);
        self.probe();
    }

    fn link(&self) -> &SessionLink {
        &self.session.link
    }

    /// The frame rate and bitrate aimed for, at the session's full size.
    fn targets(&self) -> (u32, u32) {
        let c = &self.adapt.ctrl;
        self.regions.now(c.fps(), c.kbps(), c.net_cap_kbps(), c.most_fps())
    }

    /// What the encoder gets: for the stream's size, and for a minimized viewer.
    fn rate_now(&self) -> (u32, u32) {
        let (fps, kbps) = self.targets();
        // (A picture made smaller because a far link is slow gets all of what that carries.)
        let base = match self.geometry.congest {
            level if level > 0 && self.adapt.far().is_some() => window_size(self.geometry.base, None, level),
            _ => self.geometry.base,
        };
        let kbps = effective_kbps_for(kbps, base, self.geometry.cur, self.pyrowave);
        if self.hidden {
            (HIDDEN_FPS, hidden_kbps_for(kbps, fps, self.pyrowave))
        } else {
            (fps, kbps)
        }
    }

    /// Puts changed targets into effect and tells the viewer.
    fn retarget(&mut self, reason: Option<u8>) {
        let (fps, kbps) = self.targets();
        if (fps, kbps) == (self.status.fps, self.status.kbps) {
            return;
        }
        if reason.is_none() {
            log(format!("{} now: {fps} fps / {kbps} kbps", if fps > self.adapt.ctrl.fps() { "region updates" } else { "whole pictures" }));
        }
        if !self.hidden {
            let (fps, kbps) = self.rate_now();
            self.video.set_rate(fps, kbps);
        }
        if self.telemetry {
            let reason = reason.unwrap_or(if fps < self.status.fps { REASON_ENCODE } else { REASON_PROBE });
            self.session.link.send(T_STREAM_TARGETS, &hello::stream_targets(reason, fps, kbps, self.adapt.ctrl.revision()));
        }
        self.status.fps = fps;
        self.status.kbps = kbps;
        self.publish();
    }

    /// Minimized viewer: nobody is looking, so a low frame rate.
    fn set_hidden(&mut self, h: bool) {
        if h == self.hidden {
            return;
        }
        self.hidden = h;
        let (fps, kbps) = self.rate_now();
        self.video.set_rate(fps, kbps);
        log(format!("viewer {}: {fps} fps / {kbps} kbps", if h { "minimized" } else { "restored" }));
    }

    fn cursor_scale(&self) {
        let s = self.link().set_cursor_scale(&self.geometry);
        if let Some(c) = self.session.cursor.lock().unwrap().as_ref() {
            c.set_scale(s);
        }
    }

    fn try_resize(&mut self, why: &str) {
        if !self.resize_due {
            return;
        }
        let now = now_us();
        let size = match self.geometry.wanted(now) {
            Ok(Some(s)) => s,
            Ok(None) => {
                self.resize_due = false;
                return;
            }
            Err(()) => return, // too soon: the next tick tries again
        };
        self.resize_due = false;
        let old = self.geometry.cur;
        self.geometry.cur = size;
        let (fps, kbps) = self.rate_now();
        let link = Arc::downgrade(&self.session.link);
        let was_444 = self.video.info().chroma_444;
        let announce = Box::new(move |first: u32, c444: bool| {
            if let Some(l) = link.upgrade() {
                l.announce_size(size, first);
                // The encoder can't do 4:4:4 at every size: the stream is 4:2:0 from here on.
                if c444 != was_444 {
                    log(format!("4:4:4 {} at {}x{}", if c444 { "back" } else { "not available" }, size.0, size.1));
                    l.chroma(c444);
                }
            }
        });
        match self.video.resize(size, fps, kbps, announce) {
            Ok(()) => {
                self.geometry.resized(size, now_us());
                self.cursor_scale();
                log(format!(
                    "stream {}x{} -> {}x{} ({why}; window {:?}, congestion step {})",
                    old.0, old.1, size.0, size.1, self.geometry.viewport, self.geometry.congest
                ));
                if size != old {
                    self.status.size = size;
                    self.publish();
                }
                if let Some(t) = &self.tlog {
                    let (vw, vh) = self.geometry.viewport.unwrap_or((0, 0));
                    t.event(
                        "stream_resize",
                        json!({ "reason": why, "width": size.0, "height": size.1, "viewport_w": vw, "viewport_h": vh, "congest_level": self.geometry.congest }),
                    );
                }
            }
            Err(e) => {
                self.geometry.cur = old;
                log(format!("resize to {}x{} failed: {e:#}", size.0, size.1));
                let host = self.session.host.clone();
                self.link().fail(format!("encoder restart failed: {e:#}"), host.explain(&e, "推流中途"));
            }
        }
    }

    /// One 500 ms interval for the telemetry log: the host's stages and, if the viewer reported,
    /// its latest report and the counters since the last interval.
    fn interval_json(&self, v: &VideoStats, u: &crate::udp::IntervalStats, deltas: &[TelemetryDelta]) -> serde_json::Value {
        let (fps, kbps) = self.targets();
        let mut o = json!({
            "target_fps": fps,
            "target_kbps": kbps,
            "width": self.geometry.cur.0,
            "height": self.geometry.cur.1,
            "hidden": self.hidden,
            "congest_level": self.geometry.congest,
            "host": {
                "cap_fps": v.captured as f64 * 2.0,
                "cap_delay_avg_us": v.capture_delay.avg_us,
                "cap_delay_p95_us": v.capture_delay.p95_us,
                "enc_fps": v.encoded as f64 * 2.0,
                "enc_queue_avg_us": v.enc_queue.avg_us,
                "enc_queue_p95_us": v.enc_queue.p95_us,
                "encode_avg_us": v.encode.avg_us,
                "encode_p95_us": v.encode.p95_us,
                "enc_superseded": v.superseded,
                "enc_dropped": v.dropped,
                "keyframes": v.keyframes,
                "send_queue_avg_us": u.send_queue.avg_us,
                "send_queue_p95_us": u.send_queue.p95_us,
                "tx_pace_avg_us": u.tx_pace.avg_us,
                "tx_pace_p95_us": u.tx_pace.p95_us,
                "cap_to_tx_avg_us": u.cap_to_tx.avg_us,
                "cap_to_tx_p95_us": u.cap_to_tx.p95_us,
                "send_kbps": u.bytes as f64 * 8.0 * 2.0 / 1000.0,
                "retransmits": u.retransmits,
                "send_errors": u.send_errors,
                "pace_mbps": self.session.udp.pace_mbps(),
            },
        });
        if let Some(last) = deltas.last() {
            let r = &last.raw;
            let sum = |f: fn(&TelemetryDelta) -> u32| deltas.iter().map(f).fold(0u32, u32::wrapping_add);
            let (expected, missing) = (sum(|d| d.pkts_expected), sum(|d| d.pkts_missing_orig));
            let clock_valid = r.flags & TELEM_F_CLOCK_VALID != 0;
            o["client"] = json!({
                "seq": r.seq,
                "last_frame_id": r.last_frame_id,
                "interval_ms": r.interval_ms,
                "clock_valid": clock_valid,
                "vsync": r.flags & TELEM_F_VSYNC != 0,
                "tearing": r.flags & TELEM_F_TEARING != 0,
                "rtt_min_us": r.rtt_min_us,
                "rtt_p95_us": r.rtt_p95_us,
                "cap_to_rx_avg_us": r.cap_to_rx_avg_us,
                "cap_to_rx_p95_us": r.cap_to_rx_p95_us,
                "net_transit_est_avg_us": if clock_valid && r.cap_to_rx_avg_us > 0 {
                    (r.cap_to_rx_avg_us as i64 - u.cap_to_tx.avg_us as i64).max(0)
                } else {
                    0
                },
                "reasm_avg_us": r.reasm_avg_us,
                "reasm_p95_us": r.reasm_p95_us,
                "queue_avg_us": r.queue_avg_us,
                "queue_p95_us": r.queue_p95_us,
                "decode_avg_us": r.decode_avg_us,
                "decode_p95_us": r.decode_p95_us,
                "present_avg_us": r.present_avg_us,
                "present_p95_us": r.present_p95_us,
                "e2e_avg_us": r.e2e_avg_us,
                "e2e_p95_us": r.e2e_p95_us,
                "d_frames_rx": sum(|d| d.frames_rx),
                "d_frames_rendered": sum(|d| d.frames_rendered),
                "d_drops_net": sum(|d| d.drops_net),
                "d_drops_decode": sum(|d| d.drops_decode),
                "d_nacks_sent": sum(|d| d.nacks_sent),
                "d_keyframe_reqs": sum(|d| d.keyframe_reqs),
                "d_pkts_expected": expected,
                "d_pkts_missing_orig": missing,
                "d_pkts_expected_big": sum(|d| d.pkts_expected_big),
                "d_pkts_missing_big": sum(|d| d.pkts_missing_big),
                "loss_pct": if expected > 0 { missing as f64 * 100.0 / expected as f64 } else { 0.0 },
                "mft_queued_max": deltas.iter().map(|d| d.raw.mft_queued_max).max().unwrap_or(0),
                "decode_queue_max": deltas.iter().map(|d| d.raw.decode_queue_max).max().unwrap_or(0),
            });
        }
        o
    }

    fn publish(&self) {
        if let Some(s) = self.session.server.upgrade() {
            if s.is_current(&self.session) {
                s.status(Some(self.status.clone()));
            }
        }
    }

    fn tick(&mut self) {
        let s = self.session.clone();
        let token = s.link.token;
        if let Some(silent) = s.udp.client_silence_us(token).filter(|t| *t > CLIENT_SILENCE_LIMIT_US) {
            let secs = silent / 1_000_000;
            s.link.fail(format!("nothing from the client for {secs} s"), reason::client_silent(s.host.who(), secs));
            return;
        }
        let v = self.video.take_stats();
        let u = s.udp.take_interval();
        let (deltas, last_rx) = s.inbox.lock().unwrap().take();
        let now = now_us();
        let other_rate = self.regions.sent(v.encoded, v.whole, self.adapt.ctrl.fps());
        let mut reason = None;
        let mut host = HostInterval {
            cap_frames: v.captured,
            enc_frames: v.encoded,
            enc_superseded: v.superseded,
            enc_queue: v.enc_queue,
            encode: v.encode,
            send_queue: u.send_queue,
            send_errors: u.send_errors as u32,
            regions: self.regions.active(),
            sent_bytes: u.bytes,
            repair_bytes: u.repair_bytes,
            resent_bytes: u.resent_bytes,
            repairs: s.udp.sends_repair().then(|| s.udp.extra_rows()),
            outside: s.outside.load(Relaxed),
        };
        if other_rate {
            (host.cap_frames, host.enc_superseded, host.enc_queue) = (v.encoded, 0, Default::default());
        }
        for act in self.adapt.tick(&host, &deltas, last_rx, self.hidden, now) {
            match act {
                Action::Pace { old, new } => {
                    let near = self.adapt.far().is_none();
                    if !self.unpaced || !near {
                        s.udp.set_pace_mbps(new as u64);
                    }
                    if near {
                        log(format!("pace {old} -> {new} Mbit/s (large-frame loss)"));
                    }
                    if let Some(t) = self.tlog.as_ref().filter(|_| near) {
                        let sum = |f: fn(&TelemetryDelta) -> u32| deltas.iter().map(f).sum::<u32>();
                        t.event(
                            "pace_change",
                            json!({
                                "old_mbps": old, "new_mbps": new,
                                "pkts_expected": sum(|d| d.pkts_expected), "pkts_missing": sum(|d| d.pkts_missing_orig),
                                "pkts_expected_big": sum(|d| d.pkts_expected_big), "pkts_missing_big": sum(|d| d.pkts_missing_big),
                                "drops_net": sum(|d| d.drops_net),
                            }),
                        );
                    }
                }
                Action::Rate(c) => {
                    self.regions.changed(&c);
                    reason = Some(c.reason);
                    // (Far away it goes up all the time, a little: see the line every 5 s.)
                    if self.adapt.far().is_none() || c.reason != REASON_PROBE {
                        log(format!(
                        "adapt [{}] rev={}: {} fps / {} kbps -> {} fps / {} kbps (net cap {} kbps)",
                        reason_name(c.reason),
                        c.revision,
                        c.old_fps,
                        c.old_kbps,
                        c.new_fps,
                        c.new_kbps,
                        c.net_cap_kbps
                        ));
                    }
                    if let Some(t) = &self.tlog {
                        t.event("rate_change", telemetry_log::rate_change(&c));
                    }
                }
                Action::Congest { level, reason } => {
                    // The one time the picture gets smaller by itself: say so.
                    match (self.geometry.congest, level) {
                        (0, 1..) => self.link().notice("网络太慢，画面暂时缩小了，网络恢复后会自动还原"),
                        (1.., 0) => self.link().notice("网络恢复了，画面已还原"),
                        _ => {}
                    }
                    self.geometry.congest = level;
                    self.resize_due = true;
                    self.try_resize(reason);
                }
            }
        }
        let (rtt, loss) = self.adapt.far().unwrap_or_default();
        let (pad, full) = self.adapt.pad();
        s.udp.set_far(rtt, loss, pad, full, self.adapt.far_kbps());
        // (The last one may well be on its way still.)
        s.link.keyframe_gap_us.store(if full { 600_000 + rtt } else { 0 }, Relaxed);
        self.retarget(reason);
        if self.adapt.starts_anew() {
            s.link.last_keyframe_us.store(0, Relaxed);
            s.link.request_keyframe();
        }
        self.try_resize("window");
        if let Some(t) = &self.tlog {
            t.event("interval", self.interval_json(&v, &u, &deltas));
        }

        let f = &mut self.five;
        if let Some(n) = v.desktop {
            *f.desktop.get_or_insert(0) += n as u64;
        }
        f.cap += v.captured as u64;
        f.enc += v.encoded as u64;
        f.enc_sum_us += v.encode.sum_us;
        f.enc_max_us = f.enc_max_us.max(v.encode.max_us);
        f.dropped += (v.dropped + v.superseded) as u64;
        f.keys += v.keyframes as u64;
        f.bytes += u.bytes;
        f.retx += u.retransmits;
        f.errors += u.send_errors;
        f.c2t_sum_us += u.cap_to_tx.sum_us;
        f.c2t_n += u.cap_to_tx.count;
        if let Some(d) = deltas.last() {
            f.client = true;
            f.e2e_p95 = f.e2e_p95.max(d.raw.e2e_p95_us);
            f.dec_p95 = f.dec_p95.max(d.raw.decode_p95_us);
            f.pres_p95 = f.pres_p95.max(d.raw.present_p95_us);
        }
        self.ticks += 1;
        if self.ticks % 10 == 0 {
            let f = std::mem::take(&mut self.five);
            let (fps, kbps) = self.targets();
            let mut line = format!(
                "{}x{} target {} fps / {} kbps | {}capture {:.0} fps | encode {:.0} fps avg {:.1} max {:.1} ms (drop {}, key {}) | capture→send {:.1} ms | send {:.1} Mbit/s, retx {}, err {} | pace {} Mbit/s",
                self.geometry.cur.0,
                self.geometry.cur.1,
                fps,
                kbps,
                f.desktop.map(|n| format!("desktop {:.0}/s, ", n as f64 / 5.0)).unwrap_or_default(),
                f.cap as f64 / 5.0,
                f.enc as f64 / 5.0,
                f.enc_sum_us as f64 / f.enc.max(1) as f64 / 1000.0,
                f.enc_max_us as f64 / 1000.0,
                f.dropped,
                f.keys,
                f.c2t_sum_us as f64 / f.c2t_n.max(1) as f64 / 1000.0,
                f.bytes as f64 * 8.0 / 5.0 / 1e6,
                f.retx,
                f.errors,
                self.session.udp.pace_mbps(),
            );
            if let Some((rtt, loss)) = self.adapt.far() {
                line += &format!(" | far: {} ms, {:.1} % lost", rtt / 1000, loss * 100.0);
            }
            if f.client {
                line += &format!(
                    " | viewer p95 e2e {:.1} decode {:.1} present {:.1} ms",
                    f.e2e_p95 as f64 / 1000.0,
                    f.dec_p95 as f64 / 1000.0,
                    f.pres_p95 as f64 / 1000.0
                );
            }
            log(line);
        }
    }
}

pub fn reason_name(r: u8) -> &'static str {
    match r {
        REASON_INIT => "init",
        REASON_ENCODE => "encode",
        REASON_DECODE => "decode",
        REASON_NETWORK => "network",
        REASON_PROBE => "probe",
        REASON_ROLLBACK => "rollback",
        _ => "unknown",
    }
}

/// The viewer's file connection (FILE_HELLO with the current session's token, from its address).
fn files_connect(server: &Server, stream: TcpStream, ip: Ipv4Addr, body: &[u8]) {
    let token = FileLink::hello_token(body);
    let mut nonce = None;
    // The session's viewer: it can prove it, or (not encrypted) has its address.
    let mut theirs = |s: &Session| match &s.keys {
        Some(k) => {
            nonce = k.check_file_hello(body).filter(|n| {
                let mut had = s.file_hellos.lock().unwrap();
                let new = !had.contains(n);
                if new {
                    had.push(*n);
                }
                new
            });
            nonce.is_some()
        }
        None => s.ip == ip,
    };
    let (Some(files), Some(s)) = (
        server.host.files(),
        server
            .current()
            .filter(|s| Some(s.link.token) == token && s.started.load(Relaxed) && !s.stopped.load(Relaxed))
            .filter(|s| theirs(s)),
    ) else {
        log(format!("file connection from {ip} refused: no such session"));
        return FileLink::reject(stream);
    };
    let weak = Arc::downgrade(&s);
    let reveal = files.clone();
    let ev: EventFn = Arc::new(move |e: FileEvent| {
        if let Some(line) = e.log_line() {
            log(line);
        }
        match e {
            FileEvent::Done { dir: Dir::Recv, purpose: Purpose::Save, items, .. } => {
                if let Some(p) = items.first() {
                    reveal.reveal(p);
                }
            }
            // Files the viewer pasted: onto the clipboard, then the paste shortcut.
            FileEvent::Paste(items) => {
                let Some(s) = weak.upgrade() else { return };
                let (cb, inj) = (s.clipboard.lock().unwrap().clone(), s.input.lock().unwrap().clone());
                match cb {
                    Some(cb) => cb.paste_files(
                        items,
                        Box::new(move || {
                            if let Some(i) = inj {
                                i.paste()
                            }
                        }),
                    ),
                    None => log("paste: clipboard sync is off"),
                }
            }
            _ => {}
        }
    });
    let dest_files = files.clone();
    let dest = uulan_core::files::Dest::new(move |p| dest_files.place(p != Purpose::Save));
    let link = match (&s.keys, &nonce) {
        (Some(k), Some(n)) => FileLink::accept_sealed(stream, k, n, dest, ev),
        _ => FileLink::accept(stream, dest, ev),
    };
    match link {
        Ok(link) => {
            log(format!("file connection from {ip}"));
            link.set_shelf(s.shelf.clone());
            link.set_browse(files.browse());
            if let Some(old) = s.files.lock().unwrap().replace(link) {
                old.close();
            }
            s.files_cv.notify_all();
            if s.stopped.load(Relaxed) {
                if let Some(l) = s.files.lock().unwrap().take() {
                    l.close();
                }
            }
        }
        Err(e) => log(format!("file connection from {ip}: {e:#}")),
    }
}

/// The platform's input, watched on the way for drags and scrolls ([`Motion`]).
struct Watched {
    input: InputQueue,
    motion: Arc<Motion>,
}

impl Watched {
    fn key(&self, scancode: u16, down: bool, repeat: bool) {
        self.input.key(scancode, down, repeat);
    }

    fn button(&self, button: u8, down: bool, x: u16, y: u16, at_current: bool) {
        self.motion.button(button, down, (!at_current).then_some((x, y)), now_us());
        self.input.button(button, down, x, y, at_current);
    }

    fn scroll(&self, dx: i16, dy: i16, kind: ScrollKind) {
        self.motion.scrolled(dx, dy, now_us());
        self.input.scroll(dx, dy, kind);
    }

    fn mouse_move(&self, x: u16, y: u16) {
        self.motion.moved(x, y, now_us());
        self.input.mouse_move(x, y);
    }

    fn mouse_rel(&self, dx: i16, dy: i16) {
        self.motion.moved_by(dx, dy, now_us());
        self.input.mouse_rel(dx, dy);
    }

    fn release_all(&self) {
        self.motion.released();
        self.input.release_all();
    }

    fn paste(&self) {
        self.input.paste();
    }
}
