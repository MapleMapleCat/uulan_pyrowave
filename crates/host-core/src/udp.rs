//! The host's UDP side, written once: video/audio out (paced, with a NACK history), mouse, NACK,
//! ping and telemetry in. Only packets carrying the current session token *and* coming from the
//! TCP-authenticated peer IP are accepted.

use crate::adapt::far::Train;
use crate::log;
use crate::stats::{StageSampler, StageSummary};
use crate::telemetry::ClientTelemetry;
use anyhow::{Context, Result};
use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};
use uulan_core::alf::{
    compute_uso_batch_seg_size, packetize_pyrowave, select_scalable_prefix, AlfPlan,
};
use uulan_core::fec::{encode_parity, plan_fec_superblocks, FecController};
use uulan_core::net::now_us;
use uulan_core::opus;
use uulan_core::pmtud::{is_msg_too_long, set_dont_fragment, Pmtud};
use uulan_core::proto::*;
use uulan_core::secure::{Opener, Sealer};

/// Max segments and target byte cap per Windows USO batch (under 48 KB burst credit & 64 KB USO cap).
const USO_MAX_SEGS: usize = 16;
const USO_TARGET_BATCH_BYTES: usize = 32_768;
const HISTORY: usize = 32;
/// On a far link frames are kept until the viewer can't want them any more, but not more than this.
const FAR_HISTORY: usize = 256;
/// Sound packets kept for the viewer to ask for again: about half a second.
const SOUND_HISTORY: usize = 100;
pub const DEFAULT_PACE_MBPS: u64 = 750;
const MIN_PACE_MBPS: u64 = 2;
const MAX_EXTRA_ROWS: f64 = 4.0;
/// The Mac encoders hold new captures while more than this waits to be sent ([`Udp::backlog_us`];
/// `VideoEncoder.backlogLimitUs` in Swift): a slow link gets the freshest capture once it drains.
pub const BACKLOG_HOLD_US: u64 = 25_000;

/// Per-session callbacks for input that arrives over UDP. They run on the receiving thread, which
/// pings, reports and NACKs wait for too: none may take long.
pub struct Handlers {
    pub mouse_move: Box<dyn Fn(u16, u16) + Send + Sync>,
    pub mouse_rel: Box<dyn Fn(i16, i16) + Send + Sync>,
    /// The client's UDP endpoint is known (first UdpHello, or it changed): it needs a keyframe.
    pub ready: Box<dyn Fn() + Send + Sync>,
    /// Client UDP capability flags (`U_HELLO_F_*`) reported/updated by `U_HELLO`.
    pub on_caps: Box<dyn Fn(u8) + Send + Sync>,
    /// A telemetry report (sessions that granted F_TELEMETRY).
    pub telemetry: Box<dyn Fn(ClientTelemetry) + Send + Sync>,
    /// How a train of packets arrived (`send_train`).
    pub train: Box<dyn Fn(Train) + Send + Sync>,
}

#[derive(Default)]
struct Peer {
    token: u32,
    /// Where its packets must come from, unless they are encrypted (then being able to open them is
    /// what counts: behind some routers the media comes from another address than the connection).
    allowed: Option<Ipv4Addr>,
    /// An encrypted session's keys.
    open: Option<Opener>,
    seal: Option<Arc<Sealer>>,
    addr: Option<SocketAddr>,
    telemetry: bool,
    pyrowave: bool,
    /// Capability flags advertised by viewer in `U_HELLO` (`U_HELLO_F_*`).
    client_caps: u8,
    last_mouse_seq: u32,
    /// When the last packet of this session arrived (now_us).
    last_rx_us: u64,
    handlers: Option<Arc<Handlers>>,
}

/// Where to send, and how.
#[derive(Clone)]
struct Target {
    addr: SocketAddr,
    seal: Option<Arc<Sealer>>,
}

struct VideoJob {
    data: Vec<u8>,
    /// VIDEO_F_KEY, VIDEO_F_REGION.
    flags: u8,
    capture_us: u64,
    encode_done_us: u64,
    frame_id: u32,
    token: u32,
    encode_us: u32,
    cap_wait_us: u32,
}

#[derive(Default)]
struct Queues {
    nacks: Vec<(u32, Vec<u16>, u32)>,
    /// Packets with their sequence number, for this session.
    audio: Vec<(u32, Vec<u8>, u32)>,
    audio_nacks: Vec<(u32, u32)>,
    video: VecDeque<VideoJob>,
    mtu_acks: Vec<(u32, u16, u32)>,
    /// Latest `(expected, missing, token)` from `U_TELEMETRY` for `FecController`.
    fec_telem: Vec<(u32, u32, u32)>,
    /// Incremented whenever the client UDP endpoint becomes known or changes (triggers PMTUD).
    endpoint_gen: u64,
    /// A train to send once nothing else is waiting: its number, and how fast (kbit/s).
    train: Option<(u32, u32)>,
    gen: u64,
    wake: bool,
}

impl Queues {
    /// Something to send before video.
    fn has_high(&self) -> bool {
        !self.nacks.is_empty() || !self.audio.is_empty() || !self.audio_nacks.is_empty()
    }
}

/// Cumulative counters (for logs and tests).
#[derive(Default)]
pub struct Stats {
    pub frames: AtomicU64,
    pub bytes: AtomicU64,
    pub retransmits: AtomicU64,
    /// NACKed fragments not resent because they just went out (RTX_DEDUPE_US, RTX_DEDUPE_MAX_US).
    pub retx_deduped: AtomicU64,
    pub send_errors: AtomicU64,
    pub repair_bytes: AtomicU64,
    /// Sent once more, each time counted.
    pub resent_bytes: AtomicU64,
    pub cap_to_tx_sum_us: AtomicU64,
}

/// What the sender did since the last `take_interval` (the metrics tick).
#[derive(Clone, Copy, Debug, Default)]
pub struct IntervalStats {
    pub frames: u64,
    pub bytes: u64,
    pub retransmits: u64,
    pub send_errors: u64,
    /// Repair packets (U_FEC).
    pub repair_bytes: u64,
    pub resent_bytes: u64,
    /// Encoder done -> first packet out.
    pub send_queue: StageSummary,
    /// First packet -> last packet of a frame (pacing).
    pub tx_pace: StageSummary,
    /// Capture -> first packet out.
    pub cap_to_tx: StageSummary,
}

#[derive(Default)]
struct Samplers {
    send_queue: StageSampler,
    tx_pace: StageSampler,
    cap_to_tx: StageSampler,
    base: [u64; 6],
}

pub struct Udp {
    sock: UdpSocket,
    pub port: u16,
    peer: RwLock<Peer>,
    q: Mutex<Queues>,
    cv: Condvar,
    backlog: AtomicI64,
    pace_mbps: AtomicU64,
    /// The smallest round trip in the viewer's last report (0: none yet).
    rtt_us: AtomicU64,
    /// Highest `last_frame_id` reported delivered by the viewer (`U_HELLO` / `U_TELEMETRY`).
    client_delivered: AtomicU64,
    audio_seq: AtomicU64,
    /// The session's viewer is far away (`set_far`): the round trip without queues, 0 = it isn't.
    far_rtt_us: AtomicU64,
    /// How many packets get lost, in millionths.
    loss_ppm: AtomicU64,
    pad_ppm: AtomicU64,
    full: AtomicBool,
    far_kbps: AtomicU64,
    /// `Sender::extra_rows`.
    extra_ppm: AtomicU64,
    /// It takes sound as Opus (CAP_OPUS), and what packs it while the viewer is far away.
    opus: AtomicBool,
    encoder: Mutex<Option<opus::Encoder>>,
    /// It takes repair packets (CAP_FEC).
    fec: AtomicBool,
    /// The session's viewer asked for small video packets (T_SMALL_PACKETS).
    small: AtomicBool,
    /// `close`d: the threads end (tests; a real host keeps its socket for the process).
    closed: AtomicBool,
    pub stats: Stats,
    samplers: Mutex<Samplers>,
}

/// A NACK for a fragment resent less than this long ago is a duplicate (several NACKs queued in
/// the viewer's Wi-Fi radio during a stall arrive together): don't send it again.
const RTX_DEDUPE_US: u64 = 5_000;
/// The same within the round trip the viewer reports, up to this: the resent fragment can't have
/// arrived yet. On a full link that takes a quarter of a second, and the viewer asks again every
/// 60 ms meanwhile: answering each time put several times the video's own traffic into the queue,
/// which then never drained.
const RTX_DEDUPE_MAX_US: u64 = 300_000;

/// SO_EXCLUSIVEADDRUSE: nobody else gets this port while we have it, not even with SO_REUSEADDR
/// (which uulan up to 0.5.0 sets). On Windows SO_REUSEADDR lets two sockets hold the same UDP
/// port, and all packets then go to one of them (the older): a second host must fail to bind,
/// not stream into nothing.
#[cfg(windows)]
fn exclusive(s: &socket2::Socket) {
    use std::os::windows::io::AsRawSocket;
    use windows::Win32::Networking::WinSock::{setsockopt, SOCKET, SOL_SOCKET, SO_EXCLUSIVEADDRUSE};
    let on = 1i32.to_ne_bytes();
    if unsafe { setsockopt(SOCKET(s.as_raw_socket() as usize), SOL_SOCKET, SO_EXCLUSIVEADDRUSE, Some(&on)) } != 0 {
        log(format!("udp: SO_EXCLUSIVEADDRUSE: {}", std::io::Error::last_os_error()));
    }
}

/// Elsewhere SO_REUSEADDR only lets a restarted host bind again at once.
#[cfg(not(windows))]
fn exclusive(s: &socket2::Socket) {
    let _ = s.set_reuse_address(true);
}

impl Udp {
    pub fn bind(port: u16) -> Result<Arc<Udp>> {
        let s = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::DGRAM, Some(socket2::Protocol::UDP))?;
        exclusive(&s);
        let _ = s.set_send_buffer_size(4 << 20);
        let _ = s.set_recv_buffer_size(1 << 20);
        let _ = s.set_tos(0xB8);
        s.bind(&SocketAddr::from(([0, 0, 0, 0], port)).into())
            .with_context(|| format!("UDP 端口 {port} 已被占用：另一个 uulan（或别的程序）正在用它，退出它后再打开「允许被控」"))?;
        let sock: UdpSocket = s.into();
        let port = sock.local_addr().map(|a| a.port()).unwrap_or(port);
        Ok(Arc::new(Udp {
            sock,
            port,
            peer: RwLock::new(Peer::default()),
            q: Mutex::new(Queues::default()),
            cv: Condvar::new(),
            backlog: AtomicI64::new(0),
            pace_mbps: AtomicU64::new(DEFAULT_PACE_MBPS),
            rtt_us: AtomicU64::new(0),
            client_delivered: AtomicU64::new(0),
            audio_seq: AtomicU64::new(0),
            far_rtt_us: AtomicU64::new(0),
            loss_ppm: AtomicU64::new(0),
            pad_ppm: AtomicU64::new(0),
            full: AtomicBool::new(false),
            far_kbps: AtomicU64::new(0),
            extra_ppm: AtomicU64::new(0),
            opus: AtomicBool::new(false),
            encoder: Mutex::new(None),
            fec: AtomicBool::new(false),
            small: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            stats: Stats::default(),
            samplers: Mutex::new(Samplers::default()),
        }))
    }

    pub fn start(self: &Arc<Self>) {
        let me = self.clone();
        std::thread::Builder::new()
            .name("host-udp-rx".into())
            .spawn(move || {
                #[cfg(target_os = "macos")]
                raise_priority();
                me.recv_loop()
            })
            .unwrap();
        let me = self.clone();
        std::thread::Builder::new()
            .name("host-udp-tx".into())
            .spawn(move || {
                raise_priority();
                Sender::new(me).run()
            })
            .unwrap();
    }

    /// Ends the receive and send threads.
    pub fn close(&self) {
        self.closed.store(true, Relaxed);
        self.wake();
        // Unblock recv_from with a datagram to ourselves.
        if let Ok(s) = UdpSocket::bind(("127.0.0.1", 0)) {
            let _ = s.send_to(&[0], ("127.0.0.1", self.port));
        }
    }

    /// `keys`: of an encrypted session.
    pub fn begin_session(
        &self,
        token: u32,
        ip: Ipv4Addr,
        telemetry: bool,
        pyrowave: bool,
        keys: Option<(Sealer, Opener)>,
        h: Handlers,
    ) {
        let (seal, open) = keys.unzip();
        {
            let mut p = self.peer.write().unwrap();
            *p = Peer {
                token,
                allowed: Some(ip),
                open,
                seal: seal.map(Arc::new),
                addr: None,
                telemetry,
                pyrowave,
                client_caps: 0,
                last_mouse_seq: 0,
                last_rx_us: now_us(),
                handlers: Some(Arc::new(h)),
            };
        }
        self.small.store(false, Relaxed);
        self.fec.store(false, Relaxed);
        self.set_far(0, 0.0, 0.0, false, 0);
        self.rtt_us.store(0, Relaxed);
        self.reset_queues();
    }

    /// T_SMALL_PACKETS of session `token`: for the frames from here on (one already sent keeps
    /// its fragments, so it can still be repaired).
    pub fn set_small_packets(&self, token: u32, on: bool) {
        if self.peer.read().unwrap().token == token {
            self.small.store(on, Relaxed);
        }
    }

    /// The viewer takes repair packets.
    pub(crate) fn set_fec(&self, on: bool) {
        self.fec.store(on, Relaxed);
    }

    /// The viewer takes sound as Opus.
    pub(crate) fn set_opus(&self, on: bool) {
        self.opus.store(on, Relaxed);
        *self.encoder.lock().unwrap() = None;
    }

    /// The viewer is this round trip away and loses `loss` (0..1) of the packets; 0: it is close, and
    /// asking again for what was lost is quick. `pad`: repair packets on top of what that calls for, for
    /// each packet of the picture; `full`: none but those, the link can't carry what it gets.
    ///
    /// `kbps`: the bitrate, for how much of it goes to sending things again.
    pub(crate) fn set_far(&self, rtt_us: u64, loss: f64, pad: f64, full: bool, kbps: u32) {
        self.far_kbps.store(kbps as u64, Relaxed);
        self.full.store(full, Relaxed);
        self.pad_ppm.store((pad * 1e6) as u64, Relaxed);
        self.far_rtt_us.store(rtt_us, Relaxed);
        self.loss_ppm.store((loss * 1e6) as u64, Relaxed);
    }

    /// The viewer takes repair packets (and answers trains), and is far enough away.
    pub(crate) fn sends_repair(&self) -> bool {
        self.far_rtt_us.load(Relaxed) != 0 && self.fec.load(Relaxed)
    }

    /// The repair packets each frame gets because others weren't enough lately.
    pub(crate) fn extra_rows(&self) -> f64 {
        self.extra_ppm.load(Relaxed) as f64 / 1e6
    }

    /// Sends a train of packets at `kbps`, once the viewer's address is known and no video waits.
    pub(crate) fn send_train(&self, id: u32, kbps: u32) {
        let mut q = self.q.lock().unwrap();
        q.train = Some((id, kbps));
        q.wake = true;
        self.cv.notify_one();
    }

    pub fn end_session(&self, token: u32) {
        {
            let mut p = self.peer.write().unwrap();
            if p.token != token {
                return;
            }
            *p = Peer::default();
        }
        self.reset_queues();
    }

    /// How long the viewer of session `token` has sent nothing (None: not the current session).
    pub fn client_silence_us(&self, token: u32) -> Option<u64> {
        let p = self.peer.read().unwrap();
        (p.token == token && token != 0).then(|| now_us().saturating_sub(p.last_rx_us))
    }

    /// Sender statistics since the last call.
    pub fn take_interval(&self) -> IntervalStats {
        let mut s = self.samplers.lock().unwrap();
        let now = [
            self.stats.frames.load(Relaxed),
            self.stats.bytes.load(Relaxed),
            self.stats.retransmits.load(Relaxed),
            self.stats.send_errors.load(Relaxed),
            self.stats.repair_bytes.load(Relaxed),
            self.stats.resent_bytes.load(Relaxed),
        ];
        let d: Vec<u64> = now.iter().zip(s.base.iter()).map(|(a, b)| a.wrapping_sub(*b)).collect();
        s.base = now;
        IntervalStats {
            frames: d[0],
            bytes: d[1],
            retransmits: d[2],
            send_errors: d[3],
            repair_bytes: d[4],
            resent_bytes: d[5],
            send_queue: s.send_queue.take(),
            tx_pace: s.tx_pace.take(),
            cap_to_tx: s.cap_to_tx.take(),
        }
    }

    fn reset_queues(&self) {
        self.rtt_us.store(0, Relaxed);
        self.client_delivered.store(0, Relaxed);
        let mut q = self.q.lock().unwrap();
        q.nacks.clear();
        q.audio.clear();
        q.audio_nacks.clear();
        q.video.clear();
        q.mtu_acks.clear();
        q.fec_telem.clear();
        q.train = None;
        q.gen += 1;
        q.wake = true;
        self.backlog.store(0, Relaxed);
        self.cv.notify_one();
    }

    pub fn pace_mbps(&self) -> u64 {
        self.pace_mbps.load(Relaxed)
    }
    /// Sets the UDP pacing rate in Mbit/s (`0` disables pacing for full line-rate sending).
    pub fn set_pace_mbps(&self, mbps: u64) {
        self.pace_mbps
            .store(if mbps == 0 { 0 } else { mbps.clamp(MIN_PACE_MBPS, 2000) }, Relaxed);
    }

    /// How long the video bytes still waiting to be sent take at the current pacing rate. The Mac
    /// encoders hold new captures while it is over [`BACKLOG_HOLD_US`].
    pub fn backlog_us(&self) -> u64 {
        let b = self.backlog.load(Relaxed).max(0) as u64;
        let rate = self.pace_mbps.load(Relaxed);
        let eff = if rate == 0 { 10_000 } else { rate.max(MIN_PACE_MBPS) };
        b * 8 / eff
    }

    /// One encoded access unit; `token` is captured by the caller so frames never leak across sessions.
    /// `encode_done_us`: when the encoder finished it (0: unknown).
    /// `flags`: VIDEO_F_KEY, VIDEO_F_REGION.
    pub fn send_frame(
        &self,
        data: Vec<u8>,
        flags: u8,
        capture_us: u64,
        encode_done_us: u64,
        frame_id: u32,
        token: u32,
    ) {
        self.send_frame_timed(
            data,
            flags,
            capture_us,
            encode_done_us,
            frame_id,
            token,
            0,
            u32::MAX,
        );
    }

    /// Like [`send_frame`], additionally carrying per-frame host timings for `HB_F_TIMING`.
    #[allow(clippy::too_many_arguments)]
    pub fn send_frame_timed(
        &self,
        data: Vec<u8>,
        flags: u8,
        capture_us: u64,
        encode_done_us: u64,
        frame_id: u32,
        token: u32,
        encode_us: u32,
        cap_wait_us: u32,
    ) {
        self.backlog.fetch_add(data.len() as i64, Relaxed);
        let mut q = self.q.lock().unwrap();
        let flags = flags & (VIDEO_F_KEY | VIDEO_F_REGION);
        q.video.push_back(VideoJob {
            data,
            flags,
            capture_us,
            encode_done_us,
            frame_id,
            token,
            encode_us,
            cap_wait_us,
        });
        q.wake = true;
        self.cv.notify_one();
    }

    /// Interleaved s16 PCM, sent ahead of video, and again when the viewer asks (U_AUDIO_NACK).
    pub fn send_audio(&self, pcm: &[i16], channels: u8, rate: u32, capture_us: u64, token: u32) {
        if channels == 0 || token == 0 {
            return;
        }
        let mut encoder = self.encoder.lock().unwrap();
        if self.far_rtt_us.load(Relaxed) == 0 || !self.opus.load(Relaxed) {
            *encoder = None;
        } else if encoder.as_ref().is_none_or(|e| e.channels() != channels || rate != opus::RATE) {
            *encoder = opus::Encoder::new(rate, channels);
        }
        if let Some(e) = &mut *encoder {
            e.push(pcm, capture_us, |packet, us| {
                self.queue_audio(channels | AUDIO_OPUS, rate, us, opus::FRAMES, token, |w| {
                    w.u16(packet.len() as u16).bytes(packet);
                });
            });
            return;
        }
        self.queue_audio(channels, rate, capture_us, pcm.len() / channels as usize, token, |w| {
            for &v in pcm {
                w.i16(v);
            }
        });
    }

    fn queue_audio(&self, channels: u8, rate: u32, capture_us: u64, frames: usize, token: u32, sound: impl FnOnce(&mut Writer)) {
        let seq = self.audio_seq.fetch_add(1, Relaxed) as u32 + 1;
        let mut w = Writer::with_capacity(32 + frames * 4);
        w.udp_header(U_AUDIO, 0, token).u32(seq).u64(capture_us).u32(rate).u8(channels).u16(frames as u16);
        sound(&mut w);
        let mut q = self.q.lock().unwrap();
        q.audio.push((seq, w.0, token));
        q.wake = true;
        self.cv.notify_one();
    }

    fn recv_loop(&self) {
        let mut buf = [0u8; 2048];
        let mut errors = crate::server::Errors::default();
        loop {
            let Ok((n, from)) = self.sock.recv_from(&mut buf) else {
                if self.closed.load(Relaxed) {
                    return;
                }
                errors.another();
                continue;
            };
            errors = Default::default();
            if self.closed.load(Relaxed) {
                return;
            }
            let recv_us = now_us();
            if n >= 8 {
                self.handle(&mut buf[..n], from, recv_us);
            }
        }
    }

    fn handle(&self, p: &mut [u8], from: SocketAddr, recv_us: u64) {
        let mut r = Reader::new(p);
        let (Some(MAGIC), Some(ty), Some(flags), Some(tok)) = (r.u16(), r.u8(), r.u8(), r.u32()) else { return };
        let SocketAddr::V4(from4) = from else { return };
        let (p, cur, telem, handlers, to) = {
            let mut pr = self.peer.write().unwrap();
            if pr.token == 0 || tok != pr.token {
                return;
            }
            let from_there = pr.allowed == Some(*from4.ip());
            let p = match &mut pr.open {
                Some(open) => {
                    let Some(p) = open.packet(p) else { return };
                    p
                }
                None if !from_there => return,
                None => &*p,
            };
            // (The viewer pings from the socket it receives on. A router on the way gave it another port.)
            if ty == U_PING && pr.open.is_some() && pr.addr.is_some_and(|a| a != from) {
                log(format!("client UDP endpoint now {from}"));
                pr.addr = Some(from);
            }
            pr.last_rx_us = recv_us;
            (p, pr.token, pr.telemetry, pr.handlers.clone(), Target { addr: from, seal: pr.seal.clone() })
        };
        let mut r = Reader::new(&p[8..]);
        match ty {
            U_HELLO => {
                if let Some(last_fid) = r.u32() {
                    if last_fid > 0 {
                        self.client_delivered.fetch_max(last_fid as u64, Relaxed);
                    }
                }
                let (is_new, caps_changed) = {
                    let mut pr = self.peer.write().unwrap();
                    let new = pr.addr != Some(from);
                    let cc = pr.client_caps != flags;
                    pr.addr = Some(from);
                    pr.client_caps = flags;
                    (new, cc)
                };
                if is_new {
                    log(format!(
                        "client UDP endpoint {from} (fec={}, fec_interleaved={}, pyro_alf={}, pyro_padded={}, pyro_tdc={})",
                        flags & U_HELLO_F_FEC != 0,
                        flags & U_HELLO_F_FEC_INTERLEAVED != 0,
                        flags & U_HELLO_F_PYROWAVE_ALF != 0,
                        flags & U_HELLO_F_PYRO_PADDED != 0,
                        flags & U_HELLO_F_PYROWAVE_TDC != 0
                    ));
                    {
                        let mut q = self.q.lock().unwrap();
                        q.endpoint_gen += 1;
                        q.wake = true;
                        self.cv.notify_one();
                    }
                    if let Some(h) = handlers {
                        (h.on_caps)(flags);
                        (h.ready)();
                    }
                } else {
                    if caps_changed {
                        log(format!(
                            "client UDP caps updated (fec={}, pyro_alf={}, pyro_tdc={})",
                            flags & U_HELLO_F_FEC != 0,
                            flags & U_HELLO_F_PYROWAVE_ALF != 0,
                            flags & U_HELLO_F_PYROWAVE_TDC != 0
                        ));
                        if let Some(h) = handlers {
                            (h.on_caps)(flags);
                        }
                    }
                    self.wake();
                }
            }
            U_MOUSE_MOVE => {
                let (Some(seq), Some(x), Some(y)) = (r.u32(), r.u16(), r.u16()) else { return };
                {
                    let mut pr = self.peer.write().unwrap();
                    // Drop reordered (older) moves; tolerate wrap-around.
                    if seq.wrapping_sub(pr.last_mouse_seq) > 1 << 31 || seq == pr.last_mouse_seq {
                        return;
                    }
                    pr.last_mouse_seq = seq;
                }
                if let Some(h) = handlers {
                    (h.mouse_move)(x, y);
                }
            }
            U_MOUSE_REL => {
                // Deltas add up: never drop these as "old".
                let (Some(_), Some(dx), Some(dy)) = (r.u32(), r.u16(), r.u16()) else { return };
                if let Some(h) = handlers {
                    (h.mouse_rel)(dx as i16, dy as i16);
                }
            }
            U_NACK => {
                let (Some(fid), Some(n)) = (r.u32(), r.u16()) else { return };
                let mut idx = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    let Some(i) = r.u16() else { return };
                    idx.push(i);
                }
                let mut q = self.q.lock().unwrap();
                q.nacks.push((fid, idx, cur));
                q.wake = true;
                self.cv.notify_one();
            }
            U_AUDIO_NACK => {
                let mut q = self.q.lock().unwrap();
                while let Some(seq) = r.u32() {
                    q.audio_nacks.push((seq, cur));
                }
                q.wake = true;
                self.cv.notify_one();
            }
            U_PING => {
                let Some(t0) = r.u64() else { return };
                let mut w = Writer::with_capacity(32);
                w.udp_header(U_PONG, 0, cur).u64(t0);
                if telem {
                    w.u64(recv_us);
                }
                w.u64(now_us());
                self.send_raw(&w.0, &to);
            }
            U_PROBE_ANSWER => {
                let (Some(id), Some(got), Some(count), Some(bytes), Some(span_us)) = (r.u32(), r.u16(), r.u16(), r.u32(), r.u32()) else { return };
                if let Some(h) = handlers {
                    (h.train)(Train { id, got: got as u32, count: count as u32, bytes, span_us });
                }
            }
            U_TELEMETRY if telem => {
                if let Some(t) = ClientTelemetry::parse(&p[8..]) {
                    if t.last_frame_id > 0 {
                        self.client_delivered
                            .fetch_max(t.last_frame_id as u64, Relaxed);
                    }
                    if t.rtt_min_us > 0 {
                        self.rtt_us.store(t.rtt_min_us as u64, Relaxed);
                    }
                    {
                        let mut q = self.q.lock().unwrap();
                        if q.fec_telem.len() >= 16 {
                            q.fec_telem.remove(0);
                        }
                        q.fec_telem
                            .push((t.pkts_expected, t.pkts_missing_orig, cur));
                    }
                    if let Some(h) = handlers {
                        (h.telemetry)(t);
                    }
                }
            }
            U_MTU_ACK => {
                let (Some(probe_id), Some(udp_len)) = (r.u32(), r.u16()) else { return };
                let mut q = self.q.lock().unwrap();
                q.mtu_acks.push((probe_id, udp_len, cur));
                q.wake = true;
                self.cv.notify_one();
            }
            _ => {}
        }
    }

    fn wake(&self) {
        let mut q = self.q.lock().unwrap();
        q.wake = true;
        self.cv.notify_one();
    }

    fn target(&self) -> (Option<Target>, u32) {
        let p = self.peer.read().unwrap();
        (p.addr.map(|addr| Target { addr, seal: p.seal.clone() }), p.token)
    }

    fn target_with_telemetry(&self) -> (Option<Target>, u32, bool) {
        let p = self.peer.read().unwrap();
        (
            p.addr.map(|addr| Target { addr, seal: p.seal.clone() }),
            p.token,
            p.telemetry,
        )
    }

    fn target_with_caps(&self) -> (Option<Target>, u32, bool, u8) {
        let p = self.peer.read().unwrap();
        (
            p.addr.map(|addr| Target { addr, seal: p.seal.clone() }),
            p.token,
            p.pyrowave,
            p.client_caps,
        )
    }

    fn send_raw(&self, pkt: &[u8], to: &Target) -> SendResult {
        thread_local!(static SEALED: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) });
        match &to.seal {
            Some(seal) => SEALED.with_borrow_mut(|out| {
                seal.packet(pkt, out);
                self.send_bytes(out, to.addr)
            }),
            None => self.send_bytes(pkt, to.addr),
        }
    }

    fn send_bytes(&self, pkt: &[u8], to: SocketAddr) -> SendResult {
        for attempt in 0..4 {
            match self.sock.send_to(pkt, to) {
                Ok(_) => return SendResult::Ok,
                Err(e) if attempt < 3 && send_buffer_full(&e) => {
                    std::thread::sleep(Duration::from_micros(50))
                }
                Err(e) if is_msg_too_long(&e) => return SendResult::MsgTooLong,
                Err(_) => break,
            }
        }
        self.stats.send_errors.fetch_add(1, Relaxed);
        SendResult::Error
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SendResult {
    Ok,
    MsgTooLong,
    Error,
}

/// The socket's send buffer is full for now (macOS says ENOBUFS when Wi-Fi is busy): worth a
/// few short retries rather than a lost packet that reads as loss.
fn send_buffer_full(e: &std::io::Error) -> bool {
    #[cfg(unix)]
    if e.raw_os_error() == Some(libc::ENOBUFS) {
        return true;
    }
    e.kind() == std::io::ErrorKind::WouldBlock
}

/// The send thread paces sub-millisecond: it must not wait behind encoder or UI threads.
#[cfg(windows)]
pub fn raise_priority() {
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
}

/// macOS: the user-interactive QoS class, as the host's UDP threads always had there.
#[cfg(target_os = "macos")]
pub fn raise_priority() {
    unsafe {
        let _ = libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
pub fn raise_priority() {}

/// Packetization layout of one cached access unit.
enum FrameLayout {
    /// Standard byte-sliced `U_VIDEO` fragments.
    Video {
        chunk_size: usize,
        small: bool,
        has_fec: bool,
    },
    /// PyroWave v1 block-aligned ALF `U_PYRO_BLK` packets.
    PyroAlf {
        plan: AlfPlan,
        max_pkt_payload: usize,
        has_uep_fec: bool,
        has_crit_dup: bool,
    },
}

/// An access unit kept for NACK retransmits.
struct Entry {
    data: Vec<u8>,
    flags: u8,
    capture_us: u64,
    frame_id: u32,
    token: u32,
    layout: FrameLayout,
    count: usize,
    sent: Cell<usize>,
    /// When the first went out.
    sent_us: u64,
    /// When each fragment was last retransmitted (now_us, 0 = never).
    rtx_at: Vec<Cell<u64>>,
}

impl Entry {
    #[inline]
    fn is_key(&self) -> bool {
        self.flags & VIDEO_F_KEY != 0
    }

    fn max_payload(&self) -> usize {
        match &self.layout {
            FrameLayout::Video { chunk_size, .. } => *chunk_size,
            FrameLayout::PyroAlf { max_pkt_payload, .. } => *max_pkt_payload,
        }
    }

    fn unit(&self) -> usize {
        self.max_payload()
    }

    fn exceeds_active_mtu(&self, active_udp_payload: usize) -> bool {
        match &self.layout {
            FrameLayout::Video {
                chunk_size,
                has_fec,
                ..
            } => {
                let hdr = if *has_fec { FEC_HEADER } else { VIDEO_HEADER };
                hdr + *chunk_size > active_udp_payload
            }
            FrameLayout::PyroAlf { max_pkt_payload, .. } => {
                PYRO_BLK_HEADER + *max_pkt_payload > active_udp_payload
            }
        }
    }

    fn crit_pkts(&self) -> usize {
        match &self.layout {
            FrameLayout::Video { .. } => 0,
            FrameLayout::PyroAlf { plan, .. } => plan.crit_pkts as usize,
        }
    }
}

/// State owned by the send thread.
struct Sender {
    udp: Arc<Udp>,
    gen: u64,
    endpoint_gen: u64,
    history: HashMap<u32, Rc<Entry>>,
    order: VecDeque<u32>,
    /// The last sound packets, with their sequence numbers.
    sound: VecDeque<(u32, Vec<u8>)>,
    /// Repair packets per block beyond what the loss calls for: more while the viewer has to ask for
    /// packets all the same (they get lost in bunches).
    extra_rows: f64,
    /// Bytes that may be sent again now (`may_resend`), and when that was.
    resend: (f64, u64),
    /// Of the padding (`Udp::set_far`), what didn't make a whole row yet.
    pad: f64,
    /// Waits for the viewer's address, and for the first frame to go out before it.
    train: Option<(u32, u32)>,
    last_frame_id: u32,
    last_client_delivered: u64,
    last_send: Option<Instant>,
    pace_next: Option<Instant>,
    mbps: u64,
    scratch: Vec<u8>,
    uso: uulan_core::udp_offload::UdpUso,
    uso_batch: Vec<u8>,
    pmtud: Pmtud,
    df_enabled: bool,
    fec: FecController,
    fec_buf: Vec<u8>,
}

impl Sender {
    fn new(udp: Arc<Udp>) -> Self {
        let uso = uulan_core::udp_offload::UdpUso::probe(&udp.sock);
        if uso.is_supported() {
            log(format!(
                "host UDP: USO enabled (up to {USO_MAX_SEGS} segs / {USO_TARGET_BATCH_BYTES} B per batch)"
            ));
        }
        Sender {
            udp,
            gen: 0,
            endpoint_gen: 0,
            history: HashMap::new(),
            order: VecDeque::new(),
            sound: VecDeque::new(),
            extra_rows: 0.0,
            resend: (0.0, 0),
            pad: 0.0,
            train: None,
            last_frame_id: 0,
            last_client_delivered: 0,
            last_send: None,
            pace_next: None,
            mbps: DEFAULT_PACE_MBPS,
            scratch: vec![0u8; PMTUD_MAX_UDP_PAYLOAD],
            uso,
            uso_batch: vec![0u8; 65_536],
            pmtud: Pmtud::new(),
            df_enabled: false,
            fec: FecController::new(Instant::now()),
            fec_buf: Vec::new(),
        }
    }

    fn set_df(&mut self, enable: bool) {
        if self.df_enabled != enable {
            if set_dont_fragment(&self.udp.sock, enable).is_ok() {
                self.df_enabled = enable;
            }
        }
    }

    fn on_data_emsgsize(&mut self, failed_udp_len: usize) {
        if let Some(old) = self.pmtud.on_send_emsgsize(failed_udp_len, Instant::now()) {
            self.set_df(false);
            log(format!(
                "host UDP: PMTUD EMSGSIZE at {old} B, falling back to {BASE_UDP_PAYLOAD} B"
            ));
        }
    }

    fn poll_pmtud(&mut self) {
        if self.udp.small.load(Relaxed) {
            self.set_df(false);
            return;
        }
        let rtt = self.udp.rtt_us.load(Relaxed);
        if rtt > 0 {
            self.pmtud.set_rtt_us(rtt);
        }
        let delivered = self.udp.client_delivered.load(Relaxed);
        if delivered > self.last_client_delivered {
            self.last_client_delivered = delivered;
            self.pmtud.note_progress();
        }
        let (Some(to), cur) = self.udp.target() else { return };
        if cur == 0 {
            return;
        }
        let prev_active = self.pmtud.active_udp_payload();
        // Loop so local NIC EMSGSIZE rejections resolve across the ladder/binary search in 0 RTTs.
        for _ in 0..16 {
            let now = Instant::now();
            let Some(cmd) = self.pmtud.poll_probe(now) else {
                break;
            };
            self.set_df(true);
            let len = cmd.udp_len.min(self.scratch.len());
            self.scratch[0..2].copy_from_slice(&MAGIC.to_le_bytes());
            self.scratch[2] = U_MTU_PROBE;
            self.scratch[3] = 0;
            self.scratch[4..8].copy_from_slice(&cur.to_le_bytes());
            self.scratch[8..12].copy_from_slice(&cmd.probe_id.to_le_bytes());
            self.scratch[12..14].copy_from_slice(&(len as u16).to_le_bytes());
            self.scratch[MTU_PROBE_HDR..len].fill(0);
            let pkt = std::mem::take(&mut self.scratch);
            let res = self.udp.send_raw(&pkt[..len], &to);
            self.scratch = pkt;
            if res == SendResult::MsgTooLong {
                self.pmtud.on_probe_emsgsize(cmd.probe_id, Instant::now());
                continue;
            }
            // Probe went out on the wire: wait asynchronously for U_MTU_ACK or timeout.
            break;
        }
        let cur_active = self.pmtud.active_udp_payload();
        if cur_active < prev_active {
            log(format!(
                "host UDP: PMTUD validation failed at {prev_active} B, falling back to {cur_active} B"
            ));
        }
        self.set_df(self.pmtud.is_enlarged());
    }

    fn run(mut self) {
        while !self.udp.closed.load(Relaxed) {
            let mut video = None;
            let mut has_high;
            let mut mtu_acks = Vec::new();
            let mut fec_telem = Vec::new();
            let mut endpoint_changed = false;
            let mut session_reset = false;
            {
                let mut q = self.udp.q.lock().unwrap();
                if q.gen != self.gen {
                    self.gen = q.gen;
                    self.history.clear();
                    self.order.clear();
                    self.sound.clear();
                    self.extra_rows = 0.0;
                    self.train = None;
                    self.last_frame_id = 0;
                    self.last_client_delivered = 0;
                    self.last_send = None;
                    self.pace_next = None;
                    self.pmtud.reset();
                    self.fec.reset(Instant::now());
                    session_reset = true;
                }
                if q.endpoint_gen != self.endpoint_gen {
                    self.endpoint_gen = q.endpoint_gen;
                    endpoint_changed = true;
                }
                if !q.mtu_acks.is_empty() {
                    mtu_acks = std::mem::take(&mut q.mtu_acks);
                }
                if !q.fec_telem.is_empty() {
                    fec_telem = std::mem::take(&mut q.fec_telem);
                }
                has_high = q.has_high();
                if !has_high {
                    video = q.video.pop_front();
                }
                self.train = q.train.take().or(self.train);
                let pmtud_due = endpoint_changed
                    || !mtu_acks.is_empty()
                    || self
                        .pmtud
                        .next_timer_wait(Instant::now())
                        .is_some_and(|d| d.is_zero());
                if !has_high && video.is_none() && self.train.is_none() && !pmtud_due {
                    // Idle: wait for work, the next heartbeat, or the next PMTUD probe timer.
                    let mut wait = match self.last_send {
                        Some(t) if self.last_frame_id != 0 => {
                            Duration::from_millis(20).saturating_sub(t.elapsed()).max(Duration::from_millis(1))
                        }
                        _ => Duration::from_millis(50),
                    };
                    if let Some(pw) = self.pmtud.next_timer_wait(Instant::now()) {
                        wait = wait.min(pw.max(Duration::from_millis(1)));
                    }
                    if !q.wake {
                        q = self.udp.cv.wait_timeout(q, wait).unwrap().0;
                    }
                    q.wake = false;
                    has_high = false;
                }
            }
            let raw_pace = self.udp.pace_mbps.load(Relaxed);
            self.mbps = if raw_pace == 0 {
                0
            } else {
                raw_pace.max(MIN_PACE_MBPS)
            };
            if session_reset {
                self.set_df(false);
            }
            if endpoint_changed {
                self.pmtud.reset();
                self.set_df(false);
                self.pmtud.start(Instant::now());
            }
            if !mtu_acks.is_empty() {
                let (_, cur) = self.udp.target();
                let now = Instant::now();
                for (probe_id, udp_len, tok) in mtu_acks {
                    if tok != cur || cur == 0 {
                        continue;
                    }
                    if let Some(new_udp) = self.pmtud.on_ack(probe_id, udp_len as usize, now) {
                        log(format!(
                            "host UDP: PMTUD active payload {new_udp} B (video {} B, IPv4 MTU {} B)",
                            new_udp - VIDEO_HEADER,
                            new_udp + 28
                        ));
                    }
                }
            }
            if !fec_telem.is_empty() {
                let (_, cur) = self.udp.target();
                let now = Instant::now();
                for (exp, miss, tok) in fec_telem {
                    if tok == cur && cur != 0 {
                        self.fec.on_telemetry(exp, miss, now);
                    }
                }
            }
            self.poll_pmtud();
            if has_high {
                self.drain_high();
            }
            if let Some(job) = video {
                self.process_video(job);
            } else if let (Some((id, kbps)), true, (Some(to), cur)) = (self.train, self.last_frame_id != 0, self.udp.target()) {
                self.train = None;
                self.process_train(id, kbps, &to, cur);
            }
            if self.last_frame_id != 0 && self.last_send.is_some_and(|t| t.elapsed() >= Duration::from_millis(20)) {
                self.heartbeat();
            }
        }
    }

    /// Absolute byte-based schedule with 48 KB of burst credit. Windows sleeps on multi-ms waits
    /// and yields before spinning on short sub-ms tails so `host-udp-tx` doesn't preempt
    /// `host-video`; macOS sleeps up to 2 ms because its timers are fine enough.
    fn charge(&mut self, wire: usize, allow_wait: bool) {
        if self.mbps == 0 {
            return;
        }
        let now = Instant::now();
        let burst = Duration::from_nanos(49_152 * 8_000 / self.mbps);
        let floor = now.checked_sub(burst).unwrap_or(now);
        let next = match self.pace_next {
            Some(t) if t >= floor => t,
            _ => floor,
        };
        let next = next + Duration::from_nanos(wire as u64 * 8_000 / self.mbps);
        self.pace_next = Some(next);
        if !allow_wait || next <= now {
            return;
        }
        let wait = next - now;
        #[cfg(windows)]
        if wait >= Duration::from_micros(250) {
            if wait > Duration::from_micros(1_200) {
                std::thread::sleep(wait - Duration::from_micros(600));
            }
            while Instant::now() < next {
                if next.saturating_duration_since(Instant::now()) > Duration::from_micros(150) {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        }
        #[cfg(not(windows))]
        if wait >= Duration::from_micros(80) {
            std::thread::sleep(wait.min(Duration::from_millis(2)));
        }
    }

    fn write_fragment(dst: &mut [u8], e: &Entry, idx: usize) -> usize {
        match &e.layout {
            FrameLayout::Video {
                chunk_size,
                small,
                has_fec,
            } => {
                let start = idx * *chunk_size;
                let end = (start + *chunk_size).min(e.data.len());
                let n = end.saturating_sub(start);
                let flags = e.flags
                    | (if *small { VIDEO_F_SMALL } else { 0 })
                    | (if *has_fec { VID_F_FEC } else { 0 });
                dst[0..2].copy_from_slice(&MAGIC.to_le_bytes());
                dst[2] = U_VIDEO;
                dst[3] = flags;
                dst[4..8].copy_from_slice(&e.token.to_le_bytes());
                dst[8..12].copy_from_slice(&e.frame_id.to_le_bytes());
                dst[12..14].copy_from_slice(&(idx as u16).to_le_bytes());
                dst[14..16].copy_from_slice(&(e.count as u16).to_le_bytes());
                dst[16..24].copy_from_slice(&e.capture_us.to_le_bytes());
                dst[VIDEO_HEADER..VIDEO_HEADER + n].copy_from_slice(&e.data[start..end]);
                VIDEO_HEADER + n
            }
            FrameLayout::PyroAlf {
                plan,
                has_uep_fec,
                has_crit_dup,
                ..
            } => {
                let p = plan.packets[idx];
                let n = p.len();
                let flags = (if e.is_key() { PYRO_F_KEY } else { 0 })
                    | (if p.critical { PYRO_F_CRITICAL } else { 0 })
                    | (if p.has_seq_hdr { PYRO_F_HAS_SEQ_HDR } else { 0 })
                    | (if *has_uep_fec || *has_crit_dup { PYRO_F_FEC } else { 0 })
                    | (if plan.partial_ok { PYRO_F_PARTIAL_OK } else { 0 });
                dst[0..2].copy_from_slice(&MAGIC.to_le_bytes());
                dst[2] = U_PYRO_BLK;
                dst[3] = flags;
                dst[4..8].copy_from_slice(&e.token.to_le_bytes());
                dst[8..12].copy_from_slice(&e.frame_id.to_le_bytes());
                dst[12..14].copy_from_slice(&(idx as u16).to_le_bytes());
                dst[14..16].copy_from_slice(&(e.count as u16).to_le_bytes());
                dst[16..18].copy_from_slice(&plan.crit_pkts.to_le_bytes());
                dst[18..20].copy_from_slice(&p.blocks.to_le_bytes());
                dst[20..24].copy_from_slice(&plan.total_blocks.to_le_bytes());
                dst[24..32].copy_from_slice(&e.capture_us.to_le_bytes());
                dst[PYRO_BLK_HEADER..PYRO_BLK_HEADER + n].copy_from_slice(&e.data[p.start..p.end]);
                PYRO_BLK_HEADER + n
            }
        }
    }

    /// Writes a `U_PYRO_BLK` packet padded with `PYRO_F_PADDED` (`2 B valid_len + payload + zero pad`)
    /// to an exact `seg_size` for Windows USO/URO batching.
    fn write_pyro_alf_padded(dst: &mut [u8], e: &Entry, idx: usize, seg_size: usize) -> usize {
        let FrameLayout::PyroAlf {
            plan,
            has_uep_fec,
            has_crit_dup,
            ..
        } = &e.layout
        else {
            unreachable!();
        };
        let p = plan.packets[idx];
        let n = p.len();
        debug_assert!(PYRO_BLK_HEADER + 2 + n <= seg_size);
        let flags = (if e.is_key() { PYRO_F_KEY } else { 0 })
            | (if p.critical { PYRO_F_CRITICAL } else { 0 })
            | (if p.has_seq_hdr { PYRO_F_HAS_SEQ_HDR } else { 0 })
            | (if *has_uep_fec || *has_crit_dup { PYRO_F_FEC } else { 0 })
            | (if plan.partial_ok { PYRO_F_PARTIAL_OK } else { 0 })
            | PYRO_F_PADDED;
        dst[0..2].copy_from_slice(&MAGIC.to_le_bytes());
        dst[2] = U_PYRO_BLK;
        dst[3] = flags;
        dst[4..8].copy_from_slice(&e.token.to_le_bytes());
        dst[8..12].copy_from_slice(&e.frame_id.to_le_bytes());
        dst[12..14].copy_from_slice(&(idx as u16).to_le_bytes());
        dst[14..16].copy_from_slice(&(e.count as u16).to_le_bytes());
        dst[16..18].copy_from_slice(&plan.crit_pkts.to_le_bytes());
        dst[18..20].copy_from_slice(&p.blocks.to_le_bytes());
        dst[20..24].copy_from_slice(&plan.total_blocks.to_le_bytes());
        dst[24..32].copy_from_slice(&e.capture_us.to_le_bytes());
        dst[PYRO_BLK_HEADER..PYRO_BLK_HEADER + 2].copy_from_slice(&(n as u16).to_le_bytes());
        dst[PYRO_BLK_HEADER + 2..PYRO_BLK_HEADER + 2 + n]
            .copy_from_slice(&e.data[p.start..p.end]);
        let pad_start = PYRO_BLK_HEADER + 2 + n;
        if pad_start < seg_size {
            dst[pad_start..seg_size].fill(0);
        }
        seg_size
    }

    #[allow(clippy::too_many_arguments)]
    fn send_fec_group(
        &mut self,
        e: &Entry,
        chunk_size: usize,
        group_start: usize,
        stride: usize,
        group_k: usize,
        parity_count: usize,
        to: &Target,
        paced: bool,
    ) -> SendResult {
        if group_k < 2 || parity_count == 0 {
            return SendResult::Ok;
        }
        let need = parity_count * chunk_size;
        if self.fec_buf.len() < need {
            self.fec_buf.resize(need, 0);
        }
        let mut shards: Vec<&[u8]> = Vec::with_capacity(group_k);
        for local in 0..group_k {
            let frag_idx = group_start + local * stride;
            let start = frag_idx * chunk_size;
            let end = (start + chunk_size).min(e.data.len());
            shards.push(&e.data[start..end]);
        }
        encode_parity(&shards, chunk_size, parity_count, &mut self.fec_buf[..need]);

        let last_len = if e.count == 1 {
            e.data.len()
        } else {
            e.data.len().saturating_sub((e.count - 1) * chunk_size)
        };
        let pkt_len = FEC_HEADER + chunk_size;
        let fec_flags = fec_flags_encode(e.is_key(), false, stride);
        for r in 0..parity_count {
            self.scratch[0..2].copy_from_slice(&MAGIC.to_le_bytes());
            self.scratch[2] = U_LAN_FEC;
            self.scratch[3] = fec_flags;
            self.scratch[4..8].copy_from_slice(&e.token.to_le_bytes());
            self.scratch[8..12].copy_from_slice(&e.frame_id.to_le_bytes());
            self.scratch[12..14].copy_from_slice(&(group_start as u16).to_le_bytes());
            self.scratch[14..16].copy_from_slice(&(group_k as u16).to_le_bytes());
            self.scratch[16] = r as u8;
            self.scratch[17] = parity_count as u8;
            self.scratch[18..20].copy_from_slice(&(e.count as u16).to_le_bytes());
            self.scratch[20..22].copy_from_slice(&(chunk_size as u16).to_le_bytes());
            self.scratch[22..24].copy_from_slice(&(last_len as u16).to_le_bytes());
            self.scratch[24..32].copy_from_slice(&e.capture_us.to_le_bytes());
            self.scratch[FEC_HEADER..pkt_len]
                .copy_from_slice(&self.fec_buf[r * chunk_size..(r + 1) * chunk_size]);
            let pkt = std::mem::take(&mut self.scratch);
            let res = self.udp.send_raw(&pkt[..pkt_len], to);
            self.scratch = pkt;
            if res == SendResult::MsgTooLong {
                self.on_data_emsgsize(pkt_len);
                return SendResult::MsgTooLong;
            }
            self.charge(pkt_len + 42, paced);
        }
        SendResult::Ok
    }

    /// Emits UEP GF(256) RS parity shards (`FEC_F_PYRO_ALF`) protecting PyroWave's critical
    /// Level 4 prefix `0..crit_pkts`. Each variable-length ALF packet is encoded as
    /// `[u16 LE valid_len | raw_bytes | zero_pad]` to `shard_len` so exact lengths recover in 0 RTT.
    fn send_pyro_crit_fec(
        &mut self,
        e: &Entry,
        plan: &AlfPlan,
        shard_len: usize,
        parity_count: usize,
        to: &Target,
    ) -> SendResult {
        let crit = (plan.crit_pkts as usize).min(e.count).min(FEC_MAX_DATA_SHARDS);
        if crit < 2 || parity_count == 0 || shard_len < 3 {
            return SendResult::Ok;
        }
        let mut padded_crit = vec![0u8; crit * shard_len];
        for i in 0..crit {
            let p = plan.packets[i];
            let n = p.len();
            let dst = &mut padded_crit[i * shard_len..(i + 1) * shard_len];
            dst[0..2].copy_from_slice(&(n as u16).to_le_bytes());
            dst[2..2 + n].copy_from_slice(&e.data[p.start..p.end]);
        }
        let shards: Vec<&[u8]> = (0..crit)
            .map(|i| &padded_crit[i * shard_len..(i + 1) * shard_len])
            .collect();
        let need = parity_count * shard_len;
        if self.fec_buf.len() < need {
            self.fec_buf.resize(need, 0);
        }
        encode_parity(&shards, shard_len, parity_count, &mut self.fec_buf[..need]);

        let pkt_len = FEC_HEADER + shard_len;
        let fec_flags = fec_flags_encode(e.is_key(), true, 1);
        for r in 0..parity_count {
            self.scratch[0..2].copy_from_slice(&MAGIC.to_le_bytes());
            self.scratch[2] = U_LAN_FEC;
            self.scratch[3] = fec_flags;
            self.scratch[4..8].copy_from_slice(&e.token.to_le_bytes());
            self.scratch[8..12].copy_from_slice(&e.frame_id.to_le_bytes());
            self.scratch[12..14].copy_from_slice(&0u16.to_le_bytes());
            self.scratch[14..16].copy_from_slice(&(crit as u16).to_le_bytes());
            self.scratch[16] = r as u8;
            self.scratch[17] = parity_count as u8;
            self.scratch[18..20].copy_from_slice(&(e.count as u16).to_le_bytes());
            self.scratch[20..22].copy_from_slice(&(shard_len as u16).to_le_bytes());
            // For FEC_F_PYRO_ALF, `last_len` carries `crit_pkts` so the receiver can initialize AlfAsm even if pkt 0 was lost.
            self.scratch[22..24].copy_from_slice(&plan.crit_pkts.to_le_bytes());
            self.scratch[24..32].copy_from_slice(&e.capture_us.to_le_bytes());
            self.scratch[FEC_HEADER..pkt_len]
                .copy_from_slice(&self.fec_buf[r * shard_len..(r + 1) * shard_len]);
            let pkt = std::mem::take(&mut self.scratch);
            let res = self.udp.send_raw(&pkt[..pkt_len], to);
            self.scratch = pkt;
            if res == SendResult::MsgTooLong {
                self.on_data_emsgsize(pkt_len);
                return SendResult::MsgTooLong;
            }
            self.charge(pkt_len + 42, false);
        }
        SendResult::Ok
    }

    fn send_fragment(&mut self, e: &Entry, idx: usize, to: &Target) -> (usize, SendResult) {
        let len = Self::write_fragment(&mut self.scratch, e, idx);
        let pkt = std::mem::take(&mut self.scratch);
        let res = self.udp.send_raw(&pkt[..len], to);
        self.scratch = pkt;
        if res == SendResult::MsgTooLong {
            self.on_data_emsgsize(len);
        }
        (len, res)
    }

    fn send_uso_batch(
        &mut self,
        to: &Target,
        total_bytes: usize,
        seg_count: usize,
        seg_size: usize,
    ) -> SendResult {
        let buf = &self.uso_batch[..total_bytes];
        if seg_count >= 2 && self.uso.is_supported() && to.seal.is_none() {
            for attempt in 0..4 {
                match self
                    .uso
                    .send_batch(&self.udp.sock, to.addr, buf, seg_size as u16)
                {
                    Ok(()) => return SendResult::Ok,
                    Err(e) if attempt < 3 && e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_micros(50));
                    }
                    Err(e) if is_msg_too_long(&e) => {
                        self.on_data_emsgsize(seg_size);
                        return SendResult::MsgTooLong;
                    }
                    Err(e) => {
                        log(format!("host UDP: USO fallback to send_to ({e})"));
                        break;
                    }
                }
            }
        }
        // Fallback: deliver every segment individually so no packets are ever lost.
        for chunk in buf.chunks(seg_size) {
            if self.udp.send_raw(chunk, to) == SendResult::MsgTooLong {
                self.on_data_emsgsize(chunk.len());
                return SendResult::MsgTooLong;
            }
        }
        SendResult::Ok
    }

    /// Whether `bytes` more may be sent again: half the bitrate at most, and no more at once than a fifth
    /// of a second of it. A full link loses that too. (The viewer asks again.)
    fn may_resend(&mut self, bytes: usize) -> bool {
        let per_us = self.udp.far_kbps.load(Relaxed) as f64 / 8_000.0;
        if self.udp.far_rtt_us.load(Relaxed) == 0 || per_us == 0.0 {
            return true;
        }
        let (now, most) = (now_us(), (per_us * 200_000.0).max(20_000.0));
        let (left, then) = self.resend;
        self.resend = ((left + now.saturating_sub(then) as f64 * per_us * 0.5).min(most), now);
        self.resend.0 >= bytes as f64
    }

    /// The repair packets of a frame just sent.
    fn send_repair(&mut self, e: &Entry, to: &Target) {
        let blocks = uulan_core::fec::blocks(e.count);
        let loss = self.udp.loss_ppm.load(Relaxed) as f64 / 1e6;
        let k = e.count.div_ceil(blocks);
        let key = e.flags & VIDEO_F_KEY != 0;
        let mut rows = uulan_core::fec::rows_for(k, loss, key, self.udp.far_rtt_us.load(Relaxed));
        if !self.udp.full.load(Relaxed) {
            rows = (rows + self.extra_rows.round() as usize).min(uulan_core::fec::most_rows(k, loss));
        }
        self.pad = (self.pad + k as f64 * self.udp.pad_ppm.load(Relaxed) as f64 / 1e6).min(8.0);
        let rows = (rows + self.pad as usize).min(k.max(2)).min(uulan_core::fec::MAX_ROWS);
        self.pad = self.pad.fract();
        // One frame in 250 asked for is fine; fewer where that takes long.
        let far = uulan_core::fec::trips(self.udp.far_rtt_us.load(Relaxed));
        self.extra_rows = (self.extra_rows - 0.002 / (far * far)).max(0.0);
        self.udp.extra_ppm.store((self.extra_rows * 1e6) as u64, Relaxed);
        if blocks > u8::MAX as usize || e.data.is_empty() {
            return;
        }
        let unit = e.unit();
        let flags = e.flags | if unit == SMALL_PAYLOAD { VIDEO_F_SMALL } else { 0 };
        for (i, p) in uulan_core::fec::repair(&e.data, unit, rows).iter().enumerate() {
            let mut w = Writer::with_capacity(32 + p.len());
            w.udp_header(U_FEC, flags, e.token)
                .u32(e.frame_id)
                .u16(i as u16)
                .u16(e.count as u16)
                .u64(e.capture_us)
                .u8(blocks as u8)
                .u8(rows as u8)
                .u32(e.data.len() as u32)
                .bytes(p);
            self.udp.send_raw(&w.0, to);
            self.udp.stats.repair_bytes.fetch_add(p.len() as u64, Relaxed);
            self.charge(w.0.len() + 42, true);
        }
    }

    /// 20 ms of packets at `kbps`, one after the other. Over a link that carries less they arrive
    /// further apart.
    fn process_train(&mut self, id: u32, kbps: u32, to: &Target, token: u32) {
        self.mbps = (kbps as u64).div_ceil(1000).max(MIN_PACE_MBPS);
        let count = (kbps as usize * 20 / (PROBE_BYTES * 8)).clamp(15, 160);
        // (No burst at the start.)
        self.pace_next = Some(Instant::now());
        for i in 0..count {
            let mut w = Writer::with_capacity(PROBE_BYTES);
            w.udp_header(U_PROBE, 0, token).u32(id).u16(i as u16).u16(count as u16);
            w.0.resize(PROBE_BYTES, 0);
            self.udp.send_raw(&w.0, to);
            self.charge(PROBE_BYTES + 42, i + 1 < count);
        }
    }

    /// After each AUDIO_GROUP sound packets: one to replace any of them.
    fn send_sound_repair(&mut self, to: &Target, token: u32) {
        let Some(&(last, _)) = self.sound.back() else { return };
        if last as usize % AUDIO_GROUP != 0 || self.sound.len() < AUDIO_GROUP {
            return;
        }
        let group = self.sound.range(self.sound.len() - AUDIO_GROUP..);
        let first = last.wrapping_sub(AUDIO_GROUP as u32 - 1);
        if group.clone().next().is_some_and(|(s, _)| *s != first) {
            return;
        }
        let mut sum = vec![0u8; group.clone().map(|(_, p)| p.len() - 8).max().unwrap_or(0)];
        for (_, p) in group {
            sum.iter_mut().zip(&p[8..]).for_each(|(s, b)| *s ^= b);
        }
        let mut w = Writer::with_capacity(16 + sum.len());
        w.udp_header(U_AUDIO_FEC, 0, token).u32(first).u8(AUDIO_GROUP as u8).bytes(&sum);
        self.udp.send_raw(&w.0, to);
    }

    fn drain_high(&mut self) {
        let (nacks, audio, audio_nacks) = {
            let mut q = self.udp.q.lock().unwrap();
            (std::mem::take(&mut q.nacks), std::mem::take(&mut q.audio), std::mem::take(&mut q.audio_nacks))
        };
        let (Some(to), cur) = self.udp.target() else { return };
        if cur == 0 {
            return;
        }
        for (seq, tok) in audio_nacks {
            if let Some((_, pkt)) = self.sound.iter().find(|(s, _)| *s == seq && tok == cur) {
                self.udp.send_raw(pkt, &to);
            }
        }
        for (seq, pkt, tok) in audio {
            if tok == cur {
                self.udp.send_raw(&pkt, &to);
                if self.sound.len() == SOUND_HISTORY {
                    self.sound.pop_front();
                }
                self.sound.push_back((seq, pkt));
                if self.udp.sends_repair() {
                    self.send_sound_repair(&to, cur);
                }
            }
        }
        let mut retrans = 0u64;
        let mut deduped = 0u64;
        let mut bytes = 0usize;
        let now = now_us();
        let now_inst = Instant::now();
        let dedupe = self.udp.rtt_us.load(Relaxed).clamp(RTX_DEDUPE_US, RTX_DEDUPE_MAX_US);
        let fresh = |e: &Entry, i: usize, deduped: &mut u64| {
            let t = e.rtx_at[i].get();
            if t != 0 && now.saturating_sub(t) < dedupe {
                *deduped += 1;
                return false;
            }
            e.rtx_at[i].set(now);
            true
        };
        for (fid, mut idx, tok) in nacks {
            if tok != cur {
                continue;
            }
            let Some(e) = self.history.get(&fid).cloned() else { continue };
            if e.token != cur {
                continue;
            }
            // Feed NACK loss immediately into adaptive FEC / tail-duplication controller.
            let nack_pkts = if idx.is_empty() { e.count } else { idx.len() };
            self.fec.on_nack(nack_pkts, now_inst);
            // Passive PMTUD blackhole detection: repeated full-body NACKs on oversized frames
            // mean an intermediate hop is silently dropping packets above its MTU.
            let full_body_loss =
                idx.is_empty() || (e.count >= 2 && idx.len() >= e.count.saturating_sub(1));
            if let Some(old) = self.pmtud.on_oversized_nack(
                e.frame_id,
                e.max_payload(),
                full_body_loss,
                now_inst,
            ) {
                self.set_df(false);
                log(format!(
                    "host UDP: PMTUD blackhole suspected at {old} B, falling back to {BASE_UDP_PAYLOAD} B"
                ));
            }
            // Don't retransmit obsolete oversized fragments after a blackhole fallback.
            if e.exceeds_active_mtu(self.pmtud.active_udp_payload()) {
                continue;
            }
            // For intra-only streams (PyroWave: every frame is `key == true`), skip retransmitting
            // frames already superseded by 2+ newer keyframes so obsolete repairs don't clog the link.
            if e.is_key()
                && self.last_frame_id.saturating_sub(fid) >= 2
                && self.history.get(&self.last_frame_id).is_some_and(|n| n.is_key())
            {
                continue;
            }
            let limit = e.sent.get();
            if limit == 0 {
                continue;
            }
            let est_payload = e.max_payload();
            if idx.is_empty() {
                let pace = limit * est_payload > 4 * MAX_PAYLOAD;
                for i in 0..limit {
                    if !self.may_resend(e.unit()) {
                        break;
                    }
                    if !fresh(&e, i, &mut deduped) {
                        continue;
                    }
                    let (len, res) = self.send_fragment(&e, i, &to);
                    if res == SendResult::MsgTooLong {
                        break;
                    }
                    (retrans, bytes) = (retrans + 1, bytes + len);
                    self.resend.0 -= len as f64;
                    self.charge(len + 42, pace);
                }
            } else {
                // UEP priority: for PyroWave ALF frames, retransmit critical Level 4 packets first.
                let crit = e.crit_pkts();
                if crit > 0 && idx.len() > 1 {
                    idx.sort_by_key(|&i| ((i as usize) >= crit, i));
                }
                let pace = idx.len() * est_payload > 4 * MAX_PAYLOAD;
                // On a far link one that gets lost again costs another round trip: a few go twice.
                let twice = self.udp.far_rtt_us.load(Relaxed) != 0 && idx.len() <= 8;
                if twice && e.rtx_at.iter().all(|t| t.get() == 0) {
                    self.extra_rows = (self.extra_rows + 0.5).min(MAX_EXTRA_ROWS);
                }
                let mut again = Vec::new();
                for i in idx {
                    if !self.may_resend(e.unit()) {
                        break;
                    }
                    if (i as usize) < limit && fresh(&e, i as usize, &mut deduped) {
                        let (len, res) = self.send_fragment(&e, i as usize, &to);
                        if res == SendResult::MsgTooLong {
                            break;
                        }
                        (retrans, bytes) = (retrans + 1, bytes + len);
                        self.resend.0 -= len as f64;
                        self.charge(len + 42, pace);
                        if twice {
                            again.push(i as usize);
                        }
                    }
                }
                for i in again {
                    if !self.may_resend(e.unit()) {
                        break;
                    }
                    let (len, res) = self.send_fragment(&e, i, &to);
                    if res == SendResult::MsgTooLong {
                        break;
                    }
                    bytes += len;
                    self.resend.0 -= len as f64;
                    self.charge(len + 42, false);
                }
            }
        }
        if retrans > 0 {
            self.udp.stats.retransmits.fetch_add(retrans, Relaxed);
            self.udp.stats.resent_bytes.fetch_add(bytes as u64, Relaxed);
        }
        if deduped > 0 {
            self.udp.stats.retx_deduped.fetch_add(deduped, Relaxed);
        }
    }

    fn process_video(&mut self, job: VideoJob) {
        let total = job.data.len() as i64;
        let (to, cur, pyrowave, client_caps) = self.udp.target_with_caps();
        let (Some(to), true) = (to, cur != 0 && job.token == cur) else {
            self.udp.backlog.fetch_sub(total, Relaxed);
            return;
        };
        let now_inst = Instant::now();
        let small = self.udp.small.load(Relaxed);
        let active_udp = if small {
            VIDEO_HEADER + SMALL_PAYLOAD
        } else {
            self.pmtud.active_udp_payload()
        };
        let client_fec = (client_caps & U_HELLO_F_FEC) != 0;
        let client_fec_interleaved = (client_caps & U_HELLO_F_FEC_INTERLEAVED) != 0;
        let client_pyro_alf = (client_caps & U_HELLO_F_PYROWAVE_ALF) != 0;
        let client_pyro_padded = (client_caps & U_HELLO_F_PYRO_PADDED) != 0;
        let use_pyro_uso = self.uso.is_supported() && client_pyro_padded;

        // P1b: PyroWave block-aligned ALF when both ends support it and bitstream fits cleanly.
        let mut alf_plan = if pyrowave && client_pyro_alf {
            // Reserve 2 bytes for PYRO_F_PADDED valid_len prefix (and UEP FEC valid_len prefix).
            let pad_reserve = if use_pyro_uso || (client_fec && client_fec_interleaved) {
                2
            } else {
                0
            };
            let max_pyro_payload = if small {
                SMALL_PAYLOAD.saturating_sub(8 + pad_reserve)
            } else {
                active_udp
                    .saturating_sub(PYRO_BLK_HEADER + pad_reserve)
                    .max(MAX_PAYLOAD.saturating_sub(8 + pad_reserve))
            };
            packetize_pyrowave(&job.data, max_pyro_payload)
        } else {
            None
        };

        // #3C Scalable High-Frequency Tail-Drop: when a newer frame is already queued or send
        // backlog exceeds 12 ms on a `partial_ok` full PyroWave keyframe, proactively drop the
        // lowest-priority high-frequency tail packets while keeping all Level 4 critical blocks
        // and > 91% of total blocks so the viewer decodes cleanly via `allow_partial` with 0 NACKs.
        let mut dropped_tail_bytes = 0i64;
        if let Some(plan) = alf_plan.as_mut() {
            if plan.partial_ok && plan.packets.len() > plan.crit_pkts as usize {
                let queued_newer = !self.udp.q.lock().unwrap().video.is_empty();
                let congested = queued_newer || self.udp.backlog_us() >= 12_000;
                if congested {
                    let keep = select_scalable_prefix(plan, 91);
                    if keep < plan.packets.len() {
                        dropped_tail_bytes = plan.packets[keep..]
                            .iter()
                            .map(|p| p.len() as i64)
                            .sum();
                        plan.packets.truncate(keep);
                    }
                }
            }
        }
        if dropped_tail_bytes > 0 {
            self.udp.backlog.fetch_sub(dropped_tail_bytes, Relaxed);
        }

        let (layout, count) = if let Some(plan) = alf_plan {
            let max_pkt_payload = plan.packets.iter().map(|p| p.len()).max().unwrap_or(0);
            let cnt = plan.packets.len();
            let crit = (plan.crit_pkts as usize).min(cnt);
            let max_crit_payload = plan.packets[..crit]
                .iter()
                .map(|p| p.len())
                .max()
                .unwrap_or(0);
            let has_uep_fec = client_fec
                && client_fec_interleaved
                && crit >= 2
                && (2 + max_crit_payload) <= active_udp.saturating_sub(FEC_HEADER)
                && self.fec.uep_crit_parity(crit, now_inst) > 0;
            let has_crit_dup = !has_uep_fec
                && crit > 0
                && cnt > crit
                && ((crit <= 2 && cnt >= 4) || self.fec.loss_rate(now_inst) > 0.0);
            (
                FrameLayout::PyroAlf {
                    plan,
                    max_pkt_payload,
                    has_uep_fec,
                    has_crit_dup,
                },
                cnt,
            )
        } else {
            let est_chunk = if small {
                SMALL_PAYLOAD
            } else {
                self.pmtud.active_video_payload()
            };
            let est_count = job.data.len().div_ceil(est_chunk).max(1);
            let want_fec = !self.udp.sends_repair()
                && client_fec
                && est_count >= 2
                && self
                    .fec
                    .parity_for_group(est_count.min(FEC_MAX_DATA_SHARDS), job.flags & VIDEO_F_KEY != 0, now_inst)
                    > 0;
            // Reserve 8 extra bytes when FEC is active so U_FEC (32 B header) never exceeds MTU;
            // under T_SMALL_PACKETS keep SMALL_PAYLOAD (32 + 1176 = 1208 B, still fits 1280 MTU).
            let chunk_size = if small {
                SMALL_PAYLOAD
            } else if want_fec {
                active_udp
                    .saturating_sub(FEC_HEADER)
                    .max(MAX_PAYLOAD.saturating_sub(8))
            } else {
                est_chunk
            };
            let cnt = job.data.len().div_ceil(chunk_size).max(1);
            if cnt > u16::MAX as usize {
                self.udp.backlog.fetch_sub(total, Relaxed);
                return;
            }
            (
                FrameLayout::Video {
                    chunk_size,
                    small,
                    has_fec: want_fec && cnt >= 2,
                },
                cnt,
            )
        };

        let tx_start = now_us();
        let encode_done_us = job.encode_done_us;
        let tx_queue_us = if encode_done_us != 0 {
            tx_start
                .saturating_sub(encode_done_us)
                .min(u32::MAX as u64) as u32
        } else {
            0
        };
        let encode_us = job.encode_us;
        let cap_wait_us = job.cap_wait_us;
        let e = Rc::new(Entry {
            data: job.data,
            flags: job.flags,
            capture_us: job.capture_us,
            frame_id: job.frame_id,
            token: job.token,
            layout,
            count,
            sent: Cell::new(0),
            sent_us: tx_start,
            rtx_at: vec![Cell::new(0); count],
        });
        if e.flags & VIDEO_F_KEY != 0 && self.udp.full.load(Relaxed) {
            // The picture goes on from here: over a full link nothing from before is sent again.
            self.history.clear();
            self.order.clear();
        }
        // In the history before packet 0, so mid-frame NACKs for sent fragments are served.
        self.history.insert(e.frame_id, e.clone());
        self.order.push_back(e.frame_id);
        let far_rtt = self.udp.far_rtt_us.load(Relaxed);
        // (The viewer asks up to three times.)
        let keep_us = if far_rtt == 0 { 0 } else { (4 * far_rtt + 200_000).min(2_000_000) };
        while self.order.len() > HISTORY {
            let old = self.order[0];
            let wanted = self.history.get(&old).is_some_and(|o| tx_start.saturating_sub(o.sent_us) < keep_us);
            if wanted && self.order.len() <= FAR_HISTORY {
                break;
            }
            self.order.pop_front();
            self.history.remove(&old);
        }
        // A far link's narrowest part may be slow: nothing goes out faster than the rate for it.
        let paced = ((total - dropped_tail_bytes).max(0) as usize) > 16 * MAX_PAYLOAD || far_rtt != 0;
        let mut unsent = total - dropped_tail_bytes;
        let mut send_aborted = false;

        match &e.layout {
            FrameLayout::PyroAlf {
                plan,
                has_uep_fec,
                has_crit_dup,
                ..
            } => {
                let crit = (plan.crit_pkts as usize).min(count);
                let has_uep_fec = *has_uep_fec;
                let has_crit_dup = *has_crit_dup;
                // #1 Fast-start band emission: flush critical Level 4 prefix immediately without
                // pacing wait so packet 0 reaches the viewer's zero-reassembly decoder right away.
                let mut i = 0usize;
                while i < count && !send_aborted {
                    // #5 Fixed-stride USO batching for PyroWave ALF when viewer supports PYRO_F_PADDED.
                    let in_crit = i < crit;
                    let region_end = if in_crit { crit } else { count };
                    let batch_cap = (USO_TARGET_BATCH_BYTES / active_udp.max(1)).clamp(1, USO_MAX_SEGS);
                    let batch_end = (i + batch_cap).min(region_end);
                    let uso_seg = if use_pyro_uso && to.seal.is_none() && batch_end > i + 1 {
                        compute_uso_batch_seg_size(&plan.packets, i, batch_end, active_udp)
                    } else {
                        None
                    };
                    if let Some(seg_size) = uso_seg {
                        let n_segs = batch_end - i;
                        let mut pos = 0usize;
                        let mut batch_payload = 0i64;
                        let mut batch_wire = 0usize;
                        for k in i..batch_end {
                            let len = Self::write_pyro_alf_padded(
                                &mut self.uso_batch[pos..],
                                &e,
                                k,
                                seg_size,
                            );
                            pos += len;
                            batch_payload += plan.packets[k].len() as i64;
                            batch_wire += len + 42;
                        }
                        let res = self.send_uso_batch(&to, pos, n_segs, seg_size);
                        if res == SendResult::MsgTooLong {
                            send_aborted = true;
                            break;
                        }
                        e.sent.set(batch_end);
                        unsent -= batch_payload;
                        self.udp.backlog.fetch_sub(batch_payload, Relaxed);
                        if paced && !in_crit && batch_end < count {
                            let has_high = {
                                let q = self.udp.q.lock().unwrap();
                                !q.nacks.is_empty() || !q.audio.is_empty()
                            };
                            if has_high {
                                self.drain_high();
                            }
                            self.charge(batch_wire, true);
                        } else {
                            self.charge(batch_wire, false);
                        }
                        i = batch_end;
                    } else {
                        let (len, res) = self.send_fragment(&e, i, &to);
                        if res == SendResult::MsgTooLong {
                            send_aborted = true;
                            break;
                        }
                        e.sent.set(i + 1);
                        let payload = (len - PYRO_BLK_HEADER) as i64;
                        unsent -= payload;
                        self.udp.backlog.fetch_sub(payload, Relaxed);
                        if paced && !in_crit {
                            if (i + 1) % 4 == 0 && i + 1 < count {
                                let has_high = {
                                    let q = self.udp.q.lock().unwrap();
                                    q.has_high()
                                };
                                if has_high {
                                    self.drain_high();
                                }
                            }
                            self.charge(len + 42, i + 1 < count);
                        } else {
                            self.charge(len + 42, false);
                        }
                        i += 1;
                    }
                }
                if !send_aborted {
                    // #3B Layered UEP-FEC: emit RS parity shards for multi-packet Level 4 critical
                    // prefix at frame end (combining RS erasure coding with temporal burst spacing).
                    let mut uep_fec_sent = false;
                    if has_uep_fec && crit >= 2 {
                        let max_crit_payload = plan.packets[..crit]
                            .iter()
                            .map(|p| p.len())
                            .max()
                            .unwrap_or(0);
                        let shard_len = 2 + max_crit_payload;
                        let r = self.fec.uep_crit_parity(crit, now_inst);
                        if r > 0 && shard_len <= active_udp.saturating_sub(FEC_HEADER) {
                            if self.send_pyro_crit_fec(&e, plan, shard_len, r, &to)
                                == SendResult::MsgTooLong
                            {
                                send_aborted = true;
                            } else {
                                uep_fec_sent = true;
                            }
                        }
                    }
                    // Fallback UEP temporal duplicate when crit == 1 or viewer doesn't support UEP-FEC.
                    let dup_crit = !send_aborted
                        && !uep_fec_sent
                        && (has_crit_dup
                            || (crit > 0
                                && count > crit
                                && ((crit <= 2 && count >= 4)
                                    || self.fec.loss_rate(now_inst) > 0.0)));
                    if dup_crit {
                        for ci in 0..crit {
                            let (len, res) = self.send_fragment(&e, ci, &to);
                            if res == SendResult::MsgTooLong {
                                send_aborted = true;
                                break;
                            }
                            self.charge(len + 42, false);
                        }
                    }
                    // P0 tail packet protection when `partial_ok` is not available (e.g. missing Level 4 blocks).
                    if !send_aborted && !plan.partial_ok {
                        let tail_dups = self.fec.tail_dup_count(e.is_key(), true, now_inst);
                        if tail_dups > 0 {
                            let start_tail = count.saturating_sub(tail_dups);
                            for ti in start_tail..count {
                                if dup_crit && ti < crit {
                                    continue;
                                }
                                let (len, res) = self.send_fragment(&e, ti, &to);
                                if res == SendResult::MsgTooLong {
                                    break;
                                }
                                self.charge(len + 42, false);
                            }
                        }
                    }
                }
            }
            FrameLayout::Video {
                chunk_size,
                has_fec,
                ..
            } => {
                let chunk_size = *chunk_size;
                let has_fec = *has_fec;
                let seg_size = VIDEO_HEADER + chunk_size;
                let uso_batch_segs = (USO_TARGET_BATCH_BYTES / seg_size).clamp(1, USO_MAX_SEGS);
                let superblocks = if has_fec {
                    plan_fec_superblocks(count, client_fec_interleaved)
                } else {
                    vec![uulan_core::fec::FecSuperBlock {
                        start: 0,
                        end: count,
                        stride: 1,
                    }]
                };
                for sb in superblocks {
                    if send_aborted {
                        break;
                    }
                    let (g_start, g_end) = (sb.start, sb.end);
                    let g_k = g_end - g_start;
                    if self.uso.is_supported() && to.seal.is_none() && uso_batch_segs >= 2 && g_k >= 2 {
                        let mut i = g_start;
                        while i < g_end {
                            let batch_end = (i + uso_batch_segs).min(g_end);
                            let n_segs = batch_end - i;
                            let mut pos = 0usize;
                            let mut batch_payload = 0i64;
                            let mut batch_wire = 0usize;
                            for k in i..batch_end {
                                let len = Self::write_fragment(&mut self.uso_batch[pos..], &e, k);
                                pos += len;
                                batch_payload += (len - VIDEO_HEADER) as i64;
                                batch_wire += len + 42;
                            }
                            let res = self.send_uso_batch(&to, pos, n_segs, seg_size);
                            if res == SendResult::MsgTooLong {
                                send_aborted = true;
                                break;
                            }
                            e.sent.set(batch_end);
                            unsent -= batch_payload;
                            self.udp.backlog.fetch_sub(batch_payload, Relaxed);
                            if paced && batch_end < count {
                                let has_high = {
                                    let q = self.udp.q.lock().unwrap();
                                    q.has_high()
                                };
                                if has_high {
                                    self.drain_high();
                                }
                                self.charge(batch_wire, true);
                            } else {
                                self.charge(batch_wire, false);
                            }
                            i = batch_end;
                        }
                    } else {
                        for i in g_start..g_end {
                            let (len, res) = self.send_fragment(&e, i, &to);
                            if res == SendResult::MsgTooLong {
                                send_aborted = true;
                                break;
                            }
                            e.sent.set(i + 1);
                            let payload = (len - VIDEO_HEADER) as i64;
                            unsent -= payload;
                            self.udp.backlog.fetch_sub(payload, Relaxed);
                            if paced {
                                if (i + 1) % 4 == 0 && i + 1 < count {
                                    let has_high = {
                                        let q = self.udp.q.lock().unwrap();
                                        !q.nacks.is_empty() || !q.audio.is_empty()
                                    };
                                    if has_high {
                                        self.drain_high();
                                    }
                                }
                                self.charge(len + 42, i + 1 < count);
                            } else {
                                self.charge(len + 42, false);
                            }
                        }
                    }
                    // #3A Emit interleaved (or stride=1) RS FEC parity shards for each lane in this super-block.
                    if has_fec && !send_aborted && g_k >= 2 {
                        for lane in 0..sb.stride {
                            let (lane_start, lane_k) = sb.lane(lane);
                            if lane_k < 2 {
                                continue;
                            }
                            let r = self.fec.parity_for_group(lane_k, e.is_key(), now_inst);
                            if r > 0
                                && self.send_fec_group(
                                    &e,
                                    chunk_size,
                                    lane_start,
                                    sb.stride,
                                    lane_k,
                                    r,
                                    &to,
                                    paced && g_end < count,
                                ) == SendResult::MsgTooLong
                            {
                                send_aborted = true;
                                break;
                            }
                        }
                    }
                }
                // P0: Tail packet protection when FEC isn't already trailing parity shards.
                if !send_aborted && client_fec && (!has_fec || count == 1) {
                    let tail_dups = self.fec.tail_dup_count(e.is_key(), pyrowave, now_inst);
                    if tail_dups > 0 {
                        let start_tail = count.saturating_sub(tail_dups);
                        for ti in start_tail..count {
                            let (len, res) = self.send_fragment(&e, ti, &to);
                            if res == SendResult::MsgTooLong {
                                break;
                            }
                            self.charge(len + 42, false);
                        }
                    }
                }
            }
        }
        self.fec.note_sent_pkts(count, now_inst);
        if unsent != 0 {
            self.udp.backlog.fetch_sub(unsent, Relaxed);
        }
        if self.udp.sends_repair() {
            self.send_repair(&e, &to);
        }
        self.last_frame_id = e.frame_id;
        let tx_done = now_us();
        let tx_pace_us = tx_done
            .saturating_sub(tx_start)
            .min(u32::MAX as u64) as u32;
        // The viewer then knows the whole frame is sent and NACKs a lost last fragment at once,
        // not a frame interval later when the next frame shows up. When F_TELEMETRY is active,
        // also attach this frame's host-side timings (encode, tx_queue, tx_pace, cap_wait).
        self.heartbeat_with_timing(encode_us, tx_queue_us, tx_pace_us, cap_wait_us);
        {
            let mut sm = self.udp.samplers.lock().unwrap();
            if encode_done_us != 0 {
                sm.send_queue.record(tx_start.saturating_sub(encode_done_us));
            }
            sm.tx_pace.record(tx_done.saturating_sub(tx_start));
            sm.cap_to_tx.record(tx_start.saturating_sub(e.capture_us));
        }
        let s = &self.udp.stats;
        s.frames.fetch_add(1, Relaxed);
        s.bytes.fetch_add((total - dropped_tail_bytes).max(0) as u64, Relaxed);
        s.cap_to_tx_sum_us.fetch_add(tx_start.saturating_sub(e.capture_us), Relaxed);
    }

    /// U_HEARTBEAT with the last frame sent: right after each frame, and every 20 ms when idle.
    fn heartbeat(&mut self) {
        self.last_send = Some(Instant::now());
        let (Some(to), cur) = self.udp.target() else { return };
        if cur == 0 {
            return;
        }
        let mut w = Writer::with_capacity(12);
        w.udp_header(U_HEARTBEAT, 0, cur).u32(self.last_frame_id);
        self.udp.send_raw(&w.0, &to);
    }

    /// Immediate end-of-frame U_HEARTBEAT carrying optional per-frame host timings (HB_F_TIMING).
    fn heartbeat_with_timing(
        &mut self,
        encode_us: u32,
        tx_queue_us: u32,
        tx_pace_us: u32,
        cap_wait_us: u32,
    ) {
        self.last_send = Some(Instant::now());
        let (Some(to), cur, telem) = self.udp.target_with_telemetry() else { return };
        if cur == 0 {
            return;
        }
        if telem {
            let mut w = Writer::with_capacity(28);
            w.udp_header(U_HEARTBEAT, HB_F_TIMING, cur)
                .u32(self.last_frame_id)
                .u32(encode_us)
                .u32(tx_queue_us)
                .u32(tx_pace_us)
                .u32(cap_wait_us);
            self.udp.send_raw(&w.0, &to);
        } else {
            let mut w = Writer::with_capacity(12);
            w.udp_header(U_HEARTBEAT, 0, cur).u32(self.last_frame_id);
            self.udp.send_raw(&w.0, &to);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_pmtud_discovers_enlarged_mtu_and_sends_large_fragments_over_loopback() {
        let host = Udp::bind(0).expect("bind ephemeral host UDP port");
        let host_addr = SocketAddr::from((Ipv4Addr::LOCALHOST, host.sock.local_addr().unwrap().port()));
        let token = 0x55AA_1234u32;
        host.begin_session(
            token,
            Ipv4Addr::LOCALHOST,
            false,
            false,
            None,
            Handlers {
                mouse_move: Box::new(|_, _| {}),
                mouse_rel: Box::new(|_, _| {}),
                ready: Box::new(|| {}),
                on_caps: Box::new(|_| {}),
                telemetry: Box::new(|_| {}),
                train: Box::new(|_| {}),
            },
        );
        host.start();

        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client
            .set_read_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        let mut uro = uulan_core::udp_offload::UdpUro::new(&client);

        // Register client UDP endpoint with U_HELLO -> host starts DPLPMTUD.
        let mut hello = Writer::with_capacity(12);
        hello.udp_header(U_HELLO, 0, token).u32(0);
        client.send_to(&hello.0, host_addr).unwrap();

        // Answer U_MTU_PROBE packets like `uulan_core::net::UdpRx` until MTU grows past 1400 B.
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut max_acked_udp = 0usize;
        while Instant::now() < deadline {
            let _ = uro.recv_batch(&client, |_from, pkt| {
                let mut r = Reader::new(pkt);
                let (Some(MAGIC), Some(ty), Some(_), Some(tok)) = (r.u16(), r.u8(), r.u8(), r.u32())
                else {
                    return;
                };
                if tok == token && ty == U_MTU_PROBE {
                    if let (Some(pid), Some(udp_len)) = (r.u32(), r.u16()) {
                        if pkt.len() == udp_len as usize
                            && (MTU_PROBE_HDR..=PMTUD_MAX_UDP_PAYLOAD).contains(&(udp_len as usize))
                        {
                            max_acked_udp = max_acked_udp.max(udp_len as usize);
                            let mut ack = Writer::with_capacity(MTU_PROBE_HDR);
                            ack.udp_header(U_MTU_ACK, 0, token).u32(pid).u16(udp_len);
                            let _ = client.send_to(&ack.0, host_addr);
                        }
                    }
                }
            });
            if max_acked_udp >= 8972 {
                break;
            }
        }
        assert!(
            max_acked_udp >= 1472,
            "expected loopback PMTUD to discover >= 1472 B UDP payload, got {max_acked_udp}"
        );
        // Give host a moment to ingest the final U_MTU_ACK.
        std::thread::sleep(Duration::from_millis(20));

        // Send a 64 KiB frame and verify the fragments use the enlarged chunk size (> 1376 B).
        let frame_bytes: Vec<u8> = (0..65_536).map(|i| (i % 251) as u8).collect();
        host.send_frame_timed(frame_bytes.clone(), VIDEO_F_KEY, 1_000, 1_000, 1, token, 100, 0);

        let mut frags: HashMap<u16, Vec<u8>> = HashMap::new();
        let mut expected_count = 0u16;
        let rx_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < rx_deadline {
            let _ = uro.recv_batch(&client, |_from, pkt| {
                let mut r = Reader::new(pkt);
                let (Some(MAGIC), Some(ty), Some(_), Some(tok)) = (r.u16(), r.u8(), r.u8(), r.u32())
                else {
                    return;
                };
                if tok == token && ty == U_VIDEO {
                    if let (Some(1), Some(idx), Some(count), Some(_cap)) =
                        (r.u32(), r.u16(), r.u16(), r.u64())
                    {
                        expected_count = count;
                        frags.insert(idx, r.rest().to_vec());
                    }
                }
            });
            if expected_count > 0 && frags.len() == expected_count as usize {
                break;
            }
        }
        assert!(expected_count > 0 && frags.len() == expected_count as usize);
        let first_payload_len = frags.get(&0).unwrap().len();
        assert!(
            first_payload_len > MAX_PAYLOAD,
            "expected enlarged video fragment > {MAX_PAYLOAD} B, got {first_payload_len} B (count={expected_count}, max_acked_udp={max_acked_udp})"
        );
        let mut reassembled = Vec::new();
        for idx in 0..expected_count {
            reassembled.extend_from_slice(&frags[&idx]);
        }
        assert_eq!(reassembled, frame_bytes);

        host.end_session(token);
    }

    #[test]
    fn host_adaptive_fec_recovers_dropped_fragments_over_loopback() {
        let host = Udp::bind(0).expect("bind ephemeral host UDP port");
        let host_addr = SocketAddr::from((Ipv4Addr::LOCALHOST, host.sock.local_addr().unwrap().port()));
        let token = 0x77BB_2345u32;
        host.begin_session(
            token,
            Ipv4Addr::LOCALHOST,
            false,
            false,
            None,
            Handlers {
                mouse_move: Box::new(|_, _| {}),
                mouse_rel: Box::new(|_, _| {}),
                ready: Box::new(|| {}),
                on_caps: Box::new(|_| {}),
                telemetry: Box::new(|_| {}),
                train: Box::new(|_| {}),
            },
        );
        host.start();

        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client
            .set_read_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        let mut uro = uulan_core::udp_offload::UdpUro::new(&client);

        // Advertise U_HELLO_F_FEC so the host enables adaptive RS FEC when loss occurs.
        let mut hello = Writer::with_capacity(12);
        hello.udp_header(U_HELLO, U_HELLO_F_FEC, token).u32(0);
        client.send_to(&hello.0, host_addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));

        // Send frame 1, then send a NACK on frame 1 so FecController immediately ramps up FEC.
        let warmup = vec![0x11u8; 8_000];
        host.send_frame_timed(warmup, VIDEO_F_KEY, 1_000, 1_000, 1, token, 100, 0);
        std::thread::sleep(Duration::from_millis(20));
        let mut nack = Writer::with_capacity(18);
        nack.udp_header(U_NACK, 0, token).u32(1).u16(2).u16(0).u16(1);
        client.send_to(&nack.0, host_addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));

        // Now send frame 2 (~30 KiB) -> host must emit U_VIDEO (VID_F_FEC) + U_FEC parity shards.
        let frame2: Vec<u8> = (0..30_123).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        host.send_frame_timed(frame2.clone(), 0, 2_000, 2_000, 2, token, 100, 0);

        let mut data_frags: HashMap<u16, Vec<u8>> = HashMap::new();
        let mut parities: Vec<(u8, Vec<u8>)> = Vec::new();
        let mut frame_count = 0u16;
        let mut chunk_size = 0usize;
        let mut last_len = 0usize;
        let mut saw_fec_flag = false;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let _ = uro.recv_batch(&client, |_from, pkt| {
                let mut r = Reader::new(pkt);
                let (Some(MAGIC), Some(ty), Some(flags), Some(tok)) = (r.u16(), r.u8(), r.u8(), r.u32())
                else {
                    return;
                };
                if tok != token {
                    return;
                }
                match ty {
                    U_VIDEO => {
                        if let (Some(2), Some(idx), Some(cnt), Some(_)) =
                            (r.u32(), r.u16(), r.u16(), r.u64())
                        {
                            frame_count = cnt;
                            if flags & VID_F_FEC != 0 {
                                saw_fec_flag = true;
                            }
                            data_frags.insert(idx, r.rest().to_vec());
                        }
                    }
                    U_LAN_FEC => {
                        if let (
                            Some(2),
                            Some(0),
                            Some(_k),
                            Some(pidx),
                            Some(_r),
                            Some(fcnt),
                            Some(cs),
                            Some(ll),
                            Some(_cap),
                        ) = (
                            r.u32(),
                            r.u16(),
                            r.u16(),
                            r.u8(),
                            r.u8(),
                            r.u16(),
                            r.u16(),
                            r.u16(),
                            r.u64(),
                        ) {
                            frame_count = fcnt;
                            chunk_size = cs as usize;
                            last_len = ll as usize;
                            if !parities.iter().any(|(p, _)| *p == pidx) {
                                parities.push((pidx, r.rest().to_vec()));
                            }
                        }
                    }
                    _ => {}
                }
            });
            if frame_count > 0 && data_frags.len() == frame_count as usize && !parities.is_empty() {
                break;
            }
        }
        assert!(saw_fec_flag, "host should mark frame 2 with VID_F_FEC after NACK loss");
        assert!(!parities.is_empty(), "host should emit U_FEC parity shards");
        assert!(frame_count >= 2 && chunk_size > 0);

        // Simulate dropping the last fragment (and fragment 0 if >= 2 parities arrived).
        let mut missing = vec![(frame_count - 1) as usize];
        if parities.len() >= 2 {
            missing.insert(0, 0);
        }
        let present_data: Vec<(usize, &[u8])> = (0..frame_count as usize)
            .filter(|i| !missing.contains(i))
            .map(|i| (i, data_frags[&(i as u16)].as_slice()))
            .collect();
        let present_parity: Vec<(u8, &[u8])> = parities
            .iter()
            .map(|(p, b)| (*p, b.as_slice()))
            .collect();
        let recovered = uulan_core::fec::decode_missing(
            frame_count as usize,
            chunk_size,
            &present_data,
            &missing,
            &present_parity,
        )
        .expect("RS FEC should reconstruct dropped loopback fragments");

        for (&idx, rec) in missing.iter().zip(&recovered) {
            let len = if idx + 1 == frame_count as usize {
                last_len
            } else {
                chunk_size
            };
            data_frags.insert(idx as u16, rec[..len].to_vec());
        }
        let mut rebuilt = Vec::new();
        for i in 0..frame_count {
            rebuilt.extend_from_slice(&data_frags[&i]);
        }
        assert_eq!(rebuilt, frame2);

        host.end_session(token);
    }

    #[test]
    fn host_pyrowave_alf_streams_real_encoded_frame_and_supports_partial_decode() {
        use uulan_pyrowave::{
            Acceleration, ChromaSubsampling, Decoder as PyroDecoder, DecoderOptions,
            Encoder as PyroEncoder, EncoderOptions, Geometry, VideoInfo, YcbcrFrame,
        };

        // 1. Verify our dependency-free level4_end formula matches pyrowave-codec Geometry exactly.
        for (w, h) in [(640, 360), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
            for chroma in [ChromaSubsampling::Chroma420, ChromaSubsampling::Chroma444] {
                let g = Geometry::new(VideoInfo::new(w, h, chroma)).unwrap();
                assert_eq!(
                    uulan_core::alf::pyrowave_level4_end(w, h) as usize,
                    g.critical_block_count(),
                    "level4_end mismatch for {w}x{h} {chroma:?}"
                );
            }
        }

        // 2. Encode a real 1280x720 PyroWave frame with non-linear 2D texture across Y/Cb/Cr so
        // every Level 4 subband (LL/HL/LH/HH) has non-zero energy.
        let (w, h) = (1280u32, 720u32);
        let info = VideoInfo::new(w, h, ChromaSubsampling::Chroma420);
        let mut enc = PyroEncoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        let mut y = vec![0u8; (w * h) as usize];
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_byte = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 24) as u8
        };
        for row in 0..h as usize {
            for col in 0..w as usize {
                let base = (((row / 16) ^ (col / 16)) & 1) as u8 * 140 + 40;
                y[row * w as usize + col] = base.wrapping_add(next_byte() & 0x3f);
            }
        }
        let mut uv = vec![0u8; (w * (h / 2)) as usize];
        for row in 0..(h / 2) as usize {
            for col in 0..w as usize {
                let checker = (((row / 8) ^ (col / 16)) & 1) as u8 * 96 + 64;
                uv[row * w as usize + col] = checker.wrapping_add(next_byte() & 0x2f);
            }
        }
        let ycbcr = YcbcrFrame::from_nv12(info, &y, w as usize, &uv, w as usize).unwrap();
        let encoded = enc.encode(&ycbcr, 180_000).unwrap();
        let bitstream = encoded.to_bitstream();
        assert!(bitstream.len() > 20_000);

        // 3. Stream over loopback UDP with U_HELLO_F_PYROWAVE_ALF negotiated.
        let host = Udp::bind(0).expect("bind ephemeral host UDP port");
        let host_addr = SocketAddr::from((Ipv4Addr::LOCALHOST, host.sock.local_addr().unwrap().port()));
        let token = 0x88CC_3456u32;
        host.begin_session(
            token,
            Ipv4Addr::LOCALHOST,
            false,
            true,
            None,
            Handlers {
                mouse_move: Box::new(|_, _| {}),
                mouse_rel: Box::new(|_, _| {}),
                ready: Box::new(|| {}),
                on_caps: Box::new(|_| {}),
                telemetry: Box::new(|_| {}),
                train: Box::new(|_| {}),
            },
        );
        host.start();

        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client
            .set_read_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        let mut uro = uulan_core::udp_offload::UdpUro::new(&client);

        let mut hello = Writer::with_capacity(12);
        hello
            .udp_header(U_HELLO, U_HELLO_F_FEC | U_HELLO_F_PYROWAVE_ALF, token)
            .u32(0);
        client.send_to(&hello.0, host_addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));

        host.send_frame_timed(bitstream, VIDEO_F_KEY, 1_000, 1_000, 1, token, 100, 0);

        let mut pkts: HashMap<u16, (u8, u16, Vec<u8>)> = HashMap::new();
        let mut rx_counts: HashMap<u16, usize> = HashMap::new();
        let mut pkt_count = 0u16;
        let mut crit_pkts = 0u16;
        let mut total_blocks = 0u32;
        let mut saw_hb = false;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let _ = uro.recv_batch(&client, |_from, pkt| {
                let mut r = Reader::new(pkt);
                let (Some(MAGIC), Some(ty), Some(flags), Some(tok)) = (r.u16(), r.u8(), r.u8(), r.u32())
                else {
                    return;
                };
                if tok != token {
                    return;
                }
                match ty {
                    U_PYRO_BLK => {
                        if let (
                            Some(1),
                            Some(idx),
                            Some(cnt),
                            Some(cp),
                            Some(blks),
                            Some(tb),
                            Some(_cap),
                        ) = (
                            r.u32(),
                            r.u16(),
                            r.u16(),
                            r.u16(),
                            r.u16(),
                            r.u32(),
                            r.u64(),
                        ) {
                            pkt_count = cnt;
                            crit_pkts = cp;
                            total_blocks = tb;
                            *rx_counts.entry(idx).or_insert(0) += 1;
                            pkts.entry(idx)
                                .or_insert_with(|| (flags, blks, r.rest().to_vec()));
                        }
                    }
                    U_HEARTBEAT => {
                        if r.u32() == Some(1) {
                            saw_hb = true;
                        }
                    }
                    _ => {}
                }
            });
            if saw_hb && pkt_count > 0 && pkts.len() == pkt_count as usize {
                break;
            }
        }
        assert!(pkt_count >= 4, "expected multi-packet ALF stream, got {pkt_count}");
        assert!(crit_pkts >= 1 && crit_pkts < pkt_count);
        assert!(total_blocks > 0);
        assert!(
            pkts[&0].0 & PYRO_F_PARTIAL_OK != 0,
            "full textured keyframe should advertise PYRO_F_PARTIAL_OK"
        );
        // Verify UEP duplicated critical packet 0 when crit_pkts <= 2.
        if crit_pkts <= 2 {
            assert!(
                rx_counts.get(&0).copied().unwrap_or(0) >= 2,
                "expected UEP duplicate of critical packet 0, got counts={rx_counts:?}"
            );
        }

        // 4. Drop the LAST non-critical packet and feed remaining packets out-of-order into real
        // PyroWave Decoder -> allow_partial = true must succeed with zero decode errors!
        let drop_idx = pkt_count - 1;
        let mut dec = PyroDecoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        // Feed in reverse order (excluding dropped last packet) to verify order independence.
        for idx in (0..drop_idx).rev() {
            let (_, _, body) = &pkts[&idx];
            dec.push_packet(body).expect("valid self-contained PyroWave ALF packet");
        }
        assert!(
            dec.frame_ready(true),
            "PyroWave Decoder should be partial-ready after losing 1 non-critical ALF packet (got {}/{})",
            dec.received_blocks(),
            dec.total_blocks()
        );
        let decoded = dec
            .take_frame(true)
            .expect("partial decode should not error")
            .expect("partial frame should decode cleanly");
        assert_eq!(decoded.info.width, w);
        assert_eq!(decoded.info.height, h);

        host.end_session(token);
        host.close();
    }

    #[test]
    fn host_interleaved_fec_and_pyro_padded_uep_fec_over_loopback() {
        // 1. Verify interleaved RS FEC (stride > 1) when U_HELLO_F_FEC_INTERLEAVED is negotiated.
        let host = Udp::bind(0).expect("bind host UDP");
        let host_addr = SocketAddr::from((Ipv4Addr::LOCALHOST, host.sock.local_addr().unwrap().port()));
        let token = 0x99DD_4567u32;
        host.begin_session(
            token,
            Ipv4Addr::LOCALHOST,
            false,
            false,
            None,
            Handlers {
                mouse_move: Box::new(|_, _| {}),
                mouse_rel: Box::new(|_, _| {}),
                ready: Box::new(|| {}),
                on_caps: Box::new(|_| {}),
                telemetry: Box::new(|_| {}),
                train: Box::new(|_| {}),
            },
        );
        host.start();

        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client.set_read_timeout(Some(Duration::from_millis(50))).unwrap();
        let mut uro = uulan_core::udp_offload::UdpUro::new(&client);

        let mut hello = Writer::with_capacity(12);
        hello
            .udp_header(U_HELLO, U_HELLO_F_FEC | U_HELLO_F_FEC_INTERLEAVED, token)
            .u32(0);
        client.send_to(&hello.0, host_addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));

        // Trigger NACK loss so FecController enables adaptive FEC, then send a 60 KiB frame (~44 frags -> stride=4).
        host.send_frame_timed(vec![0x22u8; 8_000], VIDEO_F_KEY, 1_000, 1_000, 1, token, 100, 0);
        std::thread::sleep(Duration::from_millis(20));
        let mut nack = Writer::with_capacity(18);
        nack.udp_header(U_NACK, 0, token).u32(1).u16(2).u16(0).u16(1);
        client.send_to(&nack.0, host_addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));

        let big_frame: Vec<u8> = (0..60_000).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        host.send_frame_timed(big_frame, VIDEO_F_KEY, 2_000, 2_000, 2, token, 100, 0);

        let mut max_stride = 1usize;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let _ = uro.recv_batch(&client, |_from, pkt| {
                let mut r = Reader::new(pkt);
                let (Some(MAGIC), Some(ty), Some(flags), Some(tok)) = (r.u16(), r.u8(), r.u8(), r.u32()) else {
                    return;
                };
                if tok == token && ty == U_LAN_FEC && r.u32() == Some(2) {
                    let (_, pyro_alf, stride) = fec_flags_decode(flags);
                    assert!(!pyro_alf);
                    max_stride = max_stride.max(stride);
                }
            });
            if max_stride >= 4 {
                break;
            }
        }
        assert!(max_stride >= 2, "expected interleaved FEC stride >= 2, got {max_stride}");
        host.end_session(token);
        host.close();
    }
}

#[cfg(test)]
mod upstream_tests {
    use super::*;

    const TOKEN: u32 = 7;

    fn session() -> (Arc<Udp>, UdpSocket) {
        let udp = Udp::bind(0).unwrap();
        udp.start();
        let handlers = Handlers {
            ready: Box::new(|| {}),
            on_caps: Box::new(|_| {}),
            mouse_move: Box::new(|_, _| {}),
            mouse_rel: Box::new(|_, _| {}),
            telemetry: Box::new(|_| {}),
            train: Box::new(|_| {}),
        };
        udp.begin_session(TOKEN, Ipv4Addr::LOCALHOST, true, false, None, handlers);
        let viewer = UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        viewer.connect(("127.0.0.1", udp.port)).unwrap();
        (udp, viewer)
    }

    fn send(viewer: &UdpSocket, ty: u8, body: &[u8]) {
        let mut w = Writer::with_capacity(8 + body.len());
        w.udp_header(ty, 0, TOKEN);
        viewer.send(&[&w.0[..], body].concat()).unwrap();
    }

    fn hello(udp: &Udp, viewer: &UdpSocket) {
        send(viewer, U_HELLO, &[]);
        let t = Instant::now();
        while udp.target().0.is_none() {
            assert!(t.elapsed() < Duration::from_secs(5), "no hello");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn lost_sound_is_sent_again() {
        let (udp, viewer) = session();
        hello(&udp, &viewer);
        viewer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let next = || {
            let mut buf = [0u8; 2048];
            loop {
                let n = viewer.recv(&mut buf).expect("sound");
                if buf[2] == U_AUDIO {
                    return (u32::from_le_bytes(buf[8..12].try_into().unwrap()), buf[..n].to_vec());
                }
            }
        };
        let sent: Vec<_> = (0..120i16)
            .map(|i| {
                udp.send_audio(&[i; 512], 2, 48_000, i as u64, TOKEN);
                next()
            })
            .collect();
        assert_eq!(sent.iter().map(|(seq, _)| *seq).collect::<Vec<_>>(), (1..=120).collect::<Vec<_>>());
        // Too old, recent, never sent, the last one.
        let ask: Vec<u8> = [1u32, 100, 500, 120].iter().flat_map(|s| s.to_le_bytes()).collect();
        send(&viewer, U_AUDIO_NACK, &ask);
        assert_eq!([next(), next()], [sent[99].clone(), sent[119].clone()]);
        udp.close();
    }

    #[test]
    fn sound_for_a_far_viewer_is_packed() {
        let (udp, viewer) = session();
        hello(&udp, &viewer);
        viewer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        // The channel count, frames, capture time and length of the next packet.
        let next = || {
            let mut buf = [0u8; 2048];
            loop {
                let n = viewer.recv(&mut buf).expect("sound");
                if buf[2] == U_AUDIO {
                    let us = u64::from_le_bytes(buf[12..20].try_into().unwrap());
                    return (buf[24], u16::from_le_bytes([buf[25], buf[26]]), us, n);
                }
            }
        };
        udp.set_far(50_000, 0.01, 0.0, false, 8_000);
        udp.send_audio(&[7; 512], 2, 48_000, 0, TOKEN);
        assert_eq!(next(), (2, 256, 0, 8 + AUDIO_HEADER + 1024), "an older viewer");
        udp.set_opus(true);
        for i in 0..15u64 {
            udp.send_audio(&[7; 512], 2, 48_000, 1_000_000 + i * 256_000 / 48, TOKEN);
        }
        for i in 0..16u64 {
            let (ch, frames, us, n) = next();
            assert!(ch == 2 | AUDIO_OPUS && frames == 240 && n < 450, "{ch} {frames} {n}");
            assert!(us.abs_diff(1_000_000 + i * 5_000) < 10, "packet {i} at {us}");
        }
        udp.set_far(0, 0.0, 0.0, false, 0);
        udp.send_audio(&[7; 512], 2, 48_000, 2_000_000, TOKEN);
        assert_eq!(next(), (2, 256, 2_000_000, 8 + AUDIO_HEADER + 1024), "close again");
        udp.close();
    }

    /// A frame that got lost whole over a narrow far link: not all of it at once on top of the picture.
    #[test]
    fn resending_leaves_room_for_the_picture() {
        let resent = |kbps: u32| {
            let (udp, viewer) = session();
            hello(&udp, &viewer);
            udp.set_far(if kbps > 0 { 50_000 } else { 0 }, 0.01, 0.0, false, kbps);
            viewer.set_read_timeout(Some(Duration::from_millis(10))).unwrap();
            // Those that arrive within 200 ms.
            let count = || {
                let (end, mut n, mut buf) = (Instant::now() + Duration::from_millis(200), 0, [0u8; 2048]);
                while Instant::now() < end {
                    n += (viewer.recv(&mut buf).is_ok() && buf[2] == U_VIDEO) as usize;
                }
                n
            };
            udp.send_frame(vec![1; 73 * MAX_PAYLOAD], VIDEO_F_KEY, now_us(), 0, 1, TOKEN);
            assert_eq!(count(), 73);
            send(&viewer, U_NACK, &[1, 0, 0, 0, 0, 0, 0, 0]);
            let n = count();
            udp.close();
            n
        };
        assert_eq!([resent(0), resent(20_000)], [73, 73], "close by, and where there is room");
        let few = resent(500);
        assert!((10..25).contains(&few), "{few}");
    }

    /// A viewer on a full link asks for the same fragment again and again before the first copy
    /// can have arrived: one copy per round trip.
    #[test]
    fn a_fragment_is_resent_once_per_round_trip() {
        let (udp, viewer) = session();
        let send = |ty: u8, body: &[u8]| send(&viewer, ty, body);
        // Copies of the video packet that arrive within `ms`.
        let copies = |ms: u64| {
            let (end, mut n, mut buf) = (Instant::now() + Duration::from_millis(ms), 0, [0u8; 2048]);
            while let Some(left) = end.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) {
                viewer.set_read_timeout(Some(left)).unwrap();
                if viewer.recv(&mut buf).is_ok_and(|len| len > 2 && buf[2] == U_VIDEO) {
                    n += 1;
                }
            }
            n
        };
        // Asks for fragment 0 of frame 1 five times, 20 ms apart.
        let ask = || (0..5).map(|_| { send(U_NACK, &[1, 0, 0, 0, 1, 0, 0, 0]); copies(20) }).sum::<u32>();
        let report = |rtt_us: u32| {
            let mut b = vec![0u8; 112];
            b[0] = 2;
            b[12..16].copy_from_slice(&rtt_us.to_le_bytes());
            send(U_TELEMETRY, &b);
        };

        hello(&udp, &viewer);
        udp.send_frame(vec![1; 500], VIDEO_F_KEY, now_us(), 0, 1, TOKEN);
        assert_eq!(copies(100), 1);

        report(3_000);
        assert_eq!(ask(), 5, "a fast link: every request is for a copy that was lost");
        std::thread::sleep(Duration::from_millis(10));
        report(250_000);
        std::thread::sleep(Duration::from_millis(260));
        assert_eq!(ask(), 1, "a full link: the first copy is still on its way");
        std::thread::sleep(Duration::from_millis(260));
        assert_eq!(ask(), 1, "a round trip later it is lost");
        udp.close();
    }
}
