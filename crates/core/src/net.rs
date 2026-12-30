//! Cross-platform networking: TCP control, UDP video reassembly + NACK, clock sync, input sending.

#[path = "carried.rs"]
pub mod carried;

pub use crate::audio::AudioQueue;
use crate::keymap::KeyMap;
use crate::proto::*;
use anyhow::{anyhow, bail, Context, Result};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(not(target_arch = "wasm32"))]
static START: OnceLock<Instant> = OnceLock::new();

/// now_us() at the top of the last udp-rx loop iteration (stall watchdog on Windows).
pub static HB_UDP: AtomicU64 = AtomicU64::new(0);

/// Monotonic microseconds since process start (client clock).
pub fn now_us() -> u64 {
    #[cfg(target_arch = "wasm32")]
    return crate::wasm::now_us();
    #[cfg(not(target_arch = "wasm32"))]
    return START.get_or_init(Instant::now).elapsed().as_micros() as u64;
}

/// Where the viewer's own packets go: the host's UDP port, or (in a browser, which has no UDP)
/// whatever carries them there. Newest wins: one that can't be sent now is dropped.
pub type PacketOut = Arc<dyn Fn(&[u8]) + Send + Sync>;

fn packets_to(sock: UdpSocket, to: SocketAddr) -> PacketOut {
    Arc::new(move |p| {
        let _ = sock.send_to(p, to);
    })
}

/// The same, sealed for the host.
#[cfg(not(target_arch = "wasm32"))]
fn sealed_packets_to(sock: UdpSocket, to: SocketAddr, seal: Option<Arc<crate::secure::Sealer>>) -> PacketOut {
    let Some(seal) = seal else { return packets_to(sock, to) };
    Arc::new(move |p| {
        let mut out = Vec::with_capacity(p.len() + crate::secure::PACKET_OVERHEAD);
        seal.packet(p, &mut out);
        let _ = sock.send_to(&out, to);
    })
}

#[derive(Clone, Debug)]
pub struct Params {
    /// 0x0 = the display's native resolution.
    pub width: u16,
    pub height: u16,
    pub fps: u16,
    pub bitrate_kbps: u32,
    pub hevc: bool,
    /// Without `hevc`: HEVC all the same if the host's encoder is as fast with it.
    /// With it: chosen automatically, so region updates in H.264 do too if the host has no others.
    pub prefer_hevc: bool,
    /// Ask for the native PyroWave intra codec (Windows host and viewer).
    pub pyrowave: bool,
    /// Prefer Vulkan GPU acceleration for PyroWave (falls back to CPU if unavailable).
    pub pyrowave_gpu: bool,
    pub chroma_444: bool,
    pub cursor_in_video: bool,
    pub audio: bool,
    pub clipboard: bool,
    /// 0 = the host's main display.
    pub display_id: u32,
    pub password: String,
    /// The modifier keys, for a host with the other system.
    pub keys: KeyMap,
    /// The window's video area in physical pixels, when the window already exists (an in-place
    /// reconnect): sent after the password so the host starts the stream at that size.
    pub viewport: Option<(u16, u16)>,
    /// The screen the session is shown on: physical pixels and scale in percent (100 = 1x). A host
    /// with no display of its own (its monitor is off or unplugged) makes a virtual one this size.
    pub screen: Option<(u16, u16, u16)>,
    /// Ask for region updates (`regions`; a viewer that composes them: Windows, Mac, browsers).
    pub regions: bool,
    /// Ask for the pointer's shapes in full detail (`regions::CAP_SHARP_POINTER`).
    pub sharp_pointer: bool,
    /// A reconnect with the host's privacy screen on: it stays as it is (`Closer::coming_back`).
    pub resume_privacy: bool,
    /// Be the host's second screen (`second_screen`) instead of controlling it.
    pub second_screen: Option<ScreenDevice>,
}

/// The device that is a second screen, as the host shows and remembers it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScreenDevice {
    pub name: String,
    /// `device::id()`.
    pub id: String,
}

#[derive(Clone, Debug)]
pub struct SessionInfo {
    /// The host's control address (the file connection goes here too).
    pub addr: SocketAddr,
    pub token: u32,
    pub udp_port: u16,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bitrate_kbps: u32,
    pub hevc: bool,
    /// The host is sending native PyroWave packets instead of H.264/HEVC.
    pub pyrowave: bool,
    /// The host is encoding PyroWave on the Vulkan GPU.
    pub pyrowave_gpu: bool,
    pub chroma_444: bool,
    pub audio: bool,
    pub clipboard: bool,
    /// Files can be copied and pasted between the two computers (F_FILE_CLIP).
    pub file_clip: bool,
    /// Bidirectional virtual file clipboard is supported by both ends (F_FILE_CLIP_BIDIR).
    pub file_clip_bidir: bool,
    /// The host's files can be browsed and downloaded (F_FILE_BROWSE).
    pub file_browse: bool,
    /// The host draws its mouse pointer into the video (F_CURSOR_IN_VIDEO granted), so the viewer
    /// hides its own. Hosts that can't (older Windows hosts) keep sending pointer shapes instead.
    pub cursor_in_video: bool,
    pub telemetry: bool,
    pub display_id: u32,
    pub displays: Vec<DisplayInfo>,
    pub host_name: String,
    /// The host's `device::id()` (HelloAck trailer; "": a host older than it).
    pub host_id: String,
    /// OS_MAC / OS_WINDOWS (HelloAck trailer).
    pub host_os: u8,
    /// CAP_* bits (HelloAck trailer after the OS; `legacy_caps` for older hosts).
    pub caps: u32,
    /// The host sends region updates (asked for with `Params::regions`, granted).
    pub regions: bool,
    pub dual_atlas: bool,
    /// Everything between the two is encrypted (`secure`).
    pub encrypted: bool,
    /// The host's addresses on private networks that reach beyond the LAN (HelloAck trailer).
    pub far: Vec<std::net::Ipv4Addr>,
    /// Its door for viewers from other networks, if it has one.
    pub door: crate::known::DoorAt,
    /// This session goes through that door.
    pub p2p: bool,
}

impl SessionInfo {
    pub fn display(&self) -> Option<&DisplayInfo> {
        self.displays.iter().find(|d| d.id == self.display_id)
    }
}

pub struct Frame {
    pub id: u32,
    pub key: bool,
    /// A region packet (`regions::Update`), not an access unit.
    pub region: bool,
    pub data: Vec<u8>,
    /// True when this frame's `U_PYRO_BLK` packets were already pushed incrementally via
    /// `PyroStreamMsg::Chunk` (zero whole-frame reassembly; `data` is empty).
    pub streamed: bool,
    /// Capture time translated to the client clock (None until clock sync converges).
    pub capture_us: Option<u64>,
    /// Client monotonic time when the first packet of this frame arrived.
    #[allow(dead_code)]
    pub first_pkt_us: u64,
    /// Client monotonic time when this frame finished reassembly and was enqueued.
    #[allow(dead_code)]
    pub assembled_us: u64,
    /// True if any NACK was sent for this frame before completion.
    #[allow(dead_code)]
    pub had_nack: bool,
}

/// Ordered FIFO stream for zero-reassembly PyroWave decoding: individual `U_PYRO_BLK` packets
/// arrive as `Chunk` while the frame is still in flight on the wire, followed by `Frame` once
/// complete or `allow_partial` ready.
pub enum PyroStreamMsg {
    Chunk { frame_id: u32, data: Arc<[u8]> },
    Frame(Frame),
}

pub type PyroStreamSink = Sender<PyroStreamMsg>;

#[derive(Clone, Default)]
pub struct PyroStreamSlot(Arc<Mutex<Option<PyroStreamSink>>>);

impl PyroStreamSlot {
    pub fn set(&self, sink: PyroStreamSink) {
        *self.0.lock().unwrap() = Some(sink);
    }
    fn take(&self) -> Option<PyroStreamSink> {
        self.0.lock().unwrap().take()
    }
}

pub enum Event {
    /// `display_w`: the width of the host's display in the shape's pixels; 0: the shape is as large
    /// as it is to be in the stream's picture.
    CursorShape { id: u32, hot_x: u16, hot_y: u16, w: u16, h: u16, bgra: Vec<u8>, display_w: u32 },
    CursorSet(u32),
    Clipboard(String),
    /// Files were copied on the host (F_FILE_CLIP).
    ClipboardFiles(crate::files::ClipFiles),
    StreamTargets {
        #[allow(dead_code)]
        reason: u8,
        #[allow(dead_code)]
        fps: u16,
        #[allow(dead_code)]
        kbps: u32,
        #[allow(dead_code)]
        revision: u32,
    },
    /// The host is about to close the session on purpose (BYE_* reason).
    Bye(u8),
    /// Which side of the host's main display this second screen is on (None: the host has no
    /// display of its own).
    SecondScreen(Option<crate::second_screen::Side>),
    /// Privacy screen state on the host (PRIVACY_*), and why it is the cover when the displays were
    /// to go dark (may be empty).
    Privacy(u8, String),
    /// The host shows its lock screen / a UAC prompt and can't capture it (T_SECURE_DESKTOP).
    SecureDesktop(bool),
    /// Windows drops the viewer's input on the host: the window in front (this exe) runs as
    /// administrator and the host doesn't (T_INPUT_BLOCKED). None: input goes through again.
    InputBlocked(Option<String>),
    /// The host is ending the session because of a problem on its side (T_HOST_ERROR): what to
    /// tell the user, and whether reconnecting may help.
    HostError {
        retry: bool,
        text: String,
    },
    /// The host's chroma subsampling changed mid-session (T_CHROMA): false = 4:2:0, true = 4:4:4.
    Chroma(bool),
    /// Something the user should know; the session goes on.
    Notice(String),
    Disconnected(String),
}

/// Closes a connection on drop: stops the UDP thread and shuts the TCP socket so the
/// host ends the session immediately.
pub struct Closer {
    stop: Arc<AtomicBool>,
    tcp: TcpStream,
    tcp_tx: Sender<Vec<u8>>,
    coming_back: bool,
    /// Lives as long as the connection.
    #[cfg(not(target_arch = "wasm32"))]
    _by: By,
}

impl Closer {
    /// Closes it to connect again right away: until then the host leaves the privacy screen as it is.
    pub fn coming_back(mut self) {
        self.coming_back = true;
    }
}

impl Drop for Closer {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if self.coming_back {
            let _ = self.tcp_tx.send(frame_msg(T_BYE, &[BYE_COMING_BACK]));
            let _ = self.tcp_tx.send(Vec::new()); // the end
            // Closed for good a little later: at once, what the host still sends would reset the
            // connection, and that can overtake the last message.
            if let Ok(tcp) = self.tcp.try_clone() {
                let late = move || {
                    std::thread::sleep(Duration::from_millis(500));
                    let _ = tcp.shutdown(std::net::Shutdown::Both);
                };
                if std::thread::Builder::new().name("tcp-close".into()).spawn(late).is_ok() {
                    return;
                }
            }
        }
        let _ = self.tcp.shutdown(std::net::Shutdown::Both);
    }
}

const MAX_TELEM_SAMPLES: usize = 512;
const KEYFRAME_COOLDOWN_US: u64 = 200_000;
/// How long the sound waits for a U_AUDIO_FEC: a group of packets, and some for the network.
const REPAIR_SPARE_MS: u64 = 28;
const NACK_TRIES: u8 = u8::MAX;

/// Full-size video packets missing this long, while this many heartbeats arrived: the network
/// drops them for their size, so ask for small ones.
const BIG_LOST_US: u64 = 800_000;
const BIG_LOST_HEARTBEATS: u32 = 15;
/// A host asked for small packets that still sent none after this long doesn't know how.
const SMALL_ANSWER_US: u64 = 3_000_000;

/// Hosts that needed small packets since this process started: asked for right away next time.
static SMALL_PACKET_HOSTS: Mutex<Vec<IpAddr>> = Mutex::new(Vec::new());

const SMALL_PACKETS_UNSUPPORTED: &str = "收得到对方的小数据包，但画面的大数据包全被网络丢掉了（常见于 VPN、隧道这类 MTU 偏小的线路）。\
     需要改用小包传画面，对方的 uulan 版本较旧还不支持，请把对方更新到最新版";

#[derive(Default)]
struct TelemetrySamples {
    rtt: Vec<u32>,
    cap_to_rx: Vec<u32>,
    reasm: Vec<u32>,
    queue: Vec<u32>,
    decode: Vec<u32>,
    present: Vec<u32>,
    e2e: Vec<u32>,
}

fn push_capped(v: &mut Vec<u32>, us: u64) {
    if v.len() < MAX_TELEM_SAMPLES {
        v.push(us.min(u32::MAX as u64) as u32);
    }
}

fn p95_index(len: usize) -> usize {
    ((len * 95 + 99) / 100).saturating_sub(1).min(len - 1)
}

fn avg_p95(v: &mut [u32]) -> (u32, u32) {
    if v.is_empty() {
        return (0, 0);
    }
    let sum: u64 = v.iter().map(|&x| x as u64).sum();
    let avg = (sum / v.len() as u64).min(u32::MAX as u64) as u32;
    v.sort_unstable();
    let p95 = v[p95_index(v.len())];
    (avg, p95)
}

fn min_p95(v: &mut [u32]) -> (u32, u32) {
    if v.is_empty() {
        return (0, 0);
    }
    v.sort_unstable();
    (v[0], v[p95_index(v.len())])
}

#[derive(Default)]
pub struct Stats {
    // 1 s HUD / console counters (reset by take())
    pub frames: AtomicU64,
    pub bytes: AtomicU64,
    /// Lost fragments put together again from repair packets (U_FEC), since the start.
    pub repaired: AtomicU64,
    pub nacks: AtomicU64,
    pub dropped: AtomicU64,
    pub keyframe_requests: AtomicU64,
    pub rendered: AtomicU64,
    pub lat_sum: AtomicU64,
    pub lat_n: AtomicU64,
    pub lat_max: AtomicU64,
    pub net_sum: AtomicU64,
    pub net_n: AtomicU64,
    pub queue_sum: AtomicU64,
    pub queue_n: AtomicU64,
    pub decode_sum: AtomicU64,
    pub decode_n: AtomicU64,
    pub present_sum: AtomicU64,
    pub present_n: AtomicU64,
    pub encode_sum: AtomicU64,
    pub encode_n: AtomicU64,
    pub tx_queue_sum: AtomicU64,
    pub tx_queue_n: AtomicU64,
    pub tx_pace_sum: AtomicU64,
    pub tx_pace_n: AtomicU64,
    pub reasm_sum: AtomicU64,
    pub reasm_n: AtomicU64,
    pub transfer_sum: AtomicU64,
    pub transfer_n: AtomicU64,
    pub cap_wait_sum: AtomicU64,
    pub cap_wait_n: AtomicU64,
    /// True once the host has sent at least one per-frame timing trailer (HB_F_TIMING).
    pub has_host_timing: AtomicBool,
    pub rtt_us: AtomicU64,

    // Live adaptive targets from host (T_STREAM_TARGETS) & display flags
    pub target_fps: AtomicU32,
    pub target_kbps: AtomicU32,
    pub flag_vsync: AtomicBool,
    pub flag_tearing: AtomicBool,
    /// Set true once renderer + decoder (or headless consumer) are ready to receive video.
    pub video_ready: AtomicBool,
    /// Announced stream size change: w << 48 | h << 32 | first frame id (0 = none pending).
    pub pending_size: AtomicU64,

    // Dedicated telemetry cumulative u32 counters (never reset by take())
    telem_frames_rx: AtomicU32,
    telem_frames_rendered: AtomicU32,
    telem_drops_net: AtomicU32,
    telem_drops_decode: AtomicU32,
    telem_nacks_sent: AtomicU32,
    telem_keyframe_reqs: AtomicU32,
    telem_pkts_expected: AtomicU32,
    telem_pkts_missing_orig: AtomicU32,
    /// Same, for large frames only: burst loss hits these, random loss hits all frames alike.
    telem_pkts_expected_big: AtomicU32,
    telem_pkts_missing_big: AtomicU32,

    // Dedicated telemetry 500 ms interval state (drained only by UdpRx::send_telemetry)
    telem_mft_queued_max: AtomicU32,
    telem_decode_queue_max: AtomicU32,
    telem_samples: Mutex<TelemetrySamples>,
    /// Recycled frame payload buffers for `Asm::init` (avoids per-frame VirtualAlloc + zero-fill).
    frame_buf_pool: Mutex<Vec<Vec<u8>>>,
    /// Packets (expected, missing at first) at the last take().
    taken_pkts: Mutex<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct StatsSnapshot {
    pub frames: u64,
    pub bytes: u64,
    pub nacks: u64,
    pub dropped: u64,
    pub keyframe_requests: u64,
    pub rendered: u64,
    #[allow(dead_code)]
    pub latency_avg_ms: f64,
    pub latency_max_ms: f64,
    pub net_avg_ms: f64,
    #[allow(dead_code)]
    pub queue_avg_ms: f64,
    #[allow(dead_code)]
    pub decode_avg_ms: f64,
    #[allow(dead_code)]
    pub present_avg_ms: f64,
    /// True when the host supplies per-frame encode & tx-queue timings (HB_F_TIMING).
    pub has_host_timing: bool,
    pub encode_avg_ms: f64,
    #[allow(dead_code)]
    pub tx_queue_avg_ms: f64,
    #[allow(dead_code)]
    pub tx_pace_avg_ms: f64,
    #[allow(dead_code)]
    pub reasm_avg_ms: f64,
    pub transfer_avg_ms: f64,
    #[allow(dead_code)]
    pub cap_wait_avg_ms: f64,
    pub rtt_ms: f64,
    #[allow(dead_code)]
    pub target_fps: u32,
    #[allow(dead_code)]
    pub target_kbps: u32,
    /// Percent of the packets that did not come the first time.
    pub loss: f64,
}

impl StatsSnapshot {
    /// Full client decode stage: decode queue wait + decoder execution / internal buffering.
    pub fn decode_stage_ms(&self) -> f64 {
        self.queue_avg_ms + self.decode_avg_ms
    }

    /// 4-stage streaming pipeline latency (ms), independent of FPS and cross-machine ClockSync:
    /// Encode + Transfer (TxQueue + RTT/2 + Reasm/Pacing/NACK) + Decode (Queue + Exec) + Render.
    pub fn pipeline_latency_ms(&self) -> f64 {
        self.encode_avg_ms + self.transfer_avg_ms + self.decode_stage_ms() + self.present_avg_ms
    }
}

impl Stats {
    pub fn take_frame_buf(&self, need: usize) -> Vec<u8> {
        let mut pool = self.frame_buf_pool.lock().unwrap();
        if !pool.is_empty() {
            // Prefer the largest already-initialized buffer to minimize any resize zero-fill.
            let mut best = 0usize;
            for i in 1..pool.len() {
                if (pool[i].len(), pool[i].capacity()) > (pool[best].len(), pool[best].capacity()) {
                    best = i;
                }
            }
            let mut buf = pool.swap_remove(best);
            if buf.len() < need {
                buf.resize(need, 0);
            }
            return buf;
        }
        vec![0u8; need]
    }

    pub fn recycle_frame_buf(&self, buf: Vec<u8>) {
        let cap = buf.capacity();
        if cap < 16_384 || cap > (4 << 20) {
            return;
        }
        let mut pool = self.frame_buf_pool.lock().unwrap();
        if pool.len() < 8 {
            pool.push(buf);
        }
    }

    pub fn record_rtt(&self, raw_us: u64, smooth_us: u64) {
        self.rtt_us.store(smooth_us, Relaxed);
        push_capped(&mut self.telem_samples.lock().unwrap().rtt, raw_us);
    }

    pub fn record_cap_to_rx(&self, us: u64) {
        push_capped(&mut self.telem_samples.lock().unwrap().cap_to_rx, us);
    }

    pub fn record_reasm(&self, us: u64) {
        self.reasm_sum.fetch_add(us, Relaxed);
        self.reasm_n.fetch_add(1, Relaxed);
        push_capped(&mut self.telem_samples.lock().unwrap().reasm, us);
    }

    #[allow(dead_code)]
    pub fn record_queue_wait(&self, us: u64) {
        self.queue_sum.fetch_add(us, Relaxed);
        self.queue_n.fetch_add(1, Relaxed);
        push_capped(&mut self.telem_samples.lock().unwrap().queue, us);
    }

    pub fn record_end_to_end(&self, us: u64) {
        self.lat_sum.fetch_add(us, Relaxed);
        self.lat_n.fetch_add(1, Relaxed);
        self.lat_max.fetch_max(us, Relaxed);
        push_capped(&mut self.telem_samples.lock().unwrap().e2e, us);
    }

    #[allow(dead_code)]
    pub fn record_decode(&self, us: u64) {
        self.decode_sum.fetch_add(us, Relaxed);
        self.decode_n.fetch_add(1, Relaxed);
        push_capped(&mut self.telem_samples.lock().unwrap().decode, us);
    }

    #[allow(dead_code)]
    pub fn record_present(&self, us: u64) {
        self.present_sum.fetch_add(us, Relaxed);
        self.present_n.fetch_add(1, Relaxed);
        push_capped(&mut self.telem_samples.lock().unwrap().present, us);
    }

    pub fn record_host_timing(
        &self,
        encode_us: u64,
        tx_queue_us: u64,
        tx_pace_us: u64,
        cap_wait_us: Option<u64>,
    ) {
        self.has_host_timing.store(true, Relaxed);
        self.encode_sum.fetch_add(encode_us, Relaxed);
        self.encode_n.fetch_add(1, Relaxed);
        self.tx_queue_sum.fetch_add(tx_queue_us, Relaxed);
        self.tx_queue_n.fetch_add(1, Relaxed);
        self.tx_pace_sum.fetch_add(tx_pace_us, Relaxed);
        self.tx_pace_n.fetch_add(1, Relaxed);
        if let Some(cw) = cap_wait_us {
            self.cap_wait_sum.fetch_add(cw, Relaxed);
            self.cap_wait_n.fetch_add(1, Relaxed);
        }
    }

    pub fn record_transfer(&self, us: u64) {
        self.transfer_sum.fetch_add(us, Relaxed);
        self.transfer_n.fetch_add(1, Relaxed);
    }

    pub fn record_frame_rx(&self) {
        self.frames.fetch_add(1, Relaxed);
        self.telem_frames_rx.fetch_add(1, Relaxed);
    }

    pub fn record_rendered(&self) {
        self.rendered.fetch_add(1, Relaxed);
        self.telem_frames_rendered.fetch_add(1, Relaxed);
    }

    pub fn record_drop_net(&self, n: u64) {
        if n > 0 {
            self.dropped.fetch_add(n, Relaxed);
            self.telem_drops_net.fetch_add(n as u32, Relaxed);
        }
    }

    #[allow(dead_code)]
    pub fn record_drop_decode(&self, n: u64) {
        if n > 0 {
            self.dropped.fetch_add(n, Relaxed);
            self.telem_drops_decode.fetch_add(n as u32, Relaxed);
        }
    }

    pub fn record_nack_sent(&self) {
        self.nacks.fetch_add(1, Relaxed);
        self.telem_nacks_sent.fetch_add(1, Relaxed);
    }

    pub fn record_keyframe_req(&self) {
        self.keyframe_requests.fetch_add(1, Relaxed);
        self.telem_keyframe_reqs.fetch_add(1, Relaxed);
    }

    pub fn add_pkts_expected(&self, n: u32, big: bool) {
        if n > 0 {
            self.telem_pkts_expected.fetch_add(n, Relaxed);
            if big {
                self.telem_pkts_expected_big.fetch_add(n, Relaxed);
            }
        }
    }

    pub fn add_pkts_missing_orig(&self, n: u32, big: bool) {
        if n > 0 {
            self.telem_pkts_missing_orig.fetch_add(n, Relaxed);
            if big {
                self.telem_pkts_missing_big.fetch_add(n, Relaxed);
            }
        }
    }

    #[allow(dead_code)]
    pub fn record_mft_queued(&self, depth: u32) {
        self.telem_mft_queued_max.fetch_max(depth, Relaxed);
    }

    #[allow(dead_code)]
    pub fn record_decode_queue_len(&self, len: u32) {
        self.telem_decode_queue_max.fetch_max(len, Relaxed);
    }

    fn drain_telemetry_samples(&self) -> (TelemetrySamples, u16, u16) {
        let samples = std::mem::take(&mut *self.telem_samples.lock().unwrap());
        let mft_max = self
            .telem_mft_queued_max
            .swap(0, Relaxed)
            .min(u16::MAX as u32) as u16;
        let q_max = self
            .telem_decode_queue_max
            .swap(0, Relaxed)
            .min(u16::MAX as u32) as u16;
        (samples, mft_max, q_max)
    }

    pub fn take(&self) -> StatsSnapshot {
        let avg = |s: &AtomicU64, n: &AtomicU64| {
            let s = s.swap(0, Relaxed);
            let n = n.swap(0, Relaxed);
            if n == 0 {
                0.0
            } else {
                s as f64 / n as f64 / 1000.0
            }
        };
        let pkts = (self.telem_pkts_expected.load(Relaxed), self.telem_pkts_missing_orig.load(Relaxed));
        let last = std::mem::replace(&mut *self.taken_pkts.lock().unwrap(), pkts);
        let (expected, missing) = (pkts.0.wrapping_sub(last.0), pkts.1.wrapping_sub(last.1));
        StatsSnapshot {
            loss: if expected == 0 { 0.0 } else { (missing as f64 * 100.0 / expected as f64).min(100.0) },
            frames: self.frames.swap(0, Relaxed),
            bytes: self.bytes.swap(0, Relaxed),
            nacks: self.nacks.swap(0, Relaxed),
            dropped: self.dropped.swap(0, Relaxed),
            keyframe_requests: self.keyframe_requests.swap(0, Relaxed),
            rendered: self.rendered.swap(0, Relaxed),
            latency_max_ms: self.lat_max.swap(0, Relaxed) as f64 / 1000.0,
            latency_avg_ms: avg(&self.lat_sum, &self.lat_n),
            net_avg_ms: avg(&self.net_sum, &self.net_n),
            queue_avg_ms: avg(&self.queue_sum, &self.queue_n),
            decode_avg_ms: avg(&self.decode_sum, &self.decode_n),
            present_avg_ms: avg(&self.present_sum, &self.present_n),
            has_host_timing: self.has_host_timing.load(Relaxed),
            encode_avg_ms: avg(&self.encode_sum, &self.encode_n),
            tx_queue_avg_ms: avg(&self.tx_queue_sum, &self.tx_queue_n),
            tx_pace_avg_ms: avg(&self.tx_pace_sum, &self.tx_pace_n),
            reasm_avg_ms: avg(&self.reasm_sum, &self.reasm_n),
            transfer_avg_ms: avg(&self.transfer_sum, &self.transfer_n),
            cap_wait_avg_ms: avg(&self.cap_wait_sum, &self.cap_wait_n),
            rtt_ms: self.rtt_us.load(Relaxed) as f64 / 1000.0,
            target_fps: self.target_fps.load(Relaxed),
            target_kbps: self.target_kbps.load(Relaxed),
        }
    }
}

/// NTP-style offset estimate from UDP ping/pong; keeps the lowest-RTT sample.
#[derive(Default)]
pub struct ClockSync {
    offset: AtomicI64,
    valid: AtomicBool,
    samples: Mutex<Vec<(u64, i64)>>,
}

impl ClockSync {
    fn add(&self, rtt: u64, offset: i64) {
        let mut s = self.samples.lock().unwrap();
        s.push((rtt, offset));
        if s.len() > 32 {
            s.remove(0);
        }
        if let Some(best) = s.iter().min_by_key(|(r, _)| *r) {
            self.offset.store(best.1, Relaxed);
            self.valid.store(true, Relaxed);
        }
    }

    pub fn is_valid(&self) -> bool {
        self.valid.load(Relaxed)
    }

    pub fn host_to_local(&self, host_us: u64) -> Option<u64> {
        if !self.valid.load(Relaxed) {
            return None;
        }
        let v = host_us as i64 - self.offset.load(Relaxed);
        (v >= 0).then_some(v as u64)
    }
}

/// One line in client.log (Windows) or stderr.
fn crumb(msg: &str) {
    crate::crumb(msg);
}

/// A message as it goes over the control and file connections.
pub fn frame_msg(ty: u8, payload: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(payload.len() + 5);
    buf.extend_from_slice(&((payload.len() + 1) as u32).to_le_bytes());
    buf.push(ty);
    buf.extend_from_slice(payload);
    buf
}

pub fn write_msg(s: &mut TcpStream, ty: u8, payload: &[u8]) -> io::Result<()> {
    s.write_all(&frame_msg(ty, payload))
}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn read_msg(s: &mut TcpStream) -> io::Result<(u8, Vec<u8>)> {
    let mut len = [0u8; 4];
    s.read_exact(&mut len)?;
    let len = u32::from_le_bytes(len) as usize;
    if len == 0 || len > 1 << 20 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad message length",
        ));
    }
    let mut body = vec![0u8; len];
    s.read_exact(&mut body)?;
    let ty = body[0];
    body.remove(0);
    Ok((ty, body))
}

/// Everything the UI thread needs to send input. Mouse moves go over UDP
/// (newest wins), everything that must not be lost goes over TCP.
pub struct InputSender {
    /// Messages for the "tcp-tx" thread. Callers (UDP thread, renderer, UI) never touch the
    /// socket themselves, so a slow or stuck TCP write can't freeze video reception.
    tcp: Mutex<Sender<Vec<u8>>>,
    /// Messages that thread hasn't written yet (`net::connect`'s).
    unsent: Arc<AtomicU32>,
    udp: PacketOut,
    token: u32,
    seq: AtomicU32,
    /// Keys held down, and when each last came (`now_us`).
    pressed: Mutex<HashMap<u16, u64>>,
    stats: Arc<Stats>,
    last_kf_req_us: AtomicU64,
    kf_cooldown_us: AtomicU64,
    /// The modifier keys as this host gets them (KeyMap::pack); switchable during the session.
    keys: AtomicU32,
    /// Hash of the privacy-screen picture last sent on this TCP connection (None = not synced yet,
    /// Some(None) = cleared/black, Some(Some(h)) = sent that picture).
    sent_privacy_image: Mutex<Option<Option<u64>>>,
    /// Off on a second screen (until the person turns it on): the keyboard, mouse and touches here
    /// don't reach the host, whichever viewer sends them.
    input_on: AtomicBool,
}

impl InputSender {
    fn new(
        tcp: Sender<Vec<u8>>,
        unsent: Arc<AtomicU32>,
        udp: PacketOut,
        token: u32,
        stats: Arc<Stats>,
        keys: KeyMap,
        input_on: bool,
    ) -> Arc<Self> {
        Arc::new(InputSender {
            tcp: Mutex::new(tcp),
            unsent,
            udp,
            token,
            seq: AtomicU32::new(0),
            pressed: Mutex::new(HashMap::new()),
            stats,
            last_kf_req_us: AtomicU64::new(0),
            kf_cooldown_us: AtomicU64::new(KEYFRAME_COOLDOWN_US),
            keys: AtomicU32::new(keys.pack()),
            sent_privacy_image: Mutex::new(None),
            input_on: AtomicBool::new(input_on),
        })
    }

    fn tcp_send(&self, ty: u8, payload: &[u8]) {
        if let Ok(tx) = self.tcp.lock() {
            self.unsent.fetch_add(1, Relaxed);
            let _ = tx.send(frame_msg(ty, payload));
        }
    }

    /// Whether the keyboard, mouse and touches here work the host.
    pub fn input_on(&self) -> bool {
        self.input_on.load(Relaxed)
    }

    pub fn set_input_on(&self, on: bool) {
        if !on && self.input_on() {
            self.release_all();
        }
        self.input_on.store(on, Relaxed);
    }

    /// Moves this second screen to that side of the host's main display.
    pub fn move_second_screen(&self, side: crate::second_screen::Side) {
        self.tcp_send(T_SECOND_SCREEN, &[side.code()]);
    }

    /// The person ended the second screen: the host needn't keep the display for a reconnect. Back
    /// once that is on its way (the caller hangs up next), or after a moment.
    pub fn end_second_screen(&self) {
        self.tcp_send(T_SECOND_SCREEN, &[0]);
        for _ in 0..20 {
            if self.unsent.load(Relaxed) == 0 {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// T_SMALL_PACKETS.
    fn small_packets(&self) {
        self.tcp_send(T_SMALL_PACKETS, &[1]);
    }

    pub fn mouse_move(&self, x: u16, y: u16) {
        if !self.input_on() {
            return;
        }
        let seq = self.seq.fetch_add(1, Relaxed).wrapping_add(1);
        let mut w = Writer::with_capacity(16);
        w.udp_header(U_MOUSE_MOVE, 0, self.token).u32(seq).u16(x).u16(y);
        (self.udp)(&w.0);
    }

    pub fn mouse_button(&self, button: u8, down: bool, x: u16, y: u16) {
        if !self.input_on() {
            return;
        }
        let mut w = Writer::with_capacity(6);
        w.u8(button).u8(down as u8).u16(x).u16(y);
        self.tcp_send(T_MOUSE_BUTTON, &w.0);
    }

    /// Game mode: press/release wherever the remote pointer currently is.
    pub fn mouse_button_here(&self, button: u8, down: bool) {
        if !self.input_on() {
            return;
        }
        let mut w = Writer::with_capacity(6);
        w.u8(button).u8(down as u8 | 2).u16(0).u16(0);
        self.tcp_send(T_MOUSE_BUTTON, &w.0);
    }

    /// Game mode: raw mouse deltas.
    pub fn mouse_relative(&self, mut dx: i32, mut dy: i32) {
        if !self.input_on() {
            return;
        }
        while dx != 0 || dy != 0 {
            let sx = dx.clamp(i16::MIN as i32, i16::MAX as i32);
            let sy = dy.clamp(i16::MIN as i32, i16::MAX as i32);
            dx -= sx;
            dy -= sy;
            let seq = self.seq.fetch_add(1, Relaxed).wrapping_add(1);
            let mut w = Writer::with_capacity(16);
            w.udp_header(U_MOUSE_REL, 0, self.token).u32(seq).i16(sx as i16).i16(sy as i16);
            (self.udp)(&w.0);
        }
    }

    /// Plain text for the remote clipboard.
    pub fn clipboard(&self, text: &str) {
        let mut w = Writer::with_capacity(text.len() + 1);
        w.u8(CLIP_TEXT).bytes(text.as_bytes());
        if w.0.len() < (1 << 20) - 16 {
            self.tcp_send(T_CLIPBOARD, &w.0);
        }
    }

    /// Announce copied files on the viewer's clipboard to the host (T_CLIPBOARD format 1).
    /// Only effective when `SessionInfo::file_clip_bidir` is true.
    pub fn clipboard_files(&self, clip: &crate::files::ClipFiles) {
        let payload = clip.encode();
        if payload.len() < (1 << 20) - 16 {
            self.tcp_send(T_CLIPBOARD, &payload);
        }
    }

    /// Press `keys` in order and release them in reverse, bypassing the key mapping
    /// (scancodes are what the Mac should see: 0xE05B = Command, 0x38 = Option, 0x1D = Control).
    pub fn combo(&self, keys: &[u16]) {
        if !self.input_on() {
            return;
        }
        for &k in keys {
            let mut w = Writer::with_capacity(3);
            w.u16(k).u8(1);
            self.tcp_send(T_KEY, &w.0);
        }
        for &k in keys.iter().rev() {
            let mut w = Writer::with_capacity(3);
            w.u16(k).u8(0);
            self.tcp_send(T_KEY, &w.0);
        }
    }

    /// Units of 1/120 wheel notch; dy > 0 scrolls up.
    pub fn scroll(&self, dx: i16, dy: i16, kind: ScrollKind) {
        if !self.input_on() {
            return;
        }
        let mut w = Writer::with_capacity(5);
        w.i16(dx).i16(dy).u8(kind.flags());
        self.tcp_send(T_SCROLL, &w.0);
    }

    fn remap(&self, sc: u16) -> u16 {
        KeyMap::unpack(self.keys.load(Relaxed)).map(sc)
    }

    /// The modifier keys from now on (DIRECT for a host with this viewer's system). Those held
    /// down are lifted first: their key-up would come as another key.
    pub fn set_keys(&self, keys: KeyMap) {
        if self.keys.load(Relaxed) != keys.pack() {
            self.release_all();
            self.keys.store(keys.pack(), Relaxed);
        }
    }

    /// `scancode`: PC Set-1, extended keys as 0xE0xx.
    pub fn key(&self, scancode: u16, down: bool) {
        self.host_key(self.remap(scancode), down);
    }

    /// The same of a key called what the host calls it: past the key mapping, as `combo`.
    pub fn host_key(&self, sc: u16, down: bool) {
        if !self.input_on() {
            return;
        }
        let repeat = {
            let mut p = self.pressed.lock().unwrap();
            let now = now_us();
            if down {
                match p.insert(sc, now) {
                    // Auto-repeat comes every <= 0.5 s after <= 1 s delay. An older entry means the
                    // key-up was lost (window switch, swallowed by another hook): lift it first so the
                    // Mac sees a fresh press instead of a "repeat" that input methods ignore.
                    Some(prev) if now.saturating_sub(prev) > 1_100_000 => {
                        let msg = format!("key heal: sc=0x{sc:x} stuck {} ms", now.saturating_sub(prev) / 1000);
                        crate::crumb(&msg);
                        let mut w = Writer::with_capacity(3);
                        w.u16(sc).u8(0);
                        self.tcp_send(T_KEY, &w.0);
                        false
                    }
                    Some(_) => true,
                    None => false,
                }
            } else {
                p.remove(&sc);
                false
            }
        };
        let mut w = Writer::with_capacity(3);
        w.u16(sc).u8(down as u8 | (repeat as u8) << 1);
        self.tcp_send(T_KEY, &w.0);
    }

    /// Whether pressing `scancode` now (before the key mapping, as passed to `key`) would be the
    /// paste shortcut on a host running `host_os` (OS_WINDOWS / OS_MAC).
    pub fn is_paste(&self, scancode: u16, host_os: u8) -> bool {
        let held: Vec<u16> = self.pressed.lock().unwrap().keys().copied().collect();
        crate::files::is_paste_combo(&held, self.remap(scancode), host_os)
    }

    /// Lift every key we pressed (focus lost) so nothing sticks on the Mac.
    pub fn release_all(&self) {
        if !self.input_on() {
            return;
        }
        let keys: Vec<u16> = self.pressed.lock().unwrap().drain().map(|(k, _)| k).collect();
        for sc in keys {
            let mut w = Writer::with_capacity(3);
            w.u16(sc).u8(0);
            self.tcp_send(T_KEY, &w.0);
        }
        self.tcp_send(T_RELEASE_ALL, &[]);
    }

    /// The window's video area in physical pixels: the host streams at most that much
    /// (same aspect ratio), so a small window costs less and is shown 1:1 without rescaling.
    pub fn viewport(&self, w: u32, h: u32) {
        let mut wr = Writer::with_capacity(4);
        wr.u16(w.min(65535) as u16).u16(h.min(65535) as u16);
        self.tcp_send(T_VIEWPORT, &wr.0);
    }

    /// Sends (or clears, when `None` or empty) the picture for the host's privacy screen in
    /// chunks over the control TCP stream. Deduplicates unchanged images on the same connection.
    pub fn send_privacy_image(&self, bytes: Option<&[u8]>) {
        let data = bytes.filter(|b| !b.is_empty());
        let tag = data.map(fnv64);
        {
            let mut sent = self.sent_privacy_image.lock().unwrap();
            if *sent == Some(tag) {
                return;
            }
            // Nothing was sent yet and there is no picture: the host already defaults to black.
            if sent.is_none() && tag.is_none() {
                *sent = Some(None);
                return;
            }
            *sent = Some(tag);
        }
        match data {
            None => {
                let mut w = Writer::with_capacity(8);
                w.u32(0).u32(0);
                self.tcp_send(T_PRIVACY_IMAGE, &w.0);
            }
            Some(b) => {
                if b.len() as u64 > crate::config::PRIVACY_IMAGE_MAX
                    || crate::config::picture_kind(b).is_none()
                {
                    return;
                }
                let total = b.len() as u32;
                let mut offset = 0usize;
                while offset < b.len() {
                    let end = (offset + PRIVACY_IMAGE_CHUNK).min(b.len());
                    let chunk = &b[offset..end];
                    let mut w = Writer::with_capacity(8 + chunk.len());
                    w.u32(total).u32(offset as u32).bytes(chunk);
                    self.tcp_send(T_PRIVACY_IMAGE, &w.0);
                    offset = end;
                }
            }
        }
    }

    /// Syncs the viewer's configured privacy-screen picture (from data_dir()) to the host if it
    /// hasn't been sent (or has changed) on this connection.
    pub fn sync_privacy_image(&self) {
        let bytes = crate::config::privacy_image_bytes();
        self.send_privacy_image(bytes.as_deref());
    }

    /// Privacy screen on the host (PRIVACY_MODE_*): its own displays go black (or show the
    /// viewer's picture) or go dark; the stream doesn't. `screen`: for PRIVACY_MODE_DISPLAYS_OFF,
    /// the virtual monitor the host's windows gather on meanwhile (超级屏; OWN_SCREEN: the size of
    /// this viewer's); None: just dark (a Windows host takes that as OWN_SCREEN).
    pub fn privacy(&self, mode: u8, screen: Option<crate::session::Screen>) {
        if mode != PRIVACY_MODE_OFF {
            self.sync_privacy_image();
        }
        let mut w = Writer::with_capacity(8);
        w.u8(mode);
        if let Some((width, height, scale)) = screen.filter(|_| mode == PRIVACY_MODE_DISPLAYS_OFF) {
            w.u16(width).u16(height).u16(scale);
        }
        self.tcp_send(T_PRIVACY, &w.0);
    }

    /// Ask the host to send the files on its clipboard (over the file connection).
    pub fn file_pull(&self) {
        self.tcp_send(T_FILE_PULL, &[]);
    }

    pub fn set_visible(&self, visible: bool) {
        self.tcp_send(T_VISIBILITY, &[visible as u8]);
    }

    /// Immediate keyframe request (manual refresh or new stream start).
    pub fn request_keyframe(&self) {
        let now = now_us().max(1);
        self.last_kf_req_us.store(now, Relaxed);
        self.tcp_send(T_REQUEST_KEYFRAME, &[]);
        self.stats.record_keyframe_req();
    }

    /// Shared 200 ms rate-limited keyframe request used by both UDP reassembly and decoder.
    pub fn request_keyframe_throttled(&self) -> bool {
        let now = now_us().max(1);
        loop {
            let prev = self.last_kf_req_us.load(Relaxed);
            if prev != 0 && now.saturating_sub(prev) < self.kf_cooldown_us.load(Relaxed) {
                return false;
            }
            if self
                .last_kf_req_us
                .compare_exchange_weak(prev, now, Relaxed, Relaxed)
                .is_ok()
            {
                self.tcp_send(T_REQUEST_KEYFRAME, &[]);
                self.stats.record_keyframe_req();
                return true;
            }
        }
    }
}

/// Called on `udp-rx` with each complete frame, in place of sending it to `Client::frames`.
/// It must not block: it runs between packets, and the NACK timers run on that thread. The Mac
/// viewer only copies the frame and queues it for its display layer; going through the channel
/// to a thread of its own cost it a wake-up per frame, which on a busy Mac now and then took
/// several ms.
pub type FrameSink = Box<dyn FnMut(Frame) + Send>;

/// Where a consumer puts its FrameSink; `udp-rx` takes it with the next frame. Set it before
/// `signal_video_ready`, so no frame goes to the channel first.
#[derive(Clone, Default)]
pub struct FrameSinkSlot(Arc<Mutex<Option<FrameSink>>>);

impl FrameSinkSlot {
    pub fn set(&self, sink: FrameSink) {
        *self.0.lock().unwrap() = Some(sink);
    }
    fn take(&self) -> Option<FrameSink> {
        self.0.lock().unwrap().take()
    }
}

pub struct Client {
    pub info: SessionInfo,
    pub input: Arc<InputSender>,
    pub stats: Arc<Stats>,
    pub audio: Arc<AudioQueue>,
    pub frames: Receiver<Frame>,
    pub frame_sink: FrameSinkSlot,
    pub pyro_stream: PyroStreamSlot,
    pub events: Receiver<Event>,
    pub closer: Closer,
}

impl Client {
    /// Signals `udp-rx` to send `U_HELLO` and start receiving video.
    pub fn signal_video_ready(&self) {
        self.stats.video_ready.store(true, Relaxed);
    }

    /// The control connection's socket (the Mac viewer asks which interface it uses).
    #[cfg(unix)]
    pub fn tcp_fd(&self) -> i32 {
        use std::os::unix::io::AsRawFd;
        self.closer.tcp.as_raw_fd()
    }
}

/// Receive threads must not wait behind the decoder or the UI: the highest priority an app
/// thread gets (Windows: time-critical; macOS: the user-interactive QoS class).
pub fn raise_thread_priority() {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL,
        };
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    unsafe {
        extern "C" {
            fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

/// A HelloAck too short to parse: not a uulan host of a compatible version.
const SHORT_HELLO_ACK: &str =
    "被控端的回复不完整：它可能不是 uulan，或两边的 uulan 版本不一致，请都更新到最新版";
/// No HelloAck in 15 s.
const HELLO_ACK_TIMEOUT: &str =
    "等了 15 秒被控端还没有回应：对方电脑可能卡住了或网络很差，请稍后再试";
/// Closed without a HelloAck: hosts before the refusal reasons, or not uulan at all.
const HELLO_ACK_CLOSED: &str =
    "被控端没有回应就断开了连接：对方的 uulan 可能太旧，请两边都更新到最新版后再试";

/// The host has no encryption and the way to it is no private network.
const NOT_ENCRYPTED: &str = "对方的 uulan 版本较旧，不支持加密。通过公网连接必须加密，请先把对方更新到最新版";
/// It had when we last spoke to it.
const ENCRYPTION_GONE: &str = "这台电脑以前是加密连接的，这次却不支持加密，可能有别的电脑占用了它的地址。\
     为了不泄露密码，这次没有连接。如果对方确实换回了旧版 uulan，把它从设备列表里删掉再连";

/// The host is there and says no (for the user).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct Refused(String);

#[cfg(not(target_arch = "wasm32"))]
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl std::error::Error for Refused {}

/// Agrees with the host on keys, from the password. None: a host from before encryption, which closed
/// the connection.
#[cfg(not(target_arch = "wasm32"))]
fn exchange_keys(tcp: &mut TcpStream, password: &str) -> Result<Option<crate::secure::Keys>> {
    let half = crate::secure::Half::new(password.as_bytes(), false);
    tcp.set_read_timeout(Some(Duration::from_secs(10)))?;
    let answer = write_msg(tcp, T_SECURE, half.message()).and_then(|_| read_msg(tcp));
    let _ = tcp.set_read_timeout(None);
    use io::ErrorKind::*;
    match answer {
        Ok((T_SECURE, theirs)) => half.finish(&theirs).map(Some).ok_or_else(|| anyhow!(SHORT_HELLO_ACK)),
        Ok((T_HELLO_ACK, b)) if b.first().is_some_and(|s| *s != 0) => bail!(Refused(crate::session::hello_refused(b[0], &b[1..]).to_string())),
        Ok(_) => bail!(SHORT_HELLO_ACK),
        Err(e) if matches!(e.kind(), UnexpectedEof | ConnectionReset | ConnectionAborted | BrokenPipe) => Ok(None),
        Err(e) if matches!(e.kind(), TimedOut | WouldBlock) => bail!(HELLO_ACK_TIMEOUT),
        Err(e) => bail!(crate::session::connection_broke(&e)),
    }
}

/// The Hello message. After the password, optional and in this order (older hosts stop reading
/// early): the window's video area (0×0 = none), the screen it is shown on, `stream_trailer` (the
/// HelloAck then ends with what was granted), and what kind of session it is if not remote control.
/// One that is there needs those before it, zeros if need be.
fn hello(p: &Params) -> Vec<u8> {
    let pw = p.password.as_bytes();
    let flags = if p.cursor_in_video {
        F_CURSOR_IN_VIDEO
    } else {
        0
    } | if p.audio { F_AUDIO } else { 0 }
        | if p.clipboard {
            F_CLIPBOARD | F_FILE_CLIP | F_FILE_CLIP_BIDIR
        } else {
            0
        }
        | F_TELEMETRY
        | F_FILE_BROWSE
        | if p.chroma_444 { F_CHROMA_444 } else { 0 };
    let mut w = Writer::default();
    w.u16(VERSION)
        .u16(p.width)
        .u16(p.height)
        .u16(p.fps)
        .u32(p.bitrate_kbps)
        .u8(if p.pyrowave {
            if p.pyrowave_gpu {
                CODEC_PYROWAVE_GPU
            } else {
                CODEC_PYROWAVE_CPU
            }
        } else {
            match (p.hevc, p.prefer_hevc) {
                (true, _) => CODEC_HEVC,
                (false, true) => CODEC_PREFER_HEVC,
                (false, false) => CODEC_H264,
            }
        })
        .u8(flags)
        .u32(p.display_id)
        .u16(pw.len() as u16)
        .bytes(pw);
    let viewport = p.viewport.filter(|v| v.0 > 0 && v.1 > 0);
    let screen = p.screen.filter(|s| s.0 > 0 && s.1 > 0);
    let stream = stream_trailer(p);
    let special = p.second_screen.is_some();
    if viewport.is_some() || screen.is_some() || stream != 0 || special {
        let (vw, vh) = viewport.unwrap_or((0, 0));
        w.u16(vw).u16(vh);
    }
    if screen.is_some() || stream != 0 || special {
        let (sw, sh, scale) = screen.unwrap_or((0, 0, 0));
        w.u16(sw).u16(sh).u16(scale);
    }
    if stream != 0 || special {
        w.u32(stream);
    }
    if let Some(d) = &p.second_screen {
        w.u8(KIND_SECOND_SCREEN).str8(&d.name).str8(&d.id);
    }
    w.0
}

/// What the viewer takes of the stream and the pointer, and HELLO_RESUME_PRIVACY.
fn stream_trailer(p: &Params) -> u32 {
    use crate::regions::{CAP_444, CAP_DUAL_ATLAS, CAP_H264_TOO, CAP_REGIONS, CAP_SHARP_POINTER, CAP_TIERS};
    let regions = CAP_REGIONS
        | CAP_TIERS
        | CAP_DUAL_ATLAS
        | if p.chroma_444 { CAP_444 } else { 0 }
        | if p.hevc && p.prefer_hevc { CAP_H264_TOO } else { 0 };
    (if p.regions { regions } else { 0 })
        | if p.resume_privacy { HELLO_RESUME_PRIVACY } else { 0 }
        | if p.sharp_pointer { CAP_SHARP_POINTER } else { 0 }
        | CAP_FEC
        // (The browser page plays the samples as they come.)
        | if cfg!(target_arch = "wasm32") { 0 } else { CAP_OPUS }
}

/// A stream by its parts, in logs and test reports: "HEVC 4:4:4 regions".
pub fn stream_name(hevc: bool, chroma_444: bool, regions: bool) -> String {
    let codec = if hevc { "HEVC" } else { "H.264" };
    format!("{codec}{}{}", if chroma_444 { " 4:4:4" } else { "" }, if regions { " regions" } else { "" })
}

impl SessionInfo {
    /// What the HelloAck from `addr` to a Hello with `p` says; what to tell the user if the host
    /// refused, or it can't be read.
    fn from_ack(body: &[u8], addr: SocketAddr, p: &Params) -> Result<SessionInfo> {
        let mut r = Reader::new(body);
        let status = r.u8().ok_or_else(|| anyhow!(SHORT_HELLO_ACK))?;
        if status != 0 {
            bail!("{}", crate::session::hello_refused(status, r.rest()));
        }
        let parse = || -> Option<SessionInfo> {
            let mut r = Reader::new(&body[1..]);
            let token = r.u32()?;
            let udp_port = r.u16()?;
            let width = r.u16()? as u32;
            let height = r.u16()? as u32;
            let fps = r.u16()? as u32;
            let bitrate_kbps = r.u32()?;
            let codec = r.u8()?;
            let mut info = SessionInfo {
                addr,
                token,
                udp_port,
                width,
                height,
                fps,
                bitrate_kbps,
                hevc: codec == CODEC_HEVC,
                pyrowave: codec == CODEC_PYROWAVE_CPU || codec == CODEC_PYROWAVE_GPU,
                pyrowave_gpu: codec == CODEC_PYROWAVE_GPU,
                chroma_444: false,
                audio: false,
                clipboard: false,
                file_clip: false,
                file_clip_bidir: false,
                file_browse: false,
                cursor_in_video: false,
                telemetry: false,
                display_id: 0,
                displays: Vec::new(),
                host_name: String::new(),
                host_id: String::new(),
                host_os: OS_MAC,
                caps: 0,
                regions: false,
                dual_atlas: false,
                encrypted: false,
                far: Vec::new(),
                door: Default::default(),
                p2p: false,
            };
            let granted = r.u8()?;
            info.audio = granted & F_AUDIO != 0;
            info.clipboard = granted & F_CLIPBOARD != 0;
            info.file_clip = granted & F_FILE_CLIP != 0 && info.clipboard;
            info.file_clip_bidir = granted & F_FILE_CLIP_BIDIR != 0 && info.file_clip;
            info.file_browse = granted & F_FILE_BROWSE != 0;
            info.cursor_in_video = granted & F_CURSOR_IN_VIDEO != 0;
            info.telemetry = granted & F_TELEMETRY != 0;
            info.chroma_444 = granted & F_CHROMA_444 != 0;
            info.display_id = r.u32()?;
            info.displays = read_displays(&mut r)?;
            info.host_name = r.str8()?;
            info.host_os = r.u8().unwrap_or(OS_MAC);
            info.caps = r.u32().unwrap_or_else(|| legacy_caps(info.host_os));
            let stream = if stream_trailer(p) != 0 || p.second_screen.is_some() { r.u32().unwrap_or(0) } else { 0 };
            info.host_id = r.str8().unwrap_or_default();
            for _ in 0..r.u8().unwrap_or(0) {
                let Some(&[a, b, c, d]) = r.bytes(4) else { break };
                info.far.push(std::net::Ipv4Addr::new(a, b, c, d));
            }
            info.door = crate::known::DoorAt { id: r.str8().unwrap_or_default(), relay: r.str8().unwrap_or_default() };
            use crate::regions::{CAP_444, CAP_DUAL_ATLAS, CAP_REGIONS, CAP_TIERS};
            let needed = CAP_REGIONS | CAP_TIERS | if info.chroma_444 { CAP_444 } else { 0 };
            info.regions = stream & needed == needed;
            info.dual_atlas = info.regions && stream & CAP_DUAL_ATLAS != 0;
            Some(info)
        };
        parse().ok_or_else(|| anyhow!(SHORT_HELLO_ACK))
    }

    /// As a viewer with a PC's keys sends them: only a Mac host's differ. (The Mac viewer maps them
    /// itself, ViewerWindow.swift; the web viewer, which may have either, sets its own.)
    fn keys(&self, p: &Params) -> KeyMap {
        if self.host_os == OS_MAC {
            p.keys
        } else {
            KeyMap::DIRECT
        }
    }

    fn new_stats(&self) -> Arc<Stats> {
        let stats = Arc::new(Stats::default());
        stats.target_fps.store(self.fps.max(1), Relaxed);
        stats.target_kbps.store(self.bitrate_kbps, Relaxed);
        stats
    }
}

/// The host's messages on the control connection once the session runs: into `Stats` or an Event.
struct ControlIn {
    stats: Arc<Stats>,
    last_targets_rev: Option<u32>,
}

impl ControlIn {
    fn new(stats: Arc<Stats>) -> Self {
        ControlIn { stats, last_targets_rev: None }
    }

    fn message(&mut self, ty: u8, body: &[u8]) -> Option<Event> {
        if ty == T_STREAM_SIZE && body.len() >= 8 {
            let mut r = Reader::new(body);
            if let (Some(w), Some(h), Some(id)) = (r.u16(), r.u16(), r.u32()) {
                self.stats.pending_size.store((w as u64) << 48 | (h as u64) << 32 | id as u64, Relaxed);
            }
            return None;
        }
        let ev = parse_event(ty, body)?;
        if let Event::StreamTargets { fps, kbps, revision, .. } = &ev {
            if self.last_targets_rev.is_none_or(|prev| *revision >= prev) {
                self.last_targets_rev = Some(*revision);
                if *fps > 0 {
                    self.stats.target_fps.store(*fps as u32, Relaxed);
                }
                if *kbps > 0 {
                    self.stats.target_kbps.store(*kbps, Relaxed);
                }
            }
        }
        Some(ev)
    }
}

#[cfg(target_arch = "wasm32")]
pub fn connect(_host: &str, _port: u16, _p: &Params) -> Result<Client> {
    bail!("no sockets in a browser: carried::Carried")
}

#[cfg(not(target_arch = "wasm32"))]
pub fn connect(host: &str, port: u16, p: &Params) -> Result<Client> {
    connect_over(host, port, p, crate::testlink::Spec::from_env())
}

/// How the host is reached, if not simply at its address. Lives as long as the connection.
#[cfg(not(target_arch = "wasm32"))]
enum By {
    Address,
    /// A stand-in for a far link.
    Link(crate::testlink::Link),
    #[cfg(feature = "p2p")]
    Way(uulan_p2p::Way),
}

/// The control connection to a host, with the keys agreed on (None: an older host).
#[cfg(not(target_arch = "wasm32"))]
struct Reached {
    tcp: TcpStream,
    keys: Option<crate::secure::Keys>,
    /// What `tcp` is connected to.
    addr: SocketAddr,
    /// The host's address, if that is how it was reached.
    ip: Option<std::net::Ipv4Addr>,
    by: By,
}

#[cfg(not(target_arch = "wasm32"))]
fn open_control(addr: SocketAddr) -> Result<TcpStream> {
    // Shown to the user as is (every viewer).
    let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).map_err(|e| anyhow!(crate::session::connect_failed(addr, &e)))?;
    tcp.set_nodelay(true)?;
    Ok(tcp)
}

/// At its address.
#[cfg(not(target_arch = "wasm32"))]
fn reach(host: &str, port: u16, password: &str, link: Option<crate::testlink::Spec>) -> Result<Reached> {
    let link = link.map(crate::testlink::Link::new);
    let real = (host, port).to_socket_addrs().ok().and_then(|mut a| a.find(|a| a.is_ipv4()));
    let Some((real, IpAddr::V4(ip))) = real.map(|a| (a, a.ip())) else { bail!(crate::session::host_not_found(host)) };
    let addr = link.as_ref().map_or(Ok(real), |l| l.tcp(real))?;
    let mut tcp = open_control(addr)?;
    let keys = exchange_keys(&mut tcp, password)?;
    if keys.is_none() {
        // An older host. The password goes to it in the clear, so not where others could be listening
        // or posing as it.
        if crate::known::encrypts(host, ip, port) {
            bail!(ENCRYPTION_GONE);
        }
        if crate::discovery::is_public(ip) {
            bail!(NOT_ENCRYPTED);
        }
        tcp = open_control(addr)?;
    }
    Ok(Reached { tcp, keys, addr, ip: Some(ip), by: link.map_or(By::Address, By::Link) })
}

/// Through its door, from another network.
#[cfg(feature = "p2p")]
fn reach_door(door: &crate::known::DoorAt, password: &str) -> Result<Reached> {
    let way = uulan_p2p::Way::find(&door.id, &door.relay).inspect_err(|e| crumb(&format!("p2p: {e:#}")))?;
    crumb(&format!("p2p: a straight way to {} after {} ms:{}", way.there, way.took.as_millis(), way.how));
    let mut tcp = open_control(way.tcp)?;
    let Some(keys) = exchange_keys(&mut tcp, password)? else { bail!(HELLO_ACK_CLOSED) };
    Ok(Reached { tcp, keys: Some(keys), addr: way.tcp, ip: None, by: By::Way(way) })
}

/// How much longer than on a LAN the host may take before its door is tried too.
#[cfg(feature = "p2p")]
const HERE_FIRST: Duration = Duration::from_millis(400);

/// Neither here nor from afar.
#[cfg(feature = "p2p")]
const NO_WAY: &str = "没有连上：对方不在这个局域网里，从外网也找不到它。请确认对方电脑开着，并且在「本机」页打开了「外网」";
#[cfg(feature = "p2p")]
const NOBODY: &str = "找不到这台电脑。请检查设备码，并确认对方电脑开着、在「本机」页打开了「外网」";
#[cfg(feature = "p2p")]
const NOT_STRAIGHT: &str = "找到了对方，但两边的网络不允许直连。换个网络（比如手机热点）再试";

#[cfg(feature = "p2p")]
fn not_straight(e: &anyhow::Error) -> bool {
    e.downcast_ref() == Some(&uulan_p2p::NoWay::NotStraight)
}

/// By its code (设备码), from anywhere.
#[cfg(feature = "p2p")]
fn reach_code(code: &crate::code::Code, password: &str) -> Result<Reached> {
    reach_door(&crate::known::door_of(code), password).map_err(|e| match e.downcast_ref::<uulan_p2p::NoWay>() {
        Some(_) if not_straight(&e) => anyhow!(NOT_STRAIGHT),
        Some(_) => anyhow!(NOBODY),
        None => e,
    })
}

/// At its address, or through its door if that doesn't lead there: whichever is first.
#[cfg(feature = "p2p")]
fn reach_either(host: &str, port: u16, password: &str, door: crate::known::DoorAt) -> Result<Reached> {
    let (tx, rx) = channel();
    let (host, pw, tx2) = (host.to_string(), password.to_string(), tx.clone());
    std::thread::Builder::new().name("reach-here".into()).spawn(move || {
        let _ = tx2.send(reach(&host, port, &pw, None));
    })?;
    let mut left = 2;
    match rx.recv_timeout(HERE_FIRST) {
        Ok(Ok(r)) => return Ok(r),
        Ok(Err(e)) if e.is::<Refused>() => return Err(e),
        Ok(Err(_)) => left = 1,
        Err(_) => {}
    }
    let pw = password.to_string();
    std::thread::Builder::new().name("reach-door".into()).spawn(move || {
        let _ = tx.send(reach_door(&door, &pw));
    })?;
    let mut why = NO_WAY;
    for _ in 0..left {
        match rx.recv()? {
            Ok(r) => return Ok(r),
            Err(e) if e.is::<Refused>() => return Err(e),
            Err(e) if not_straight(&e) => why = NOT_STRAIGHT,
            Err(_) => {}
        }
    }
    bail!(why)
}

/// `connect`; `link`: through a stand-in for a far link (tests, UULAN_LINK).
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_over(host: &str, port: u16, p: &Params, link: Option<crate::testlink::Spec>) -> Result<Client> {
    #[cfg(feature = "p2p")]
    if let Some(code) = crate::code::Code::parse(host) {
        return start(host, port, p, reach_code(&code, &p.password)?);
    }
    #[cfg(feature = "p2p")]
    if let Some(door) = crate::known::door(host, port).filter(|_| link.is_none()) {
        return start(host, port, p, reach_either(host, port, &p.password, door)?);
    }
    start(host, port, p, reach(host, port, &p.password, link)?)
}

/// The session with a host that was reached.
#[cfg(not(target_arch = "wasm32"))]
fn start(host: &str, port: u16, p: &Params, r: Reached) -> Result<Client> {
    let Reached { tcp, keys, addr, ip: real_ip, by } = r;
    let (seal, unseal) = keys.as_ref().map(|k| k.control(crate::secure::Side::Viewer)).unzip();
    let mut tcp_out = crate::wire::MsgOut::new(tcp.try_clone()?, seal);
    let mut tcp_in = crate::wire::MsgIn::new(tcp.try_clone()?, unseal);
    // The host knows from being able to open it that the password is right.
    let without = keys.is_some().then(|| Params { password: String::new(), ..p.clone() });
    tcp_out.send(T_HELLO, &hello(without.as_ref().unwrap_or(p)))?;

    let (body, early_events) = read_hello_ack(&mut tcp_in)?;
    let mut info = SessionInfo::from_ack(&body, addr, p)?;
    // It took this for remote control: not what the person picked.
    if p.second_screen.is_some() && info.caps & CAP_SECOND_SCREEN == 0 {
        bail!("{}", crate::second_screen::host_too_old(&info.host_name));
    }
    let (seal, unseal) = keys.as_ref().map(|k| k.packets(crate::secure::Side::Viewer)).unzip();
    let seal = seal.map(Arc::new);
    if let Some(k) = &keys {
        info.encrypted = true;
        crate::secure::session_started(info.token, k);
        crate::known::met(host, real_ip, port, &info.host_id, &info.far, &info.door);
    }

    let sock = socket2::Socket::new(
        socket2::Domain::IPV4,
        socket2::Type::DGRAM,
        Some(socket2::Protocol::UDP),
    )?;
    // Big enough for a 4K keyframe burst; macOS caps it at kern.ipc.maxsockbuf (8 MB).
    for mb in [16, 8, 6, 4, 2] {
        if sock.set_recv_buffer_size(mb << 20).is_ok() {
            break;
        }
    }
    let _ = sock.set_send_buffer_size(1 << 20);
    let _ = sock.set_tos(0xB8);
    sock.bind(&SocketAddr::from(([0, 0, 0, 0], 0)).into())?;
    let udp: UdpSocket = sock.into();
    udp.set_read_timeout(Some(Duration::from_millis(2)))?;
    let host_udp = SocketAddr::new(real_ip.map_or(addr.ip(), IpAddr::V4), info.udp_port);
    let host_udp = match &by {
        By::Address => host_udp,
        By::Link(l) => l.udp(host_udp)?,
        #[cfg(feature = "p2p")]
        By::Way(w) => {
            info.p2p = true;
            w.udp
        }
    };

    let stats = info.new_stats();
    let audio = Arc::new(AudioQueue::default());
    let stop = Arc::new(AtomicBool::new(false));
    let (tcp_tx, tcp_rx) = channel::<Vec<u8>>();
    let closer = Closer { stop: stop.clone(), tcp: tcp.try_clone()?, tcp_tx: tcp_tx.clone(), coming_back: false, _by: by };
    let unsent = Arc::new(AtomicU32::new(0));
    let to_send = unsent.clone();
    std::thread::Builder::new().name("tcp-tx".into()).spawn(move || {
        while let Ok(msg) = tcp_rx.recv() {
            if msg.is_empty() {
                tcp_out.shutdown(std::net::Shutdown::Write);
                break;
            }
            let (t0, len) = (Instant::now(), msg.len());
            if tcp_out.send_frame(msg).is_err() {
                // Wake tcp-rx immediately instead of leaving it blocked on silent link loss.
                tcp_out.shutdown(std::net::Shutdown::Both);
                break;
            }
            // (The closer's own messages aren't counted.)
            let _ = to_send.try_update(Relaxed, Relaxed, |n| n.checked_sub(1));
            let ms = t0.elapsed().as_millis();
            if ms >= 50 {
                crumb(&format!("tcp write of {len} bytes took {ms} ms"));
            }
        }
    })?;
    let input_bind: SocketAddr = match host_udp {
        SocketAddr::V4(_) => SocketAddr::from(([0, 0, 0, 0], 0)),
        SocketAddr::V6(_) => SocketAddr::from(([0u16; 8], 0)),
    };
    let input_udp = UdpSocket::bind(input_bind).context("bind input UDP socket")?;
    input_udp.set_nonblocking(true)?;
    let (keys, on) = (info.keys(p), p.second_screen.is_none());
    let input = InputSender::new(tcp_tx, unsent, sealed_packets_to(input_udp, host_udp, seal.clone()), info.token, stats.clone(), keys, on);

    let (ev_tx, ev_rx) = channel();
    for ev in early_events {
        let _ = ev_tx.send(ev);
    }

    let notices = ev_tx.clone();
    {
        let stop = stop.clone();
        let stats = stats.clone();
        std::thread::Builder::new().name("tcp-rx".into()).spawn(move || {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            raise_thread_priority();
            let mut control = ControlIn::new(stats);
            let reason = loop {
                if stop.load(Relaxed) {
                    return; // closed on purpose: no Disconnected event
                }
                match tcp_in.recv() {
                    Ok((ty, body)) => {
                        if let Some(ev) = control.message(ty, &body) {
                            if ev_tx.send(ev).is_err() {
                                break "receiver gone".to_string();
                            }
                        }
                    }
                    Err(e) => break crate::session::connection_broke(&e),
                }
            };
            if stop.swap(true, Relaxed) {
                return;
            }
            let _ = ev_tx.send(Event::Disconnected(reason));
        })?;
    }

    let out = sealed_packets_to(udp.try_clone()?, host_udp, seal);
    let (mut rx, frame_rx) = UdpRx::new(
        out,
        host_udp.ip(),
        info.token,
        info.telemetry,
        input.clone(),
        audio.clone(),
        stop,
        notices,
    );
    rx.regions = info.regions;
    rx.pyrowave = info.pyrowave;
    // (A tunnel between private networks has room for 1280 bytes, and tells nobody.)
    let tunnel =
        real_ip.is_none_or(|ip| crate::discovery::is_overlay(ip) || crate::discovery::is_public(ip));
    if tunnel
        || std::env::var_os("UULAN_SMALL_PACKETS").is_some()
        || SMALL_PACKET_HOSTS.lock().unwrap().contains(&addr.ip())
    {
        rx.ask_small_packets(now_us());
    }
    let frame_sink = rx.sink_slot.clone();
    let pyro_stream = rx.pyro_stream_slot.clone();
    std::thread::Builder::new()
        .name("udp-rx".into())
        .spawn(move || rx.run(udp, unseal))?;

    Ok(Client {
        info,
        input,
        stats,
        audio,
        frames: frame_rx,
        frame_sink,
        pyro_stream,
        events: ev_rx,
        closer,
    })
}

/// A message in place of the HelloAck. Older Mac hosts (<= v0.4.0) started CursorMonitor before
/// sending T_HELLO_ACK, so T_CURSOR_SHAPE (0x07) / T_CURSOR_SET (0x08) could arrive ahead of it:
/// a small number of those is kept for later (within the same 15 s deadline).
fn before_hello_ack(ty: u8, body: &[u8], skipped: &mut usize, early: &mut Vec<Event>) -> Result<()> {
    const MAX_EARLY: usize = 16;
    if matches!(ty, T_CURSOR_SHAPE | T_CURSOR_SET) && *skipped < MAX_EARLY {
        *skipped += 1;
        early.extend(parse_event(ty, body));
        return Ok(());
    }
    bail!("被控端的回复无法识别（类型 {ty:#04x}）：它可能不是 uulan，或两边的 uulan 版本不一致，请都更新到最新版")
}

#[cfg(not(target_arch = "wasm32"))]
fn read_hello_ack(tcp: &mut crate::wire::MsgIn) -> Result<(Vec<u8>, Vec<Event>)> {
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut early = Vec::new();
    let mut skipped = 0usize;
    let res = loop {
        let Some(rem) = deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
        else {
            break Err(anyhow!(HELLO_ACK_TIMEOUT));
        };
        tcp.sock().set_read_timeout(Some(rem))?;
        // (A host that couldn't open the Hello, the password being wrong, says so in the clear.)
        let refused = |m: &[u8]| m.len() >= 2 && m[0] == T_HELLO_ACK && m[1] != 0;
        let (ty, body) = match tcp.recv_or(refused) {
            Ok(m) => m,
            Err(e) => {
                break Err(match e.kind() {
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
                        anyhow!(HELLO_ACK_TIMEOUT)
                    }
                    io::ErrorKind::UnexpectedEof => anyhow!(HELLO_ACK_CLOSED),
                    io::ErrorKind::InvalidData => anyhow!(SHORT_HELLO_ACK),
                    _ => anyhow!(crate::session::connection_broke(&e)),
                })
            }
        };
        if ty == T_HELLO_ACK {
            break Ok((body, early));
        }
        if let Err(e) = before_hello_ack(ty, &body, &mut skipped, &mut early) {
            break Err(e);
        }
    };
    let _ = tcp.sock().set_read_timeout(None);
    res
}

fn parse_event(ty: u8, body: &[u8]) -> Option<Event> {
    let mut r = Reader::new(body);
    match ty {
        T_CURSOR_SHAPE => {
            let id = r.u32()?;
            let hot_x = r.u16()?;
            let hot_y = r.u16()?;
            let w = r.u16()?;
            let h = r.u16()?;
            let bgra = r.bytes(w as usize * h as usize * 4)?.to_vec();
            let display_w = r.u32().unwrap_or(0);
            Some(Event::CursorShape { id, hot_x, hot_y, w, h, bgra, display_w })
        }
        T_CURSOR_SET => Some(Event::CursorSet(r.u32()?)),
        T_BYE => Some(Event::Bye(r.u8()?)),
        T_STREAM_TARGETS => {
            if body.len() != 12 {
                return None;
            }
            let schema = r.u8()?;
            if schema != STREAM_TARGETS_SCHEMA {
                return None;
            }
            let reason = r.u8()?;
            let fps = r.u16()?;
            let kbps = r.u32()?;
            let revision = r.u32()?;
            Some(Event::StreamTargets {
                reason,
                fps,
                kbps,
                revision,
            })
        }
        T_CLIPBOARD => match r.u8()? {
            CLIP_TEXT => Some(Event::Clipboard(
                String::from_utf8_lossy(r.rest()).into_owned(),
            )),
            f @ (CLIP_FILES | CLIP_IMAGE) => {
                crate::files::ClipFiles::decode_msg(&[&[f][..], r.rest()].concat())
                    .map(Event::ClipboardFiles)
            }
            _ => None,
        },
        T_PRIVACY => Some(Event::Privacy(r.u8()?, String::from_utf8_lossy(r.rest()).into_owned())),
        T_SECURE_DESKTOP => Some(Event::SecureDesktop(r.u8()? != 0)),
        T_INPUT_BLOCKED => Some(Event::InputBlocked(match r.u8()? {
            0 => None,
            _ => Some(String::from_utf8_lossy(r.rest()).into_owned()),
        })),
        T_HOST_ERROR => {
            let retry = r.u8()? & HOST_ERROR_RETRY != 0;
            let text = String::from_utf8_lossy(r.rest()).trim().to_string();
            (!text.is_empty()).then_some(Event::HostError { retry, text })
        }
        T_CHROMA => Some(Event::Chroma(r.u8()? != 0)),
        T_SECOND_SCREEN => Some(Event::SecondScreen(crate::second_screen::Side::from_code(r.u8()?))),
        _ => None,
    }
}

/// QUIC RFC 9002 §6.1.1 packet reordering threshold for event-driven instant NACK.
const K_PACKET_THRESHOLD: u16 = 3;
/// Tighter reordering threshold for UEP-protected critical PyroWave packets.
const K_CRIT_THRESHOLD: u16 = 2;
/// Short grace window after `all_out` on FEC-protected frames so slightly reordered trailing
/// `U_FEC` parity shards (or `dup_crit` packets) still recover in 0 RTT before NACK fires.
/// Must stay strictly below `ALIVE_GAP_US` (2000 us) so static desktops never stall.
const FEC_ALL_OUT_GRACE_US: u64 = 1_000;

/// Maximum bytes allowed for a single reassembled frame buffer (or ALF payload accumulation).
const MAX_REASSEMBLY_BYTES: usize = 16 << 20;
/// Maximum fragment count per frame (bounds both `Asm` and `AlfAsm` per-fragment metadata).
const MAX_REASSEMBLY_FRAGS: u16 = 8_192;
/// Maximum total bytes accounted across all incomplete frames in a single `UdpRx` session.
const MAX_SESSION_REASSEMBLY_BYTES: usize = 64 << 20;
/// Hard cap on simultaneously tracked incomplete frames in `UdpRx::frames`.
const MAX_PENDING_FRAMES: usize = 256;
/// Threshold for synchronous vs asynchronous RS FEC recovery on the UDP receive thread.
/// Single small missing shard (`missing == 1 && shard_len <= FEC_SYNC_MAX_SHARD_LEN`) runs
/// synchronously; multi-shard or large-shard erasures offload to the dedicated FEC worker.
const FEC_SYNC_MAX_SHARD_LEN: usize = 2_048;
/// Bounded in-flight queue depth for the dedicated FEC worker thread.
const FEC_WORKER_QUEUE_CAP: usize = 16;

#[inline]
fn should_offload_fec(missing_count: usize, shard_len: usize) -> bool {
    missing_count > 1 || shard_len > FEC_SYNC_MAX_SHARD_LEN
}

/// Packs variable-length PyroWave ALF shards into a single reusable contiguous buffer using the
/// `[u16 LE valid_len | payload | zero_pad]` wire format matching `send_pyro_crit_fec`.
fn pack_alf_present_shards<'a>(
    present: &[(usize, &[u8])],
    shard_len: usize,
    scratch: &'a mut Vec<u8>,
) -> Option<Vec<(usize, &'a [u8])>> {
    let total = present.len().checked_mul(shard_len)?;
    scratch.clear();
    scratch.resize(total, 0);
    for (slot, &(_, raw)) in present.iter().enumerate() {
        if 2 + raw.len() > shard_len {
            return None;
        }
        let dst = &mut scratch[slot * shard_len..(slot + 1) * shard_len];
        dst[0..2].copy_from_slice(&(raw.len() as u16).to_le_bytes());
        dst[2..2 + raw.len()].copy_from_slice(raw);
    }
    let mut out = Vec::with_capacity(present.len());
    for (slot, &(local, _)) in present.iter().enumerate() {
        out.push((local, &scratch[slot * shard_len..(slot + 1) * shard_len]));
    }
    Some(out)
}

enum FecJob {
    Video {
        fid: u32,
        group_idx: usize,
        k: usize,
        shard_len: usize,
        present_data: Vec<(usize, Vec<u8>)>,
        missing_local: Vec<usize>,
        present_parity: Vec<(u8, Vec<u8>)>,
    },
    Alf {
        fid: u32,
        group_idx: usize,
        k: usize,
        shard_len: usize,
        present_data: Vec<(usize, Arc<[u8]>)>,
        missing_local: Vec<usize>,
        present_parity: Vec<(u8, Vec<u8>)>,
    },
}

struct FecResult {
    fid: u32,
    group_idx: usize,
    pyro_alf: bool,
    missing_local: Vec<usize>,
    recovered: Option<Vec<Vec<u8>>>,
}

/// Dedicated background worker for heavy GF(256) RS erasure recovery so multi-shard or
/// jumbo-MTU FEC decodes do not block UDP packet reception.
struct FecWorker {
    tx: Option<SyncSender<FecJob>>,
    rx: Receiver<FecResult>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl FecWorker {
    fn spawn() -> Option<Self> {
        let (job_tx, job_rx) = sync_channel::<FecJob>(FEC_WORKER_QUEUE_CAP);
        let (res_tx, res_rx) = channel::<FecResult>();
        let join = std::thread::Builder::new()
            .name("uulan-fec".into())
            .spawn(move || {
                let mut alf_pad_buf: Vec<u8> = Vec::new();
                while let Ok(job) = job_rx.recv() {
                    let res = match job {
                        FecJob::Video {
                            fid,
                            group_idx,
                            k,
                            shard_len,
                            present_data,
                            missing_local,
                            present_parity,
                        } => {
                            let p_data: Vec<(usize, &[u8])> = present_data
                                .iter()
                                .map(|(l, b)| (*l, b.as_slice()))
                                .collect();
                            let p_par: Vec<(u8, &[u8])> = present_parity
                                .iter()
                                .map(|(r, b)| (*r, b.as_slice()))
                                .collect();
                            let recovered = crate::fec::decode_missing(
                                k,
                                shard_len,
                                &p_data,
                                &missing_local,
                                &p_par,
                            );
                            FecResult {
                                fid,
                                group_idx,
                                pyro_alf: false,
                                missing_local,
                                recovered,
                            }
                        }
                        FecJob::Alf {
                            fid,
                            group_idx,
                            k,
                            shard_len,
                            present_data,
                            missing_local,
                            present_parity,
                        } => {
                            let raw_refs: Vec<(usize, &[u8])> = present_data
                                .iter()
                                .map(|(l, b)| (*l, b.as_ref()))
                                .collect();
                            let recovered =
                                pack_alf_present_shards(&raw_refs, shard_len, &mut alf_pad_buf)
                                    .and_then(|padded| {
                                        let p_par: Vec<(u8, &[u8])> = present_parity
                                            .iter()
                                            .map(|(r, b)| (*r, b.as_slice()))
                                            .collect();
                                        crate::fec::decode_missing(
                                            k,
                                            shard_len,
                                            &padded,
                                            &missing_local,
                                            &p_par,
                                        )
                                    });
                            FecResult {
                                fid,
                                group_idx,
                                pyro_alf: true,
                                missing_local,
                                recovered,
                            }
                        }
                    };
                    if res_tx.send(res).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            tx: Some(job_tx),
            rx: res_rx,
            join: Some(join),
        })
    }

    fn try_submit(&self, job: FecJob) -> Result<(), FecJob> {
        let Some(tx) = self.tx.as_ref() else {
            return Err(job);
        };
        tx.try_send(job).map_err(|e| match e {
            std::sync::mpsc::TrySendError::Full(j)
            | std::sync::mpsc::TrySendError::Disconnected(j) => j,
        })
    }
}

impl Drop for FecWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

#[inline]
fn checked_frame_bytes(count: u16, chunk: usize) -> Option<usize> {
    if count == 0 || count > MAX_REASSEMBLY_FRAGS {
        return None;
    }
    let bytes = (count as usize).checked_mul(chunk)?;
    (bytes <= MAX_REASSEMBLY_BYTES).then_some(bytes)
}

#[inline]
fn asm_meta_bytes(count: u16, is_alf: bool) -> usize {
    let n = count as usize;
    // have(1) + counted_missing(1) + nacked_at(8) + nack_tries(1) + fec_owner(2)
    let base = n * (1 + 1 + std::mem::size_of::<u64>() + 1 + std::mem::size_of::<u16>());
    if is_alf {
        // pkts(Option<Arc<[u8]>>) + streamed_pkts(1)
        base + n * (std::mem::size_of::<Option<Arc<[u8]>>>() + 1)
    } else {
        base
    }
}

/// One RS FEC group inside an `Asm` frame (allocated only when `U_FEC` packets arrive).
struct FecGroup {
    start: u16,
    stride: u8,
    pyro_alf: bool,
    shard_len: u16,
    data_count: u16,
    parity_count: u8,
    parities: Vec<(u8, Vec<u8>)>,
    recovered: bool,
    pending_async: bool,
}

impl FecGroup {
    #[inline]
    fn stride_usize(&self) -> usize {
        (self.stride as usize).max(1)
    }

    #[inline]
    fn global_idx(&self, local: usize) -> usize {
        self.start as usize + local * self.stride_usize()
    }

    #[inline]
    fn last_global_idx(&self) -> usize {
        self.start as usize + self.data_count.saturating_sub(1) as usize * self.stride_usize()
    }

    #[inline]
    fn clear_parities(&mut self) -> usize {
        let freed: usize = self.parities.iter().map(|(_, b)| b.len()).sum();
        self.parities.clear();
        freed
    }
}

/// Variable-length PyroWave block-aligned ALF assembly state (allocated only for `U_PYRO_BLK` frames).
struct AlfAsm {
    pkts: Vec<Option<Arc<[u8]>>>,
    /// True for indices already streamed directly to `PyroStreamSink` (prevents duplicates).
    streamed_pkts: Vec<bool>,
    /// True once this frame has entered zero-reassembly direct-feed streaming mode.
    streamed: bool,
    crit_pkts: u16,
    got_crit: u16,
    seq_hdr_pkt: Option<u16>,
    partial_ok: bool,
    total_blocks: u32,
    got_blocks: u32,
    got_bytes: usize,
}

/// One frame being reassembled. `count == 0` means "known missing, no packet seen yet".
struct Asm {
    count: u16,
    got: u16,
    /// Payload size of every non-last fragment (`0` until any `idx < count - 1` arrives, or
    /// `payload.len()` when `count == 1`). Established per frame so PMTUD can change MTU mid-stream.
    chunk_size: usize,
    /// Cached "large frame" classification (~>64 KB) locked in at `init` so expected/missing big
    /// counters always stay paired even if MTU changes.
    big_frame: bool,
    /// Temporary stash if `idx == count - 1` arrives before any non-last fragment establishes
    /// `chunk_size` (only possible when `count > 1` and packets reorder).
    last_frag: Option<Vec<u8>>,
    /// True if this frame carries adaptive `U_FEC` parity shards (grants short grace window before NACK).
    has_fec: bool,
    /// Authoritative final-fragment length advertised by `U_FEC` (used if the final fragment is lost
    /// and reconstructed from RS parity).
    fec_last_len: Option<usize>,
    /// Active RS FEC groups for this frame (empty when FEC is not used).
    fec_groups: Vec<FecGroup>,
    /// Direct fragment-to-FEC-group index (`u16::MAX` = not assigned to any known FEC group).
    fec_owner: Vec<u16>,
    /// Present for PyroWave ALF block-aligned frames (`U_PYRO_BLK`), `None` for standard `U_VIDEO`.
    alf: Option<AlfAsm>,
    have: Vec<bool>,
    counted_missing: Vec<bool>,
    whole_frame_missed: bool,
    data: Vec<u8>,
    last_len: usize,
    key: bool,
    region: bool,
    cap: u64,
    first_seen: u64,
    last_nack: u64,
    nacks: u8,
    /// Highest fragment index received + 1 (0 = none yet).
    hi: u16,
    /// `hi` as of the previous tick: a hole below it is a loss, not a packet still on the wire.
    prev_hi: u16,
    /// Contiguous received prefix length (`have[0..contig]` are all true).
    contig: u16,
    /// Monotonic instant-NACK scan cursor for `U_VIDEO` / non-critical `U_PYRO_BLK` packets.
    nack_scan: u16,
    /// Monotonic instant-NACK scan cursor for PyroWave critical packets (`0..crit_pkts`).
    crit_scan: u16,
    /// Link-alive time when this frame first became `all_out` (0 = not yet `all_out`).
    all_out_since_alive: u64,
    /// Link-alive time (UdpRx::alive_now) when the frame was first known / a fragment last arrived.
    first_alive: u64,
    last_rx_alive: u64,
    /// When each fragment was last NACKed, link-alive time (0 = never). `last_nack` too.
    nacked_at: Vec<u64>,
    /// NACKs sent per fragment: the retry interval doubles each time, at most NACK_TRIES.
    nack_tries: Vec<u8>,
    /// Approximate bytes accounted against `UdpRx::reasm_bytes` for this in-flight frame.
    accounted_bytes: usize,
    /// Repair packets (U_FEC) here, by their number, and how many blocks they are for.
    repair: Vec<(usize, Vec<u8>)>,
    blocks: usize,
}

/// The packets of a U_PROBE train so far.
struct Train {
    id: u32,
    count: u16,
    got: u16,
    /// Without the first.
    bytes: u32,
    first_us: u64,
    last_us: u64,
}

impl Asm {
    fn placeholder(now: u64, alive: u64) -> Self {
        Asm {
            count: 0,
            got: 0,
            chunk_size: 0,
            big_frame: false,
            last_frag: None,
            has_fec: false,
            fec_last_len: None,
            fec_groups: Vec::new(),
            fec_owner: Vec::new(),
            alf: None,
            have: Vec::new(),
            counted_missing: Vec::new(),
            whole_frame_missed: false,
            data: Vec::new(),
            last_len: 0,
            key: false,
            region: false,
            cap: 0,
            first_seen: now,
            last_nack: 0,
            nacks: 0,
            hi: 0,
            prev_hi: 0,
            contig: 0,
            nack_scan: 0,
            crit_scan: 0,
            all_out_since_alive: 0,
            first_alive: alive,
            last_rx_alive: 0,
            nacked_at: Vec::new(),
            nack_tries: Vec::new(),
            accounted_bytes: 0,
            repair: Vec::new(),
            blocks: 1,
        }
    }
    fn init(&mut self, count: u16, chunk_hint: usize, est_chunk: usize, stats: &Stats) -> Option<usize> {
        let data_bytes = if chunk_hint > 0 || count == 1 {
            checked_frame_bytes(count, chunk_hint)?
        } else {
            if count == 0 || count > MAX_REASSEMBLY_FRAGS {
                return None;
            }
            0
        };
        self.count = count;
        self.chunk_size = chunk_hint;
        let est_bytes = (count as usize).saturating_mul(if chunk_hint > 0 {
            chunk_hint
        } else {
            est_chunk.max(MAX_PAYLOAD)
        });
        self.big_frame = count > 1 && est_bytes > (BIG_FRAME_PKTS as usize * MAX_PAYLOAD);
        self.have = vec![false; count as usize];
        self.counted_missing = vec![self.whole_frame_missed; count as usize];
        self.nacked_at = vec![0; count as usize];
        self.nack_tries = vec![0; count as usize];
        self.fec_owner = vec![u16::MAX; count as usize];
        if chunk_hint > 0 || count == 1 {
            self.data = stats.take_frame_buf(data_bytes);
        }
        stats.add_pkts_expected(count as u32, self.big_frame);
        if self.whole_frame_missed {
            stats.add_pkts_missing_orig(count as u32, self.big_frame);
        }
        Some(asm_meta_bytes(count, false).saturating_add(data_bytes))
    }
    fn init_alf(
        &mut self,
        count: u16,
        crit_pkts: u16,
        total_blocks: u32,
        est_chunk: usize,
        stats: &Stats,
    ) -> Option<usize> {
        if count == 0 || count > MAX_REASSEMBLY_FRAGS {
            return None;
        }
        self.count = count;
        self.chunk_size = est_chunk.max(MAX_PAYLOAD);
        let est_bytes = (count as usize).saturating_mul(self.chunk_size);
        self.big_frame = count > 1 && est_bytes > (BIG_FRAME_PKTS as usize * MAX_PAYLOAD);
        self.have = vec![false; count as usize];
        self.counted_missing = vec![self.whole_frame_missed; count as usize];
        self.nacked_at = vec![0; count as usize];
        self.nack_tries = vec![0; count as usize];
        self.fec_owner = vec![u16::MAX; count as usize];
        self.alf = Some(AlfAsm {
            pkts: vec![None; count as usize],
            streamed_pkts: vec![false; count as usize],
            streamed: false,
            crit_pkts,
            got_crit: 0,
            seq_hdr_pkt: None,
            partial_ok: false,
            total_blocks,
            got_blocks: 0,
            got_bytes: 0,
        });
        stats.add_pkts_expected(count as u32, self.big_frame);
        if self.whole_frame_missed {
            stats.add_pkts_missing_orig(count as u32, self.big_frame);
        }
        Some(asm_meta_bytes(count, true))
    }
    fn complete(&self) -> bool {
        self.count > 0 && self.got == self.count
    }
    #[inline]
    fn mark_have(&mut self, i: usize) {
        debug_assert!(!self.have[i]);
        self.have[i] = true;
        self.got += 1;
        self.hi = self.hi.max(i as u16 + 1);
        if i == self.contig as usize {
            let mut c = i + 1;
            while c < self.have.len() && self.have[c] {
                c += 1;
            }
            self.contig = c as u16;
        }
    }
    #[inline]
    fn fec_superblock_size(&self) -> usize {
        if self.count as usize >= 12 {
            96
        } else {
            FEC_MAX_DATA_SHARDS
        }
    }
    /// Looks up an existing FEC group in O(1) via `fec_owner[group_start]`, or creates and
    /// registers a new disjoint FEC group, populating `fec_owner` once for all member fragments.
    /// Returns `None` if the incoming group metadata conflicts/overlaps with an existing group.
    fn register_or_find_fec_group(
        &mut self,
        pyro_alf: bool,
        group_start: u16,
        stride: u8,
        shard_len: u16,
        data_count: u16,
        parity_count: u8,
    ) -> Option<usize> {
        let start_idx = group_start as usize;
        if start_idx >= self.fec_owner.len() {
            return None;
        }
        let existing = self.fec_owner[start_idx];
        if existing != u16::MAX {
            let g = self.fec_groups.get(existing as usize)?;
            if g.pyro_alf == pyro_alf
                && g.start == group_start
                && g.stride == stride
                && g.data_count == data_count
            {
                return Some(existing as usize);
            }
            return None;
        }
        if self.fec_groups.len() >= u16::MAX as usize {
            return None;
        }
        let stride_u = (stride as usize).max(1);
        for local in 0..data_count as usize {
            let gi = start_idx + local * stride_u;
            if gi >= self.fec_owner.len() || self.fec_owner[gi] != u16::MAX {
                return None;
            }
        }
        let gidx = self.fec_groups.len();
        self.fec_groups.push(FecGroup {
            start: group_start,
            stride,
            pyro_alf,
            shard_len,
            data_count,
            parity_count,
            parities: Vec::with_capacity(parity_count as usize),
            recovered: false,
            pending_async: false,
        });
        for local in 0..data_count as usize {
            let gi = start_idx + local * stride_u;
            self.fec_owner[gi] = gidx as u16;
        }
        Some(gidx)
    }

    /// Collects only the minimal missing shards from FEC group `gidx` that FEC cannot recover on
    /// its own, preventing duplicate work between RS parity and NACK retransmissions.
    #[allow(clippy::too_many_arguments)]
    fn collect_fec_group_nacks(
        &mut self,
        gidx: usize,
        limit: usize,
        parities_final: bool,
        alive: u64,
        retry: Option<u64>,
        missing_in_group: &mut Vec<usize>,
        out: &mut Vec<u16>,
        newly_missing: &mut u32,
    ) {
        let g = &self.fec_groups[gidx];
        if g.recovered || g.pending_async {
            return;
        }
        let k = g.data_count as usize;
        let start = g.start as usize;
        let stride = g.stride_usize();
        missing_in_group.clear();
        for local in 0..k {
            let gi = start + local * stride;
            if gi < limit && !self.have[gi] {
                missing_in_group.push(gi);
            }
        }
        let miss = missing_in_group.len();
        if miss == 0 {
            return;
        }
        let usable_parity = if parities_final {
            let p = g.parities.len();
            // If we already hold >= miss parity shards yet `!g.recovered`, RS decode could not run
            // (e.g. missing ALF buffer); fall back to NACKing all missing shards.
            if p < miss {
                p
            } else {
                0
            }
        } else {
            g.parity_count as usize
        };
        let deficit = miss.saturating_sub(usable_parity);
        if deficit == 0 {
            return;
        }
        let mut in_flight = 0usize;
        for &gi in missing_in_group.iter() {
            let t = self.nacked_at[gi];
            let still_waiting = match retry {
                None => t != 0,
                Some(r) => t != 0 && alive.saturating_sub(t) < r,
            };
            if still_waiting {
                in_flight += 1;
            }
        }
        let mut need = deficit.saturating_sub(in_flight);
        if need == 0 {
            return;
        }
        for &gi in missing_in_group.iter() {
            if need == 0 || out.len() >= 600 {
                break;
            }
            let t = self.nacked_at[gi];
            let tries = self.nack_tries[gi];
            let eligible = match retry {
                None => t == 0,
                Some(r) => tries < NACK_TRIES && (t == 0 || alive.saturating_sub(t) >= r),
            };
            if !eligible {
                continue;
            }
            self.nacked_at[gi] = alive;
            self.nack_tries[gi] = tries.saturating_add(1);
            if !self.counted_missing[gi] {
                self.counted_missing[gi] = true;
                *newly_missing += 1;
            }
            out.push(gi as u16);
            need -= 1;
        }
    }
    /// True if this PyroWave ALF full keyframe satisfies `pyrowave-codec`'s `allow_partial`
    /// criteria: `SequenceHeader` + all Level 4 critical packets present and > 90% of blocks received.
    fn alf_partial_ready(&self) -> bool {
        if !self.key || self.count == 0 {
            return false;
        }
        let Some(alf) = self.alf.as_ref() else {
            return false;
        };
        alf.partial_ok
            && alf.seq_hdr_pkt.is_some()
            && alf.got_crit >= alf.crit_pkts
            && alf.total_blocks > 0
            && (alf.got_blocks as u64) * 100 > (alf.total_blocks as u64) * 90
    }
    /// Applies already-decoded `U_VIDEO` RS shards into `self.data`, skipping any shard that
    /// arrived from the network while async decoding was in flight.
    fn apply_fec_video_recovered(
        &mut self,
        group_idx: usize,
        missing_local: &[usize],
        recovered: &[Vec<u8>],
        stats: &Stats,
    ) -> usize {
        if self.alf.is_some() || self.chunk_size == 0 || group_idx >= self.fec_groups.len() {
            return 0;
        }
        if self.fec_groups[group_idx].recovered || self.fec_groups[group_idx].pyro_alf {
            return 0;
        }
        let chunk = self.chunk_size;
        let last_idx = self.count as usize - 1;
        let fec_last_len = self.fec_last_len.unwrap_or(chunk).min(chunk);
        let stride = self.fec_groups[group_idx].stride_usize();
        let start = self.fec_groups[group_idx].start as usize;
        let mut newly_missing = 0u32;
        let mut applied = 0usize;
        for (&local, shard) in missing_local.iter().zip(recovered) {
            let gidx = start + local * stride;
            if gidx >= self.count as usize || self.have[gidx] {
                continue;
            }
            let off = gidx * chunk;
            let copy_len = if gidx == last_idx {
                self.last_len = fec_last_len;
                fec_last_len
            } else {
                chunk
            };
            if off + copy_len > self.data.len() || copy_len > shard.len() {
                continue;
            }
            self.data[off..off + copy_len].copy_from_slice(&shard[..copy_len]);
            if !self.counted_missing[gidx] {
                self.counted_missing[gidx] = true;
                newly_missing += 1;
            }
            self.mark_have(gidx);
            applied += 1;
        }
        if newly_missing > 0 {
            stats.add_pkts_missing_orig(newly_missing, self.big());
        }
        self.fec_groups[group_idx].recovered = true;
        self.fec_groups[group_idx].pending_async = false;
        let freed = self.fec_groups[group_idx].clear_parities();
        self.accounted_bytes = self.accounted_bytes.saturating_sub(freed);
        applied
    }

    /// Attempts GF(256) RS erasure recovery on a `U_VIDEO` FEC group (supports both contiguous
    /// `stride = 1` and interleaved `stride > 1` groups).
    /// Uses a two-tier strategy: single small missing shards recover synchronously; multi-shard
    /// or jumbo-shard erasures offload to `worker` when present.
    fn try_fec_recover(
        &mut self,
        fid: u32,
        group_idx: usize,
        stats: &Stats,
        worker: Option<&FecWorker>,
    ) -> usize {
        if self.alf.is_some() || self.chunk_size == 0 || group_idx >= self.fec_groups.len() {
            return 0;
        }
        let g = &self.fec_groups[group_idx];
        if g.recovered || g.pending_async || g.pyro_alf {
            return 0;
        }
        let k = g.data_count as usize;
        if k == 0 || g.last_global_idx() >= self.count as usize {
            return 0;
        }
        let mut missing_local = Vec::new();
        for local in 0..k {
            if !self.have[g.global_idx(local)] {
                missing_local.push(local);
            }
        }
        if missing_local.is_empty() {
            self.fec_groups[group_idx].recovered = true;
            let freed = self.fec_groups[group_idx].clear_parities();
            self.accounted_bytes = self.accounted_bytes.saturating_sub(freed);
            return 0;
        }
        if missing_local.len() > g.parities.len() {
            return 0;
        }
        let chunk = self.chunk_size;
        let last_idx = self.count as usize - 1;
        if let Some(w) = worker.filter(|_| should_offload_fec(missing_local.len(), chunk)) {
            let mut present_owned: Vec<(usize, Vec<u8>)> =
                Vec::with_capacity(k - missing_local.len());
            for local in 0..k {
                let gidx = g.global_idx(local);
                if self.have[gidx] {
                    let off = gidx * chunk;
                    let len = if gidx == last_idx {
                        self.last_len
                    } else {
                        chunk
                    };
                    present_owned.push((local, self.data[off..off + len].to_vec()));
                }
            }
            let parity_owned: Vec<(u8, Vec<u8>)> = g
                .parities
                .iter()
                .take(missing_local.len())
                .map(|(r, buf)| (*r, buf.clone()))
                .collect();
            let job = FecJob::Video {
                fid,
                group_idx,
                k,
                shard_len: chunk,
                present_data: present_owned,
                missing_local: missing_local.clone(),
                present_parity: parity_owned,
            };
            if w.try_submit(job).is_ok() {
                self.fec_groups[group_idx].pending_async = true;
                return 0;
            }
        }
        let g = &self.fec_groups[group_idx];
        let mut present_data: Vec<(usize, &[u8])> = Vec::with_capacity(k - missing_local.len());
        for local in 0..k {
            let gidx = g.global_idx(local);
            if self.have[gidx] {
                let off = gidx * chunk;
                let len = if gidx == last_idx {
                    self.last_len
                } else {
                    chunk
                };
                present_data.push((local, &self.data[off..off + len]));
            }
        }
        let present_parity: Vec<(u8, &[u8])> = g
            .parities
            .iter()
            .map(|(r, buf)| (*r, buf.as_slice()))
            .collect();
        let Some(recovered) = crate::fec::decode_missing(
            k,
            chunk,
            &present_data,
            &missing_local,
            &present_parity,
        ) else {
            return 0;
        };
        self.apply_fec_video_recovered(group_idx, &missing_local, &recovered, stats)
    }

    /// Applies already-decoded PyroWave ALF critical shards into `self.alf`, returning newly
    /// recovered `(packet_idx, Arc<[u8]>)` pairs so callers can stream them out without copies.
    fn apply_fec_alf_recovered(
        &mut self,
        group_idx: usize,
        missing_local: &[usize],
        recovered: &[Vec<u8>],
        stats: &Stats,
    ) -> Vec<(usize, Arc<[u8]>)> {
        if group_idx >= self.fec_groups.len() || self.alf.is_none() {
            return Vec::new();
        }
        if self.fec_groups[group_idx].recovered || !self.fec_groups[group_idx].pyro_alf {
            return Vec::new();
        }
        let stride = self.fec_groups[group_idx].stride_usize();
        let start = self.fec_groups[group_idx].start as usize;
        let mut out = Vec::with_capacity(recovered.len());
        let mut newly_missing = 0u32;
        for (&local, shard) in missing_local.iter().zip(recovered) {
            let gidx = start + local * stride;
            if gidx >= self.count as usize || self.have[gidx] {
                continue;
            }
            let Some(raw) = crate::alf::unwrap_padded_alf(shard) else {
                continue;
            };
            let Some((has_seq, blocks, seq_total)) = crate::alf::inspect_pyrowave_packet(raw) else {
                continue;
            };
            let raw_arc: Arc<[u8]> = Arc::from(raw);
            {
                let alf = self.alf.as_mut().unwrap();
                alf.pkts[gidx] = Some(Arc::clone(&raw_arc));
                alf.got_bytes = alf.got_bytes.saturating_add(raw_arc.len());
                alf.got_blocks = alf.got_blocks.saturating_add(blocks as u32);
                if gidx < alf.crit_pkts as usize {
                    alf.got_crit = alf.got_crit.saturating_add(1);
                }
                if has_seq {
                    alf.seq_hdr_pkt = Some(gidx as u16);
                    if let Some(tb) = seq_total {
                        if alf.total_blocks == 0 {
                            alf.total_blocks = tb;
                        }
                    }
                }
            }
            if !self.counted_missing[gidx] {
                self.counted_missing[gidx] = true;
                newly_missing += 1;
            }
            self.mark_have(gidx);
            out.push((gidx, raw_arc));
        }
        if newly_missing > 0 {
            stats.add_pkts_missing_orig(newly_missing, self.big());
        }
        self.fec_groups[group_idx].recovered = true;
        self.fec_groups[group_idx].pending_async = false;
        let freed = self.fec_groups[group_idx].clear_parities();
        self.accounted_bytes = self.accounted_bytes.saturating_sub(freed);
        out
    }

    /// Attempts GF(256) RS erasure recovery on a PyroWave critical-packet `FEC_F_PYRO_ALF` group.
    /// Returns recovered `(packet_idx, raw_pyrowave_bytes)` pairs when recovered synchronously;
    /// offloads heavy multi-shard / jumbo-shard recovery to `worker` when present.
    fn try_fec_recover_alf(
        &mut self,
        fid: u32,
        group_idx: usize,
        stats: &Stats,
        worker: Option<&FecWorker>,
        alf_pad_scratch: &mut Vec<u8>,
    ) -> Vec<(usize, Arc<[u8]>)> {
        if group_idx >= self.fec_groups.len() {
            return Vec::new();
        }
        let Some(alf) = self.alf.as_ref() else {
            return Vec::new();
        };
        let g = &self.fec_groups[group_idx];
        if g.recovered || g.pending_async || !g.pyro_alf {
            return Vec::new();
        }
        let k = g.data_count as usize;
        let shard_len = g.shard_len as usize;
        if k < 2 || shard_len < 3 || g.last_global_idx() >= self.count as usize {
            return Vec::new();
        }
        let mut missing_local = Vec::new();
        for local in 0..k {
            let gidx = g.global_idx(local);
            if !self.have[gidx] {
                missing_local.push(local);
            } else if alf.pkts[gidx].is_none() {
                // Present packet wasn't retained for FEC reconstruction.
                return Vec::new();
            }
        }
        if missing_local.is_empty() {
            self.fec_groups[group_idx].recovered = true;
            let freed = self.fec_groups[group_idx].clear_parities();
            self.accounted_bytes = self.accounted_bytes.saturating_sub(freed);
            return Vec::new();
        }
        if missing_local.len() > g.parities.len() {
            return Vec::new();
        }
        if let Some(w) = worker.filter(|_| should_offload_fec(missing_local.len(), shard_len)) {
            let mut present_arcs: Vec<(usize, Arc<[u8]>)> =
                Vec::with_capacity(k - missing_local.len());
            for local in 0..k {
                let gidx = g.global_idx(local);
                if self.have[gidx] {
                    let raw = alf.pkts[gidx].as_ref().unwrap();
                    if 2 + raw.len() > shard_len {
                        return Vec::new();
                    }
                    present_arcs.push((local, Arc::clone(raw)));
                }
            }
            let parity_owned: Vec<(u8, Vec<u8>)> = g
                .parities
                .iter()
                .take(missing_local.len())
                .map(|(r, buf)| (*r, buf.clone()))
                .collect();
            let job = FecJob::Alf {
                fid,
                group_idx,
                k,
                shard_len,
                present_data: present_arcs,
                missing_local: missing_local.clone(),
                present_parity: parity_owned,
            };
            if w.try_submit(job).is_ok() {
                self.fec_groups[group_idx].pending_async = true;
                return Vec::new();
            }
        }
        let alf = self.alf.as_ref().unwrap();
        let g = &self.fec_groups[group_idx];
        let mut raw_refs: Vec<(usize, &[u8])> = Vec::with_capacity(k - missing_local.len());
        for local in 0..k {
            let gidx = g.global_idx(local);
            if self.have[gidx] {
                raw_refs.push((local, alf.pkts[gidx].as_ref().unwrap().as_ref()));
            }
        }
        let Some(present_data) = pack_alf_present_shards(&raw_refs, shard_len, alf_pad_scratch)
        else {
            return Vec::new();
        };
        let present_parity: Vec<(u8, &[u8])> = g
            .parities
            .iter()
            .map(|(r, buf)| (*r, buf.as_slice()))
            .collect();
        let Some(recovered) = crate::fec::decode_missing(
            k,
            shard_len,
            &present_data,
            &missing_local,
            &present_parity,
        ) else {
            return Vec::new();
        };
        self.apply_fec_alf_recovered(group_idx, &missing_local, &recovered, stats)
    }

    /// True if fragment `idx` sits inside an unrecovered FEC group whose current loss is still
    /// within the group's parity budget (so we let FEC recover it in 0 RTT instead of NACKing early).
    fn protected_by_pending_fec(&self, idx: usize) -> bool {
        if !self.has_fec {
            return false;
        }
        // O(1) check if we already know the group covering `idx`.
        let owner = *self.fec_owner.get(idx).unwrap_or(&u16::MAX);
        if owner != u16::MAX {
            let g = &self.fec_groups[owner as usize];
            if g.recovered {
                return false;
            }
            if g.pending_async {
                return true;
            }
            let k = g.data_count as usize;
            let miss = (0..k).filter(|&l| !self.have[g.global_idx(l)]).count();
            // If missing already exceeds parity_count, FEC cannot save this group: NACK immediately.
            return miss <= g.parity_count as usize;
        }
        if let Some(alf) = &self.alf {
            // For PyroWave UEP-FEC / dup_crit, protection packets arrive right after the final
            // body packet `count - 1` (before `U_HEARTBEAT`), so defer until `all_out` grace expires.
            return idx < alf.crit_pkts as usize;
        }
        // Group parity hasn't arrived yet: parity shards follow the superblock's final data packet
        // (`group_end - 1`). For the final superblock they arrive before `U_HEARTBEAT`; for earlier
        // superblocks they arrive before the next superblock's data packets (`group_end..`).
        let sb_size = self.fec_superblock_size();
        let group_start = (idx / sb_size) * sb_size;
        let group_end = (group_start + sb_size).min(self.count as usize);
        if group_end >= self.count as usize {
            true
        } else {
            (self.hi as usize) < group_end + K_PACKET_THRESHOLD as usize
        }
    }
    fn big(&self) -> bool {
        self.big_frame
    }
    /// Gets lost fragments back with the repair packets, in each block that has enough of them.
    fn repair(&mut self, stats: &Stats) {
        if self.repair.is_empty() || self.complete() || self.chunk_size == 0 {
            return;
        }
        let unit = self.chunk_size;
        for b in 0..self.blocks {
            let lost: Vec<usize> = (b..self.count as usize)
                .step_by(self.blocks)
                .filter(|&i| !self.have[i])
                .collect();
            let packets: Vec<(usize, &[u8])> = self
                .repair
                .iter()
                .filter(|(j, _)| j % self.blocks == b)
                .map(|(j, p)| (j / self.blocks, &p[..]))
                .collect();
            if lost.is_empty()
                || !crate::fec::recover(&mut self.data, unit, &self.have, self.blocks, b, &packets)
            {
                continue;
            }
            for &i in &lost {
                self.mark_have(i);
                if !std::mem::replace(&mut self.counted_missing[i], true) {
                    stats.add_pkts_missing_orig(1, self.big());
                }
            }
            stats.repaired.fetch_add(lost.len() as u64, Relaxed);
        }
    }
    fn count_remaining_missing(&mut self, stats: &Stats) {
        if self.count == 0 {
            return;
        }
        let mut newly = 0u32;
        for i in 0..self.count as usize {
            if !self.have[i] && !self.counted_missing[i] {
                self.counted_missing[i] = true;
                newly += 1;
            }
        }
        stats.add_pkts_missing_orig(newly, self.big());
    }
}

struct UdpRx {
    /// Region packets were granted: others are dropped.
    regions: bool,
    out: PacketOut,
    host: IpAddr,
    token: u32,
    telemetry_enabled: bool,
    pyrowave: bool,
    telem_seq: u32,
    /// Total bytes accounted across all incomplete frames in `self.frames`.
    reasm_bytes: usize,
    frames: BTreeMap<u32, Asm>,
    next: Option<u32>,
    max_seen: u32,
    /// Highest frame the host has finished sending (U_HEARTBEAT: hosts send one right after each
    /// frame, and every 20 ms when idle). Whatever of it is still missing was lost, not still on
    /// the wire, so it is NACKed at once instead of when the next frame shows up.
    sent_through: u32,
    /// Run `tick` now rather than at the next 1 ms (a heartbeat reported a frame still missing).
    tick_now: bool,
    waiting_key: bool,
    first_video_us: u64,
    first_activity_us: u64,
    hello_sent: bool,
    last_hello: u64,
    last_ping: u64,
    last_telemetry: u64,
    last_tick: u64,
    last_delivered: u32,
    /// Most recently observed non-last video fragment payload size (defaults to `MAX_PAYLOAD`).
    last_chunk_size: usize,
    /// Last frame_id whose HB_F_TIMING trailer was ingested (prevents duplicate counting).
    last_hb_timing_fid: u32,
    /// Most recent host tx_queue_us (fallback if one per-frame heartbeat packet is lost).
    last_tx_queue_us: u64,
    /// Host tx_queue_us for frames whose HB_F_TIMING arrived before deliver() (e.g. NACK repair).
    host_timings: VecDeque<(u32, u64)>,
    /// Delivered frames awaiting their immediate HB_F_TIMING trailer:
    /// (frame_id, one_way_us, reasm_us, delivered_at_us).
    pending_xfer: VecDeque<(u32, u64, u64, u64)>,
    /// Smallest-recent RTT for the NACK timers (one late pong must not stretch them).
    rtt_us: u64,
    /// The smallest RTT of the last period of 5 s and of the current one, which began then (0: none).
    rtt_least: [u64; 2],
    rtt_period: u64,
    /// When the last repair packet came. While the host sends them after its frames, a hole may fill
    /// without asking.
    fec_seen_us: u64,
    /// And the frames since then.
    fec_frames: u32,
    train: Option<Train>,
    /// The last sound packets (what follows their UDP header), for U_AUDIO_FEC.
    sound: VecDeque<(u32, Vec<u8>)>,
    /// Link-alive clock: follows the wall clock while packets keep arriving, but a silence adds
    /// at most ALIVE_GAP_US. A Mac's Wi-Fi radio leaves the AP's channel for ~90 ms every ~0.5 s
    /// (AWDL); nothing arrives then and our NACKs wait in its queue. NACK retries and give-up
    /// timers run on this clock, so a stall doesn't become duplicate NACKs and dropped frames.
    last_rx_us: u64,
    alive_at_rx: u64,
    /// NACK -> repair delay (link-alive µs), following its recent peak: after a stall the AP
    /// sends its backlog first, so repairs take several RTTs and retrying sooner duplicates them.
    repair_us: u64,
    tx: Sender<Frame>,
    sink_slot: FrameSinkSlot,
    /// Taken from `sink_slot`: complete frames go here instead of to `tx`.
    sink: Option<FrameSink>,
    /// Optional zero-reassembly streaming sink for PyroWave `U_PYRO_BLK` packets.
    pyro_stream_slot: PyroStreamSlot,
    pyro_stream: Option<PyroStreamSink>,
    /// Active head-of-line frame ID currently streaming directly into `pyro_stream`.
    streaming_fid: Option<u32>,
    input: Arc<InputSender>,
    stats: Arc<Stats>,
    clock: Arc<ClockSync>,
    audio: Arc<AudioQueue>,
    /// In place of `audio`: takes the sound packets (what follows their UDP header). A browser's
    /// player has a queue of its own, on its sound thread.
    audio_out: Option<Box<dyn FnMut(&[u8]) + Send>>,
    stop: Arc<AtomicBool>,
    notices: Sender<Event>,
    /// A full-size fragment is missing since then and none has arrived after it (0 = none is), and
    /// the heartbeats received meanwhile.
    big_lost_us: u64,
    big_lost_heartbeats: u32,
    /// When the host was asked for small packets (0 = it wasn't), and whether it sent some.
    small_asked_us: u64,
    small_seen: bool,
    small_told: bool,
    /// When the sound was last looked at for the log, and its packets lost and dropouts then.
    audio_logged: (u64, u64, u64),
    /// Debug: drop this fraction of incoming video and sound packets (UULAN_DROP=percent).
    drop_rate: f64,
    /// Debug: drop video packets that don't fit this MTU (UULAN_MTU=bytes).
    mtu: usize,
    rng: u64,
    /// Reusable NACK scratch buffers (avoid per-NACK heap alloc/free on lossy paths).
    nack_scratch: Vec<u16>,
    fec_missing_scratch: Vec<usize>,
    nack_pkt_buf: Vec<u8>,
    tick_nack_ids: Vec<(u32, usize, usize)>,
    tick_nack_indices: Vec<u16>,
    /// Single contiguous scratch buffer for synchronous ALF FEC shard padding.
    alf_pad_scratch: Vec<u8>,
    /// Dedicated background worker for heavy multi-shard / jumbo-shard RS FEC decoding.
    fec_worker: Option<FecWorker>,
}

const ALIVE_GAP_US: u64 = 2000;

impl UdpRx {
    /// The receive side of a session (`run` it on a thread of its own) and where its frames go
    /// unless a FrameSink is set.
    fn new(
        out: PacketOut,
        host: IpAddr,
        token: u32,
        telemetry_enabled: bool,
        input: Arc<InputSender>,
        audio: Arc<AudioQueue>,
        stop: Arc<AtomicBool>,
        notices: Sender<Event>,
    ) -> (Self, Receiver<Frame>) {
        let (tx, frames) = channel();
        let rx = UdpRx {
            regions: false,
            out,
            host,
            token,
            telemetry_enabled,
            pyrowave: false,
            telem_seq: 0,
            reasm_bytes: 0,
            frames: BTreeMap::new(),
            next: None,
            max_seen: 0,
            sent_through: 0,
            tick_now: false,
            waiting_key: false,
            first_video_us: 0,
            first_activity_us: 0,
            hello_sent: false,
            last_hello: 0,
            last_ping: 0,
            last_telemetry: 0,
            last_tick: 0,
            rtt_us: 0,
            rtt_least: [0; 2],
            rtt_period: 0,
            fec_seen_us: 0,
            fec_frames: 0,
            sound: VecDeque::new(),
            train: None,
            last_rx_us: 0,
            alive_at_rx: 0,
            repair_us: 0,
            last_delivered: 0,
            last_chunk_size: MAX_PAYLOAD,
            last_hb_timing_fid: 0,
            last_tx_queue_us: 0,
            host_timings: VecDeque::with_capacity(32),
            pending_xfer: VecDeque::with_capacity(16),
            tx,
            sink_slot: FrameSinkSlot::default(),
            sink: None,
            pyro_stream_slot: PyroStreamSlot::default(),
            pyro_stream: None,
            streaming_fid: None,
            stats: input.stats.clone(),
            input,
            clock: Arc::new(ClockSync::default()),
            audio,
            audio_out: None,
            stop,
            notices,
            big_lost_us: 0,
            big_lost_heartbeats: 0,
            small_asked_us: 0,
            small_seen: false,
            small_told: false,
            audio_logged: (now_us(), 0, 0),
            mtu: std::env::var("UULAN_MTU").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            drop_rate: std::env::var("UULAN_DROP").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) / 100.0,
            rng: 0x9E37_79B9_7F4A_7C15 ^ now_us(),
            nack_scratch: Vec::new(),
            fec_missing_scratch: Vec::new(),
            nack_pkt_buf: Vec::new(),
            tick_nack_ids: Vec::new(),
            tick_nack_indices: Vec::new(),
            alf_pad_scratch: Vec::new(),
            fec_worker: None,
        };
        (rx, frames)
    }

    fn enable_fec_worker(&mut self) {
        if self.fec_worker.is_none() {
            self.fec_worker = FecWorker::spawn();
        }
    }

    fn drain_fec_results(&mut self, now: u64) -> usize {
        let mut applied_groups = 0usize;
        let mut any_complete = false;
        loop {
            let res = match self.fec_worker.as_ref() {
                Some(w) => match w.rx.try_recv() {
                    Ok(r) => r,
                    Err(_) => break,
                },
                None => break,
            };
            let Some(a) = self.frames.get_mut(&res.fid) else {
                continue;
            };
            if res.group_idx >= a.fec_groups.len() || a.fec_groups[res.group_idx].recovered {
                continue;
            }
            let Some(recovered) = res.recovered else {
                a.fec_groups[res.group_idx].pending_async = false;
                continue;
            };
            let before = a.accounted_bytes;
            if !res.pyro_alf {
                a.apply_fec_video_recovered(
                    res.group_idx,
                    &res.missing_local,
                    &recovered,
                    &self.stats,
                );
            } else {
                let recovered_chunks = a.apply_fec_alf_recovered(
                    res.group_idx,
                    &res.missing_local,
                    &recovered,
                    &self.stats,
                );
                if !recovered_chunks.is_empty() && a.alf.as_ref().is_some_and(|alf| alf.streamed) {
                    if let Some(tx) = self.pyro_stream.as_ref() {
                        let alf = a.alf.as_mut().unwrap();
                        for (ridx, raw) in recovered_chunks {
                            if !alf.streamed_pkts[ridx] {
                                let _ = tx.send(PyroStreamMsg::Chunk {
                                    frame_id: res.fid,
                                    data: raw,
                                });
                                alf.streamed_pkts[ridx] = true;
                            }
                        }
                    }
                }
            }
            self.reasm_bytes = self
                .reasm_bytes
                .saturating_sub(before.saturating_sub(a.accounted_bytes));
            applied_groups += 1;
            if a.complete() {
                any_complete = true;
            }
        }
        if any_complete {
            self.try_deliver(now);
        }
        applied_groups
    }

    #[inline]
    fn can_reserve_reasm_bytes(&self, extra: usize) -> bool {
        self.reasm_bytes
            .checked_add(extra)
            .is_some_and(|total| total <= MAX_SESSION_REASSEMBLY_BYTES)
    }

    fn remove_frame(&mut self, id: u32) -> Option<Asm> {
        let a = self.frames.remove(&id)?;
        self.reasm_bytes = self.reasm_bytes.saturating_sub(a.accounted_bytes);
        Some(a)
    }

    fn evict_oldest_frame(&mut self) -> Option<(u32, Asm)> {
        let (evicted_id, mut a) = self.frames.pop_first()?;
        self.reasm_bytes = self.reasm_bytes.saturating_sub(a.accounted_bytes);
        a.count_remaining_missing(&self.stats);
        if !a.data.is_empty() {
            self.stats.recycle_frame_buf(std::mem::take(&mut a.data));
        }
        if self.next.is_some_and(|n| evicted_id >= n) {
            self.next = Some(evicted_id.wrapping_add(1));
            self.waiting_key = true;
            self.stats.record_drop_net(1);
        }
        Some((evicted_id, a))
    }

    fn ensure_frame_slot(&mut self, fid: u32) -> bool {
        if self.frames.contains_key(&fid) || self.frames.len() < MAX_PENDING_FRAMES {
            return true;
        }
        let oldest = self.frames.first_key_value().map(|(&k, _)| k);
        if oldest.is_some_and(|old| fid > old) {
            self.evict_oldest_frame();
            true
        } else {
            false
        }
    }

    fn alive_now(&self, now: u64) -> u64 {
        if self.last_rx_us == 0 {
            now
        } else {
            self.alive_at_rx + now.saturating_sub(self.last_rx_us).min(ALIVE_GAP_US)
        }
    }

    /// A link where the round trip is long because of the distance, not because it is full; or one over
    /// the internet, however short it is there: the host knows, and sends repair packets with every frame.
    fn far(&self) -> bool {
        if self.fec_seen_us != 0 && self.fec_frames < 30 {
            return true;
        }
        let least = self.rtt_least.iter().filter(|r| **r != 0).min();
        least.is_some_and(|r| *r > FAR_RTT_US)
    }

    fn note_rtt(&mut self, rtt: u64, now: u64) {
        if now.saturating_sub(self.rtt_period) > 5_000_000 {
            self.rtt_least = [self.rtt_least[1], 0];
            self.rtt_period = now;
        }
        let least = &mut self.rtt_least[1];
        *least = if *least == 0 { rtt } else { rtt.min(*least) };
        // A keyframe asked for can't be here sooner.
        let cooldown = if self.far() { KEYFRAME_COOLDOWN_US.max(self.rtt_us * 3 / 2 + 150_000) } else { KEYFRAME_COOLDOWN_US };
        self.input.kf_cooldown_us.store(cooldown, Relaxed);
    }

    /// A keyframe is on its way in: asking for another would only make it take longer. (Close by the
    /// timing is as it always was.)
    fn keyframe_coming(&self, now: u64) -> bool {
        let patience = 2 * self.rtt_us + 100_000;
        self.far() && self.frames.values().any(|a| a.key && a.count > 0 && self.alive_now(now).saturating_sub(a.last_rx_alive) < patience)
    }

    fn note_repair(&mut self, d: u64) {
        let d = d.min(if self.far() { (2 * self.rtt_us).max(100_000) } else { 100_000 });
        // Peak-hold with a slow decay: one quick repair must not undo a slow one.
        self.repair_us = d.max(self.repair_us - self.repair_us / 16);
    }

    fn simulated_loss(&mut self) -> bool {
        if self.drop_rate <= 0.0 {
            return false;
        }
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng % 1_000_000) as f64 / 1_000_000.0 < self.drop_rate
    }

    fn ask_small_packets(&mut self, now: u64) {
        self.small_asked_us = now.max(1);
        self.input.small_packets();
    }

    /// Full-size fragments are known to be missing (NACKed, or frames nothing came of).
    fn note_big_lost(&mut self, now: u64) {
        if self.big_lost_us == 0 {
            self.big_lost_us = now.max(1);
            self.big_lost_heartbeats = 0;
        }
    }

    /// A path with a small MTU (VPN, tunnel) can drop every full-size packet without a word: the
    /// connection is up and small packets arrive, but the picture stays black. Ask for small ones.
    fn check_packet_size(&mut self, now: u64) {
        if self.big_lost_us == 0 || self.small_seen {
            return;
        }
        if self.small_asked_us == 0 {
            if now.saturating_sub(self.big_lost_us) >= BIG_LOST_US && self.big_lost_heartbeats >= BIG_LOST_HEARTBEATS {
                crumb("full-size video packets never arrive, small ones do: asking for small packets");
                self.ask_small_packets(now);
            }
        } else if !self.small_told && now.saturating_sub(self.small_asked_us.max(self.big_lost_us)) >= SMALL_ANSWER_US {
            self.small_told = true;
            crumb("the host doesn't know small packets");
            let _ = self.notices.send(Event::Notice(SMALL_PACKETS_UNSUPPORTED.into()));
        }
    }

    fn ask_for_audio(&self, now: u64) {
        self.ask_for_sound(&self.audio.missing(now, self.rtt_us));
    }

    fn ask_for_sound(&self, missing: &[u32]) {
        if missing.is_empty() {
            return;
        }
        let mut w = Writer::with_capacity(8 + missing.len() * 4);
        w.udp_header(U_AUDIO_NACK, 0, self.token);
        for seq in missing {
            w.u32(*seq);
        }
        self.send(&w.0);
    }

    /// Once a minute, when the sound had to be covered up or stopped meanwhile.
    fn log_audio(&mut self, now: u64) {
        if now.saturating_sub(self.audio_logged.0) < 60_000_000 {
            return;
        }
        let (lost, dropouts) = (self.audio.lost.load(Relaxed), self.audio.dropouts.load(Relaxed));
        let (_, lost0, dropouts0) = std::mem::replace(&mut self.audio_logged, (now, lost, dropouts));
        if lost != lost0 || dropouts != dropouts0 {
            crumb(&format!(
                "audio: {} packets lost for good, {} dropouts in the last minute, {} ms queued",
                lost - lost0, dropouts - dropouts0, self.audio.queued_ms()
            ));
        }
    }

    fn send_hello(&mut self, now: u64) {
        self.last_hello = now;
        let mut flags = U_HELLO_F_FEC | U_HELLO_F_FEC_INTERLEAVED;
        if self.pyrowave {
            flags |= U_HELLO_F_PYROWAVE_ALF | U_HELLO_F_PYRO_PADDED | U_HELLO_F_PYROWAVE_TDC;
        }
        let mut w = Writer::with_capacity(12);
        w.udp_header(U_HELLO, flags, self.token)
            .u32(self.last_delivered);
        self.send(&w.0);
    }

    fn ensure_pyro_stream(&mut self) {
        if self.pyro_stream.is_none() {
            self.pyro_stream = self.pyro_stream_slot.take();
        }
    }

    /// Promotes the current head-of-line PyroWave ALF frame (`self.next`) into zero-reassembly
    /// streaming mode, flushing any packets already buffered out-of-order (SequenceHeader first).
    fn flush_head_to_stream(&mut self) {
        self.ensure_pyro_stream();
        let Some(tx) = self.pyro_stream.as_ref() else {
            return;
        };
        let Some(fid) = self.next else {
            return;
        };
        let Some(a) = self.frames.get_mut(&fid) else {
            return;
        };
        let Some(alf) = a.alf.as_mut() else {
            return;
        };
        if self.streaming_fid == Some(fid) && alf.streamed {
            return;
        }
        self.streaming_fid = Some(fid);
        alf.streamed = true;
        let seq_idx = alf.seq_hdr_pkt.map(|p| p as usize);
        let crit = alf.crit_pkts as usize;
        let keep_crit_for_fec = a.has_fec;
        if let Some(si) = seq_idx {
            if !alf.streamed_pkts[si] {
                if let Some(pkt) = if keep_crit_for_fec && si < crit {
                    alf.pkts[si].clone()
                } else {
                    alf.pkts[si].take()
                } {
                    let _ = tx.send(PyroStreamMsg::Chunk {
                        frame_id: fid,
                        data: pkt,
                    });
                    alf.streamed_pkts[si] = true;
                }
            }
        }
        for i in 0..alf.pkts.len() {
            if alf.streamed_pkts[i] {
                continue;
            }
            let keep = keep_crit_for_fec && i < crit;
            if let Some(pkt) = if keep {
                alf.pkts[i].clone()
            } else {
                alf.pkts[i].take()
            } {
                let _ = tx.send(PyroStreamMsg::Chunk {
                    frame_id: fid,
                    data: pkt,
                });
                alf.streamed_pkts[i] = true;
            }
        }
    }

    fn send_ping(&mut self, now: u64) {
        self.last_ping = now;
        let mut w = Writer::with_capacity(16);
        w.udp_header(U_PING, 0, self.token).u64(now);
        self.send(&w.0);
    }

    fn send_telemetry(&mut self, interval_ms: u16) {
        self.telem_seq = self.telem_seq.wrapping_add(1);
        let (mut samples, mft_queued_max, decode_queue_max) = self.stats.drain_telemetry_samples();
        let (rtt_min_us, rtt_p95_us) = min_p95(&mut samples.rtt);
        let (cap_to_rx_avg_us, cap_to_rx_p95_us) = avg_p95(&mut samples.cap_to_rx);
        let (reasm_avg_us, reasm_p95_us) = avg_p95(&mut samples.reasm);
        let (queue_avg_us, queue_p95_us) = avg_p95(&mut samples.queue);
        let (decode_avg_us, decode_p95_us) = avg_p95(&mut samples.decode);
        let (present_avg_us, present_p95_us) = avg_p95(&mut samples.present);
        let (e2e_avg_us, e2e_p95_us) = avg_p95(&mut samples.e2e);

        let mut flags = 0u8;
        if self.clock.is_valid() {
            flags |= TELEM_F_CLOCK_VALID;
        }
        if self.stats.flag_vsync.load(Relaxed) {
            flags |= TELEM_F_VSYNC;
        }
        if self.stats.flag_tearing.load(Relaxed) {
            flags |= TELEM_F_TEARING;
        }

        let mut w = Writer::with_capacity(8 + 112);
        w.udp_header(U_TELEMETRY, 0, self.token)
            .u8(TELEMETRY_SCHEMA)
            .u8(flags)
            .u16(interval_ms)
            .u32(self.telem_seq)
            .u32(self.last_delivered)
            .u32(rtt_min_us)
            .u32(rtt_p95_us)
            .u32(cap_to_rx_avg_us)
            .u32(cap_to_rx_p95_us)
            .u32(reasm_avg_us)
            .u32(reasm_p95_us)
            .u32(queue_avg_us)
            .u32(queue_p95_us)
            .u32(decode_avg_us)
            .u32(decode_p95_us)
            .u32(present_avg_us)
            .u32(present_p95_us)
            .u32(e2e_avg_us)
            .u32(e2e_p95_us)
            .u32(self.stats.telem_frames_rx.load(Relaxed))
            .u32(self.stats.telem_frames_rendered.load(Relaxed))
            .u32(self.stats.telem_drops_net.load(Relaxed))
            .u32(self.stats.telem_drops_decode.load(Relaxed))
            .u32(self.stats.telem_nacks_sent.load(Relaxed))
            .u32(self.stats.telem_keyframe_reqs.load(Relaxed))
            .u32(self.stats.telem_pkts_expected.load(Relaxed))
            .u32(self.stats.telem_pkts_missing_orig.load(Relaxed))
            .u16(mft_queued_max)
            .u16(decode_queue_max)
            .u32(self.stats.telem_pkts_expected_big.load(Relaxed))
            .u32(self.stats.telem_pkts_missing_big.load(Relaxed));
        debug_assert_eq!(w.0.len(), 8 + 112);
        self.send(&w.0);
    }

    /// Before the first packet.
    fn begin(&mut self) {
        // Send initial Ping immediately so clock sync converges before video starts;
        // defer U_HELLO until the consumer (renderer+decoder or headless) signals video_ready.
        let start = now_us();
        if self.stats.video_ready.load(Relaxed) {
            self.hello_sent = true;
            self.send_hello(start);
        }
        self.send_ping(start);
        self.last_telemetry = start;
        self.last_tick = start;
    }

    /// Runs the timers when it is time: at least every 1 ms, sooner after a packet that asks for it.
    fn pulse(&mut self, now: u64) -> bool {
        let due = now.saturating_sub(self.last_tick) >= 1000 || self.tick_now;
        if due {
            self.tick_now = false;
            self.last_tick = now;
            self.tick(now);
        }
        due
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn run(mut self, sock: UdpSocket, mut unseal: Option<crate::secure::Opener>) {
        // Little CPU work but must never be starved by decoder/renderer threads.
        raise_thread_priority();
        self.begin();

        let host_ip = self.host;
        self.enable_fec_worker();
        let mut uro = crate::udp_offload::UdpUro::new(&sock);
        if uro.is_enabled() {
            crumb(&format!(
                "udp-rx: URO enabled (max {} B)",
                crate::udp_offload::URO_MAX_COALESCED_BYTES
            ));
        }
        // Stall watchdog: the recv timeout is 2 ms, so any longer gap means this thread was
        // blocked or not scheduled. Written to client.log with the step that was running.
        let mut loop_end = now_us();
        let mut stall_logs = 0u32;
        while !self.stop.load(Relaxed) {
            HB_UDP.store(now_us(), Relaxed);
            let mut handled = false;
            let mut t_recv = 0u64;
            let mut what = "recv";
            let mut recv_err: Option<(io::ErrorKind, Option<i32>)> = None;
            match uro.recv_batch(&sock, |from, pkt| {
                if !handled {
                    t_recv = now_us();
                    handled = true;
                }
                // What opens came from the host, wherever that is by now.
                let packet = match &mut unseal {
                    Some(u) => u.packet(pkt),
                    None => (from.ip() == host_ip).then_some(&*pkt),
                };
                if let Some(p) = packet {
                    self.handle_at(p, t_recv);
                }
            }) {
                Ok(_) => {
                    if handled {
                        what = "handle";
                    } else {
                        t_recv = now_us();
                    }
                }
                // Timeouts are our tick; Windows also reports ICMP port-unreachable
                // as WSAECONNRESET on UDP sockets, which is harmless here.
                Err(e) => {
                    t_recv = now_us();
                    recv_err = Some((e.kind(), e.raw_os_error()));
                }
            }
            let now = now_us();
            self.drain_fec_results(now);
            let recv_us = t_recv.saturating_sub(loop_end);
            let mut work_us = now.saturating_sub(t_recv);
            if self.pulse(now) {
                let t = now_us();
                if t.saturating_sub(now) > work_us {
                    work_us = t.saturating_sub(now);
                    what = "tick";
                }
            }
            loop_end = now_us();
            if (recv_us > 50_000 || work_us > 50_000) && stall_logs < 200 {
                stall_logs += 1;
                crumb(&format!(
                    "udp-rx stall: recv {} ms, {what} {} ms, err={recv_err:?}, frames pending {}, next {:?}, max_seen {}",
                    recv_us / 1000, work_us / 1000, self.frames.len(), self.next, self.max_seen
                ));
            }
        }
    }

    fn send(&self, pkt: &[u8]) {
        (self.out)(pkt);
    }

    fn handle(&mut self, p: &[u8]) {
        self.handle_at(p, now_us());
    }

    fn handle_at(&mut self, p: &[u8], rx_now: u64) {
        let mut r = Reader::new(p);
        let (Some(magic), Some(ty), Some(flags), Some(tok)) = (r.u16(), r.u8(), r.u8(), r.u32())
        else {
            return;
        };
        if magic != MAGIC || tok != self.token {
            return;
        }
        self.alive_at_rx = self.alive_now(rx_now);
        self.last_rx_us = rx_now;
        match ty {
            U_VIDEO => {
                if self.simulated_loss() || p.len() + 28 > self.mtu {
                    return;
                }
                let (Some(fid), Some(idx), Some(count), Some(cap)) =
                    (r.u32(), r.u16(), r.u16(), r.u64())
                else {
                    return;
                };
                let payload = r.rest();
                self.on_video(fid, idx, count, flags, cap, payload, rx_now);
            }
            U_LAN_FEC => {
                if self.simulated_loss() || p.len() + 28 > self.mtu {
                    return;
                }
                let (
                    Some(fid),
                    Some(group_start),
                    Some(data_count),
                    Some(parity_idx),
                    Some(parity_count),
                    Some(frame_count),
                    Some(chunk_size),
                    Some(last_len),
                    Some(cap),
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
                )
                else {
                    return;
                };
                let payload = r.rest();
                let (key, pyro_alf, stride) = fec_flags_decode(flags);
                self.on_fec(
                    fid,
                    key,
                    pyro_alf,
                    stride,
                    group_start,
                    data_count,
                    parity_idx,
                    parity_count,
                    frame_count,
                    chunk_size as usize,
                    last_len as usize,
                    cap,
                    payload,
                    rx_now,
                );
            }
            U_PYRO_BLK => {
                if self.simulated_loss() || p.len() + 28 > self.mtu {
                    return;
                }
                let (
                    Some(fid),
                    Some(idx),
                    Some(count),
                    Some(crit_pkts),
                    Some(blocks_in_pkt),
                    Some(total_blocks),
                    Some(cap),
                ) = (
                    r.u32(),
                    r.u16(),
                    r.u16(),
                    r.u16(),
                    r.u16(),
                    r.u32(),
                    r.u64(),
                )
                else {
                    return;
                };
                let payload = r.rest();
                self.on_pyro_blk(
                    fid,
                    idx,
                    count,
                    crit_pkts,
                    blocks_in_pkt,
                    total_blocks,
                    flags,
                    cap,
                    payload,
                    rx_now,
                );
            }
            U_PONG => {
                let (Some(c1), Some(h2)) = (r.u64(), r.u64()) else {
                    return;
                };
                let h3 = r.u64();
                let c4 = rx_now;
                let (rtt, offset) = if let Some(h3) = h3 {
                    let host_proc = h3.saturating_sub(h2);
                    let rtt = c4.saturating_sub(c1).saturating_sub(host_proc);
                    let offset =
                        (((h2 as i128) - (c1 as i128)) + ((h3 as i128) - (c4 as i128))) / 2;
                    (rtt, offset as i64)
                } else {
                    let rtt = c4.saturating_sub(c1);
                    let offset = (h2 as i128 - (c1 as i128 + (rtt as i128) / 2)) as i64;
                    (rtt, offset)
                };
                self.clock.add(rtt, offset);
                self.rtt_us = if self.rtt_us == 0 {
                    rtt
                } else {
                    rtt.min((self.rtt_us * 7 + rtt) / 8 + 200)
                };
                self.stats.record_rtt(rtt, self.rtt_us);
                self.note_rtt(rtt, c4);
            }
            U_FEC => {
                if self.simulated_loss() || p.len() + 28 > self.mtu {
                    return;
                }
                let (Some(fid), Some(number), Some(count), Some(cap)) = (r.u32(), r.u16(), r.u16(), r.u64()) else { return };
                let (Some(blocks), Some(rows), Some(len)) = (r.u8(), r.u8(), r.u32()) else { return };
                self.on_repair(fid, number as usize, count, flags, cap, (blocks as usize, rows as usize), len as usize, r.rest(), rx_now);
            }
            U_AUDIO => {
                if self.simulated_loss() {
                    return;
                }
                self.on_sound(r.rest(), rx_now);
            }
            U_AUDIO_FEC => {
                let (Some(first), Some(n)) = (r.u32(), r.u8()) else { return };
                if self.simulated_loss() || n == 0 || n > 16 {
                    return;
                }
                let mut sum = r.rest().to_vec();
                let mut lost = (0..n as u32).map(|i| first.wrapping_add(i)).filter(|s| !self.sound.iter().any(|(x, _)| x == s));
                let (Some(seq), None) = (lost.next(), lost.next()) else { return };
                for (_, b) in self.sound.iter().filter(|(x, _)| x.wrapping_sub(first) < n as u32) {
                    sum.iter_mut().zip(b).for_each(|(s, b)| *s ^= b);
                }
                // As long as its header says: seq, capture time, rate, channels, frames, samples.
                let mut h = Reader::new(&sum);
                let (Some(s), Some(_), Some(_), Some(ch), Some(frames)) = (h.u32(), h.u64(), h.u32(), h.u8(), h.u16()) else { return };
                let len = AUDIO_HEADER
                    + if ch & AUDIO_OPUS != 0 {
                        2 + h.u16().unwrap_or(0) as usize
                    } else {
                        frames as usize * ch as usize * 2
                    };
                if s == seq && len <= sum.len() {
                    self.audio.repair_ms.store(REPAIR_SPARE_MS, Relaxed);
                    self.on_sound(&sum[..len], rx_now);
                }
            }
            // (A browser gets packets in heaps: when each came says nothing there.)
            U_PROBE if cfg!(not(target_arch = "wasm32")) => {
                let (Some(id), Some(i), Some(count)) = (r.u32(), r.u16(), r.u16()) else { return };
                let t = match &mut self.train {
                    Some(t) if t.id == id => t,
                    t => t.insert(Train { id, count, got: 0, bytes: 0, first_us: rx_now, last_us: rx_now }),
                };
                t.got += 1;
                t.bytes += if t.got > 1 { p.len() as u32 } else { 0 };
                t.last_us = rx_now;
                if i + 1 >= count {
                    self.answer_train();
                }
            }
            U_HEARTBEAT => {
                self.big_lost_heartbeats = self.big_lost_heartbeats.saturating_add(1);
                if let Some(last) = r.u32() {
                    if last > 0 && self.first_activity_us == 0 {
                        self.first_activity_us = rx_now;
                    }
                    self.max_seen = self.max_seen.max(last);
                    if last > self.sent_through {
                        self.sent_through = last;
                        // A frame up to `last` is not delivered yet: some of it was lost.
                        self.tick_now = self.next.is_some_and(|n| n <= last);
                    }
                    if flags & HB_F_TIMING != 0 {
                        if let (Some(encode_us), Some(tx_queue_us), Some(tx_pace_us), Some(cap_wait_raw)) =
                            (r.u32(), r.u32(), r.u32(), r.u32())
                        {
                            self.on_host_timing(
                                last,
                                encode_us as u64,
                                tx_queue_us as u64,
                                tx_pace_us as u64,
                                cap_wait_raw,
                            );
                        }
                    }
                }
            }
            U_MTU_PROBE => {
                if let (Some(probe_id), Some(udp_len)) = (r.u32(), r.u16()) {
                    let want = udp_len as usize;
                    if want >= MTU_PROBE_HDR
                        && want <= PMTUD_MAX_UDP_PAYLOAD
                        && p.len() == want
                    {
                        let mut w = Writer::with_capacity(MTU_PROBE_HDR);
                        w.udp_header(U_MTU_ACK, 0, self.token)
                            .u32(probe_id)
                            .u16(udp_len);
                        self.send(&w.0);
                    }
                }
            }
            _ => {}
        }
    }

    fn send_nack_with_buf(
        out: &PacketOut,
        token: u32,
        stats: &Stats,
        buf: &mut Vec<u8>,
        fid: u32,
        missing: &[u16],
        twice: bool,
    ) {
        buf.clear();
        let need = 16 + missing.len() * 2;
        if buf.capacity() < need {
            buf.reserve(need - buf.capacity());
        }
        buf.extend_from_slice(&MAGIC.to_le_bytes());
        buf.push(U_NACK);
        buf.push(0);
        buf.extend_from_slice(&token.to_le_bytes());
        buf.extend_from_slice(&fid.to_le_bytes());
        buf.extend_from_slice(&(missing.len() as u16).to_le_bytes());
        for &i in missing {
            buf.extend_from_slice(&i.to_le_bytes());
        }
        (out)(buf);
        if twice {
            // Lost on a far link, it would cost another round trip.
            (out)(buf);
        }
        stats.record_nack_sent();
    }

    fn send_nack_scratch(&mut self, fid: u32) {
        let twice = self.far();
        Self::send_nack_with_buf(
            &self.out,
            self.token,
            &self.stats,
            &mut self.nack_pkt_buf,
            fid,
            &self.nack_scratch,
            twice,
        );
    }

    fn answer_train(&mut self) {
        let Some(t) = self.train.take() else { return };
        let mut w = Writer::with_capacity(24);
        w.udp_header(U_PROBE_ANSWER, 0, self.token)
            .u32(t.id)
            .u16(t.got)
            .u16(t.count)
            .u32(t.bytes)
            .u32((t.last_us - t.first_us) as u32);
        self.send(&w.0);
    }

    /// A sound packet, after its UDP header.
    fn on_sound(&mut self, body: &[u8], now: u64) {
        if let Some(seq) = body.first_chunk::<4>().map(|b| u32::from_le_bytes(*b)) {
            if self.sound.len() == 4 * AUDIO_GROUP {
                self.sound.pop_front();
            }
            self.sound.push_back((seq, body.to_vec()));
        }
        if let Some(out) = &mut self.audio_out {
            out(body);
        } else if self.audio.packet(body, now) {
            self.ask_for_audio(now);
        }
    }

    /// A repair packet: `number` of `rows` for each of the `blocks` of a frame `len` bytes long.
    #[allow(clippy::too_many_arguments)]
    fn on_repair(
        &mut self,
        fid: u32,
        number: usize,
        count: u16,
        flags: u8,
        cap: u64,
        (blocks, rows): (usize, usize),
        len: usize,
        packet: &[u8],
        now: u64,
    ) {
        let (key, region) = (flags & VIDEO_F_KEY != 0, flags & VIDEO_F_REGION != 0);
        let unit = if flags & VIDEO_F_SMALL != 0 { SMALL_PAYLOAD } else { MAX_PAYLOAD };
        let fits = count > 0
            && count <= MAX_REASSEMBLY_FRAGS
            && blocks == crate::fec::blocks(count as usize)
            && rows <= crate::fec::MAX_ROWS
            && number < blocks * rows
            && len.div_ceil(unit) == count as usize
            && packet.len() == len.min(unit);
        if !fits || (region && (key || !self.regions)) {
            return;
        }
        (self.fec_seen_us, self.fec_frames) = (now, 0);
        if self.next.is_some_and(|n| fid < n) {
            return;
        }
        self.max_seen = self.max_seen.max(fid);
        let alive = self.alive_now(now);
        let a = self.frames.entry(fid).or_insert_with(|| Asm::placeholder(now, alive));
        if a.count == 0 {
            let Some(added) = a.init(count, unit, unit, &self.stats) else { return };
            self.reasm_bytes = self.reasm_bytes.saturating_add(added);
            (a.key, a.region, a.cap) = (key, region, cap);
        }
        if a.count != count
            || a.chunk_size != unit
            || a.complete()
            || a.key != key
            || a.region != region
            || a.repair.iter().any(|(j, _)| *j == number)
        {
            return;
        }
        a.blocks = blocks;
        a.last_len = len - (count as usize - 1) * unit;
        a.last_rx_alive = alive;
        a.repair.push((number, packet.to_vec()));
        a.repair(&self.stats);
        if a.complete() {
            self.try_deliver(now);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_video(
        &mut self,
        fid: u32,
        idx: u16,
        count: u16,
        flags: u8,
        cap: u64,
        payload: &[u8],
        now: u64,
    ) {
        let key = flags & VIDEO_F_KEY != 0;
        let small = flags & VIDEO_F_SMALL != 0;
        let region = flags & VIDEO_F_REGION != 0;
        let has_fec = flags & VID_F_FEC != 0;
        let max_len = if small {
            SMALL_PAYLOAD
        } else {
            PMTUD_MAX_VIDEO_PAYLOAD
        };
        if count == 0
            || count > MAX_REASSEMBLY_FRAGS
            || idx >= count
            || payload.len() > max_len
            || (region && (key || !self.regions))
        {
            return;
        }
        let is_last = idx + 1 == count;
        if !is_last && payload.is_empty() {
            return;
        }
        let chunk_hint = if small && count > 1 {
            SMALL_PAYLOAD
        } else if !is_last || count == 1 {
            payload.len()
        } else {
            0
        };
        if (chunk_hint > 0 || count == 1) && checked_frame_bytes(count, chunk_hint).is_none() {
            return;
        }
        if small {
            if !self.small_seen {
                self.small_seen = true;
                let mut hosts = SMALL_PACKET_HOSTS.lock().unwrap();
                if !hosts.contains(&self.host) {
                    hosts.push(self.host);
                }
            }
        } else if payload.len() >= MAX_PAYLOAD {
            self.big_lost_us = 0;
        }
        if let Some(n) = self.next {
            if fid < n {
                return; // already delivered or given up
            }
        }
        if self.first_video_us == 0 {
            self.first_video_us = now;
        }
        if self.first_activity_us == 0 {
            self.first_activity_us = now;
        }
        let prev_max = self.max_seen;
        self.max_seen = self.max_seen.max(fid);
        if fid > prev_max && self.next.is_some_and(|n| fid > n) {
            self.tick_now = true;
        }
        let needs_init = self.frames.get(&fid).map_or(true, |a| a.count == 0);
        if needs_init {
            let init_data = if chunk_hint > 0 || count == 1 {
                let Some(bytes) = checked_frame_bytes(count, chunk_hint) else {
                    return;
                };
                bytes
            } else {
                0
            };
            let init_bytes = asm_meta_bytes(count, false).saturating_add(init_data);
            if !self.can_reserve_reasm_bytes(init_bytes) || !self.ensure_frame_slot(fid) {
                return;
            }
        }
        let alive = self.alive_now(now);
        let est_chunk = self.last_chunk_size;
        let is_far = self.far();
        let a = self
            .frames
            .entry(fid)
            .or_insert_with(|| Asm::placeholder(now, alive));
        let mut repair = None;
        if a.count == 0 {
            let Some(used) = a.init(count, chunk_hint, est_chunk, &self.stats) else {
                return;
            };
            a.accounted_bytes = a.accounted_bytes.saturating_add(used);
            self.reasm_bytes = self.reasm_bytes.saturating_add(used);
            // First fragment of a frame we NACKed whole: a repair-delay sample.
            if a.last_nack != 0 {
                repair = Some(alive.saturating_sub(a.last_nack));
            }
        }
        let i = idx as usize;
        if a.count != count
            || a.alf.is_some()
            || a.have[i]
            || (a.got > 0 && (a.key != key || a.region != region))
        {
            return;
        }
        if count == 1 {
            if a.data.len() < payload.len() {
                a.data.resize(payload.len(), 0);
            }
            a.data[..payload.len()].copy_from_slice(payload);
            a.last_len = payload.len();
        } else if !is_last {
            if a.chunk_size == 0 {
                if a.last_frag
                    .as_ref()
                    .is_some_and(|lf| lf.len() > payload.len())
                {
                    return;
                }
                let Some(frame_bytes) = checked_frame_bytes(count, payload.len()) else {
                    return;
                };
                if self
                    .reasm_bytes
                    .checked_add(frame_bytes)
                    .is_none_or(|t| t > MAX_SESSION_REASSEMBLY_BYTES)
                {
                    return;
                }
                a.chunk_size = payload.len();
                a.data = self.stats.take_frame_buf(frame_bytes);
                a.accounted_bytes = a.accounted_bytes.saturating_add(frame_bytes);
                self.reasm_bytes = self.reasm_bytes.saturating_add(frame_bytes);
                if let Some(lf) = a.last_frag.take() {
                    let last_off = (count as usize - 1) * a.chunk_size;
                    a.data[last_off..last_off + lf.len()].copy_from_slice(&lf);
                    a.accounted_bytes = a.accounted_bytes.saturating_sub(lf.len());
                    self.reasm_bytes = self.reasm_bytes.saturating_sub(lf.len());
                }
            } else if payload.len() != a.chunk_size {
                return;
            }
            let off = i * a.chunk_size;
            a.data[off..off + payload.len()].copy_from_slice(payload);
        } else {
            // Last fragment of a multi-fragment frame.
            if a.chunk_size == 0 {
                if self
                    .reasm_bytes
                    .checked_add(payload.len())
                    .is_none_or(|t| t > MAX_SESSION_REASSEMBLY_BYTES)
                {
                    return;
                }
                a.last_frag = Some(payload.to_vec());
                a.last_len = payload.len();
                a.accounted_bytes = a.accounted_bytes.saturating_add(payload.len());
                self.reasm_bytes = self.reasm_bytes.saturating_add(payload.len());
            } else {
                if payload.len() > a.chunk_size {
                    return;
                }
                let off = i * a.chunk_size;
                a.data[off..off + payload.len()].copy_from_slice(payload);
                a.last_len = payload.len();
            }
        }
        if !is_last && a.chunk_size > 0 {
            self.last_chunk_size = a.chunk_size;
        }
        if has_fec {
            a.has_fec = true;
        }
        if a.nacked_at[i] != 0 {
            repair = Some(alive.saturating_sub(a.nacked_at[i]));
        }
        a.mark_have(i);
        a.last_rx_alive = alive;
        a.key = key;
        a.region = region;
        a.cap = cap;
        self.stats.bytes.fetch_add(payload.len() as u64, Relaxed);
        // If parity shards for this fragment's FEC group already arrived, try 0-RTT recovery now.
        let owner = a.fec_owner[i];
        if !a.complete() && owner != u16::MAX {
            let gidx = owner as usize;
            if !a.fec_groups[gidx].recovered
                && !a.fec_groups[gidx].pending_async
                && !a.fec_groups[gidx].pyro_alf
            {
                let before = a.accounted_bytes;
                a.try_fec_recover(fid, gidx, &self.stats, self.fec_worker.as_ref());
                self.reasm_bytes = self
                    .reasm_bytes
                    .saturating_sub(before.saturating_sub(a.accounted_bytes));
            }
        }
        // (With one that came late there may be enough far-link repair packets.)
        a.repair(&self.stats);
        let complete = a.complete();
        // P0: Event-driven instant NACK (QUIC RFC 9002 kPacketThreshold = 3), O(n) amortized per frame.
        self.nack_scratch.clear();
        if !complete && !a.whole_frame_missed && !is_far && a.hi > K_PACKET_THRESHOLD {
            let mut newly = 0u32;
            if !a.has_fec {
                let limit = (a.hi - K_PACKET_THRESHOLD) as usize;
                let start = (a.nack_scan.max(a.contig)) as usize;
                if start < limit {
                    let mut scanned = limit;
                    for j in start..limit {
                        if a.have[j] || a.nacked_at[j] != 0 {
                            continue;
                        }
                        a.nacked_at[j] = alive;
                        a.nack_tries[j] = 1;
                        if !a.counted_missing[j] {
                            a.counted_missing[j] = true;
                            newly += 1;
                        }
                        self.nack_scratch.push(j as u16);
                        if self.nack_scratch.len() >= 600 {
                            scanned = j + 1;
                            break;
                        }
                    }
                    a.nack_scan = a.nack_scan.max(scanned as u16);
                }
            } else {
                // With FEC active, each superblock's U_FEC parity shards follow its last data
                // packet on the wire. Only expire a superblock once K_PACKET_THRESHOLD packets of
                // the next superblock have arrived without FEC recovering it; the final superblock
                // is resolved by `on_fec` / `U_HEARTBEAT` / `tick`.
                let sb_size = a.fec_superblock_size();
                let expired_end = (((a.hi - K_PACKET_THRESHOLD) as usize) / sb_size) * sb_size;
                let start = (a.nack_scan.max(a.contig)) as usize;
                if start < expired_end {
                    for gidx in 0..a.fec_groups.len() {
                        let g = &a.fec_groups[gidx];
                        if !g.pyro_alf
                            && !g.recovered
                            && (g.start as usize) < expired_end
                            && g.last_global_idx() < expired_end
                        {
                            a.collect_fec_group_nacks(
                                gidx,
                                expired_end,
                                true,
                                alive,
                                None,
                                &mut self.fec_missing_scratch,
                                &mut self.nack_scratch,
                                &mut newly,
                            );
                        }
                    }
                    let mut scanned = expired_end;
                    for j in start..expired_end {
                        if self.nack_scratch.len() >= 600 {
                            scanned = j;
                            break;
                        }
                        if a.have[j] || a.nacked_at[j] != 0 {
                            continue;
                        }
                        let owner = a.fec_owner[j];
                        if owner != u16::MAX && !a.fec_groups[owner as usize].pyro_alf {
                            continue;
                        }
                        a.nacked_at[j] = alive;
                        a.nack_tries[j] = 1;
                        if !a.counted_missing[j] {
                            a.counted_missing[j] = true;
                            newly += 1;
                        }
                        self.nack_scratch.push(j as u16);
                    }
                    a.nack_scan = a.nack_scan.max(scanned as u16);
                    if self.nack_scratch.len() > 1 {
                        self.nack_scratch.sort_unstable();
                    }
                }
            }
            if newly > 0 {
                self.stats.add_pkts_missing_orig(newly, a.big());
            }
            if !self.nack_scratch.is_empty() {
                a.last_nack = alive;
                a.nacks = a.nacks.saturating_add(1);
            }
        }
        if !self.nack_scratch.is_empty() {
            self.send_nack_scratch(fid);
        }
        if let Some(d) = repair {
            self.note_repair(d);
        }
        if complete {
            self.try_deliver(now);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_fec(
        &mut self,
        fid: u32,
        key: bool,
        pyro_alf: bool,
        stride: usize,
        group_start: u16,
        data_count: u16,
        parity_idx: u8,
        parity_count: u8,
        frame_count: u16,
        chunk_size: usize,
        last_len: usize,
        cap: u64,
        payload: &[u8],
        now: u64,
    ) {
        let last_member = (group_start as usize)
            .saturating_add((data_count.saturating_sub(1) as usize).saturating_mul(stride.max(1)));
        if frame_count == 0
            || frame_count > MAX_REASSEMBLY_FRAGS
            || data_count == 0
            || data_count as usize > FEC_MAX_DATA_SHARDS
            || parity_count == 0
            || parity_count as usize > FEC_MAX_PARITY_SHARDS
            || parity_idx >= parity_count
            || stride == 0
            || stride > 8
            || last_member >= frame_count as usize
            || chunk_size == 0
            || chunk_size > PMTUD_MAX_FEC_PAYLOAD
            || (!pyro_alf && last_len > chunk_size)
            || payload.len() != chunk_size
        {
            return;
        }
        let frame_bytes = if !pyro_alf {
            let Some(bytes) = checked_frame_bytes(frame_count, chunk_size) else {
                return;
            };
            bytes
        } else {
            0
        };
        if let Some(n) = self.next {
            if fid < n {
                return;
            }
        }
        if self.first_video_us == 0 {
            self.first_video_us = now;
        }
        if self.first_activity_us == 0 {
            self.first_activity_us = now;
        }
        self.max_seen = self.max_seen.max(fid);
        let alive = self.alive_now(now);
        let est_chunk = self.last_chunk_size;
        self.ensure_pyro_stream();

        if pyro_alf {
            // Layered UEP-FEC for PyroWave critical Level 4 packets (`0..crit_pkts`).
            let needs_init = self.frames.get(&fid).map_or(true, |a| a.count == 0);
            if needs_init {
                let init_bytes = asm_meta_bytes(frame_count, true);
                if !self.can_reserve_reasm_bytes(init_bytes) || !self.ensure_frame_slot(fid) {
                    return;
                }
            }
            let crit_pkts = (last_len as u16).max(data_count).min(frame_count);
            let a = self
                .frames
                .entry(fid)
                .or_insert_with(|| Asm::placeholder(now, alive));
            if a.count == 0 {
                let Some(used) = a.init_alf(frame_count, crit_pkts, 0, est_chunk, &self.stats)
                else {
                    return;
                };
                a.accounted_bytes = a.accounted_bytes.saturating_add(used);
                self.reasm_bytes = self.reasm_bytes.saturating_add(used);
            }
            if a.count != frame_count || a.alf.is_none() || a.complete() {
                return;
            }
            a.has_fec = true;
            a.last_rx_alive = alive;
            a.key = key;
            a.cap = cap;
            self.stats.bytes.fetch_add(payload.len() as u64, Relaxed);
            let Some(gidx) = a.register_or_find_fec_group(
                true,
                group_start,
                stride as u8,
                chunk_size as u16,
                data_count,
                parity_count,
            ) else {
                return;
            };
            let mut recovered_chunks = Vec::new();
            if !a.fec_groups[gidx].recovered
                && !a.fec_groups[gidx]
                    .parities
                    .iter()
                    .any(|(r, _)| *r == parity_idx)
            {
                if self
                    .reasm_bytes
                    .checked_add(payload.len())
                    .is_some_and(|t| t <= MAX_SESSION_REASSEMBLY_BYTES)
                {
                    a.fec_groups[gidx]
                        .parities
                        .push((parity_idx, payload.to_vec()));
                    a.accounted_bytes = a.accounted_bytes.saturating_add(payload.len());
                    self.reasm_bytes = self.reasm_bytes.saturating_add(payload.len());
                    let before = a.accounted_bytes;
                    recovered_chunks = a.try_fec_recover_alf(
                        fid,
                        gidx,
                        &self.stats,
                        self.fec_worker.as_ref(),
                        &mut self.alf_pad_scratch,
                    );
                    self.reasm_bytes = self
                        .reasm_bytes
                        .saturating_sub(before.saturating_sub(a.accounted_bytes));
                }
            }
            let is_streamed = a.alf.as_ref().is_some_and(|alf| alf.streamed);
            if is_streamed && !recovered_chunks.is_empty() {
                if let Some(tx) = self.pyro_stream.as_ref() {
                    let alf = a.alf.as_mut().unwrap();
                    for (idx, raw) in recovered_chunks {
                        if !alf.streamed_pkts[idx] {
                            let _ = tx.send(PyroStreamMsg::Chunk {
                                frame_id: fid,
                                data: raw,
                            });
                            alf.streamed_pkts[idx] = true;
                        }
                    }
                }
            }
            let complete = a.complete();
            // If missing critical packets already exceed this group's parity budget, immediately
            // NACK only the minimal deficit (`miss - parity_count`) without waiting for tick.
            self.nack_scratch.clear();
            if !complete && !a.whole_frame_missed && !a.fec_groups[gidx].recovered {
                let crit_end = a.alf.as_ref().map_or(0, |alf| alf.crit_pkts as usize);
                let confirmed_limit = if a.hi == a.count {
                    crit_end
                } else {
                    crit_end.min(a.hi.saturating_sub(K_CRIT_THRESHOLD) as usize)
                };
                let mut newly = 0u32;
                a.collect_fec_group_nacks(
                    gidx,
                    confirmed_limit,
                    false,
                    alive,
                    None,
                    &mut self.fec_missing_scratch,
                    &mut self.nack_scratch,
                    &mut newly,
                );
                if newly > 0 {
                    self.stats.add_pkts_missing_orig(newly, a.big());
                }
                if !self.nack_scratch.is_empty() {
                    a.last_nack = alive;
                    a.nacks = a.nacks.saturating_add(1);
                }
            }
            if !self.nack_scratch.is_empty() {
                self.send_nack_scratch(fid);
            }
            if complete {
                self.try_deliver(now);
            }
            return;
        }

        let needs_init = self.frames.get(&fid).map_or(true, |a| a.count == 0);
        if needs_init {
            let init_bytes = asm_meta_bytes(frame_count, false).saturating_add(frame_bytes);
            if !self.can_reserve_reasm_bytes(init_bytes) || !self.ensure_frame_slot(fid) {
                return;
            }
        }
        let a = self
            .frames
            .entry(fid)
            .or_insert_with(|| Asm::placeholder(now, alive));
        if a.count == 0 {
            let Some(used) = a.init(frame_count, chunk_size, est_chunk, &self.stats) else {
                return;
            };
            a.accounted_bytes = a.accounted_bytes.saturating_add(used);
            self.reasm_bytes = self.reasm_bytes.saturating_add(used);
        }
        if a.count != frame_count || a.alf.is_some() || a.complete() {
            return;
        }
        if a.chunk_size == 0 {
            if a.last_frag.as_ref().is_some_and(|lf| lf.len() > chunk_size) {
                return;
            }
            if self
                .reasm_bytes
                .checked_add(frame_bytes)
                .is_none_or(|t| t > MAX_SESSION_REASSEMBLY_BYTES)
            {
                return;
            }
            a.chunk_size = chunk_size;
            a.data = self.stats.take_frame_buf(frame_bytes);
            a.accounted_bytes = a.accounted_bytes.saturating_add(frame_bytes);
            self.reasm_bytes = self.reasm_bytes.saturating_add(frame_bytes);
            if let Some(lf) = a.last_frag.take() {
                let last_off = (frame_count as usize - 1) * chunk_size;
                a.data[last_off..last_off + lf.len()].copy_from_slice(&lf);
                a.accounted_bytes = a.accounted_bytes.saturating_sub(lf.len());
                self.reasm_bytes = self.reasm_bytes.saturating_sub(lf.len());
            }
        } else if a.chunk_size != chunk_size {
            return;
        }
        a.has_fec = true;
        a.fec_last_len = Some(last_len);
        a.last_rx_alive = alive;
        a.key = key;
        a.cap = cap;
        self.last_chunk_size = chunk_size;
        self.stats.bytes.fetch_add(payload.len() as u64, Relaxed);

        let Some(gidx) = a.register_or_find_fec_group(
            false,
            group_start,
            stride as u8,
            chunk_size as u16,
            data_count,
            parity_count,
        ) else {
            return;
        };
        if !a.fec_groups[gidx].recovered
            && !a.fec_groups[gidx]
                .parities
                .iter()
                .any(|(r, _)| *r == parity_idx)
        {
            if self
                .reasm_bytes
                .checked_add(payload.len())
                .is_some_and(|t| t <= MAX_SESSION_REASSEMBLY_BYTES)
            {
                a.fec_groups[gidx]
                    .parities
                    .push((parity_idx, payload.to_vec()));
                a.accounted_bytes = a.accounted_bytes.saturating_add(payload.len());
                self.reasm_bytes = self.reasm_bytes.saturating_add(payload.len());
                let before = a.accounted_bytes;
                a.try_fec_recover(fid, gidx, &self.stats, self.fec_worker.as_ref());
                self.reasm_bytes = self
                    .reasm_bytes
                    .saturating_sub(before.saturating_sub(a.accounted_bytes));
            }
        }
        let complete = a.complete();
        // If confirmed losses in this FEC group already exceed `parity_count`, immediately NACK
        // only the exact deficit (`miss - parity_count`) so FEC recovers the rest in 0 RTT.
        self.nack_scratch.clear();
        if !complete && !a.whole_frame_missed && !a.fec_groups[gidx].recovered {
            let group_end = a.fec_groups[gidx].last_global_idx() + 1;
            let confirmed_limit = if (a.hi as usize) >= group_end {
                group_end
            } else {
                a.hi.saturating_sub(K_PACKET_THRESHOLD) as usize
            };
            let mut newly = 0u32;
            a.collect_fec_group_nacks(
                gidx,
                confirmed_limit,
                false,
                alive,
                None,
                &mut self.fec_missing_scratch,
                &mut self.nack_scratch,
                &mut newly,
            );
            if newly > 0 {
                self.stats.add_pkts_missing_orig(newly, a.big());
            }
            if !self.nack_scratch.is_empty() {
                a.last_nack = alive;
                a.nacks = a.nacks.saturating_add(1);
            }
        }
        if !self.nack_scratch.is_empty() {
            self.send_nack_scratch(fid);
        }
        if complete {
            self.try_deliver(now);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_pyro_blk(
        &mut self,
        fid: u32,
        idx: u16,
        count: u16,
        crit_pkts: u16,
        blocks_in_pkt: u16,
        total_blocks: u32,
        flags: u8,
        cap: u64,
        raw_payload: &[u8],
        now: u64,
    ) {
        if count == 0
            || count > MAX_REASSEMBLY_FRAGS
            || idx >= count
            || crit_pkts > count
            || raw_payload.is_empty()
            || raw_payload.len() > PMTUD_MAX_PYRO_PAYLOAD
        {
            return;
        }
        // #5 Unwrap PYRO_F_PADDED fixed-stride USO/URO payload in O(1).
        let payload = if flags & PYRO_F_PADDED != 0 {
            let Some(unwrapped) = crate::alf::unwrap_padded_alf(raw_payload) else {
                return;
            };
            unwrapped
        } else {
            raw_payload
        };
        if let Some(n) = self.next {
            if fid < n {
                return;
            }
        }
        if self.first_video_us == 0 {
            self.first_video_us = now;
        }
        if self.first_activity_us == 0 {
            self.first_activity_us = now;
        }
        let prev_max = self.max_seen;
        self.max_seen = self.max_seen.max(fid);
        if fid > prev_max && self.next.is_some_and(|n| fid > n) {
            self.tick_now = true;
        }
        let alive = self.alive_now(now);
        let est_chunk = self.last_chunk_size;
        let is_key = flags & PYRO_F_KEY != 0;
        let has_uep_fec = flags & PYRO_F_FEC != 0;
        self.ensure_pyro_stream();
        // #1 Decide if this packet belongs to the active head-of-line frame eligible for
        // zero-reassembly direct-feed streaming to the PyroWave decoder.
        let can_stream = self.pyro_stream.is_some()
            && match self.next {
                Some(n) => fid == n,
                None => {
                    if self.streaming_fid == Some(fid) {
                        true
                    } else if is_key && self.streaming_fid.is_none() {
                        self.streaming_fid = Some(fid);
                        true
                    } else {
                        false
                    }
                }
            };
        let needs_init = self.frames.get(&fid).map_or(true, |a| a.count == 0);
        if needs_init {
            let init_bytes = asm_meta_bytes(count, true);
            if !self.can_reserve_reasm_bytes(init_bytes) || !self.ensure_frame_slot(fid) {
                return;
            }
        }
        let a = self
            .frames
            .entry(fid)
            .or_insert_with(|| Asm::placeholder(now, alive));
        let mut repair = None;
        if a.count == 0 {
            let Some(used) = a.init_alf(count, crit_pkts, total_blocks, est_chunk, &self.stats)
            else {
                return;
            };
            a.accounted_bytes = a.accounted_bytes.saturating_add(used);
            self.reasm_bytes = self.reasm_bytes.saturating_add(used);
            if a.last_nack != 0 {
                repair = Some(alive.saturating_sub(a.last_nack));
            }
        }
        let i = idx as usize;
        if a.count != count || a.have[i] {
            return;
        }
        let Some(alf) = a.alf.as_mut() else {
            return;
        };
        if alf.got_bytes.saturating_add(payload.len()) > MAX_REASSEMBLY_BYTES {
            return;
        }
        if alf.total_blocks == 0 && total_blocks > 0 {
            alf.total_blocks = total_blocks;
        }
        if has_uep_fec {
            a.has_fec = true;
        }
        let keep_for_fec =
            (has_uep_fec || a.has_fec) && idx < alf.crit_pkts && alf.crit_pkts >= 2;
        let retain_in_asm = !can_stream || keep_for_fec;
        if retain_in_asm
            && self
                .reasm_bytes
                .checked_add(payload.len())
                .is_none_or(|t| t > MAX_SESSION_REASSEMBLY_BYTES)
        {
            return;
        }
        if can_stream {
            alf.streamed = true;
            if let Some(tx) = self.pyro_stream.as_ref() {
                if !alf.streamed_pkts[i] {
                    let pkt: Arc<[u8]> = Arc::from(payload);
                    if keep_for_fec {
                        alf.pkts[i] = Some(Arc::clone(&pkt));
                        a.accounted_bytes = a.accounted_bytes.saturating_add(payload.len());
                        self.reasm_bytes = self.reasm_bytes.saturating_add(payload.len());
                    }
                    let _ = tx.send(PyroStreamMsg::Chunk {
                        frame_id: fid,
                        data: pkt,
                    });
                    alf.streamed_pkts[i] = true;
                }
            }
        } else {
            alf.pkts[i] = Some(Arc::from(payload));
            a.accounted_bytes = a.accounted_bytes.saturating_add(payload.len());
            self.reasm_bytes = self.reasm_bytes.saturating_add(payload.len());
        }
        alf.got_bytes = alf.got_bytes.saturating_add(payload.len());
        alf.got_blocks = alf.got_blocks.saturating_add(blocks_in_pkt as u32);
        if idx < alf.crit_pkts {
            alf.got_crit = alf.got_crit.saturating_add(1);
        }
        if flags & PYRO_F_HAS_SEQ_HDR != 0 {
            alf.seq_hdr_pkt = Some(idx);
        }
        if flags & PYRO_F_PARTIAL_OK != 0 {
            alf.partial_ok = true;
        }
        let crit_pkts_cur = alf.crit_pkts;
        if a.nacked_at[i] != 0 {
            repair = Some(alive.saturating_sub(a.nacked_at[i]));
        }
        a.mark_have(i);
        a.last_rx_alive = alive;
        a.key = is_key;
        a.cap = cap;
        self.stats.bytes.fetch_add(payload.len() as u64, Relaxed);

        // If UEP-FEC parity for critical Level 4 packets already arrived, try 0-RTT recovery now.
        let owner = a.fec_owner[i];
        if !a.complete() && idx < crit_pkts_cur && owner != u16::MAX {
            let gidx = owner as usize;
            let mut recovered_chunks = Vec::new();
            if !a.fec_groups[gidx].recovered
                && !a.fec_groups[gidx].pending_async
                && a.fec_groups[gidx].pyro_alf
            {
                let before = a.accounted_bytes;
                recovered_chunks = a.try_fec_recover_alf(
                    fid,
                    gidx,
                    &self.stats,
                    self.fec_worker.as_ref(),
                    &mut self.alf_pad_scratch,
                );
                self.reasm_bytes = self
                    .reasm_bytes
                    .saturating_sub(before.saturating_sub(a.accounted_bytes));
            }
            if !recovered_chunks.is_empty() && a.alf.as_ref().is_some_and(|alf| alf.streamed) {
                if let Some(tx) = self.pyro_stream.as_ref() {
                    let alf = a.alf.as_mut().unwrap();
                    for (ridx, raw) in recovered_chunks {
                        if !alf.streamed_pkts[ridx] {
                            let _ = tx.send(PyroStreamMsg::Chunk {
                                frame_id: fid,
                                data: raw,
                            });
                            alf.streamed_pkts[ridx] = true;
                        }
                    }
                }
            }
        }
        let complete = a.complete();

        // P0 + UEP: Event-driven instant NACK with tighter threshold for critical Level 4 packets,
        // O(n) amortized per frame.
        self.nack_scratch.clear();
        if !complete && !a.whole_frame_missed {
            let mut newly = 0u32;
            // Critical prefix `0..crit_pkts`: when `a.has_fec` is set, UEP-FEC parity or temporal
            // duplicates follow the frame body (before `U_HEARTBEAT`), so defer to `on_fec`/`tick`.
            if !a.has_fec {
                let crit_limit =
                    crit_pkts_cur.min(a.hi.saturating_sub(K_CRIT_THRESHOLD)) as usize;
                let crit_start = (a.crit_scan.max(a.contig)) as usize;
                if crit_start < crit_limit {
                    let mut scanned = crit_limit;
                    for j in crit_start..crit_limit {
                        if a.have[j] || a.nacked_at[j] != 0 {
                            continue;
                        }
                        a.nacked_at[j] = alive;
                        a.nack_tries[j] = 1;
                        if !a.counted_missing[j] {
                            a.counted_missing[j] = true;
                            newly += 1;
                        }
                        self.nack_scratch.push(j as u16);
                        if self.nack_scratch.len() >= 600 {
                            scanned = j + 1;
                            break;
                        }
                    }
                    a.crit_scan = a.crit_scan.max(scanned as u16);
                }
            }
            // Non-critical packets `crit_pkts..count` are never FEC-protected.
            let norm_limit = a.hi.saturating_sub(K_PACKET_THRESHOLD) as usize;
            let norm_start = (a.nack_scan.max(crit_pkts_cur).max(a.contig)) as usize;
            if norm_start < norm_limit && self.nack_scratch.len() < 600 {
                let mut scanned = norm_limit;
                for j in norm_start..norm_limit {
                    if a.have[j] || a.nacked_at[j] != 0 {
                        continue;
                    }
                    a.nacked_at[j] = alive;
                    a.nack_tries[j] = 1;
                    if !a.counted_missing[j] {
                        a.counted_missing[j] = true;
                        newly += 1;
                    }
                    self.nack_scratch.push(j as u16);
                    if self.nack_scratch.len() >= 600 {
                        scanned = j + 1;
                        break;
                    }
                }
                a.nack_scan = a.nack_scan.max(scanned as u16);
            }
            if newly > 0 {
                self.stats.add_pkts_missing_orig(newly, a.big());
            }
            if !self.nack_scratch.is_empty() {
                a.last_nack = alive;
                a.nacks = a.nacks.saturating_add(1);
            }
        }
        if !self.nack_scratch.is_empty() {
            self.send_nack_scratch(fid);
        }
        if let Some(d) = repair {
            self.note_repair(d);
        }
        if complete {
            self.try_deliver(now);
        }
    }

    fn drop_before(&mut self, id: u32, count_missing: bool) {
        let keep = self.frames.split_off(&id);
        let dropped = std::mem::replace(&mut self.frames, keep);
        for (_, mut a) in dropped {
            self.reasm_bytes = self.reasm_bytes.saturating_sub(a.accounted_bytes);
            if count_missing {
                a.count_remaining_missing(&self.stats);
            }
            if !a.data.is_empty() {
                self.stats.recycle_frame_buf(a.data);
            }
        }
    }

    fn try_deliver(&mut self, now: u64) {
        loop {
            let next = match self.next {
                Some(n) => n,
                None => {
                    // Start at the newest complete keyframe.
                    let first_key = self
                        .frames
                        .iter()
                        .rev()
                        .find(|(_, a)| a.complete() && a.key)
                        .map(|(id, _)| *id);
                    match first_key {
                        Some(id) => {
                            self.drop_before(id, true);
                            self.next = Some(id);
                            id
                        }
                        None => return,
                    }
                }
            };
            if self.frames.get(&next).is_some_and(|a| a.complete()) {
                let a = self.remove_frame(next).unwrap();
                self.next = Some(next.wrapping_add(1));
                if self.waiting_key && !a.key {
                    self.stats.record_drop_net(1);
                    continue; // references a frame we gave up on
                }
                self.waiting_key = false;
                self.deliver(next, a, now);
                continue;
            }
            // Always jump to an already-complete newer keyframe even if waiting_key == false.
            let key = self
                .frames
                .iter()
                .rev()
                .find(|(id, a)| **id > next && a.complete() && a.key)
                .map(|(id, _)| *id);
            if let Some(kid) = key {
                let skipped = kid.saturating_sub(next) as u64;
                self.stats.record_drop_net(skipped);
                // For intra-only PyroWave, packets actually lost were already counted when NACKed;
                // don't falsely count unseen fragments of a superseded frame as burst loss.
                self.drop_before(kid, !self.pyrowave);
                self.next = Some(kid);
                self.waiting_key = false;
                continue;
            }
            break;
        }
        self.flush_head_to_stream();
    }

    fn on_host_timing(
        &mut self,
        fid: u32,
        encode_us: u64,
        tx_queue_us: u64,
        tx_pace_us: u64,
        cap_wait_raw: u32,
    ) {
        if self.last_hb_timing_fid != 0 && (fid.wrapping_sub(self.last_hb_timing_fid) as i32) <= 0 {
            return;
        }
        let prev_tx_q = self.last_tx_queue_us;
        self.last_hb_timing_fid = fid;
        self.last_tx_queue_us = tx_queue_us;
        let cap_wait = (cap_wait_raw != u32::MAX).then_some(cap_wait_raw as u64);
        self.stats
            .record_host_timing(encode_us, tx_queue_us, tx_pace_us, cap_wait);

        let mut matched = false;
        while let Some(&(pfid, one_way, reasm, _)) = self.pending_xfer.front() {
            let cmp = pfid.wrapping_sub(fid) as i32;
            if cmp < 0 {
                self.pending_xfer.pop_front();
                self.stats.record_transfer(prev_tx_q + one_way + reasm);
            } else if cmp == 0 {
                self.pending_xfer.pop_front();
                self.stats.record_transfer(tx_queue_us + one_way + reasm);
                matched = true;
                break;
            } else {
                break;
            }
        }
        if !matched {
            self.host_timings.push_back((fid, tx_queue_us));
            while self.host_timings.len() > 32 {
                self.host_timings.pop_front();
            }
        }
    }

    fn flush_pending_xfer(&mut self, now: u64) {
        while let Some(&(_, one_way, reasm, delivered_at)) = self.pending_xfer.front() {
            if self.pending_xfer.len() > 8 || now.saturating_sub(delivered_at) >= 10_000 {
                self.pending_xfer.pop_front();
                self.stats
                    .record_transfer(self.last_tx_queue_us + one_way + reasm);
            } else {
                break;
            }
        }
    }

    fn deliver(&mut self, id: u32, a: Asm, now: u64) {
        self.ensure_pyro_stream();
        if self.streaming_fid == Some(id) {
            self.streaming_fid = None;
        }
        let (data, streamed) = if let Some(mut alf) = a.alf {
            if alf.streamed {
                // Flush any rare unstreamed packet (e.g. if `streamed` toggled mid-frame) before
                // emitting the zero-copy `Frame` completion marker.
                if let Some(tx) = self.pyro_stream.as_ref() {
                    for i in 0..alf.pkts.len() {
                        if !alf.streamed_pkts[i] {
                            if let Some(pkt) = alf.pkts[i].take() {
                                let _ = tx.send(PyroStreamMsg::Chunk {
                                    frame_id: id,
                                    data: pkt,
                                });
                                alf.streamed_pkts[i] = true;
                            }
                        }
                    }
                }
                (Vec::new(), true)
            } else {
                // Concatenate self-contained PyroWave v1 packets, always placing the SequenceHeader
                // packet first so partial keyframes decode cleanly with `allow_partial = true`.
                let mut out = self.stats.take_frame_buf(alf.got_bytes);
                out.clear();
                let seq_idx = alf.seq_hdr_pkt.map(|p| p as usize);
                if let Some(si) = seq_idx {
                    if let Some(pkt) = alf.pkts.get(si).and_then(|p| p.as_ref()) {
                        out.extend_from_slice(pkt);
                    }
                }
                for (i, pkt) in alf.pkts.iter().enumerate() {
                    if seq_idx == Some(i) {
                        continue;
                    }
                    if let Some(pkt) = pkt {
                        out.extend_from_slice(pkt);
                    }
                }
                (out, false)
            }
        } else {
            let len = if a.count == 1 {
                a.last_len
            } else {
                (a.count as usize - 1) * a.chunk_size + a.last_len
            };
            let mut data = a.data;
            data.truncate(len);
            (data, false)
        };
        let first_pkt_us = a.first_seen;
        let assembled_us = now;
        let had_nack = a.nacks > 0;
        let capture_us = self.clock.host_to_local(a.cap);
        let reasm_us = assembled_us.saturating_sub(first_pkt_us);
        self.stats.record_reasm(reasm_us);
        let one_way_us = if self.rtt_us > 0 {
            self.rtt_us / 2
        } else {
            self.stats.rtt_us.load(Relaxed) / 2
        };
        // Match host tx_queue_us if HB_F_TIMING already arrived; otherwise wait briefly for the
        // immediate per-frame heartbeat sent right after the last video fragment.
        let mut matched_tx_q = None;
        while let Some(&(hfid, tx_q)) = self.host_timings.front() {
            let cmp = hfid.wrapping_sub(id) as i32;
            if cmp < 0 {
                self.host_timings.pop_front();
            } else if cmp == 0 {
                self.host_timings.pop_front();
                matched_tx_q = Some(tx_q);
                break;
            } else {
                break;
            }
        }
        if let Some(tx_q) = matched_tx_q {
            self.stats.record_transfer(tx_q + one_way_us + reasm_us);
        } else if self.telemetry_enabled {
            self.pending_xfer.push_back((id, one_way_us, reasm_us, now));
            self.flush_pending_xfer(now);
        } else {
            self.stats.record_transfer(one_way_us + reasm_us);
        }
        if let Some(c) = capture_us {
            if !had_nack && first_pkt_us >= c {
                self.stats.record_cap_to_rx(first_pkt_us - c);
            }
            if now > c {
                self.stats.net_sum.fetch_add(now - c, Relaxed);
                self.stats.net_n.fetch_add(1, Relaxed);
            }
        }
        self.stats.record_frame_rx();
        self.last_delivered = id;
        self.fec_frames = self.fec_frames.saturating_add(1);
        let f = Frame {
            id,
            key: a.key,
            region: a.region,
            data,
            streamed,
            capture_us,
            first_pkt_us,
            assembled_us,
            had_nack,
        };
        if let Some(tx) = self.pyro_stream.as_ref() {
            let _ = tx.send(PyroStreamMsg::Frame(f));
            return;
        }
        if self.sink.is_none() {
            self.sink = self.sink_slot.take();
        }
        match &mut self.sink {
            Some(sink) => sink(f),
            None => {
                let _ = self.tx.send(f);
            }
        }
    }

    fn tick(&mut self, now: u64) {
        self.drain_fec_results(now);
        self.flush_pending_xfer(now);
        if self.train.as_ref().is_some_and(|t| now.saturating_sub(t.last_us) > PROBE_WAIT_US) {
            self.answer_train();
        }
        self.ask_for_audio(now);
        self.log_audio(now);
        // With telemetry, ping often: the host judges queueing by the smallest RTT of each
        // report, which a periodic Wi-Fi stall can't raise but a standing queue does.
        if now.saturating_sub(self.last_ping)
            >= if self.telemetry_enabled {
                50_000
            } else {
                200_000
            }
        {
            self.send_ping(now);
        }
        if !self.hello_sent {
            if !self.stats.video_ready.load(Relaxed) {
                return;
            }
            self.hello_sent = true;
            self.last_telemetry = now;
            self.send_hello(now);
        } else {
            let hello_every = if self.first_video_us == 0 {
                50_000
            } else {
                1_000_000
            };
            if now.saturating_sub(self.last_hello) >= hello_every {
                self.send_hello(now);
            }
        }
        if self.telemetry_enabled && now.saturating_sub(self.last_telemetry) >= 500_000 {
            let interval_ms =
                (now.saturating_sub(self.last_telemetry) / 1000).min(u16::MAX as u64) as u16;
            self.last_telemetry = now;
            self.send_telemetry(interval_ms);
        }

        match self.next {
            Some(next) => {
                // Frames we know exist (a newer one arrived / heartbeat) but saw nothing of.
                if self.max_seen >= next {
                    let end = self.max_seen.min(next.saturating_add(64));
                    for id in next..=end {
                        let alive = self.alive_now(now);
                        self.frames
                            .entry(id)
                            .or_insert_with(|| Asm::placeholder(now, alive));
                    }
                }
            }
            None => {
                // Recover both partial startup video and static-screen startup where heartbeat
                // reports max_seen > 0 while first_video_us is still 0.
                let stall = if self.keyframe_coming(now) {
                    false
                } else if self.first_video_us != 0 {
                    now.saturating_sub(self.first_video_us) > 200_000
                } else {
                    self.max_seen > 0 && now.saturating_sub(self.first_activity_us) > 50_000
                };
                if stall {
                    self.input.request_keyframe_throttled();
                    self.note_big_lost(now);
                }
            }
        }

        // NACK only fragments that are really lost. A big frame is paced over several ms, so
        // "not here yet" means lost only when (a) a later fragment of the same frame arrived at
        // least one tick ago (a hole), (b) the host said it has sent the whole frame or a later
        // frame has started (it sends frames in order), or (c) the frame stopped making
        // progress. NACKing packets still on the wire doubled the traffic of every large frame
        // and made the loss look like 50-80 %. Retries and stalls count link-alive time.
        let alive = self.alive_now(now);
        let rtt = self.rtt_us.max(1000);
        let far = self.far();
        // Far away every try counts: again as soon as the answer to the last one is overdue.
        let retry = if far {
            (rtt * 5 / 4 + 5_000).max(self.repair_us * 5 / 4).min(2 * rtt + 50_000)
        } else {
            (2 * rtt).max(4000).max(self.repair_us * 3 / 2).min(60_000)
        };
        let tail_stall = if far { 30_000 } else { (2 * rtt).max(3000) };
        let max_seen = self.max_seen;
        self.tick_nack_ids.clear();
        self.tick_nack_indices.clear();
        let latest_key = self
            .frames
            .iter()
            .rev()
            .find(|(_, a)| a.key)
            .map(|(id, _)| *id);
        let mut big_lost = false;
        for (id, a) in self.frames.iter_mut() {
            if a.complete() {
                continue;
            }
            // For intra-only PyroWave keyframes, don't waste bandwidth NACKing a frame already
            // superseded by 2+ newer keyframes.
            if self.pyrowave
                && a.key
                && latest_key.is_some_and(|lk| lk.saturating_sub(*id) >= 2)
            {
                continue;
            }
            // The host said it has sent all of this frame / a newer frame has started.
            let sent = *id <= self.sent_through;
            let newer = *id < max_seen;
            // Either way all its fragments went out, so one still missing that was never NACKed
            // is lost (one NACKed has its own retry timer). Not in a frame NACKed whole: its
            // resent fragments are still arriving behind newer frames, none marked as NACKed.
            let all_out = (sent || newer) && !a.whole_frame_missed;
            if a.count == 0 {
                // Known to exist (a later frame or the heartbeat said so) but nothing arrived.
                if (sent || newer && now.saturating_sub(a.first_seen) >= 3000)
                    && (a.last_nack == 0 || alive.saturating_sub(a.last_nack) >= retry)
                {
                    a.whole_frame_missed = true;
                    a.last_nack = alive;
                    a.nacks = a.nacks.saturating_add(1);
                    let start = self.tick_nack_indices.len();
                    self.tick_nack_ids.push((*id, start, 0));
                }
                continue;
            }
            // Scalable high-frequency drop on receiver: if a full PyroWave ALF frame already meets
            // `allow_partial` criteria and all its packets were sent, skip NACKing lost high-freq
            // tail packets and let the partial-decode fast path deliver immediately.
            if all_out && a.alf_partial_ready() {
                continue;
            }
            let stalled = alive.saturating_sub(a.last_rx_alive.max(a.first_alive)) >= tail_stall;
            if all_out && a.all_out_since_alive == 0 {
                a.all_out_since_alive = alive.max(1);
            }
            let fec_grace_done = !a.has_fec
                || stalled
                || (all_out
                    && a.all_out_since_alive != 0
                    && alive.saturating_sub(a.all_out_since_alive) >= FEC_ALL_OUT_GRACE_US);
            let limit = if all_out || stalled {
                a.count
            } else if self.fec_seen_us != 0 && now.saturating_sub(self.fec_seen_us) < 1_000_000 {
                // Far-link repair packets are still to come.
                0
            } else {
                a.prev_hi
            };
            a.prev_hi = a.hi;
            self.nack_scratch.clear();
            let mut newly = 0u32;
            // 1. Deficit-aware NACK for already-known unrecovered FEC groups.
            if !a.fec_groups.is_empty() {
                for gidx in 0..a.fec_groups.len() {
                    if a.fec_groups[gidx].recovered {
                        continue;
                    }
                    let group_end = a.fec_groups[gidx].last_global_idx() + 1;
                    let sb_expired = !a.fec_groups[gidx].pyro_alf
                        && group_end < a.count as usize
                        && (a.hi as usize) >= group_end + K_PACKET_THRESHOLD as usize;
                    let parities_final = fec_grace_done || sb_expired;
                    a.collect_fec_group_nacks(
                        gidx,
                        limit as usize,
                        parities_final,
                        alive,
                        Some(retry),
                        &mut self.fec_missing_scratch,
                        &mut self.nack_scratch,
                        &mut newly,
                    );
                }
            }
            // 2. Remaining missing packets not covered by any known FEC group.
            let scan_start = (a.contig as usize).min(limit as usize);
            for i in scan_start..limit as usize {
                if self.nack_scratch.len() >= 600 {
                    break;
                }
                if a.have[i] {
                    continue;
                }
                if a.fec_owner[i] != u16::MAX {
                    continue;
                }
                if !fec_grace_done && a.protected_by_pending_fec(i) {
                    continue;
                }
                let t = a.nacked_at[i];
                let tries = a.nack_tries[i];
                // Fixed retry interval: backing off or capping tries was tested on a saturated
                // link and only made keyframes take longer (or never) to complete.
                if tries == NACK_TRIES || (t != 0 && alive.saturating_sub(t) < retry) {
                    continue;
                }
                a.nacked_at[i] = alive;
                a.nack_tries[i] = tries.saturating_add(1);
                if !a.counted_missing[i] {
                    a.counted_missing[i] = true;
                    newly += 1;
                }
                self.nack_scratch.push(i as u16);
            }
            if self.nack_scratch.len() > 1 {
                self.nack_scratch.sort_unstable();
            }
            self.stats.add_pkts_missing_orig(newly, a.big());
            if !self.nack_scratch.is_empty() {
                big_lost |= self.nack_scratch[0] + 1 < a.count;
                a.last_nack = alive;
                a.nacks = a.nacks.saturating_add(1);
                let start = self.tick_nack_indices.len();
                let len = self.nack_scratch.len();
                self.tick_nack_indices.extend_from_slice(&self.nack_scratch);
                self.tick_nack_ids.push((*id, start, len));
            }
        }
        if !self.tick_nack_ids.is_empty() && big_lost {
            self.note_big_lost(now);
        }
        self.check_packet_size(now);
        for idx in 0..self.tick_nack_ids.len() {
            let (id, start, len) = self.tick_nack_ids[idx];
            Self::send_nack_with_buf(
                &self.out,
                self.token,
                &self.stats,
                &mut self.nack_pkt_buf,
                id,
                &self.tick_nack_indices[start..start + len],
                far,
            );
        }

        // PyroWave ALF partial-decode fast path (`allow_partial`): if a full keyframe has its
        // SequenceHeader, all Level 4 critical blocks, and > 90% of blocks after the host finished
        // sending it (plus a brief grace window for quick LAN repairs), deliver it directly instead
        // of stalling 12-60 ms for 1-2 lost high-frequency packets.
        if let Some(next) = self.next {
            let can_partial = self.frames.get(&next).is_some_and(|a| {
                if a.complete() || !a.alf_partial_ready() {
                    return false;
                }
                let sent = next <= self.sent_through;
                let newer = next < max_seen;
                if !(sent || newer) {
                    return false;
                }
                let grace = if newer {
                    1_200u64
                } else {
                    (rtt + 1_000).clamp(1_200, ALIVE_GAP_US)
                };
                alive.saturating_sub(a.last_rx_alive.max(a.first_alive)) >= grace
            });
            if can_partial {
                if let Some(a) = self.remove_frame(next) {
                    self.next = Some(next.wrapping_add(1));
                    self.waiting_key = false;
                    self.deliver(next, a, now);
                    self.try_deliver(now);
                }
            }
        } else {
            // Startup keyframe partial fast path when `self.next` is still None.
            let partial_start = self
                .frames
                .iter()
                .rev()
                .find(|(id, a)| {
                    if a.complete() || !a.alf_partial_ready() {
                        return false;
                    }
                    let all_out = **id <= self.sent_through || **id < max_seen;
                    all_out
                        && alive.saturating_sub(a.last_rx_alive.max(a.first_alive))
                            >= (rtt + 1_000).clamp(1_200, ALIVE_GAP_US)
                })
                .map(|(id, _)| *id);
            if let Some(kid) = partial_start {
                self.drop_before(kid, false);
                if let Some(a) = self.remove_frame(kid) {
                    self.next = Some(kid.wrapping_add(1));
                    self.waiting_key = false;
                    self.deliver(kid, a, now);
                    self.try_deliver(now);
                }
            }
        }

        // Give up on the head-of-line frame only when it stops making progress (20-35 ms for
        // P-frames, 40-60 ms for keyframes / large frames since the last fragment arrived), so
        // a big frame that is still streaming in at a paced rate is never thrown away.
        if let Some(next) = self.next {
            let has_newer_key = self.frames.iter().any(|(id, a)| *id > next && a.key);
            if let Some(a) = self.frames.get(&next) {
                let (base, stall_timeout, max_age) = if self.pyrowave && has_newer_key {
                    // Intra-only PyroWave with a newer keyframe already arriving: give up quickly
                    // instead of stalling 40-60 ms for a superseded frame.
                    let base = (2 * rtt + 8_000).clamp(12_000, 25_000);
                    (base, base.max(retry + rtt), 60_000u64)
                } else {
                    let est_bytes =
                        (a.count as usize).saturating_mul(a.chunk_size.max(self.last_chunk_size));
                    let is_key_or_large = a.key || est_bytes > 80 * MAX_PAYLOAD;
                    let base = if is_key_or_large {
                        (4 * rtt + 30_000).clamp(40_000, 60_000)
                    } else {
                        (3 * rtt + 15_000).clamp(20_000, 35_000)
                    };
                    (base, base.max(2 * retry + rtt), 400_000u64)
                };
                let _ = base;
                let too_long = if far {
                    (3 * rtt + 200_000).max(max_age)
                } else {
                    max_age
                };
                let stalled =
                    alive.saturating_sub(a.last_rx_alive.max(a.first_alive)) > stall_timeout;
                let too_old = now.saturating_sub(a.first_seen) > too_long;
                if !a.complete() && (stalled || too_old) {
                    if let Some(mut dropped) = self.remove_frame(next) {
                        if !self.pyrowave || !has_newer_key {
                            dropped.count_remaining_missing(&self.stats);
                        }
                        if !dropped.data.is_empty() {
                            self.stats.recycle_frame_buf(dropped.data);
                        }
                    }
                    self.next = Some(next.wrapping_add(1));
                    self.stats.record_drop_net(1);
                    if (!self.pyrowave || !has_newer_key) && !self.keyframe_coming(now) {
                        self.waiting_key = true;
                        self.input.request_keyframe_throttled();
                    }
                    self.try_deliver(now);
                }
            }
        }
        if self.waiting_key && !self.keyframe_coming(now) {
            self.input.request_keyframe_throttled();
        }
        while self.frames.len() > MAX_PENDING_FRAMES {
            self.evict_oldest_frame();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: u32 = 7;

    /// A receiver whose host is a socket of the test's: its NACKs arrive there.
    fn receiver() -> (UdpRx, UdpSocket, Receiver<Frame>) {
        let (rx, host, frames, _, _) = receiver_with_control();
        (rx, host, frames)
    }

    /// Also what it sends over TCP, and its events.
    #[allow(clippy::type_complexity)]
    fn receiver_with_control() -> (UdpRx, UdpSocket, Receiver<Frame>, Receiver<Vec<u8>>, Receiver<Event>) {
        let host = UdpSocket::bind("127.0.0.1:0").unwrap();
        // Loopback packets arrive through the kernel's input thread, not during `send_to`.
        host.set_read_timeout(Some(Duration::from_millis(20)))
            .unwrap();
        let stats = Arc::new(Stats::default());
        stats.video_ready.store(true, Relaxed);
        let ((tcp, control), (ev_tx, events)) = (channel(), channel());
        let to_host = || packets_to(UdpSocket::bind("127.0.0.1:0").unwrap(), host.local_addr().unwrap());
        let input = InputSender::new(tcp, Arc::default(), to_host(), TOKEN, stats, KeyMap::DIRECT, true);
        let ip = host.local_addr().unwrap().ip();
        let (rx, frames) = UdpRx::new(to_host(), ip, TOKEN, false, input, Arc::default(), Arc::default(), ev_tx);
        (rx, host, frames, control, events)
    }

    fn video(fid: u32, idx: u16, count: u16, key: bool) -> Vec<u8> {
        let mut w = Writer::with_capacity(24 + 100);
        w.udp_header(U_VIDEO, key as u8, TOKEN)
            .u32(fid)
            .u16(idx)
            .u16(count)
            .u64(0);
        w.0.extend_from_slice(&[0x55; 100]);
        w.0
    }

    /// Fragment `idx` of `data` cut into `unit`-byte fragments.
    fn fragment(fid: u32, idx: usize, data: &[u8], unit: usize) -> Vec<u8> {
        let mut w = Writer::with_capacity(24 + unit);
        let flags = VIDEO_F_KEY | if unit == SMALL_PAYLOAD { VIDEO_F_SMALL } else { 0 };
        w.udp_header(U_VIDEO, flags, TOKEN).u32(fid).u16(idx as u16).u16(data.len().div_ceil(unit) as u16).u64(0);
        w.0.extend_from_slice(&data[idx * unit..((idx + 1) * unit).min(data.len())]);
        w.0
    }

    /// The path drops what doesn't fit a 1280-byte MTU, for `ms`: keyframes of `data` come, only
    /// their last fragment gets through, and a heartbeat follows each. One every 16 ms by a clock
    /// of its own, from `start` at frame 0: a busy computer's sleeps took too long to count on.
    fn black_hole(rx: &mut UdpRx, data: &[u8], start: u64, first: u32, ms: u64) -> u32 {
        rx.mtu = 1280;
        let end = first + (ms / 16) as u32;
        for fid in first..end {
            for i in 0..data.len().div_ceil(MAX_PAYLOAD) {
                recv(rx, &fragment(fid, i, data, MAX_PAYLOAD));
            }
            recv(rx, &heartbeat(fid));
            rx.tick(start + fid as u64 * 16_000);
        }
        end
    }

    fn asked_for_small(control: &Receiver<Vec<u8>>) -> bool {
        control.try_iter().any(|m| m[4..] == [T_SMALL_PACKETS, 1])
    }

    #[test]
    fn small_mtu_path_gets_small_packets() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i * 7) as u8).collect();
        let (mut rx, _host, frames, control, events) = receiver_with_control();
        let start = now_us();
        let fid = black_hole(&mut rx, &data, start, 1, 600);
        assert!(!asked_for_small(&control), "too early");
        let fid = black_hole(&mut rx, &data, start, fid, 400);
        assert!(asked_for_small(&control));
        assert!(frames.try_recv().is_err());
        // The host does as asked: the whole picture arrives, byte for byte (last fragment first).
        for i in (0..data.len().div_ceil(SMALL_PAYLOAD)).rev() {
            recv(&mut rx, &fragment(fid, i, &data, SMALL_PAYLOAD));
        }
        assert_eq!(frames.try_recv().expect("a frame").data, data);
        rx.small_asked_us = 1; // long ago
        rx.tick(now_us());
        assert!(events.try_recv().is_err(), "nothing to tell");
    }

    #[test]
    fn old_host_without_small_packets_is_reported_once() {
        let data = vec![9u8; 5000];
        let (mut rx, _host, _frames, control, events) = receiver_with_control();
        black_hole(&mut rx, &data, now_us(), 1, 1000);
        assert!(asked_for_small(&control));
        rx.small_asked_us = 1; // three seconds ago and more
        rx.big_lost_us = 1;
        std::thread::sleep(Duration::from_millis(5));
        let late = now_us() + SMALL_ANSWER_US;
        rx.check_packet_size(late);
        rx.check_packet_size(late);
        assert!(matches!(events.try_recv(), Ok(Event::Notice(t)) if t.contains("更新")));
        assert!(events.try_recv().is_err());
    }

    #[test]
    fn ordinary_loss_keeps_full_size_packets() {
        let data = vec![3u8; 5000];
        let (mut rx, _host, _frames, control, _events) = receiver_with_control();
        // Every frame loses its second fragment for good, the others arrive.
        let until = now_us() + 1_100_000;
        let mut fid = 1;
        while now_us() < until {
            for i in [0, 2, 3] {
                recv(&mut rx, &fragment(fid, i, &data, MAX_PAYLOAD));
            }
            recv(&mut rx, &heartbeat(fid));
            rx.tick(now_us());
            fid += 1;
            std::thread::sleep(Duration::from_millis(16));
        }
        assert!(!asked_for_small(&control));
    }

    fn heartbeat(fid: u32) -> Vec<u8> {
        let mut w = Writer::with_capacity(12);
        w.udp_header(U_HEARTBEAT, 0, TOKEN).u32(fid);
        w.0
    }

    /// As `run` does: a packet, then a tick if one is due now.
    fn recv(rx: &mut UdpRx, p: &[u8]) {
        rx.handle(p);
        if std::mem::take(&mut rx.tick_now) {
            rx.tick(now_us());
        }
    }

    /// The NACKs the host got (waits 20 ms for more): (frame, fragments; empty = the whole frame).
    fn nacks(host: &UdpSocket) -> Vec<(u32, Vec<u16>)> {
        let mut out = Vec::new();
        let mut buf = [0u8; 2048];
        while let Ok(n) = host.recv(&mut buf) {
            let mut r = Reader::new(&buf[..n]);
            let (_, Some(ty), _, _) = (r.u16(), r.u8(), r.u8(), r.u32()) else {
                continue;
            };
            if ty == U_NACK {
                let (fid, count) = (r.u32().unwrap(), r.u16().unwrap());
                out.push((fid, (0..count).map(|_| r.u16().unwrap()).collect()));
            }
        }
        out
    }

    /// Keyframe 1 delivered; the session is streaming.
    fn streaming() -> (UdpRx, UdpSocket, Receiver<Frame>) {
        let (mut rx, host, frames) = receiver();
        recv(&mut rx, &video(1, 0, 1, true));
        rx.tick(now_us());
        assert_eq!(frames.try_recv().unwrap().id, 1);
        nacks(&host);
        (rx, host, frames)
    }

    #[test]
    fn frame_end_heartbeat_nacks_a_lost_last_fragment_at_once() {
        let (mut rx, host, _frames) = streaming();
        recv(&mut rx, &video(2, 0, 3, false));
        recv(&mut rx, &video(2, 1, 3, false));
        rx.tick(now_us());
        assert_eq!(nacks(&host), vec![], "fragment 2 may still be on the wire");
        recv(&mut rx, &heartbeat(2));
        assert_eq!(nacks(&host), vec![(2, vec![2])]);
    }

    /// Frame `fid` of `data` as a host sends it to a viewer far away: fragments, repair packets.
    fn with_repair(fid: u32, data: &[u8], rows: usize) -> Vec<Vec<u8>> {
        let count = data.len().div_ceil(MAX_PAYLOAD);
        let mut out: Vec<_> = (0..count).map(|i| fragment(fid, i, data, MAX_PAYLOAD)).collect();
        for (i, p) in crate::fec::repair(data, MAX_PAYLOAD, rows).iter().enumerate() {
            let mut w = Writer::with_capacity(32 + p.len());
            w.udp_header(U_FEC, VIDEO_F_KEY, TOKEN).u32(fid).u16(i as u16).u16(count as u16).u64(0);
            w.u8(crate::fec::blocks(count) as u8).u8(rows as u8).u32(data.len() as u32).bytes(p);
            out.push(w.0);
        }
        out
    }

    #[test]
    fn repair_packets_replace_lost_fragments_without_asking() {
        let data: Vec<u8> = (0..10 * MAX_PAYLOAD - 321).map(|i| (i * 7 + i / 251) as u8).collect();
        // The first, one in the middle, the short last one; and all of them at once.
        for lost in [vec![0], vec![4], vec![9], vec![0, 4, 9]] {
            let (mut rx, host, frames) = streaming();
            rx.note_rtt(50_000, now_us());
            for (i, p) in with_repair(2, &data, 3).iter().enumerate() {
                if !lost.contains(&i) {
                    recv(&mut rx, p);
                }
            }
            assert_eq!(frames.try_recv().expect("complete").data, data, "{lost:?}");
            assert_eq!(nacks(&host), vec![], "{lost:?}");
            assert_eq!(rx.stats.repaired.load(Relaxed), lost.len() as u64);
        }
        // One more than can be repaired: only what is missing is asked for, after the last packet.
        let (mut rx, host, frames) = streaming();
        rx.note_rtt(50_000, now_us());
        for p in &with_repair(2, &data, 1)[2..] {
            recv(&mut rx, p);
        }
        recv(&mut rx, &heartbeat(2));
        assert!(frames.try_recv().is_err());
        // (Twice, as always where the host sends repair packets.)
        assert_eq!(nacks(&host), vec![(2, vec![0, 1]); 2]);
        recv(&mut rx, &fragment(2, 1, &data, MAX_PAYLOAD));
        assert_eq!(frames.try_recv().expect("one more is enough").data, data);
    }

    #[test]
    fn far_as_long_as_the_host_sends_repair_packets() {
        // (Over the internet, though the round trip is as short as on a LAN.)
        let (mut rx, _host, frames) = streaming();
        rx.note_rtt(4_000, now_us());
        assert!(!rx.far());
        with_repair(2, &[1; 3_000], 1).iter().for_each(|p| recv(&mut rx, p));
        assert!(frames.try_recv().is_ok() && rx.far());
        // The way leads through the LAN after all.
        for fid in 3..40 {
            recv(&mut rx, &video(fid, 0, 1, false));
        }
        assert!(!rx.far());
    }

    #[test]
    fn a_lost_sound_packet_comes_out_of_the_others() {
        let (mut rx, _host, _frames) = streaming();
        let heard = Arc::new(std::sync::Mutex::new(Vec::new()));
        let out = heard.clone();
        rx.audio_out = Some(Box::new(move |b: &[u8]| out.lock().unwrap().push(b.to_vec())));
        // (Of different lengths, as they can be, and once the third is Opus.)
        for opus in [0, AUDIO_OPUS] {
            heard.lock().unwrap().clear();
            rx.sound.clear();
            let packets = sound_group(opus);
            let mut sum = vec![0u8; packets.iter().map(|p| p.len()).max().unwrap()];
            for p in &packets {
                sum.iter_mut().zip(p).for_each(|(s, b)| *s ^= b);
            }
            for p in packets.iter().enumerate().filter(|(i, _)| *i != 2).map(|(_, p)| p) {
                let mut w = Writer::with_capacity(8 + p.len());
                w.udp_header(U_AUDIO, 0, TOKEN).bytes(p);
                recv(&mut rx, &w.0);
            }
            let mut w = Writer::with_capacity(16 + sum.len());
            w.udp_header(U_AUDIO_FEC, 0, TOKEN).u32(1).u8(4).bytes(&sum);
            recv(&mut rx, &w.0);
            assert_eq!(heard.lock().unwrap().last(), Some(&packets[2]));
            // Again, with nothing missing: nothing.
            recv(&mut rx, &w.0);
            assert_eq!(heard.lock().unwrap().len(), 4);
        }
    }

    /// Four sound packets; `opus`: AUDIO_OPUS for the third.
    fn sound_group(opus: u8) -> Vec<Vec<u8>> {
        (1..=4u32)
            .map(|seq| {
                let frames = 200 + seq as u16 * 3;
                let mut w = Writer::with_capacity(64);
                w.u32(seq).u64(seq as u64 * 5_000).u32(48_000);
                if seq == 3 && opus != 0 {
                    w.u8(2 | opus).u16(240).u16(100).bytes(&[seq as u8; 100]);
                    return w.0;
                }
                w.u8(2).u16(frames);
                w.0.extend((0..frames as usize * 4).map(|i| (i as u32 * seq) as u8));
                w.0
            })
            .collect()
    }

    #[test]
    fn frame_end_heartbeat_nacks_a_frame_lost_whole() {
        let (mut rx, host, _frames) = streaming();
        recv(&mut rx, &heartbeat(2));
        assert_eq!(nacks(&host), vec![(2, vec![])]);
    }

    #[test]
    fn frame_end_heartbeat_also_covers_a_frame_already_being_repaired() {
        let (mut rx, host, _frames) = streaming();
        for i in [0, 2] {
            recv(&mut rx, &video(2, i, 6, false));
        }
        rx.tick(now_us());
        recv(&mut rx, &video(2, 3, 6, false));
        rx.tick(now_us());
        assert_eq!(
            nacks(&host),
            vec![(2, vec![1])],
            "a hole below what arrived a tick ago"
        );
        recv(&mut rx, &video(2, 4, 6, false));
        recv(&mut rx, &heartbeat(2));
        // Fragment 1 waits for its retry timer; the lost last one goes out now.
        assert_eq!(nacks(&host), vec![(2, vec![5])]);
    }

    #[test]
    fn frame_resent_whole_is_not_nacked_again_while_it_arrives() {
        let (mut rx, host, _frames) = streaming();
        recv(&mut rx, &heartbeat(2));
        assert_eq!(nacks(&host), vec![(2, vec![])]);
        // Its resent fragments come in one by one, behind newer frames.
        recv(&mut rx, &video(2, 0, 3, false));
        recv(&mut rx, &heartbeat(3));
        rx.tick(now_us());
        assert!(nacks(&host).iter().all(|(id, _)| *id != 2));
    }

    #[test]
    fn frame_sink_takes_frames_in_place_of_the_channel() {
        let (mut rx, _host, frames) = receiver();
        let got = Arc::new(Mutex::new(Vec::new()));
        let g = got.clone();
        rx.sink_slot
            .set(Box::new(move |f: Frame| g.lock().unwrap().push(f.id)));
        recv(&mut rx, &video(1, 0, 1, true));
        rx.tick(now_us());
        recv(&mut rx, &video(2, 0, 2, false));
        recv(&mut rx, &video(2, 1, 2, false));
        assert_eq!(*got.lock().unwrap(), vec![1, 2]);
        assert!(frames.try_recv().is_err());
    }

    #[test]
    fn pointer_shapes() {
        let mut w = Writer::default();
        w.u32(7).u16(1).u16(0).u16(2).u16(1).bytes(&[9; 8]);
        let shape = |b: &[u8]| match parse_event(T_CURSOR_SHAPE, b) {
            Some(Event::CursorShape { id: 7, hot_x: 1, hot_y: 0, w: 2, h: 1, bgra, display_w }) if bgra == [9; 8] => Some(display_w),
            _ => None,
        };
        assert_eq!(shape(&w.0), Some(0));
        w.u32(7680);
        assert_eq!(shape(&w.0), Some(7680));
    }

    #[test]
    fn input_blocked_event() {
        // The host's T_INPUT_BLOCKED body: u8 1 + exe name, or u8 0.
        let mut body = vec![1u8];
        body.extend_from_slice("任务管理器.exe".as_bytes());
        match parse_event(T_INPUT_BLOCKED, &body) {
            Some(Event::InputBlocked(Some(app))) => assert_eq!(app, "任务管理器.exe"),
            _ => panic!("expected InputBlocked(Some)"),
        }
        assert!(matches!(
            parse_event(T_INPUT_BLOCKED, &[0]),
            Some(Event::InputBlocked(None))
        ));
        assert!(parse_event(T_INPUT_BLOCKED, &[]).is_none());
        assert!(crate::session::input_blocked_notice("Taskmgr.exe").contains("「Taskmgr.exe」"));
    }

    #[test]
    fn host_error_event() {
        let mut body = vec![HOST_ERROR_RETRY];
        body.extend_from_slice("对方电脑的显卡驱动重置了".as_bytes());
        match parse_event(T_HOST_ERROR, &body) {
            Some(Event::HostError { retry: true, text }) => {
                assert_eq!(text, "对方电脑的显卡驱动重置了")
            }
            _ => panic!("expected HostError"),
        }
        assert!(matches!(
            parse_event(T_HOST_ERROR, b"\0x"),
            Some(Event::HostError { retry: false, .. })
        ));
        // Nothing to show: ignored.
        assert!(parse_event(T_HOST_ERROR, &[1]).is_none());
        assert!(parse_event(T_HOST_ERROR, &[]).is_none());
    }

    #[test]
    fn chroma_event() {
        assert!(matches!(
            parse_event(T_CHROMA, &[0]),
            Some(Event::Chroma(false))
        ));
        assert!(matches!(
            parse_event(T_CHROMA, &[1]),
            Some(Event::Chroma(true))
        ));
        assert!(parse_event(T_CHROMA, &[]).is_none());
    }

    #[test]
    fn clipboard_files_event_round_trip() {
        let clip = crate::files::ClipFiles {
            id: 9,
            tops: vec![("报告.pdf".into(), false), ("目录".into(), true)],
            files: Some(3),
            total: Some(5u64 << 30),
            image: false,
        };
        let encoded = clip.encode();
        match parse_event(T_CLIPBOARD, &encoded) {
            Some(Event::ClipboardFiles(c)) => assert_eq!(c, clip),
            other => panic!("unexpected event: {}", other.is_some()),
        }
        let shelf = crate::files::Shelf::default();
        let png = b"\x89PNG\r\n\x1a\nnot really";
        let image = shelf.offer_image(png).expect("offered");
        assert!(image.image && image.total == Some(png.len() as u64));
        assert_eq!(image.encode()[0], CLIP_IMAGE);
        match parse_event(T_CLIPBOARD, &image.encode()) {
            Some(Event::ClipboardFiles(c)) => assert_eq!(c, image),
            other => panic!("unexpected event: {}", other.is_some()),
        }
        shelf.clear();
        let empty = crate::files::ClipFiles::empty();
        match parse_event(T_CLIPBOARD, &empty.encode()) {
            Some(Event::ClipboardFiles(c)) => assert!(c.tops.is_empty() && c.id == 0),
            _ => panic!("expected empty ClipboardFiles"),
        }
        // F_FILE_CLIP_BIDIR and F_CHROMA_444 are distinct Hello flag bits.
        let all = [
            F_CURSOR_IN_VIDEO,
            F_AUDIO,
            F_CLIPBOARD,
            F_TELEMETRY,
            F_FILE_CLIP,
            F_FILE_BROWSE,
            F_FILE_CLIP_BIDIR,
            F_CHROMA_444,
        ];
        let mut combined = 0u8;
        for f in all {
            assert_eq!(combined & f, 0);
            combined |= f;
        }
    }

    pub(super) fn test_params() -> Params {
        Params {
            width: 2560,
            height: 1440,
            fps: 120,
            bitrate_kbps: 58_000,
            hevc: false,
            prefer_hevc: false,
            pyrowave: false,
            pyrowave_gpu: false,
            chroma_444: false,
            cursor_in_video: false,
            audio: true,
            clipboard: true,
            display_id: 0,
            password: "secret".into(),
            keys: KeyMap::default(),
            viewport: None,
            screen: None,
            regions: false,
            sharp_pointer: false,
            resume_privacy: false,
            second_screen: None,
        }
    }

    #[test]
    fn hello_trailers() {
        let mut p = test_params();
        // Always there: what the viewer takes of the stream (CAP_FEC and CAP_OPUS at least), and so all before it.
        const FEC: u16 = 1 << 15;
        const OPUS: u16 = 1;
        let base = hello(&p).len() - 14;
        let tail = |p: &Params| {
            let h = hello(p);
            h[base..]
                .chunks(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect::<Vec<u16>>()
        };
        assert_eq!(tail(&p), [0, 0, 0, 0, 0, FEC, OPUS]);
        p.viewport = Some((1280, 720));
        assert_eq!(tail(&p), [1280, 720, 0, 0, 0, FEC, OPUS]);
        // The screen comes after the viewport; without a window, a 0×0 viewport keeps its place.
        p.screen = Some((3840, 2160, 150));
        assert_eq!(tail(&p), [1280, 720, 3840, 2160, 150, FEC, OPUS]);
        p.viewport = None;
        assert_eq!(tail(&p), [0, 0, 3840, 2160, 150, FEC, OPUS]);
        p.screen = Some((0, 0, 100));
        assert_eq!(tail(&p), [0, 0, 0, 0, 0, FEC, OPUS]);
        p.screen = None;
        p.sharp_pointer = true;
        assert_eq!(tail(&p), [0, 0, 0, 0, 0, 1 << 14 | FEC, OPUS]);
        p.sharp_pointer = false;
        p.regions = true;
        assert_eq!(tail(&p), [0, 0, 0, 0, 0, 8 | 16 | 32 | FEC, OPUS]);
        p.chroma_444 = true;
        assert_eq!(tail(&p), [0, 0, 0, 0, 0, 8 | 16 | 32 | 512 | FEC, OPUS]);
        // HEVC because the viewer is set to it, or automatically.
        p.hevc = true;
        assert_eq!(tail(&p), [0, 0, 0, 0, 0, 8 | 16 | 32 | 512 | FEC, OPUS]);
        p.prefer_hevc = true;
        assert_eq!(tail(&p), [0, 0, 0, 0, 0, 8 | 16 | 32 | 512 | 1024 | FEC, OPUS]);
        // Back for its privacy screen, whatever it takes of the stream.
        p.resume_privacy = true;
        assert_eq!(tail(&p), [0, 0, 0, 0, 0, 8 | 16 | 32 | 512 | 1024 | 2048 | FEC, OPUS]);
        p.regions = false;
        assert_eq!(tail(&p), [0, 0, 0, 0, 0, 2048 | FEC, OPUS]);
        // A second screen says so after all of them, whichever there are.
        p.resume_privacy = false;
        p.second_screen = Some(ScreenDevice { name: "iPad".into(), id: "ab".into() });
        assert_eq!(hello(&p)[base..base + 14], [&[0u8; 10][..], &FEC.to_le_bytes(), &OPUS.to_le_bytes()].concat());
        assert_eq!(hello(&p)[base + 14..], [&[1, 4], &b"iPad"[..], &[2], b"ab"].concat());
        p.screen = Some((2360, 1640, 200));
        let h = hello(&p);
        assert_eq!(h[base + 4..base + 10], [2360u16.to_le_bytes(), 1640u16.to_le_bytes(), 200u16.to_le_bytes()].concat());
        assert_eq!(h[base + 14..], [&[1, 4], &b"iPad"[..], &[2], b"ab"].concat());
        p.regions = true;
        assert_eq!(hello(&p)[base + 14..], [&[1, 4], &b"iPad"[..], &[2], b"ab"].concat());
    }

    #[test]
    fn hello_codec() {
        // After version, width, height, fps and kbps.
        let codec = |hevc, prefer_hevc| hello(&Params { hevc, prefer_hevc, ..test_params() })[12];
        assert_eq!([codec(false, false), codec(true, false), codec(true, true), codec(false, true)], [0, 1, 1, 2]);
    }

    fn hello_ack_payload() -> Vec<u8> {
        let mut w = Writer::default();
        w.u8(0) // status ok
            .u32(42) // token
            .u16(47801) // udp_port
            .u16(2228) // width
            .u16(1440) // height
            .u16(120) // fps
            .u32(58_000) // bitrate_kbps
            .u8(0) // H.264
            .u8(F_AUDIO | F_CLIPBOARD | F_TELEMETRY) // granted
            .u32(1); // display_id
        write_displays(
            &mut w,
            &[DisplayInfo {
                id: 1,
                width: 3456,
                height: 2234,
                main: true,
                name: "Built-in".into(),
            }],
        );
        w.str8("MacBook Pro").u8(OS_MAC);
        w.0
    }

    /// The connection an old host answers: the first one began with a message it doesn't know, so it
    /// closed that.
    fn old_host_accept(l: &std::net::TcpListener) -> (TcpStream, Vec<u8>) {
        let (mut s, _) = l.accept().unwrap();
        assert_eq!(read_msg(&mut s).unwrap().0, T_SECURE);
        drop(s);
        let (mut s, _) = l.accept().unwrap();
        let (ty, hello) = read_msg(&mut s).unwrap();
        assert_eq!(ty, T_HELLO);
        (s, hello)
    }

    #[test]
    fn connect_tolerates_early_cursor_shape_before_hello_ack() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            let (mut s, hello) = old_host_accept(&listener);
            // It needs the password in the Hello.
            assert!(hello.windows(6).any(|w| w == test_params().password.as_bytes()));
            // Simulate an older Mac host sending CursorShape (0x07) ahead of HelloAck (0x02).
            let mut cur = Writer::default();
            cur.u32(0x12345678)
                .u16(1)
                .u16(2)
                .u16(2)
                .u16(2)
                .bytes(&[0u8; 16]);
            write_msg(&mut s, T_CURSOR_SHAPE, &cur.0).unwrap();
            write_msg(&mut s, T_HELLO_ACK, &hello_ack_payload()).unwrap();
            // Keep socket alive until client drops it.
            let _ = read_msg(&mut s);
        });

        let client = connect("127.0.0.1", port, &test_params()).expect("connect should succeed");
        assert_eq!(client.info.host_name, "MacBook Pro");
        assert!(!client.info.encrypted);
        assert_eq!(client.info.width, 2228);
        assert_eq!(client.info.height, 1440);
        // Asked for nothing it didn't grant: the viewer keeps drawing the pointer itself.
        assert!(client.info.audio && client.info.telemetry && !client.info.cursor_in_video);
        match client.events.recv_timeout(Duration::from_secs(2)).unwrap() {
            Event::CursorShape { id, hot_x, hot_y, w, h, bgra, .. } => {
                assert_eq!((id, hot_x, hot_y, w, h, bgra.len()), (0x12345678, 1, 2, 2, 2, 16));
            }
            _ => panic!("expected early CursorShape event to be preserved"),
        }
        drop(client);
        srv.join().unwrap();
    }

    #[test]
    fn connect_rejects_unexpected_reply_type() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = old_host_accept(&listener);
            write_msg(&mut s, 0x55, &[1, 2, 3]).unwrap();
        });

        let err = connect("127.0.0.1", port, &test_params())
            .err()
            .expect("should fail");
        assert!(
            err.to_string().contains("无法识别（类型 0x55）"),
            "got: {err}"
        );
        srv.join().unwrap();
    }

    #[test]
    fn connect_reports_a_host_that_closes_without_answering() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            old_host_accept(&listener);
        });
        let err = connect("127.0.0.1", port, &test_params())
            .err()
            .expect("should fail");
        assert_eq!(err.to_string(), HELLO_ACK_CLOSED);
        srv.join().unwrap();
    }

    #[test]
    fn pyrowave_jump_to_newer_frame_does_not_inflate_missing_stats() {
        let (mut rx, _host, frames) = streaming();
        rx.pyrowave = true;
        // Frame 2 arrives partially (1 of 100 fragments); frame 3 arrives complete (intra keyframe).
        recv(&mut rx, &video(2, 0, 100, true));
        recv(&mut rx, &video(3, 0, 1, true));
        assert_eq!(frames.try_recv().unwrap().id, 3);
        // The 99 unseen fragments of superseded frame 2 must not be counted as lost packets
        // that would falsely trigger congestion backoff in RateControl.
        assert_eq!(rx.stats.telem_pkts_missing_orig.load(Relaxed), 0);
        assert!(!rx.waiting_key);
    }

    fn heartbeat_timing(
        fid: u32,
        encode_us: u32,
        tx_queue_us: u32,
        tx_pace_us: u32,
        cap_wait_us: u32,
    ) -> Vec<u8> {
        let mut w = Writer::default();
        w.udp_header(U_HEARTBEAT, HB_F_TIMING, 7)
            .u32(fid)
            .u32(encode_us)
            .u32(tx_queue_us)
            .u32(tx_pace_us)
            .u32(cap_wait_us);
        w.0
    }

    #[test]
    fn four_stage_latency_correlates_host_timing_in_both_orders() {
        let (mut rx, _host, frames) = streaming();
        let _ = rx.stats.take(); // clear frame 1 delivered by streaming() before RTT was set
        rx.telemetry_enabled = true;
        rx.rtt_us = 2_000; // one-way = 1_000 us

        // Case 1: video frame 2 completes first, then immediate HB_F_TIMING arrives.
        recv(&mut rx, &video(2, 0, 1, true));
        assert_eq!(frames.try_recv().unwrap().id, 2);
        recv(&mut rx, &heartbeat_timing(2, 1_500, 300, 100, 2_000));
        // Duplicate heartbeat for frame 2 must not double-count.
        recv(&mut rx, &heartbeat_timing(2, 9_999, 9_999, 0, 0));

        // Case 2: HB_F_TIMING for frame 3 arrives before its final fragment (e.g. after NACK).
        recv(&mut rx, &heartbeat_timing(3, 2_500, 500, 200, u32::MAX));
        recv(&mut rx, &video(3, 0, 1, true));
        assert_eq!(frames.try_recv().unwrap().id, 3);

        // Add client-side queue, decode, and present timings.
        rx.stats.record_queue_wait(200);
        rx.stats.record_decode(1_000);
        rx.stats.record_present(500);

        let snap = rx.stats.take();
        assert!(snap.has_host_timing);
        // encode avg = (1.5 + 2.5) / 2 = 2.0 ms
        assert!((snap.encode_avg_ms - 2.0).abs() < 0.05, "enc={}", snap.encode_avg_ms);
        // tx_queue avg = (0.3 + 0.5) / 2 = 0.4 ms; tx_pace avg = (0.1 + 0.2) / 2 = 0.15 ms
        assert!((snap.tx_queue_avg_ms - 0.4).abs() < 0.05, "txq={}", snap.tx_queue_avg_ms);
        assert!((snap.tx_pace_avg_ms - 0.15).abs() < 0.01, "pace={}", snap.tx_pace_avg_ms);
        assert!(snap.reasm_avg_ms >= 0.0 && snap.reasm_avg_ms < 1.0, "reasm={}", snap.reasm_avg_ms);
        assert!(
            snap.transfer_avg_ms >= 1.35 && snap.transfer_avg_ms <= 2.5,
            "xfer={}",
            snap.transfer_avg_ms
        );
        // cap_wait only counted frame 2 (2.0 ms); frame 3 was repeat (u32::MAX) and skipped.
        assert!((snap.cap_wait_avg_ms - 2.0).abs() < 0.05, "cw={}", snap.cap_wait_avg_ms);
        // decode stage = queue (0.2) + decode (1.0) = 1.2 ms; present = 0.5 ms.
        assert!((snap.decode_stage_ms() - 1.2).abs() < 0.01);
        let expected_pipe =
            snap.encode_avg_ms + snap.transfer_avg_ms + snap.decode_stage_ms() + snap.present_avg_ms;
        assert!((snap.pipeline_latency_ms() - expected_pipe).abs() < 1e-9);
    }

    fn video_with_payload(fid: u32, idx: u16, count: u16, key: bool, payload: &[u8]) -> Vec<u8> {
        let mut w = Writer::with_capacity(VIDEO_HEADER + payload.len());
        w.udp_header(U_VIDEO, key as u8, TOKEN)
            .u32(fid)
            .u16(idx)
            .u16(count)
            .u64(0)
            .bytes(payload);
        w.0
    }

    fn mtu_acks(host: &UdpSocket) -> Vec<(u32, u16)> {
        let mut out = Vec::new();
        let mut buf = [0u8; 256];
        while let Ok(n) = host.recv(&mut buf) {
            let mut r = Reader::new(&buf[..n]);
            let (_, Some(ty), _, _) = (r.u16(), r.u8(), r.u8(), r.u32()) else {
                continue;
            };
            if ty == U_MTU_ACK {
                out.push((r.u32().unwrap(), r.u16().unwrap()));
            }
        }
        out
    }

    #[test]
    fn mtu_probe_replies_with_ack_and_rejects_truncated_or_oversized() {
        let (mut rx, host, _frames) = streaming();
        // Valid 8972-byte probe.
        let mut probe = Writer::with_capacity(8972);
        probe
            .udp_header(U_MTU_PROBE, 0, TOKEN)
            .u32(42)
            .u16(8972);
        probe.0.resize(8972, 0);
        recv(&mut rx, &probe.0);

        // Truncated probe (claims 8972, actual length 4000): must be ignored.
        let mut trunc = probe.0[..4000].to_vec();
        trunc[8..12].copy_from_slice(&43u32.to_le_bytes());
        recv(&mut rx, &trunc);

        // Oversized probe above PMTUD_MAX_UDP_PAYLOAD: must be ignored.
        let over_len = (PMTUD_MAX_UDP_PAYLOAD + 100) as u16;
        let mut over = Writer::with_capacity(over_len as usize);
        over.udp_header(U_MTU_PROBE, 0, TOKEN)
            .u32(44)
            .u16(over_len);
        over.0.resize(over_len as usize, 0);
        recv(&mut rx, &over.0);

        assert_eq!(mtu_acks(&host), vec![(42, 8972)]);
    }

    #[test]
    fn dynamic_chunk_size_reassembles_jumbo_mixed_and_reordered_frames() {
        let (mut rx, _host, frames) = streaming();

        // Frame 2 uses baseline 1376 B chunks; Frame 3 uses 8948 B jumbo chunks;
        // interleave them and deliver Frame 3's last fragment BEFORE its first fragment!
        let f2_a = vec![0x11u8; 1376];
        let f2_b = vec![0x22u8; 300];
        let f3_a = vec![0xAAu8; 8948];
        let f3_b = vec![0xBBu8; 8948];
        let f3_c = vec![0xCCu8; 512];

        // Frame 3 last fragment arrives first (before chunk_size is known for frame 3).
        recv(&mut rx, &video_with_payload(3, 2, 3, false, &f3_c));
        // Frame 2 arrives completely at 1376 B chunks.
        recv(&mut rx, &video_with_payload(2, 0, 2, false, &f2_a));
        recv(&mut rx, &video_with_payload(2, 1, 2, false, &f2_b));
        let got2 = frames.try_recv().expect("frame 2 delivered");
        assert_eq!(got2.id, 2);
        assert_eq!(got2.data.len(), 1376 + 300);
        assert_eq!(&got2.data[..1376], &f2_a[..]);
        assert_eq!(&got2.data[1376..], &f2_b[..]);

        // Now Frame 3's remaining jumbo fragments arrive.
        recv(&mut rx, &video_with_payload(3, 1, 3, false, &f3_b));
        recv(&mut rx, &video_with_payload(3, 0, 3, false, &f3_a));
        let got3 = frames.try_recv().expect("frame 3 delivered");
        assert_eq!(got3.id, 3);
        assert_eq!(got3.data.len(), 8948 * 2 + 512);
        assert_eq!(&got3.data[..8948], &f3_a[..]);
        assert_eq!(&got3.data[8948..8948 * 2], &f3_b[..]);
        assert_eq!(&got3.data[8948 * 2..], &f3_c[..]);

        // Single-fragment jumbo frame (count == 1, 6000 B payload).
        let f4 = vec![0x77u8; 6000];
        recv(&mut rx, &video_with_payload(4, 0, 1, false, &f4));
        let got4 = frames.try_recv().expect("frame 4 delivered");
        assert_eq!(got4.id, 4);
        assert_eq!(got4.data, f4);
    }

    #[test]
    fn instant_nack_fires_on_packet_threshold_without_waiting_for_tick() {
        let (mut rx, host, _frames) = streaming();
        // Send fragments 0, 2, 3, 4 (missing fragment 1 -> gap reaches K_PACKET_THRESHOLD = 3).
        for idx in [0u16, 2, 3, 4] {
            rx.handle(&video(2, idx, 8, false));
        }
        // Without calling rx.tick(), instant NACK for fragment 1 must already have fired.
        assert_eq!(nacks(&host), vec![(2, vec![1])]);
        // Arriving fragment 5 must not re-NACK fragment 1 before retry timer.
        rx.handle(&video(2, 5, 8, false));
        assert_eq!(nacks(&host), vec![]);
    }

    #[test]
    fn fec_recovers_multiple_lost_fragments_in_zero_rtt_including_last_fragment() {
        let (mut rx, host, frames) = streaming();
        let chunk = 512usize;
        let last_len = 173usize;
        let k = 6usize;
        let r = 2usize;
        let mut shards: Vec<Vec<u8>> = (0..k)
            .map(|i| {
                let len = if i + 1 == k { last_len } else { chunk };
                (0..len).map(|j| ((i * 37 + j * 13 + 7) & 0xff) as u8).collect()
            })
            .collect();
        let refs: Vec<&[u8]> = shards.iter().map(|s| s.as_slice()).collect();
        let mut parity = vec![0u8; r * chunk];
        crate::fec::encode_parity(&refs, chunk, r, &mut parity);

        let video_fec = |idx: u16, payload: &[u8]| {
            let mut w = Writer::with_capacity(VIDEO_HEADER + payload.len());
            w.udp_header(U_VIDEO, VID_F_FEC, TOKEN)
                .u32(2)
                .u16(idx)
                .u16(k as u16)
                .u64(12345);
            w.bytes(payload);
            w.0
        };
        let fec_pkt = |pidx: u8, payload: &[u8]| {
            let mut w = Writer::with_capacity(FEC_HEADER + payload.len());
            w.udp_header(U_LAN_FEC, 0, TOKEN)
                .u32(2)
                .u16(0)
                .u16(k as u16)
                .u8(pidx)
                .u8(r as u8)
                .u16(k as u16)
                .u16(chunk as u16)
                .u16(last_len as u16)
                .u64(12345);
            w.bytes(payload);
            w.0
        };

        // Drop data shards 1 and 5 (the shorter final fragment!).
        for idx in [0usize, 2, 3, 4] {
            rx.handle(&video_fec(idx as u16, &shards[idx]));
        }
        // Because VID_F_FEC is set and group is not past end, no premature NACK should fire.
        assert_eq!(nacks(&host), vec![]);
        assert!(frames.try_recv().is_err());

        // Deliver both parity shards -> 0-RTT reconstruction and immediate delivery!
        rx.handle(&fec_pkt(0, &parity[0..chunk]));
        assert!(frames.try_recv().is_err());
        rx.handle(&fec_pkt(1, &parity[chunk..2 * chunk]));

        let got = frames.try_recv().expect("FEC should deliver frame 2 in 0 RTT");
        assert_eq!(got.id, 2);
        let expected: Vec<u8> = shards.drain(..).flatten().collect();
        assert_eq!(got.data, expected);
        assert_eq!(nacks(&host), vec![], "zero NACKs needed when FEC recovers");
    }

    #[test]
    fn pyrowave_alf_reassembles_out_of_order_and_delivers_partial_keyframe_under_loss() {
        let (mut rx, host, frames) = streaming();
        rx.pyrowave = true;

        let make_pyro = |fid: u32,
                         idx: u16,
                         count: u16,
                         crit_pkts: u16,
                         blocks: u16,
                         total_blocks: u32,
                         flags: u8,
                         payload: &[u8]| {
            let mut w = Writer::with_capacity(PYRO_BLK_HEADER + payload.len());
            w.udp_header(U_PYRO_BLK, flags, TOKEN)
                .u32(fid)
                .u16(idx)
                .u16(count)
                .u16(crit_pkts)
                .u16(blocks)
                .u32(total_blocks)
                .u64(999);
            w.bytes(payload);
            w.0
        };

        // 12 packets total, 1 critical packet (idx 0, 10 blocks), 11 non-critical (10 blocks each = 120 total).
        // Deliver idx 0 (critical + seq hdr) and 10 of 11 non-critical (drop idx 11 -> 110/120 = 91.6% > 90%).
        let p0 = b"SEQHDR__CRIT_BLOCKS_0";
        // Send packet 1 first (out of order) then packet 0 (seq hdr) then packets 2..11.
        recv(
            &mut rx,
            &make_pyro(2, 1, 12, 1, 10, 120, PYRO_F_KEY | PYRO_F_PARTIAL_OK, b"BLK_1"),
        );
        recv(
            &mut rx,
            &make_pyro(
                2,
                0,
                12,
                1,
                10,
                120,
                PYRO_F_KEY | PYRO_F_CRITICAL | PYRO_F_HAS_SEQ_HDR | PYRO_F_PARTIAL_OK,
                p0,
            ),
        );
        for idx in 2..11u16 {
            let body = format!("BLK_{idx}");
            recv(
                &mut rx,
                &make_pyro(
                    2,
                    idx,
                    12,
                    1,
                    10,
                    120,
                    PYRO_F_KEY | PYRO_F_PARTIAL_OK,
                    body.as_bytes(),
                ),
            );
        }
        // Host signals frame 2 finished sending via heartbeat (pkt 11 was lost).
        recv(&mut rx, &heartbeat(2));
        // Wait just past ALIVE_GAP_US (2 ms) so partial fast path triggers.
        let later = now_us() + 3_000;
        rx.tick(later);

        let got = frames
            .try_recv()
            .expect("partial PyroWave ALF keyframe should deliver without 40 ms stall");
        assert_eq!(got.id, 2);
        assert!(got.key);
        // SequenceHeader packet must always be placed first despite out-of-order arrival.
        assert!(got.data.starts_with(p0));
        assert!(String::from_utf8_lossy(&got.data).contains("BLK_1"));
        assert!(String::from_utf8_lossy(&got.data).contains("BLK_10"));
        let _ = nacks(&host);
    }

    #[test]
    fn interleaved_fec_recovers_consecutive_burst_loss_in_udprx() {
        let (mut rx, host, frames) = receiver();
        let chunk = 1200usize;
        let count = 32usize;
        let payload: Vec<u8> = (0..(count - 1) * chunk + 413)
            .map(|i| ((i * 37 + 13) & 0xff) as u8)
            .collect();
        let last_len = payload.len() - (count - 1) * chunk;

        // Drop 4 consecutive fragments (8..12) while using stride=4 with only R=1 parity per lane.
        let dropped = [8usize, 9, 10, 11];
        for idx in 0..count {
            if dropped.contains(&idx) {
                continue;
            }
            let s = idx * chunk;
            let e = (s + chunk).min(payload.len());
            let mut w = Writer::with_capacity(VIDEO_HEADER + (e - s));
            w.udp_header(U_VIDEO, VID_F_KEY | VID_F_FEC, TOKEN)
                .u32(1)
                .u16(idx as u16)
                .u16(count as u16)
                .u64(1000)
                .bytes(&payload[s..e]);
            recv(&mut rx, &w.0);
        }
        assert!(frames.try_recv().is_err());

        // Emit 1 parity shard per interleaved lane (stride=4, k=8 each).
        let sbs = crate::fec::plan_fec_superblocks(count, true);
        assert_eq!(sbs[0].stride, 4);
        let mut parity_buf = vec![0u8; chunk];
        for lane in 0..4usize {
            let (start, k) = sbs[0].lane(lane);
            let shards: Vec<&[u8]> = (0..k)
                .map(|l| {
                    let g = start + l * 4;
                    let s = g * chunk;
                    let e = (s + chunk).min(payload.len());
                    &payload[s..e]
                })
                .collect();
            crate::fec::encode_parity(&shards, chunk, 1, &mut parity_buf);
            let mut w = Writer::with_capacity(FEC_HEADER + chunk);
            w.udp_header(U_LAN_FEC, fec_flags_encode(true, false, 4), TOKEN)
                .u32(1)
                .u16(start as u16)
                .u16(k as u16)
                .u8(0)
                .u8(1)
                .u16(count as u16)
                .u16(chunk as u16)
                .u16(last_len as u16)
                .u64(1000)
                .bytes(&parity_buf);
            recv(&mut rx, &w.0);
        }

        let got = frames
            .try_recv()
            .expect("4-way interleaved FEC should recover 4 consecutive dropped packets in 0 RTT");
        assert_eq!(got.id, 1);
        assert_eq!(got.data, payload);
        assert_eq!(
            nacks(&host),
            vec![],
            "interleaved FEC must recover without premature NACKs even after final data packet arrives"
        );
    }

    #[test]
    fn pyro_alf_padded_uep_fec_and_zero_reassembly_stream_end_to_end() {
        let (mut rx, host, _frames) = receiver();
        let (ptx, prx) = channel::<PyroStreamMsg>();
        rx.pyro_stream_slot.set(ptx);

        // Build a synthetic valid PyroWave v1 bitstream (640x360, level4_end = 12).
        let make_seq = |total_blocks: u32| -> [u8; 8] {
            let w0 = ((640u32 - 1) & 0x3fff) | (((360u32 - 1) & 0x3fff) << 14) | (1u32 << 31);
            let w1 = total_blocks & 0x00ff_ffff;
            let mut b = [0u8; 8];
            b[0..4].copy_from_slice(&w0.to_le_bytes());
            b[4..8].copy_from_slice(&w1.to_le_bytes());
            b
        };
        let push_blk = |buf: &mut Vec<u8>, idx: u32, words: u16| {
            let w0 = 0x0001u32 | (((words & 0x0fff) as u32) << 16);
            let w1 = 10u32 | ((idx & 0x00ff_ffff) << 8);
            buf.extend_from_slice(&w0.to_le_bytes());
            buf.extend_from_slice(&w1.to_le_bytes());
            for k in 2..words as usize {
                buf.extend_from_slice(&((idx as usize + k) as u32).to_le_bytes());
            }
        };
        let mut bs = Vec::new();
        bs.extend_from_slice(&make_seq(24));
        for idx in 0..12u32 {
            push_blk(&mut bs, idx, 40); // 160 B critical
        }
        for idx in 12..24u32 {
            push_blk(&mut bs, idx, 60); // 240 B non-critical
        }
        let plan = crate::alf::packetize_pyrowave(&bs, 1200).unwrap();
        assert_eq!(plan.crit_pkts, 2);
        let count = plan.packets.len() as u16;
        let crit = plan.crit_pkts as usize;

        // Drop critical packet 0 (contains SequenceHeader!) and send packets 1..count with PYRO_F_PADDED.
        let seg_payload_len = 1250usize;
        for i in 1..plan.packets.len() {
            let p = plan.packets[i];
            let raw = &bs[p.start..p.end];
            let mut padded = vec![0u8; seg_payload_len];
            padded[0..2].copy_from_slice(&(raw.len() as u16).to_le_bytes());
            padded[2..2 + raw.len()].copy_from_slice(raw);
            let flags = PYRO_F_KEY
                | PYRO_F_PARTIAL_OK
                | PYRO_F_PADDED
                | if p.critical {
                    PYRO_F_CRITICAL | PYRO_F_FEC
                } else {
                    0
                };
            let mut w = Writer::with_capacity(PYRO_BLK_HEADER + seg_payload_len);
            w.udp_header(U_PYRO_BLK, flags, TOKEN)
                .u32(1)
                .u16(i as u16)
                .u16(count)
                .u16(plan.crit_pkts)
                .u16(p.blocks)
                .u32(plan.total_blocks)
                .u64(2000)
                .bytes(&padded);
            recv(&mut rx, &w.0);
        }

        // Now send 1 UEP-FEC parity shard (FEC_F_PYRO_ALF) covering critical packets 0..crit.
        let max_crit = plan.packets[..crit].iter().map(|p| p.len()).max().unwrap();
        let shard_len = 2 + max_crit;
        let mut crit_bufs = vec![0u8; crit * shard_len];
        for i in 0..crit {
            let p = plan.packets[i];
            let raw = &bs[p.start..p.end];
            let dst = &mut crit_bufs[i * shard_len..(i + 1) * shard_len];
            dst[0..2].copy_from_slice(&(raw.len() as u16).to_le_bytes());
            dst[2..2 + raw.len()].copy_from_slice(raw);
        }
        let shard_refs: Vec<&[u8]> = (0..crit)
            .map(|i| &crit_bufs[i * shard_len..(i + 1) * shard_len])
            .collect();
        let mut parity = vec![0u8; shard_len];
        crate::fec::encode_parity(&shard_refs, shard_len, 1, &mut parity);
        let mut fw = Writer::with_capacity(FEC_HEADER + shard_len);
        fw.udp_header(U_LAN_FEC, fec_flags_encode(true, true, 1), TOKEN)
            .u32(1)
            .u16(0)
            .u16(crit as u16)
            .u8(0)
            .u8(1)
            .u16(count)
            .u16(shard_len as u16)
            .u16(plan.crit_pkts)
            .u64(2000)
            .bytes(&parity);
        recv(&mut rx, &fw.0);

        // Collect streamed chunks + final zero-copy Frame marker from `prx`.
        let mut chunks = Vec::new();
        let mut done_frame = None;
        while let Ok(msg) = prx.try_recv() {
            match msg {
                PyroStreamMsg::Chunk { frame_id, data } => {
                    assert_eq!(frame_id, 1);
                    chunks.push(data);
                }
                PyroStreamMsg::Frame(f) => {
                    done_frame = Some(f);
                }
            }
        }
        let f = done_frame.expect("UEP-FEC should recover dropped pkt 0 and complete streamed frame");
        assert!(f.streamed, "frame must be delivered via zero-reassembly streaming path");
        assert!(f.data.is_empty(), "streamed frame must not allocate/copy a reassembled buffer");
        assert_eq!(chunks.len(), plan.packets.len());
        // Recovered packet 0 (with SequenceHeader) must be among the streamed chunks intact.
        let p0 = &bs[plan.packets[0].start..plan.packets[0].end];
        assert!(chunks.iter().any(|c| c.as_ref() == p0));
        assert_eq!(
            nacks(&host),
            vec![],
            "UEP-FEC must recover critical packet 0 without premature NACKs after final body packet"
        );
    }

    #[test]
    fn fec_excess_loss_nacks_only_minimal_deficit_not_all_missing() {
        let (mut rx, host, frames) = streaming();
        let chunk = 512usize;
        let last_len = 211usize;
        let k = 10usize;
        let r = 2usize;
        let shards: Vec<Vec<u8>> = (0..k)
            .map(|i| {
                let len = if i + 1 == k { last_len } else { chunk };
                (0..len).map(|j| ((i * 41 + j * 17 + 3) & 0xff) as u8).collect()
            })
            .collect();
        let refs: Vec<&[u8]> = shards.iter().map(|s| s.as_slice()).collect();
        let mut parity = vec![0u8; r * chunk];
        crate::fec::encode_parity(&refs, chunk, r, &mut parity);

        let video_fec = |idx: usize| {
            let mut w = Writer::with_capacity(VIDEO_HEADER + shards[idx].len());
            w.udp_header(U_VIDEO, VID_F_FEC, TOKEN)
                .u32(2)
                .u16(idx as u16)
                .u16(k as u16)
                .u64(5000);
            w.bytes(&shards[idx]);
            w.0
        };
        let fec_pkt = |pidx: u8| {
            let mut w = Writer::with_capacity(FEC_HEADER + chunk);
            w.udp_header(U_LAN_FEC, fec_flags_encode(false, false, 1), TOKEN)
                .u32(2)
                .u16(0)
                .u16(k as u16)
                .u8(pidx)
                .u8(r as u8)
                .u16(k as u16)
                .u16(chunk as u16)
                .u16(last_len as u16)
                .u64(5000);
            w.bytes(&parity[pidx as usize * chunk..(pidx as usize + 1) * chunk]);
            w.0
        };

        // Drop 3 shards (1, 3, 5) while parity_count = 2 (final shard 9 DOES arrive!).
        for idx in [0, 2, 4, 6, 7, 8, 9] {
            recv(&mut rx, &video_fec(idx));
        }
        // Before U_FEC arrives, no premature NACK should fire even though final packet 9 arrived.
        assert_eq!(nacks(&host), vec![]);

        // Parity 0 arrives: miss (3) > parity_count (2) -> immediately NACK only deficit = 1 shard ([1])!
        recv(&mut rx, &fec_pkt(0));
        assert_eq!(nacks(&host), vec![(2, vec![1])]);

        // Parity 1 arrives: shard 1 is already in-flight -> no redundant NACKs.
        recv(&mut rx, &fec_pkt(1));
        assert_eq!(nacks(&host), vec![]);
        assert!(frames.try_recv().is_err());

        // Only the 1 retransmitted shard arrives -> RS parity recovers shards 3 and 5 in 0 RTT!
        recv(&mut rx, &video_fec(1));
        let got = frames
            .try_recv()
            .expect("1 retransmitted shard + 2 parities should recover all 3 missing shards");
        assert_eq!(got.id, 2);
        let expected: Vec<u8> = shards.iter().flatten().copied().collect();
        assert_eq!(got.data, expected);
        assert_eq!(nacks(&host), vec![]);
        assert_eq!(rx.stats.telem_pkts_missing_orig.load(Relaxed), 3);
    }

    #[test]
    fn fec_reordered_heartbeat_respects_grace_and_avoids_duplicate_nack() {
        let (mut rx, host, frames) = streaming();
        let chunk = 512usize;
        let k = 8usize;
        let shards: Vec<Vec<u8>> = (0..k)
            .map(|i| (0..chunk).map(|j| ((i * 29 + j * 11) & 0xff) as u8).collect())
            .collect();
        let refs: Vec<&[u8]> = shards.iter().map(|s| s.as_slice()).collect();
        let mut parity = vec![0u8; chunk];
        crate::fec::encode_parity(&refs, chunk, 1, &mut parity);

        let video_fec = |fid: u32, idx: usize| {
            let mut w = Writer::with_capacity(VIDEO_HEADER + chunk);
            w.udp_header(U_VIDEO, VID_F_FEC, TOKEN)
                .u32(fid)
                .u16(idx as u16)
                .u16(k as u16)
                .u64(6000);
            w.bytes(&shards[idx]);
            w.0
        };
        let fec_pkt = |fid: u32| {
            let mut w = Writer::with_capacity(FEC_HEADER + chunk);
            w.udp_header(U_LAN_FEC, fec_flags_encode(false, false, 1), TOKEN)
                .u32(fid)
                .u16(0)
                .u16(k as u16)
                .u8(0)
                .u8(1)
                .u16(k as u16)
                .u16(chunk as u16)
                .u16(chunk as u16)
                .u64(6000);
            w.bytes(&parity);
            w.0
        };

        // Frame 2: shard 2 dropped; U_HEARTBEAT(2) arrives slightly ahead of U_FEC (reordered).
        for idx in [0, 1, 3, 4, 5, 6, 7] {
            recv(&mut rx, &video_fec(2, idx));
        }
        recv(&mut rx, &heartbeat(2));
        assert_eq!(
            nacks(&host),
            vec![],
            "reordered heartbeat must grant short FEC grace before NACKing"
        );
        // Trailing U_FEC arrives within grace -> 0-RTT recovery, zero NACKs.
        recv(&mut rx, &fec_pkt(2));
        let got = frames.try_recv().expect("frame 2 recovered via FEC");
        assert_eq!(got.id, 2);
        assert_eq!(nacks(&host), vec![]);

        // Frame 3: shard 2 dropped AND U_FEC is genuinely lost -> NACK fires once grace elapses.
        for idx in [0, 1, 3, 4, 5, 6, 7] {
            recv(&mut rx, &video_fec(3, idx));
        }
        recv(&mut rx, &heartbeat(3));
        assert_eq!(nacks(&host), vec![]);
        rx.tick(now_us() + FEC_ALL_OUT_GRACE_US + 200);
        assert_eq!(nacks(&host), vec![(3, vec![2])]);
    }

    #[test]
    fn multi_superblock_fec_expires_only_after_next_superblock_threshold() {
        let (mut rx, host, _frames) = streaming();
        let count = 110u16; // superblock 0 = 0..96, superblock 1 = 96..110
        let send_pkt = |rx: &mut UdpRx, idx: u16| {
            let mut w = Writer::with_capacity(VIDEO_HEADER + 64);
            w.udp_header(U_VIDEO, VID_F_FEC, TOKEN)
                .u32(2)
                .u16(idx)
                .u16(count)
                .u64(7000);
            w.bytes(&[idx as u8; 64]);
            rx.handle(&w.0);
        };
        // Drop packet 10 in superblock 0; deliver all other packets of superblock 0 + packets 96, 97.
        for idx in 0..98u16 {
            if idx != 10 {
                send_pkt(&mut rx, idx);
            }
        }
        assert_eq!(
            nacks(&host),
            vec![],
            "superblock 0 must stay protected until K_PACKET_THRESHOLD packets of superblock 1 arrive"
        );
        // Packet 98 arrives (hi = 99 == 96 + K_PACKET_THRESHOLD) with no U_FEC -> NACK packet 10!
        send_pkt(&mut rx, 98);
        assert_eq!(nacks(&host), vec![(2, vec![10])]);
        // Subsequent packets in superblock 1 must not re-NACK packet 10.
        for idx in 99..count {
            send_pkt(&mut rx, idx);
        }
        assert_eq!(nacks(&host), vec![]);
    }

    #[test]
    fn instant_nack_cursors_advance_monotonically_on_large_frame() {
        let (mut rx, host, frames) = streaming();
        let count = 500u16;
        // Frame 2: clean in-order arrival -> contig tracks hi and nack_scan never needs to run.
        for idx in 0..count - 1 {
            rx.handle(&video(2, idx, count, false));
        }
        {
            let a = rx.frames.get(&2).unwrap();
            assert_eq!(a.contig, count - 1);
            assert_eq!(a.nack_scan, 0);
        }
        rx.handle(&video(2, count - 1, count, false));
        assert_eq!(frames.try_recv().unwrap().id, 2);
        assert_eq!(nacks(&host), vec![]);

        // Frame 3: drop packet 5 -> NACK fires once on packet 8, nack_scan advances monotonically to count - 3.
        for idx in 0..count {
            if idx == 5 {
                continue;
            }
            rx.handle(&video(3, idx, count, false));
            if idx == 8 {
                assert_eq!(nacks(&host), vec![(3, vec![5])]);
            }
        }
        assert_eq!(nacks(&host), vec![]);
        let a = rx.frames.get(&3).unwrap();
        assert_eq!(a.contig, 5);
        assert_eq!(a.nack_scan, count - K_PACKET_THRESHOLD);
    }

    #[test]
    fn handle_at_reuses_batch_timestamp_consistently() {
        let (mut rx, _host, frames) = streaming();
        let batch_ts = 9_876_543u64;
        rx.handle_at(&video(2, 0, 3, false), batch_ts);
        rx.handle_at(&video(2, 1, 3, false), batch_ts);
        rx.handle_at(&video(2, 2, 3, false), batch_ts);
        let f = frames.try_recv().expect("frame 2 should deliver");
        assert_eq!(f.id, 2);
        assert_eq!(f.first_pkt_us, batch_ts);
        assert_eq!(f.assembled_us, batch_ts);
        assert_eq!(rx.last_rx_us, batch_ts);
    }

    #[test]
    fn reassembly_memory_and_frag_count_limits_reject_oversized_and_cap_session() {
        // 1. Unit check on checked_frame_bytes
        assert_eq!(checked_frame_bytes(0, 1400), None);
        assert_eq!(checked_frame_bytes(MAX_REASSEMBLY_FRAGS + 1, 100), None);
        assert_eq!(checked_frame_bytes(2048, 16_000), None); // 32 MB > 16 MB
        assert_eq!(checked_frame_bytes(1000, 1400), Some(1_400_000));

        // 2. Oversized U_VIDEO count & count*chunk rejected without inserting into frames
        let (mut rx, _host, _frames) = streaming();
        let make_vid = |fid: u32, idx: u16, count: u16, payload_len: usize| {
            let mut w = Writer::with_capacity(VIDEO_HEADER + payload_len);
            w.udp_header(U_VIDEO, VIDEO_F_KEY, TOKEN)
                .u32(fid)
                .u16(idx)
                .u16(count)
                .u64(0);
            w.0.resize(VIDEO_HEADER + payload_len, 0xAB);
            w.0
        };
        rx.handle(&make_vid(10, 0, u16::MAX, 1400));
        assert!(!rx.frames.contains_key(&10));
        assert_eq!(rx.reasm_bytes, 0);

        rx.handle(&make_vid(11, 0, 4000, 8000)); // 32 MB > MAX_REASSEMBLY_BYTES
        assert!(!rx.frames.contains_key(&11));
        assert_eq!(rx.reasm_bytes, 0);

        // 3. Oversized U_PYRO_BLK count rejected before ALF metadata allocation
        let mut pw = Writer::with_capacity(PYRO_BLK_HEADER + 64);
        pw.udp_header(U_PYRO_BLK, PYRO_F_KEY, TOKEN)
            .u32(12)
            .u16(0)
            .u16(MAX_REASSEMBLY_FRAGS + 1)
            .u16(2)
            .u16(1)
            .u32(10)
            .u64(0);
        pw.0.resize(PYRO_BLK_HEADER + 64, 0xCD);
        rx.handle(&pw.0);
        assert!(!rx.frames.contains_key(&12));
        assert_eq!(rx.reasm_bytes, 0);

        // 4. Session total memory cap: 6 x 10 MB fits (~60 MB < 64 MB), 7th (~70 MB) is rejected
        for fid in 20..26u32 {
            rx.handle(&make_vid(fid, 0, 1000, 10_000)); // ~10 MB each
            assert!(rx.frames.contains_key(&fid));
        }
        rx.handle(&make_vid(26, 0, 1000, 10_000)); // would exceed 64 MB session cap
        assert!(!rx.frames.contains_key(&26));
        assert!(rx.reasm_bytes <= MAX_SESSION_REASSEMBLY_BYTES);

        // Dropping incomplete frames releases accounted session bytes back to 0.
        rx.drop_before(100, false);
        assert_eq!(rx.reasm_bytes, 0);
        rx.handle(&make_vid(100, 0, 1000, 10_000));
        assert!(rx.frames.contains_key(&100));
    }

    #[test]
    fn fec_owner_maps_interleaved_groups_directly_and_rejects_overlap() {
        let (mut rx, _host, _frames) = receiver();
        let chunk = 512usize;
        let count = 16u16;
        let fec_pkt = |start: u16, k: u16, stride: usize, pidx: u8| {
            let mut w = Writer::with_capacity(FEC_HEADER + chunk);
            w.udp_header(U_LAN_FEC, fec_flags_encode(true, false, stride), TOKEN)
                .u32(1)
                .u16(start)
                .u16(k)
                .u8(pidx)
                .u8(1)
                .u16(count)
                .u16(chunk as u16)
                .u16(chunk as u16)
                .u64(100);
            w.0.resize(FEC_HEADER + chunk, 0x11);
            w.0
        };
        // Register two interleaved lanes (stride=4, k=4) starting at 0 and 1.
        rx.handle(&fec_pkt(0, 4, 4, 0));
        rx.handle(&fec_pkt(1, 4, 4, 0));
        {
            let a = rx.frames.get(&1).unwrap();
            assert_eq!(a.fec_groups.len(), 2);
            for local in 0..4usize {
                assert_eq!(a.fec_owner[local * 4], 0);
                assert_eq!(a.fec_owner[1 + local * 4], 1);
                assert_eq!(a.fec_owner[2 + local * 4], u16::MAX);
                assert_eq!(a.fec_owner[3 + local * 4], u16::MAX);
            }
        }
        // Conflicting overlapping group (start=0, k=8, stride=1) must be rejected cleanly.
        rx.handle(&fec_pkt(0, 8, 1, 0));
        let a = rx.frames.get(&1).unwrap();
        assert_eq!(a.fec_groups.len(), 2);
        assert_eq!(a.fec_owner[2], u16::MAX);
    }

    #[test]
    fn nack_scratch_buffers_are_reused_without_realloc() {
        let (mut rx, host, _frames) = streaming();
        // Trigger instant NACK on frame 2 (drop idx 1..4, send idx 0 and 6).
        rx.handle(&video(2, 0, 10, false));
        rx.handle(&video(2, 6, 10, false));
        assert_eq!(nacks(&host), vec![(2, vec![1, 2, 3])]);
        // Trigger tick NACK on frame 2 after heartbeat (8 missing -> warms capacity).
        rx.handle(&heartbeat(2));
        rx.tick(now_us() + 100_000);
        let got = nacks(&host);
        assert!(!got.is_empty());
        let scratch_ptr = rx.nack_scratch.as_ptr();
        let pkt_ptr = rx.nack_pkt_buf.as_ptr();
        let tick_idx_ptr = rx.tick_nack_indices.as_ptr();

        // Subsequent instant & tick NACKs on frame 3 within warmed capacity reuse exact allocations.
        rx.handle(&video(3, 0, 10, false));
        rx.handle(&video(3, 4, 10, false));
        assert_eq!(rx.nack_scratch.as_ptr(), scratch_ptr);
        assert_eq!(rx.nack_pkt_buf.as_ptr(), pkt_ptr);
        rx.handle(&heartbeat(3));
        rx.tick(now_us() + 200_000);
        assert_eq!(rx.nack_scratch.as_ptr(), scratch_ptr);
        assert_eq!(rx.nack_pkt_buf.as_ptr(), pkt_ptr);
        assert_eq!(rx.tick_nack_indices.as_ptr(), tick_idx_ptr);
    }

    #[test]
    fn two_tier_fec_worker_sync_single_small_and_async_multi_or_jumbo_and_arc_alf() {
        // Part A: single small missing shard recovers synchronously even with worker enabled.
        let (mut rx, host, frames) = streaming();
        rx.enable_fec_worker();

        let small_chunk = 1024usize;
        let k = 6usize;
        let small_shards: Vec<Vec<u8>> = (0..k)
            .map(|i| (0..small_chunk).map(|j| ((i * 29 + j) & 0xff) as u8).collect())
            .collect();
        let refs: Vec<&[u8]> = small_shards.iter().map(|s| s.as_slice()).collect();
        let mut p1 = vec![0u8; small_chunk];
        crate::fec::encode_parity(&refs, small_chunk, 1, &mut p1);

        let send_vid = |rx: &mut UdpRx, fid: u32, idx: usize, count: usize, payload: &[u8]| {
            let mut w = Writer::with_capacity(VIDEO_HEADER + payload.len());
            w.udp_header(U_VIDEO, VID_F_FEC, TOKEN)
                .u32(fid)
                .u16(idx as u16)
                .u16(count as u16)
                .u64(1000);
            w.bytes(payload);
            rx.handle(&w.0);
        };
        let send_fec = |rx: &mut UdpRx,
                        fid: u32,
                        k: usize,
                        pidx: u8,
                        r: u8,
                        chunk: usize,
                        last_len: usize,
                        payload: &[u8]| {
            let mut w = Writer::with_capacity(FEC_HEADER + payload.len());
            w.udp_header(U_LAN_FEC, 0, TOKEN)
                .u32(fid)
                .u16(0)
                .u16(k as u16)
                .u8(pidx)
                .u8(r)
                .u16(k as u16)
                .u16(chunk as u16)
                .u16(last_len as u16)
                .u64(1000);
            w.bytes(payload);
            rx.handle(&w.0);
        };

        for idx in [0, 1, 3, 4, 5] {
            send_vid(&mut rx, 2, idx, k, &small_shards[idx]);
        }
        send_fec(&mut rx, 2, k, 0, 1, small_chunk, small_chunk, &p1);
        // Must already be delivered synchronously (no drain_fec_results needed)!
        let f2 = frames
            .try_recv()
            .expect("single small shard should recover synchronously");
        assert_eq!(f2.id, 2);
        let exp2: Vec<u8> = small_shards.iter().flatten().copied().collect();
        assert_eq!(f2.data, exp2);

        // Part B: jumbo shard (4096 B > FEC_SYNC_MAX_SHARD_LEN) with 2 missing shards offloads to worker.
        let jumbo_chunk = 4096usize;
        let jumbo_last = 1234usize;
        let r = 2usize;
        let jumbo_shards: Vec<Vec<u8>> = (0..k)
            .map(|i| {
                let len = if i + 1 == k { jumbo_last } else { jumbo_chunk };
                (0..len).map(|j| ((i * 53 + j * 7) & 0xff) as u8).collect()
            })
            .collect();
        let jrefs: Vec<&[u8]> = jumbo_shards.iter().map(|s| s.as_slice()).collect();
        let mut jpar = vec![0u8; r * jumbo_chunk];
        crate::fec::encode_parity(&jrefs, jumbo_chunk, r, &mut jpar);

        // Drop shards 1 and 5 (last fragment).
        for idx in [0, 2, 3, 4] {
            send_vid(&mut rx, 3, idx, k, &jumbo_shards[idx]);
        }
        send_fec(&mut rx, 3, k, 0, r as u8, jumbo_chunk, jumbo_last, &jpar[..jumbo_chunk]);
        send_fec(&mut rx, 3, k, 1, r as u8, jumbo_chunk, jumbo_last, &jpar[jumbo_chunk..]);
        // Offloaded asynchronously: pending_async is set and frame is not yet synchronously delivered.
        assert!(rx.frames.get(&3).unwrap().fec_groups[0].pending_async);
        assert!(frames.try_recv().is_err());

        // Drain worker until frame 3 delivers intact.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while frames.try_recv().ok().map(|f| {
            assert_eq!(f.id, 3);
            let exp3: Vec<u8> = jumbo_shards.iter().flatten().copied().collect();
            assert_eq!(f.data, exp3);
        }).is_none() {
            assert!(
                std::time::Instant::now() < deadline,
                "async FEC worker did not complete in time"
            );
            rx.drain_fec_results(now_us());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(nacks(&host), vec![]);

        // Part C: PyroWave ALF critical packets share Arc<[u8]> (zero duplicate byte copy)
        // and offload multi-missing UEP-FEC to the worker.
        let (mut rx_alf, _host_alf, _frames_alf) = receiver();
        rx_alf.enable_fec_worker();
        let (ptx, prx) = channel::<PyroStreamMsg>();
        rx_alf.pyro_stream_slot.set(ptx);

        let make_seq = |total_blocks: u32| -> [u8; 8] {
            let w0 = ((640u32 - 1) & 0x3fff) | (((360u32 - 1) & 0x3fff) << 14) | (1u32 << 31);
            let w1 = total_blocks & 0x00ff_ffff;
            let mut b = [0u8; 8];
            b[0..4].copy_from_slice(&w0.to_le_bytes());
            b[4..8].copy_from_slice(&w1.to_le_bytes());
            b
        };
        let push_blk = |buf: &mut Vec<u8>, idx: u32, words: u16| {
            let w0 = 0x0001u32 | (((words & 0x0fff) as u32) << 16);
            let w1 = 10u32 | ((idx & 0x00ff_ffff) << 8);
            buf.extend_from_slice(&w0.to_le_bytes());
            buf.extend_from_slice(&w1.to_le_bytes());
            for k in 2..words as usize {
                buf.extend_from_slice(&((idx as usize + k) as u32).to_le_bytes());
            }
        };
        let mut bs = Vec::new();
        bs.extend_from_slice(&make_seq(48));
        for idx in 0..36u32 {
            push_blk(&mut bs, idx, 40);
        }
        for idx in 36..48u32 {
            push_blk(&mut bs, idx, 60);
        }
        let plan = crate::alf::packetize_pyrowave(&bs, 400).unwrap();
        assert!(plan.crit_pkts >= 4, "need >= 4 critical packets for 2-loss test");
        let count = plan.packets.len() as u16;
        let crit = plan.crit_pkts as usize;

        // Drop critical packets 0 and 1; send 2..count.
        for i in 2..plan.packets.len() {
            let p = plan.packets[i];
            let raw = &bs[p.start..p.end];
            let flags = PYRO_F_KEY
                | PYRO_F_PARTIAL_OK
                | if p.critical {
                    PYRO_F_CRITICAL | PYRO_F_FEC
                } else {
                    0
                };
            let mut w = Writer::with_capacity(PYRO_BLK_HEADER + raw.len());
            w.udp_header(U_PYRO_BLK, flags, TOKEN)
                .u32(1)
                .u16(i as u16)
                .u16(count)
                .u16(plan.crit_pkts)
                .u16(p.blocks)
                .u32(plan.total_blocks)
                .u64(3000)
                .bytes(raw);
            rx_alf.handle(&w.0);
        }
        // Verify Arc<[u8]> sharing: streamed critical packet 2 shares exact Arc buffer with alf.pkts[2].
        let first_streamed = match prx.try_recv().unwrap() {
            PyroStreamMsg::Chunk { data, .. } => data,
            _ => panic!("expected Chunk"),
        };
        let retained = rx_alf.frames.get(&1).unwrap().alf.as_ref().unwrap().pkts[2]
            .as_ref()
            .unwrap();
        assert!(
            Arc::ptr_eq(&first_streamed, retained),
            "critical ALF packet must share Arc<[u8]> between FEC store and PyroStreamMsg"
        );

        // Send 2 UEP-FEC parity shards to trigger async ALF recovery.
        let max_crit = plan.packets[..crit].iter().map(|p| p.len()).max().unwrap();
        let shard_len = 2 + max_crit;
        let mut crit_bufs = vec![0u8; crit * shard_len];
        for i in 0..crit {
            let p = plan.packets[i];
            let raw = &bs[p.start..p.end];
            let dst = &mut crit_bufs[i * shard_len..(i + 1) * shard_len];
            dst[0..2].copy_from_slice(&(raw.len() as u16).to_le_bytes());
            dst[2..2 + raw.len()].copy_from_slice(raw);
        }
        let srefs: Vec<&[u8]> = (0..crit)
            .map(|i| &crit_bufs[i * shard_len..(i + 1) * shard_len])
            .collect();
        let mut apar = vec![0u8; 2 * shard_len];
        crate::fec::encode_parity(&srefs, shard_len, 2, &mut apar);
        for pidx in 0..2u8 {
            let mut fw = Writer::with_capacity(FEC_HEADER + shard_len);
            fw.udp_header(U_LAN_FEC, fec_flags_encode(true, true, 1), TOKEN)
                .u32(1)
                .u16(0)
                .u16(crit as u16)
                .u8(pidx)
                .u8(2)
                .u16(count)
                .u16(shard_len as u16)
                .u16(plan.crit_pkts)
                .u64(3000)
                .bytes(&apar[pidx as usize * shard_len..(pidx as usize + 1) * shard_len]);
            rx_alf.handle(&fw.0);
        }
        assert!(rx_alf.frames.get(&1).unwrap().fec_groups[0].pending_async);

        let mut chunks = vec![first_streamed];
        let mut done_frame = None;
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while done_frame.is_none() {
            assert!(
                std::time::Instant::now() < deadline,
                "async ALF FEC worker did not complete in time"
            );
            rx_alf.drain_fec_results(now_us());
            while let Ok(msg) = prx.try_recv() {
                match msg {
                    PyroStreamMsg::Chunk { data, .. } => chunks.push(data),
                    PyroStreamMsg::Frame(f) => done_frame = Some(f),
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(done_frame.unwrap().streamed);
        assert_eq!(chunks.len(), plan.packets.len());
        let p0 = &bs[plan.packets[0].start..plan.packets[0].end];
        let p1 = &bs[plan.packets[1].start..plan.packets[1].end];
        assert!(chunks.iter().any(|c| c.as_ref() == p0));
        assert!(chunks.iter().any(|c| c.as_ref() == p1));
    }
}

#[cfg(test)]
mod codec_wire_tests {
    use super::{hello, Params};
    use crate::keymap::KeyMap;
    use crate::proto::{CODEC_PYROWAVE_CPU, CODEC_PYROWAVE_GPU};

    fn params(pyrowave_gpu: bool) -> Params {
        Params {
            width: 2560,
            height: 1440,
            fps: 120,
            bitrate_kbps: 58_000,
            hevc: false,
            prefer_hevc: false,
            pyrowave: true,
            pyrowave_gpu,
            chroma_444: false,
            cursor_in_video: false,
            audio: true,
            clipboard: true,
            display_id: 0,
            password: "secret".into(),
            keys: KeyMap::default(),
            viewport: None,
            screen: None,
            regions: false,
            sharp_pointer: false,
            resume_privacy: false,
            second_screen: None,
        }
    }

    #[test]
    fn hello_requests_pyrowave_with_codec_cpu() {
        let bytes = hello(&params(false));
        // version, width, height, fps, bitrate precede the codec byte.
        assert_eq!(bytes[12], CODEC_PYROWAVE_CPU);
    }

    #[test]
    fn hello_requests_pyrowave_gpu_with_codec_gpu() {
        let bytes = hello(&params(true));
        assert_eq!(bytes[12], CODEC_PYROWAVE_GPU);
    }
}
