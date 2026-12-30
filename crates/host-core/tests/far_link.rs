//! The engine and the real viewer over stand-ins for far links (uulan_core::testlink): what
//! arrives, how late, and how steadily. `cargo test --release --test far_link -- --ignored
//! --nocapture` prints the table for the links below (`UULAN_FAR_SECS`: how long each runs).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use uulan_core::files::{self, FileEvent, FileLink};
use uulan_core::net::{self, Params};
use uulan_core::proto::*;
use uulan_core::testlink::Spec;
use uulan_host_core::*;

const SIZE: (u32, u32) = (1920, 1080);

/// `office`: the screen moves for one second in five and is still in between.
#[derive(Default)]
struct FakeHost {
    office: bool,
    /// Answers the file connection; files go here.
    files: Option<Arc<Folder>>,
}

struct Folder(std::path::PathBuf);

impl Files for Folder {
    fn save_dir(&self) -> std::path::PathBuf {
        self.0.join("saved")
    }
    fn stage_dir(&self) -> std::path::PathBuf {
        self.0.join("staged")
    }
    fn browse(&self) -> Arc<uulan_core::files::Browse> {
        Arc::new(uulan_core::files::Browse::plain(Vec::new))
    }
}

impl Host for FakeHost {
    fn os(&self) -> u8 {
        OS_MAC
    }
    fn caps(&self) -> u32 {
        CAP_SMALL_PACKETS | CAP_STREAM_RESIZE
    }
    fn name(&self) -> String {
        "far".into()
    }
    fn files(&self) -> Option<Arc<dyn Files>> {
        Some(self.files.clone()?)
    }
    fn displays(&self) -> Vec<DisplayInfo> {
        vec![DisplayInfo { id: 1, width: SIZE.0 as u16, height: SIZE.1 as u16, main: true, name: "Fake".into() }]
    }
    fn open(&self, _: &DisplayRequest, link: Arc<SessionLink>, _: Option<Kept>) -> Result<Box<dyn HostSession>, Refusal> {
        Ok(Box::new(FakeSession(link, self.office)))
    }
}

struct FakeSession(Arc<SessionLink>, bool);

impl HostSession for FakeSession {
    fn displays(&self) -> Vec<DisplayInfo> {
        FakeHost { office: self.1, ..Default::default() }.displays()
    }
    fn display(&self) -> (u32, String) {
        (1, "Fake".into())
    }
    fn start_video(&self, spec: VideoSpec, out: FrameOut) -> anyhow::Result<Arc<dyn Video>> {
        let (fps, kbps) = (spec.rates)(SIZE, SIZE);
        let v = Arc::new(FakeVideo {
            info: Mutex::new(VideoInfo { native: SIZE, base: SIZE, size: SIZE, hevc: true, encoder: "fake".into(), ..Default::default() }),
            fps: AtomicU32::new(fps),
            kbps: AtomicU32::new(kbps),
            next_id: AtomicU32::new(1),
            key: AtomicBool::new(true),
            stop: AtomicBool::new(false),
            encoded: AtomicU32::new(0),
            office: self.1,
        });
        let (v2, link) = (v.clone(), self.0.clone());
        std::thread::spawn(move || v2.run(out, link));
        Ok(v)
    }
    fn input(&self) -> Option<Arc<dyn Input>> {
        None
    }
    fn stop(&self) {}
}

struct FakeVideo {
    info: Mutex<VideoInfo>,
    fps: AtomicU32,
    kbps: AtomicU32,
    next_id: AtomicU32,
    key: AtomicBool,
    stop: AtomicBool,
    encoded: AtomicU32,
    office: bool,
}

impl FakeVideo {
    /// A busy screen: every frame about its share of the bitrate, a keyframe five times that.
    fn run(&self, out: FrameOut, link: Arc<SessionLink>) {
        let begun = Instant::now();
        let mut next = begun;
        while !self.stop.load(Relaxed) && !link.stopped() {
            let fps = self.fps.load(Relaxed).max(1);
            next += Duration::from_micros(1_000_000 / fps as u64);
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
            // Like the encoders: no new capture while the last ones still wait to be sent.
            if out.backlog_us() > udp::BACKLOG_HOLD_US {
                continue;
            }
            let still = self.office && begun.elapsed().as_secs() % 5 != 0;
            if still && !self.key.load(Relaxed) && self.next_id.load(Relaxed) > 1 {
                std::thread::sleep(Duration::from_millis(200));
                next = Instant::now();
            }
            let id = self.next_id.fetch_add(1, Relaxed);
            let key = self.key.swap(false, Relaxed) || id == 1;
            let mean = self.kbps.load(Relaxed) as usize * 125 / fps as usize;
            let size = mean * (70 + (id as usize * 37) % 60) / 100 * if key { 5 } else { 1 };
            let size = if still && !key { 300 } else { size };
            let mut data = vec![id as u8; size.max(64)];
            let t = net::now_us();
            data[..8].copy_from_slice(&t.to_le_bytes());
            out.send_frame(data, key, t, t, id);
            self.encoded.fetch_add(1, Relaxed);
        }
    }
}

impl Video for FakeVideo {
    fn info(&self) -> VideoInfo {
        self.info.lock().unwrap().clone()
    }
    fn set_rate(&self, fps: u32, kbps: u32) {
        self.fps.store(fps, Relaxed);
        self.kbps.store(kbps, Relaxed);
    }
    fn resize(&self, size: (u32, u32), fps: u32, kbps: u32, announce: Box<dyn FnOnce(u32, bool) + Send>) -> anyhow::Result<()> {
        self.info.lock().unwrap().size = size;
        self.set_rate(fps, kbps);
        announce(self.next_id.load(Relaxed), false);
        self.key.store(true, Relaxed);
        Ok(())
    }
    fn request_keyframe(&self) {
        self.key.store(true, Relaxed);
    }
    fn take_stats(&self) -> VideoStats {
        let n = self.encoded.swap(0, Relaxed);
        VideoStats { captured: n, encoded: n, ..Default::default() }
    }
    fn stop(&self) {
        self.stop.store(true, Relaxed);
    }
}

/// (Good enough for 外网直连.)
const PASSWORD: &str = "k7m4qx2p";

fn params() -> Params {
    Params {
        second_screen: None,
        width: 0,
        height: 0,
        fps: 60,
        bitrate_kbps: 40_000,
        hevc: true,
        prefer_hevc: false,
        pyrowave: false,
        pyrowave_gpu: false,
        chroma_444: false,
        cursor_in_video: true,
        audio: false,
        clipboard: false,
        display_id: 0,
        password: PASSWORD.into(),
        keys: uulan_core::keymap::KeyMap::DIRECT,
        viewport: None,
        screen: None,
        regions: false,
        sharp_pointer: false,
        resume_privacy: false,
    }
}

#[derive(Debug, Default)]
struct Seen {
    /// Until the first picture.
    first_ms: f64,
    fps: f64,
    /// Capture to whole at the viewer.
    late_ms: [f64; 3],
    /// Times nothing new came for 100 ms, and the time that took in all.
    freezes: usize,
    frozen_ms: f64,
    keyframes_asked: u64,
    dropped: u64,
    /// The bitrate aimed for, on average, and how often it or the frame rate changed, per minute.
    mbit: f64,
    changes: f64,
}

/// `settle`: seconds left out of everything but `first_ms`.
fn watch(link: Option<Spec>, outside: bool, settle: f64, secs: f64) -> Seen {
    let opts = Options { port: 0, password: PASSWORD.into(), discovery: false, outside, ..Default::default() };
    let server = Server::start(Arc::new(FakeHost { office: false, ..Default::default() }), opts).unwrap();
    let t0 = Instant::now();
    let client = net::connect_over("127.0.0.1", server.port(), &params(), link).unwrap();
    look(&server, client, t0, settle, secs)
}

fn look(server: &Server, client: net::Client, t0: Instant, settle: f64, secs: f64) -> Seen {
    client.signal_video_ready();
    let mut s = Seen::default();
    let (mut late, mut last, mut n) = (Vec::new(), None::<Instant>, 0);
    let mut settled = false;
    let (mut aims, mut aim) = (Vec::new(), (0, 0));
    let trace = std::env::var_os("UULAN_FAR_LINK").is_some();
    let (mut half, mut worst, mut frames) = (Instant::now(), 0.0f64, 0);
    while t0.elapsed().as_secs_f64() < settle + secs {
        if !settled && t0.elapsed().as_secs_f64() >= settle {
            settled = true;
            client.stats.take();
        }
        if settled {
            let now = (client.stats.target_kbps.load(Relaxed), client.stats.target_fps.load(Relaxed));
            aims.push(now.0 as f64);
            s.changes += (std::mem::replace(&mut aim, now) != now && aims.len() > 1) as u32 as f64 * 60.0 / secs;
        }
        let Ok(f) = client.frames.recv_timeout(Duration::from_millis(50)) else { continue };
        let now = Instant::now();
        if trace {
            worst = worst.max((net::now_us() - u64::from_le_bytes(f.data[..8].try_into().unwrap())) as f64 / 1000.0);
            frames += 1;
            if half.elapsed().as_millis() >= 500 {
                let st = &client.stats;
                println!(
                    "{:5.1} s: {frames} frames, up to {worst:.0} ms late, target {:.1} Mbit/s, {} repaired, {} asked for, {} dropped",
                    t0.elapsed().as_secs_f64(),
                    st.target_kbps.load(Relaxed) as f64 / 1000.0,
                    st.repaired.load(Relaxed),
                    st.nacks.load(Relaxed),
                    st.dropped.load(Relaxed)
                );
                (half, worst, frames) = (Instant::now(), 0.0, 0);
            }
        }
        if last.is_none() {
            s.first_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        if settled {
            n += 1;
            late.push((net::now_us() - u64::from_le_bytes(f.data[..8].try_into().unwrap())) as f64 / 1000.0);
            let gap = last.map_or(0.0, |l| (now - l).as_secs_f64() * 1000.0);
            if gap > 100.0 {
                s.freezes += 1;
                s.frozen_ms += gap;
            }
        }
        last = Some(now);
    }
    // Still nothing at the end.
    let gap = last.map_or(secs * 1000.0, |l| l.elapsed().as_secs_f64() * 1000.0);
    if gap > 100.0 {
        s.freezes += 1;
        s.frozen_ms += gap;
    }
    late.sort_by(f64::total_cmp);
    if !late.is_empty() {
        s.late_ms = [0.5, 0.95, 0.99].map(|q| late[((late.len() - 1) as f64 * q) as usize]);
    }
    s.fps = n as f64 / secs;
    let st = client.stats.take();
    (s.keyframes_asked, s.dropped) = (st.keyframe_requests, st.dropped);
    s.mbit = aims.iter().sum::<f64>() / aims.len().max(1) as f64 / 1000.0;
    drop(client);
    server.disconnect();
    s
}

const LINKS: &[(&str, &str)] = &[
    ("同一局域网", ""),
    ("局域网 2% 丢包", "rtt=2,loss=2"),
    ("同城很近，按局域网", "rtt=8,loss=0.5,mbit=50"),
    ("同城很近", "rtt=8,loss=0.5,mbit=50"),
    ("同城很近 上行窄，按局域网", "rtt=8,loss=0.5,mbit=15"),
    ("同城很近 上行窄", "rtt=8,loss=0.5,mbit=15"),
    ("同城", "rtt=20,loss=0.5,mbit=50"),
    ("跨省", "rtt=50,loss=1,mbit=30"),
    ("跨省 上行窄", "rtt=50,loss=1,mbit=10"),
    ("跨省 丢包重", "rtt=60,loss=5,burst=2,mbit=30"),
    ("跨国", "rtt=120,loss=2,mbit=30"),
    ("跨洋", "rtt=200,loss=2,burst=2,mbit=20"),
    ("手机流量", "rtt=50,loss=1,mbit=12,low=5,jitter=8"),
    ("手机流量 很慢", "rtt=60,loss=2,mbit=3.5,jitter=8"),
    ("很差 窄", "rtt=80,loss=5,burst=2,mbit=1.5,jitter=10"),
    ("很差 丢包", "rtt=80,loss=12,burst=3,mbit=8,jitter=10"),
    ("很差 忽快忽慢", "rtt=80,loss=5,burst=2,mbit=6,low=1,jitter=10"),
];

#[test]
#[ignore = "takes half a minute; prints a table"]
fn table() {
    let secs = std::env::var("UULAN_FAR_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(15.0);
    // At the same time: each is a few percent of a core.
    // UULAN_FAR_LINK: only this one, and what happens on it every half second.
    let only = std::env::var("UULAN_FAR_LINK").ok();
    let runs: Vec<_> = LINKS
        .iter()
        .filter(|(name, _)| only.as_ref().is_none_or(|o| o.split('|').any(|o| o == *name)))
        .map(|(name, link)| {
            let link = (!link.is_empty()).then(|| Spec::parse(link).unwrap());
            let outside = !name.contains("局域网");
            (name, std::thread::spawn(move || watch(link, outside, 5.0, secs)))
        })
        .collect();
    println!("| 线路 | 首帧 ms | 帧率 | 延迟 中位/95%/99% ms | 卡顿次数 | 卡住 ms | 要关键帧 | 丢帧 | 目标 Mbit/s | 每分钟调整 |");
    for (name, r) in runs {
        let s = r.join().unwrap();
        let [a, b, c] = s.late_ms;
        println!(
            "| {name} | {:.0} | {:.1} | {a:.0} / {b:.0} / {c:.0} | {} | {:.0} | {} | {} | {:.1} | {:.0} |",
            s.first_ms, s.fps, s.freezes, s.frozen_ms, s.keyframes_asked, s.dropped, s.mbit, s.changes
        );
    }
}

/// 外网直连 as it is used: by the code of a computer never met before, and to a known one that isn't
/// where it was. Over the internet (iroh's servers), and with UULAN_P2P_FAR=1 through this network's
/// router.
#[test]
#[ignore = "needs the internet; prints what it saw"]
fn a_device_in_another_network_is_reached_through_its_door() {
    use uulan_core::{config, known};
    let dir = std::env::temp_dir().join(format!("uulan-door-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    config::set_config_dir(dir.clone());
    let opts = Options { port: 0, password: PASSWORD.into(), discovery: false, ..Default::default() };
    let server = Server::start(Arc::new(FakeHost { office: false, files: Some(Arc::new(Folder(dir.clone()))) }), opts).unwrap();
    let peer = Arc::new(std::sync::Mutex::new(None));
    let p = peer.clone();
    server.set_on_status(move |s| {
        if let Some(s) = s {
            *p.lock().unwrap() = Some(s.peer);
        }
    });
    let t = Instant::now();
    let code = uulan_core::code::Code::random();
    server.set_p2p(Some(&code)).unwrap();
    println!("door open after {} ms", t.elapsed().as_millis());

    // Never met. (The door needs a moment to be found.)
    std::thread::sleep(Duration::from_secs(6));
    let t = Instant::now();
    let stranger = net::connect(&code.address(), 47800, &params()).unwrap();
    println!("by its code after {} ms", t.elapsed().as_millis());
    assert!(stranger.info.p2p && stranger.info.encrypted);
    assert!(known::door(&code.address(), 47800).is_some());
    drop(stranger);
    server.set_password("1234");
    let easy = net::connect(&code.address(), 47800, &net::Params { password: "1234".into(), ..params() }).err().unwrap();
    assert!(easy.to_string().contains("密码太简单"), "{easy}");
    server.set_password(PASSWORD);

    // At home once.
    let home = net::connect("127.0.0.1", server.port(), &params()).unwrap();
    let door = home.info.door.clone();
    assert!(!door.id.is_empty() && !home.info.p2p);
    drop(home);
    // (Nobody has this address.)
    known::met("192.0.2.7", Some(std::net::Ipv4Addr::new(192, 0, 2, 7)), server.port(), "id", &[], &door);
    let wrong = net::Params { password: "no".into(), ..params() };
    println!("the wrong password: {}", net::connect("192.0.2.7", server.port(), &wrong).err().unwrap());
    let t0 = Instant::now();
    let client = net::connect("192.0.2.7", server.port(), &params()).unwrap();
    println!("connected after {} ms", t0.elapsed().as_millis());
    assert!(client.info.p2p && client.info.encrypted);
    // A file on its way beside the picture.
    let file = dir.join("20 MB");
    std::fs::write(&file, (0..20_000_000u32).map(|i| (i ^ i >> 9) as u8).collect::<Vec<_>>()).unwrap();
    let (tx, sent) = std::sync::mpsc::channel();
    let t = Instant::now();
    let ev = move |e| {
        if let FileEvent::Done { secs, .. } = e {
            let _ = tx.send(secs);
        }
    };
    let link = FileLink::connect(client.info.addr, client.info.token, Arc::new(files::default_dest), Arc::new(ev)).unwrap();
    println!("file connection after {} ms", t.elapsed().as_millis());
    assert!(link.send(vec![file.clone()]));
    let s = look(&server, client, Instant::now(), 0.5, 12.0);
    println!("20 MB sent in {:.1} s", sent.try_recv().unwrap());
    assert!(std::fs::read(dir.join("saved/20 MB")).unwrap() == std::fs::read(&file).unwrap());
    let t = Instant::now();
    let again = net::connect("192.0.2.7", server.port(), &params()).unwrap();
    println!("connected again after {} ms", t.elapsed().as_millis());
    assert!(again.info.p2p);
    drop(again);
    let from = peer.lock().unwrap().clone().unwrap_or_default();
    println!("the host saw a viewer {}", from.trim_start_matches(|c: char| c.is_ascii_hexdigit() || ".:".contains(c)));
    println!("{s:.1?}");
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(from.ends_with("（外网直连）") && s.fps > 58.0, "{from} {s:?}");
}

/// Trains of packets show what the link carries before the picture needs it.
#[test]
fn a_far_link_is_measured_at_once() {
    let opts = Options { port: 0, password: PASSWORD.into(), discovery: false, ..Default::default() };
    let server = Server::start(Arc::new(FakeHost { office: true, ..Default::default() }), opts).unwrap();
    let link = Spec::parse("rtt=30,mbit=100").unwrap();
    let client = net::connect_over("127.0.0.1", server.port(), &params(), Some(link)).unwrap();
    client.signal_video_ready();
    let t0 = Instant::now();
    // The picture alone would take ten seconds, and longer when it is still. (A computer that is busy
    // itself, as in CI, rightly stops at what the first train proved.)
    while client.stats.target_kbps.load(Relaxed) < 15_000 {
        assert!(t0.elapsed() < Duration::from_secs(4), "{} kbps", client.stats.target_kbps.load(Relaxed));
        let _ = client.frames.recv_timeout(Duration::from_millis(20));
    }
}

/// How soon the bitrate is what the link carries: always something moving, and mostly still.
#[test]
#[ignore = "takes half a minute; prints a table"]
fn how_soon() {
    const AT: [f64; 7] = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0];
    let run = |office: bool, link: Spec| {
        let opts = Options { port: 0, password: PASSWORD.into(), discovery: false, ..Default::default() };
        let server = Server::start(Arc::new(FakeHost { office, ..Default::default() }), opts).unwrap();
        let t0 = Instant::now();
        let client = net::connect_over("127.0.0.1", server.port(), &params(), Some(link)).unwrap();
        client.signal_video_ready();
        let mut seen = Vec::new();
        while seen.len() < AT.len() {
            let _ = client.frames.recv_timeout(Duration::from_millis(20));
            if t0.elapsed().as_secs_f64() >= AT[seen.len()] {
                seen.push(client.stats.target_kbps.load(Relaxed) as f64 / 1000.0);
            }
        }
        drop(client);
        server.disconnect();
        seen
    };
    let only = std::env::var("UULAN_FAR_LINK").ok();
    let runs: Vec<_> = LINKS
        .iter()
        .skip(2)
        .filter(|(name, _)| only.as_ref().is_none_or(|o| o.split('|').any(|o| o == *name)))
        .flat_map(|(name, link)| [false, true].map(|office| (name, office, Spec::parse(link).unwrap())))
        .map(|(name, office, link)| (name, office, std::thread::spawn(move || run(office, link))))
        .collect();
    println!("| 线路 | 画面 | 目标 Mbit/s，连上后 {} s |", AT.map(|t| t.to_string()).join(" / "));
    for (name, office, r) in runs {
        let seen: Vec<_> = r.join().unwrap().iter().map(|m| format!("{m:.1}")).collect();
        println!("| {name} | {} | {} |", if office { "时动时静" } else { "一直在动" }, seen.join(" / "));
    }
}
