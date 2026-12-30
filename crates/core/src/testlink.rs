//! A stand-in for a far link, to test and feel one without leaving the LAN: relays on this computer
//! that the viewer connects through, which delay, drop and queue what passes.
//!
//! `UULAN_LINK=rtt=100,loss=2,mbit=20` puts every connection of a viewer through one. Keys (all
//! optional): `rtt` ms, `loss` percent (each way), `burst` packets lost in a row on average,
//! `mbit` the host's upload, `queue` ms its router holds before dropping, `jitter` ms, `low` what the
//! upload falls to for 10 s in every 30 (mobile data).

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    pub rtt_ms: f64,
    /// Percent.
    pub loss: f64,
    pub burst: f64,
    /// 0: no limit.
    pub mbit: f64,
    pub queue_ms: f64,
    pub jitter_ms: f64,
    /// Mbit/s, 0: always `mbit`.
    pub low: f64,
}

impl Default for Spec {
    fn default() -> Self {
        Spec { rtt_ms: 0.0, loss: 0.0, burst: 1.0, mbit: 0.0, queue_ms: 150.0, jitter_ms: 0.0, low: 0.0 }
    }
}

impl Spec {
    pub fn parse(s: &str) -> Option<Spec> {
        let mut spec = Spec::default();
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (k, v) = part.split_once('=')?;
            let v: f64 = v.trim().parse().ok().filter(|v: &f64| v.is_finite() && *v >= 0.0)?;
            match k.trim() {
                "rtt" => spec.rtt_ms = v,
                "loss" => spec.loss = v,
                "burst" => spec.burst = v.max(1.0),
                "mbit" => spec.mbit = v,
                "queue" => spec.queue_ms = v,
                "jitter" => spec.jitter_ms = v,
                "low" => spec.low = v,
                _ => return None,
            }
        }
        Some(spec)
    }

    pub fn from_env() -> Option<Spec> {
        Spec::parse(&std::env::var("UULAN_LINK").ok()?)
    }
}

/// One direction: when each packet comes out at the other end, if it does.
struct Way {
    spec: Spec,
    /// Whether `mbit` applies.
    narrow: bool,
    began: Instant,
    free_at: Instant,
    last_out: Instant,
    losing: bool,
    rng: u64,
}

impl Way {
    fn new(spec: Spec, narrow: bool, seed: u64) -> Way {
        Way { spec, narrow, began: Instant::now(), free_at: Instant::now(), last_out: Instant::now(), losing: false, rng: seed | 1 }
    }

    fn random(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 / (1u64 << 53) as f64
    }

    fn lost(&mut self) -> bool {
        let p = (self.spec.loss / 100.0).min(0.95);
        let leave = 1.0 / self.spec.burst;
        let r = self.random();
        self.losing = if self.losing { r >= leave } else { r < p * leave / (1.0 - p) };
        self.losing
    }

    /// `reliable`: TCP, which is only delayed.
    fn out_at(&mut self, bytes: usize, reliable: bool) -> Option<Instant> {
        let now = Instant::now();
        let mut at = now;
        if self.narrow && self.spec.mbit > 0.0 {
            let start = self.free_at.max(now);
            if !reliable && (start - now).as_secs_f64() * 1000.0 > self.spec.queue_ms {
                return None;
            }
            let low = self.spec.low > 0.0 && self.began.elapsed().as_secs() % 30 >= 20;
            let mbit = if low { self.spec.low } else { self.spec.mbit };
            at = start + Duration::from_secs_f64(bytes as f64 * 8.0 / (mbit * 1e6));
            self.free_at = at;
        }
        if !reliable && self.lost() {
            return None;
        }
        let jitter = self.random() * self.spec.jitter_ms;
        at += Duration::from_secs_f64((self.spec.rtt_ms / 2.0 + jitter) / 1000.0);
        // In order, as on nearly every real path.
        self.last_out = self.last_out.max(at);
        Some(self.last_out)
    }
}

/// Takes things out at their time.
fn deliver<T>(rx: Receiver<(Instant, T)>, mut out: impl FnMut(T) -> bool) {
    while let Ok((at, x)) = rx.recv() {
        let wait = at.saturating_duration_since(Instant::now());
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        if !out(x) {
            return;
        }
    }
}

/// The relays of one connection; they stop when it is dropped.
pub struct Link {
    spec: Spec,
    stop: Arc<AtomicBool>,
    down: Arc<Mutex<Way>>,
    up: Arc<Mutex<Way>>,
}

impl Link {
    pub fn new(spec: Spec) -> Link {
        Link {
            spec,
            stop: Arc::default(),
            down: Arc::new(Mutex::new(Way::new(spec, true, 0x9E37_79B9_7F4A_7C15))),
            up: Arc::new(Mutex::new(Way::new(spec, false, 0x2545_F491_4F6C_DD1D))),
        }
    }

    pub fn spec(&self) -> Spec {
        self.spec
    }

    /// Where to connect to reach `to` over the link.
    pub fn tcp(&self, to: SocketAddr) -> std::io::Result<SocketAddr> {
        let l = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        l.set_nonblocking(true)?;
        let at = l.local_addr()?;
        let (stop, down, up) = (self.stop.clone(), self.down.clone(), self.up.clone());
        std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                let Ok((near, _)) = l.accept() else {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                };
                let _ = near.set_nonblocking(false);
                let Ok(far) = TcpStream::connect_timeout(&to, Duration::from_secs(5)) else { continue };
                let _ = (near.set_nodelay(true), far.set_nodelay(true));
                if let (Ok(n), Ok(f)) = (near.try_clone(), far.try_clone()) {
                    relay_tcp(near, f, up.clone());
                    relay_tcp(far, n, down.clone());
                }
            }
        });
        Ok(at)
    }

    /// Where to send packets for `to`; answers come from there too.
    pub fn udp(&self, to: SocketAddr) -> std::io::Result<SocketAddr> {
        let near = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0))?;
        let at = near.local_addr()?;
        // The viewer receives on one socket and sends the pointer from another: one way out each,
        // so the host tells them apart.
        let outs: Arc<Mutex<Vec<(SocketAddr, UdpSocket)>>> = Arc::default();
        near.set_read_timeout(Some(Duration::from_millis(100)))?;
        let (stop, down, up) = (self.stop.clone(), self.down.clone(), self.up.clone());
        std::thread::spawn(move || {
            let mut buf = [0u8; 2048];
            let (tx, rx) = channel::<(Instant, (Vec<u8>, UdpSocket))>();
            std::thread::spawn(move || {
                deliver(rx, move |(p, s)| {
                    let _ = s.send_to(&p, to);
                    true
                })
            });
            while !stop.load(Relaxed) {
                let Ok((n, from)) = near.recv_from(&mut buf) else { continue };
                let mut outs = outs.lock().unwrap();
                if !outs.iter().any(|(a, _)| *a == from) {
                    let Ok(s) = UdpSocket::bind(("0.0.0.0", 0)) else { continue };
                    let _ = s.set_read_timeout(Some(Duration::from_millis(100)));
                    if let (Ok(far), Ok(near)) = (s.try_clone(), near.try_clone()) {
                        relay_back(far, near, from, down.clone(), stop.clone());
                    }
                    outs.push((from, s));
                }
                let s = &outs.iter().find(|(a, _)| *a == from).unwrap().1;
                if let (Some(t), Ok(s)) = (up.lock().unwrap().out_at(n + 28, false), s.try_clone()) {
                    let _ = tx.send((t, (buf[..n].to_vec(), s)));
                }
            }
        });
        Ok(at)
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
    }
}

fn relay_back(far: UdpSocket, near: UdpSocket, to: SocketAddr, way: Arc<Mutex<Way>>, stop: Arc<AtomicBool>) {
    let (tx, rx): (Sender<(Instant, Vec<u8>)>, _) = channel();
    std::thread::spawn(move || {
        deliver(rx, move |p| {
            let _ = near.send_to(&p, to);
            true
        })
    });
    std::thread::spawn(move || {
        crate::net::raise_thread_priority();
        let mut buf = [0u8; 2048];
        while !stop.load(Relaxed) {
            let Ok((n, _)) = far.recv_from(&mut buf) else { continue };
            if let Some(t) = way.lock().unwrap().out_at(n + 28, false) {
                let _ = tx.send((t, buf[..n].to_vec()));
            }
        }
    });
}

fn relay_tcp(mut from: TcpStream, mut to: TcpStream, way: Arc<Mutex<Way>>) {
    let (tx, rx) = channel::<(Instant, Vec<u8>)>();
    std::thread::spawn(move || {
        deliver(rx, |p| to.write_all(&p).is_ok());
        let _ = to.shutdown(std::net::Shutdown::Both);
    });
    std::thread::spawn(move || {
        let mut buf = vec![0u8; 16 << 10];
        while let Ok(n @ 1..) = from.read(&mut buf) {
            let Some(t) = way.lock().unwrap().out_at(n, true) else { break };
            if tx.send((t, buf[..n].to_vec())).is_err() {
                break;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_link_by_its_numbers() {
        let s = Spec::parse("rtt=100, loss=2,mbit=20").unwrap();
        assert_eq!((s.rtt_ms, s.loss, s.mbit, s.burst), (100.0, 2.0, 20.0, 1.0));
        assert!(Spec::parse("rtt=100;loss=2").is_none() && Spec::parse("speed=3").is_none());
        // Lost as often as asked for, also in bursts.
        for burst in [1.0, 4.0] {
            let mut w = Way::new(Spec { loss: 5.0, burst, ..Default::default() }, false, 77);
            let lost = (0..200_000).filter(|_| w.lost()).count() as f64 / 2_000.0;
            assert!((4.5..5.5).contains(&lost), "{lost} % in bursts of {burst}");
        }
    }
}
