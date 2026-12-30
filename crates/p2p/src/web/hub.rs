//! The sockets that browsers come in on, and what comes in: WebRTC's address checks (ICE, answered
//! here and never asked: "ice-lite") and the connections themselves, each handed to its `peer`.
//!
//! All sockets take the same names and passwords, so a browser may try any number of them with any
//! number of its own: whatever gets through is one of its connections.

use super::peer;
use crate::{stun, tcp, Inside};
use anyhow::{Context, Result};
use ring::hmac;
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, BufReader};
use tokio::net::{TcpStream, UdpSocket};
use tokio::sync::mpsc;
use tokio::time::timeout;

/// Connections at a time. A page tries several at once and drops all but one.
const PEERS: usize = 40;
/// Packets that wait for a peer.
const WAITING: usize = 1024;
/// A socket nobody uses is closed after so long.
const UNUSED: Duration = Duration::from_secs(4);
/// Where a browser was heard from is forgotten after so long without a word.
const QUIET: Duration = Duration::from_secs(60);

enum Line {
    Udp(UdpSocket),
    /// Each packet after its length (RFC 4571), as over ours.
    Tcp(mpsc::Sender<Vec<u8>>),
}

pub struct Sock {
    line: Line,
    id: usize,
    /// A browser got through to it.
    pub heard: AtomicBool,
}

impl Sock {
    fn new(line: Line) -> Arc<Sock> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Arc::new(Sock { line, id: NEXT.fetch_add(1, Relaxed), heard: AtomicBool::new(false) })
    }

    pub async fn send(&self, b: &[u8], to: SocketAddr) {
        match &self.line {
            Line::Udp(s) => drop(s.send_to(b, to).await),
            // (Full: lost, as in a router.)
            Line::Tcp(s) => drop(s.try_send(tcp::framed(b))),
        }
    }

    /// Only for the router here to let answers from there in.
    pub fn opens(&self, b: &[u8], to: SocketAddr) {
        if let Line::Udp(s) = &self.line {
            let _ = s.try_send_to(b, to);
        }
    }

    /// Its packets end after so many routers.
    pub fn hops(&self, n: u32) {
        if let Line::Udp(s) = &self.line {
            let _ = s.set_ttl(n);
        }
    }
}

/// A packet for a peer: from where, on which socket.
pub struct Got {
    pub on: Arc<Sock>,
    pub from: SocketAddr,
    pub packet: Vec<u8>,
}

struct Heard {
    /// Which of the browser's connections it is (its ICE name).
    who: Vec<u8>,
    at: Instant,
}

pub struct Hub {
    /// The ICE name and password.
    pub name: String,
    password: String,
    key: hmac::Key,
    pub dtls: peer::Identity,
    pub inside: Arc<dyn Inside>,
    heard: Mutex<HashMap<(usize, SocketAddr), Heard>>,
    peers: Mutex<HashMap<Vec<u8>, mpsc::Sender<Got>>>,
}

impl Hub {
    pub fn new(inside: Arc<dyn Inside>) -> Result<Arc<Hub>> {
        let (name, password) = (word(8)?, word(24)?);
        let key = hmac::Key::new(hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY, password.as_bytes());
        Ok(Arc::new(Hub { name, password, key, dtls: peer::Identity::new()?, inside, heard: Mutex::default(), peers: Mutex::default() }))
    }

    pub fn password(&self) -> &str {
        &self.password
    }

    /// Browsers can come in on `s` from now on, until nobody holds what is returned.
    pub fn listen(self: &Arc<Self>, s: UdpSocket) -> Arc<Sock> {
        let _ = socket2::SockRef::from(&s).set_send_buffer_size(2 << 20);
        let sock = Sock::new(Line::Udp(s));
        let (hub, on) = (self.clone(), sock.clone());
        tokio::spawn(async move {
            let Line::Udp(s) = &on.line else { return };
            let mut b = vec![0u8; 2048];
            let mut looked = Instant::now();
            loop {
                if looked.elapsed() > UNUSED {
                    if Arc::strong_count(&on) == 1 {
                        break;
                    }
                    looked = Instant::now();
                }
                match timeout(UNUSED, s.recv_from(&mut b)).await {
                    Ok(Ok((n, from))) => hub.packet(&on, from, &b[..n]).await,
                    // (Windows: an earlier packet found nobody.)
                    Ok(Err(e)) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
                    // (That network is gone, or something passing.)
                    Ok(Err(_)) => tokio::time::sleep(Duration::from_millis(50)).await,
                    Err(_) => {}
                }
            }
            hub.gone(&on);
        });
        sock
    }

    /// One that is connected to a browser at `from`, over TCP.
    pub fn stream(self: &Arc<Self>, s: TcpStream, from: SocketAddr) {
        let _ = s.set_nodelay(true);
        let (rx, tx) = s.into_split();
        let (out, going) = mpsc::channel(tcp::QUEUE);
        tokio::spawn(tcp::send_all(going, tx));
        let (hub, on) = (self.clone(), Sock::new(Line::Tcp(out)));
        tokio::spawn(async move {
            let mut rx = BufReader::with_capacity(64 << 10, rx);
            let mut next = async || {
                let mut p = vec![0; rx.read_u16().await? as usize];
                rx.read_exact(&mut p).await?;
                std::io::Result::Ok(p)
            };
            while let Ok(Ok(p)) = timeout(QUIET, next()).await {
                if p.len() > tcp::LONGEST {
                    break;
                }
                hub.packet(&on, from, &p).await;
            }
            hub.gone(&on);
        });
    }

    fn gone(&self, s: &Sock) {
        self.heard.lock().unwrap().retain(|(id, _), _| *id != s.id);
    }

    async fn packet(self: &Arc<Self>, on: &Arc<Sock>, from: SocketAddr, p: &[u8]) {
        match p.first() {
            Some(0..=3) => {
                let Some(check) = Check::read(p, &self.name, &self.key) else { return };
                if !on.heard.swap(true, Relaxed) {
                    // (It may have been set to open the router only.)
                    on.hops(64);
                }
                on.send(&check.answer(from, &self.key), from).await;
                let mut heard = self.heard.lock().unwrap();
                if heard.len() > 4096 {
                    heard.retain(|_, h| h.at.elapsed() < QUIET);
                }
                heard.insert((on.id, from), Heard { who: check.who.to_vec(), at: Instant::now() });
            }
            // DTLS.
            Some(20..=63) => {
                let Some(who) = self.heard.lock().unwrap().get(&(on.id, from)).map(|h| h.who.clone()) else { return };
                let got = Got { on: on.clone(), from, packet: p.to_vec() };
                let Some(to) = self.peer(who) else { return };
                // (Full: lost, as on the way.)
                let _ = to.try_send(got);
            }
            _ => {}
        }
    }

    fn peer(self: &Arc<Self>, who: Vec<u8>) -> Option<mpsc::Sender<Got>> {
        let mut peers = self.peers.lock().unwrap();
        if let Some(p) = peers.get(&who) {
            return Some(p.clone());
        }
        if peers.len() >= PEERS {
            return None;
        }
        let (tx, rx) = mpsc::channel(WAITING);
        peers.insert(who.clone(), tx.clone());
        let hub = self.clone();
        tokio::spawn(async move {
            if let Err(why) = peer::run(&hub, rx).await {
                hub.inside.log(&format!("web: a connection ended: {why:#}"));
            }
            // (Some time after, so that what is still on the way doesn't look like a new one.)
            tokio::time::sleep(Duration::from_secs(2)).await;
            hub.peers.lock().unwrap().remove(&who);
        });
        Some(tx)
    }
}

/// `n` characters that ICE takes.
fn word(n: usize) -> Result<String> {
    const OF: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b = vec![0u8; n];
    getrandom::fill(&mut b).context("random numbers")?;
    Ok(b.iter().map(|b| OF[(b % 64) as usize] as char).collect())
}

/// A browser's question whether its packets get here (STUN, RFC 8489 and 8445).
struct Check<'a> {
    id: [u8; 12],
    who: &'a [u8],
}

const USERNAME: u16 = 0x0006;
const INTEGRITY: u16 = 0x0008;
const XOR_ADDRESS: u16 = 0x0020;
const FINGERPRINT: u16 = 0x8028;

impl Check<'_> {
    /// None: it's something else, or not for `name` with this key.
    fn read<'a>(p: &'a [u8], name: &str, key: &hmac::Key) -> Option<Check<'a>> {
        let (head, body) = p.split_at_checked(20)?;
        if head[..2] != [0, 1] || head[4..8] != stun::COOKIE {
            return None;
        }
        let mut who = None;
        let mut at = 0;
        while let Some(&[k0, k1, l0, l1]) = body.get(at..at + 4) {
            let len = u16::from_be_bytes([l0, l1]) as usize;
            let value = body.get(at + 4..at + 4 + len)?;
            match u16::from_be_bytes([k0, k1]) {
                USERNAME => who = Some(value.strip_prefix(name.as_bytes())?.strip_prefix(b":")?),
                INTEGRITY => {
                    // Over all before it, as if the message ended after it.
                    let mut said = p[..20 + at].to_vec();
                    said[2..4].copy_from_slice(&(at as u16 + 24).to_be_bytes());
                    hmac::verify(key, &said, value).ok()?;
                    return Some(Check { id: head[8..20].try_into().unwrap(), who: who? });
                }
                _ => {}
            }
            at += 4 + len.next_multiple_of(4);
        }
        None
    }

    fn answer(&self, from: SocketAddr, key: &hmac::Key) -> Vec<u8> {
        let mut m = [&[1, 1, 0, 0], &stun::COOKIE[..], &self.id].concat();
        let hide = [&stun::COOKIE[..], &self.id].concat();
        let port = (from.port() ^ 0x2112).to_be_bytes();
        let (family, ip) = match from.ip().to_canonical() {
            IpAddr::V4(a) => (1, a.octets().to_vec()),
            IpAddr::V6(a) => (2, a.octets().to_vec()),
        };
        let ip = ip.iter().zip(&hide).map(|(a, b)| a ^ b);
        let value: Vec<u8> = [0, family, port[0], port[1]].into_iter().chain(ip).collect();
        attribute(&mut m, XOR_ADDRESS, &value);
        length(&mut m, 24);
        let tag = hmac::sign(key, &m);
        attribute(&mut m, INTEGRITY, tag.as_ref());
        length(&mut m, 8);
        let sum = crc32(&m) ^ 0x5354_554E;
        attribute(&mut m, FINGERPRINT, &sum.to_be_bytes());
        m
    }
}

fn attribute(m: &mut Vec<u8>, kind: u16, value: &[u8]) {
    m.extend(kind.to_be_bytes());
    m.extend((value.len() as u16).to_be_bytes());
    m.extend(value);
    m.resize(m.len().next_multiple_of(4), 0);
}

/// The length in the header, once `more` bytes follow what is there.
fn length(m: &mut [u8], more: usize) {
    let len = (m.len() - 20 + more) as u16;
    m[2..4].copy_from_slice(&len.to_be_bytes());
}

fn crc32(b: &[u8]) -> u32 {
    !b.iter().fold(!0u32, |c, b| (0..8).fold(c ^ *b as u32, |c, _| c >> 1 ^ 0xEDB8_8320 & (c & 1).wrapping_neg()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The example of RFC 5769, 2.1 and 2.2.
    #[test]
    fn a_check_and_its_answer() {
        let key = hmac::Key::new(hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY, b"VOkJxbRl1RmTxUk/WvJxBt");
        let hex = |s: &str| -> Vec<u8> {
            let s: String = s.split_whitespace().collect();
            (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
        };
        let ask = hex("000100582112a442b7e7a701bc34d686fa87dfae802200105354554e207465737420636c69656e74002400046e0001ff80290008932ff9b151263b36\
             000600096576746a3a68367659202020000800149aeaa70cbfd8cb56781ef2b5b2d3f249c1b571a280280004e57a3bcf");
        let check = Check::read(&ask, "evtj", &key).unwrap();
        assert_eq!(check.who, b"h6vY");
        assert!(Check::read(&ask, "other", &key).is_none());
        let mut changed = ask.clone();
        changed[30] ^= 1;
        assert!(Check::read(&changed, "evtj", &key).is_none());
        assert!((0..ask.len() - 8).all(|n| Check::read(&ask[..n], "evtj", &key).is_none()));

        let got = check.answer("192.0.2.1:32853".parse().unwrap(), &key);
        // (The RFC's has a SOFTWARE attribute too.)
        assert_eq!(got[20..32], hex("00200008 0001a147 e112a643")[..]);
        assert_eq!(got.len(), 20 + 12 + 24 + 8);
        let sum = u32::from_be_bytes(got[got.len() - 4..].try_into().unwrap());
        assert_eq!(sum, crc32(&got[..got.len() - 8]) ^ 0x5354_554E);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
