//! Encrypted sessions. The two ends agree on a key with SPAKE2 from the password: nobody on the
//! way can read or change what follows, a recording of it can't be tried against passwords, and
//! whoever pretends to be the host doesn't learn the password. One wrong password costs one
//! connection, which the host counts.
//!
//! ```text
//! viewer                                 host
//! T_SECURE  version, SPAKE2 half    ->
//!                                   <-   T_SECURE  version, SPAKE2 half
//! T_HELLO   (sealed, no password)   ->                   it opens: the password was right
//!                                   <-   T_HELLO_ACK (sealed)
//! ```
//!
//! From then on every message and packet is sealed with AES-256-GCM, each connection and
//! direction with its own key. The host says nothing that depends on the password before the viewer
//! has proved it knows it. A refusal may come unsealed at any point before that.

use crate::crypt::{self, Aead, Prk, Rng};
use spake2::{Ed25519Group, Identity, Password, Spake2};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

pub const SECURE_VERSION: u8 = 1;
pub(crate) use crate::crypt::TAG;
/// A sealed UDP packet: the 8-byte header as it is, a counter, the rest sealed, the tag.
pub const PACKET_OVERHEAD: usize = 8 + TAG;
const NONCE: usize = 16;

/// This side's half of the exchange, waiting for the other's.
pub struct Half {
    state: Spake2<Ed25519Group>,
    mine: Vec<u8>,
    host: bool,
}

impl Half {
    pub fn new(password: &[u8], host: bool) -> Half {
        let (viewer_id, host_id) = (Identity::new(b"uulan viewer"), Identity::new(b"uulan host"));
        let pw = Password::new(password);
        let start = if host { Spake2::<Ed25519Group>::start_b_with_rng } else { Spake2::<Ed25519Group>::start_a_with_rng };
        let (state, half) = start(&pw, &viewer_id, &host_id, Rng);
        Half { state, mine: [&[SECURE_VERSION][..], &half].concat(), host }
    }

    /// The T_SECURE message to send.
    pub fn message(&self) -> &[u8] {
        &self.mine
    }

    /// The keys, once the other side's T_SECURE is here. None: that isn't one. Whether both have the
    /// same password shows only when the first sealed message is opened.
    pub fn finish(self, theirs: &[u8]) -> Option<Keys> {
        if theirs.first() != Some(&SECURE_VERSION) {
            return None;
        }
        let shared = self.state.finish(&theirs[1..]).ok()?;
        // Bound to everything said so far.
        let (viewer, host) = if self.host { (theirs, &self.mine[..]) } else { (&self.mine[..], theirs) };
        let said = crypt::sha256(&[&(viewer.len() as u32).to_le_bytes(), viewer, host].concat());
        Some(Keys(Prk::extract(&said, &shared)))
    }
}

/// What every key of a session comes from.
#[derive(Clone)]
pub struct Keys(Prk);

impl std::fmt::Debug for Keys {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("Keys")
    }
}

/// Which way something goes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Viewer,
    Host,
}

impl Side {
    fn other(self) -> Side {
        match self {
            Side::Viewer => Side::Host,
            Side::Host => Side::Viewer,
        }
    }
    fn name(self) -> &'static [u8] {
        match self {
            Side::Viewer => b" from viewer",
            Side::Host => b" from host",
        }
    }
}

impl Keys {
    fn derive(&self, label: &[&[u8]]) -> [u8; 32] {
        self.0.expand(label)
    }

    fn pair(&self, what: &[&[u8]], side: Side) -> (Sealer, Opener) {
        let key = |s: Side| self.derive(&[what, &[s.name()]].concat());
        (Sealer::new(&key(side)), Opener::new(&key(side.other())))
    }

    /// The control connection, for this side of it: to seal with, to open with. (Once per session, like
    /// `packets`: a second `Sealer` would use the same numbers again.)
    pub fn control(&self, side: Side) -> (Sealer, Opener) {
        self.pair(&[b"uulan control"], side)
    }

    pub fn packets(&self, side: Side) -> (Sealer, Opener) {
        self.pair(&[b"uulan packets"], side)
    }

    /// The viewer's FILE_HELLO for the session with `token`: the token, a nonce, and the proof that
    /// it is this session's viewer (the token alone is in every packet for all to see).
    pub fn file_hello(&self, token: u32) -> (Vec<u8>, FileNonce) {
        let nonce = random_nonce();
        let mut m = token.to_le_bytes().to_vec();
        m.extend_from_slice(&nonce);
        let proof = crypt::hmac(&self.derive(&[b"uulan file hello"]), &m);
        m.extend_from_slice(&proof);
        (m, FileNonce(nonce))
    }

    /// The host's check of it.
    pub fn check_file_hello(&self, body: &[u8]) -> Option<FileNonce> {
        let (m, proof) = body.split_at_checked(4 + NONCE)?;
        let ok = crypt::hmac_is(&self.derive(&[b"uulan file hello"]), m, proof);
        ok.then(|| FileNonce(m[4..].try_into().unwrap()))
    }

    /// A file connection has keys of its own, from a nonce of each side.
    pub fn files(&self, viewer: &FileNonce, host: &FileNonce, side: Side) -> (Sealer, Opener) {
        self.pair(&[b"uulan files", &viewer.0, &host.0], side)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileNonce(pub [u8; NONCE]);

impl FileNonce {
    pub fn new() -> FileNonce {
        FileNonce(random_nonce())
    }

    pub fn read(b: &[u8]) -> Option<FileNonce> {
        Some(FileNonce(b.get(..NONCE)?.try_into().ok()?))
    }
}

impl Default for FileNonce {
    fn default() -> Self {
        Self::new()
    }
}

/// From the system's random numbers.
pub fn random<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    crypt::fill(&mut b);
    b
}

fn random_nonce() -> [u8; NONCE] {
    random()
}

fn nonce(n: u64) -> crypt::Nonce {
    let mut b = [0u8; 12];
    b[4..].copy_from_slice(&n.to_le_bytes());
    b
}

/// Seals with one key; every message gets the next number, whichever thread sends it.
pub struct Sealer {
    key: Aead,
    next: AtomicU64,
}

impl Sealer {
    fn new(key: &[u8; 32]) -> Sealer {
        Sealer { key: Aead::new(key), next: AtomicU64::new(0) }
    }

    /// `packet` (a UDP packet with its 8-byte header) sealed, into `out`.
    pub fn packet(&self, packet: &[u8], out: &mut Vec<u8>) {
        let n = self.next.fetch_add(1, Relaxed);
        let (header, body) = packet.split_at(8);
        out.clear();
        out.extend_from_slice(header);
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(body);
        let tag = self.key.seal(nonce(n), header, &mut out[16..]);
        out.extend_from_slice(&tag);
    }

    /// A `frame_msg` sealed; sent in the order they were sealed in.
    pub(crate) fn message(&self, mut frame: Vec<u8>) -> Vec<u8> {
        let n = self.next.fetch_add(1, Relaxed);
        let tag = self.key.seal(nonce(n), &[], &mut frame[4..]);
        frame.extend_from_slice(&tag);
        let len = (frame.len() - 4) as u32;
        frame[..4].copy_from_slice(&len.to_le_bytes());
        frame
    }
}

/// Opens what the other side's `Sealer` sealed.
pub struct Opener {
    key: Aead,
    next: u64,
    seen: Window,
}

impl Opener {
    fn new(key: &[u8; 32]) -> Opener {
        Opener { key: Aead::new(key), next: 0, seen: Window::default() }
    }

    /// The packet as it was, in place. None: not from the other side, changed on the way, or one
    /// that came before.
    pub fn packet<'a>(&mut self, p: &'a mut [u8]) -> Option<&'a [u8]> {
        if p.len() < 8 + PACKET_OVERHEAD {
            return None;
        }
        let n = u64::from_le_bytes(p[8..16].try_into().unwrap());
        if !self.seen.is_new(n) {
            return None;
        }
        let header: [u8; 8] = p[..8].try_into().unwrap();
        let len = self.key.open(nonce(n), &header, &mut p[16..])?;
        self.seen.add(n);
        // The header again, right before what follows it.
        p[8..16].copy_from_slice(&header);
        Some(&p[8..16 + len])
    }

    pub(crate) fn message(&mut self, mut body: Vec<u8>) -> Option<Vec<u8>> {
        let len = self.key.open(nonce(self.next), &[], &mut body)?;
        self.next += 1;
        body.truncate(len);
        Some(body)
    }
}

/// The numbers of the last packets (up to `Window::SPAN` back): each is taken once.
struct Window {
    /// One more than the highest.
    end: u64,
    bits: [u64; 64],
}

impl Default for Window {
    fn default() -> Self {
        Window { end: 0, bits: [0; 64] }
    }
}

impl Window {
    /// The oldest block is being cleared as numbers go up.
    const SPAN: u64 = 63 * 64;

    fn is_new(&self, n: u64) -> bool {
        if n >= self.end {
            return n < u64::MAX;
        }
        self.end - n <= Self::SPAN && self.bits[(n / 64 % 64) as usize] & 1 << (n % 64) == 0
    }

    fn add(&mut self, n: u64) {
        if n >= self.end {
            // The blocks from the one after the highest's up to this one's start empty.
            let first = self.end.div_ceil(64);
            for b in first.max((n / 64).saturating_sub(63))..=n / 64 {
                self.bits[(b % 64) as usize] = 0;
            }
            self.end = n + 1;
        }
        self.bits[(n / 64 % 64) as usize] |= 1 << (n % 64);
    }
}

/// The keys of this viewer's running sessions by their token, for the file connections: those are
/// opened by the platform's code, which knows the token.
static SESSIONS: Mutex<Vec<(u32, Keys)>> = Mutex::new(Vec::new());

pub fn session_started(token: u32, keys: &Keys) {
    let mut s = SESSIONS.lock().unwrap();
    s.retain(|(t, _)| *t != token);
    s.push((token, keys.clone()));
    if s.len() > 32 {
        s.remove(0);
    }
}

pub fn session_keys(token: u32) -> Option<Keys> {
    SESSIONS.lock().unwrap().iter().find(|(t, _)| *t == token).map(|(_, k)| k.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::frame_msg;
    use crate::proto::T_HELLO;

    fn agree(viewer: &str, host: &str) -> (Keys, Keys) {
        let (v, h) = (Half::new(viewer.as_bytes(), false), Half::new(host.as_bytes(), true));
        let (to_host, to_viewer) = (v.message().to_vec(), h.message().to_vec());
        (v.finish(&to_viewer).unwrap(), h.finish(&to_host).unwrap())
    }

    #[test]
    fn only_the_same_password_opens() {
        let (v, h) = agree("482913", "482913");
        let frame = frame_msg(T_HELLO, b"hello");
        let sealed = v.control(Side::Viewer).0.message(frame.clone());
        assert!(!sealed.windows(5).any(|w| w == b"hello"));
        assert_eq!(h.control(Side::Host).1.message(sealed[4..].to_vec()).unwrap(), frame[4..]);
        // Another direction, connection or password: another key.
        assert!(v.control(Side::Viewer).1.message(sealed[4..].to_vec()).is_none());
        assert!(h.packets(Side::Host).1.message(sealed[4..].to_vec()).is_none());
        let (v, h) = agree("482913", "482914");
        let sealed = v.control(Side::Viewer).0.message(frame);
        assert!(h.control(Side::Host).1.message(sealed[4..].to_vec()).is_none());
        // Not an answer at all.
        assert!(Half::new(b"x", false).finish(b"").is_none());
        assert!(Half::new(b"x", false).finish(&[SECURE_VERSION; 34]).is_none());
        assert!(Half::new(b"x", false).finish(&[9; 34]).is_none());
    }

    #[test]
    fn packets_come_once_and_unchanged() {
        let (v, h) = agree("pw", "pw");
        let (seal, mut open) = (h.packets(Side::Host).0, v.packets(Side::Viewer).1);
        let plain: Vec<u8> = (0..1400u32).map(|i| i as u8).collect();
        let mut sealed = Vec::new();
        seal.packet(&plain, &mut sealed);
        assert_eq!(sealed.len(), plain.len() + PACKET_OVERHEAD);
        assert_eq!(sealed[..8], plain[..8]);
        for at in [0, 9, 40, sealed.len() - 1] {
            let mut p = sealed.clone();
            p[at] ^= 1;
            assert!(open.packet(&mut p).is_none(), "changed at {at}");
        }
        assert_eq!(open.packet(&mut sealed.clone()).unwrap(), plain);
        assert!(open.packet(&mut sealed.clone()).is_none(), "a second time");
        assert!(open.packet(&mut [0; 20]).is_none());
    }

    #[test]
    fn every_number_is_taken_once() {
        let mut w = Window::default();
        // Against a plain list: out of order, in jumps, and over the whole window.
        let mut taken = std::collections::HashSet::new();
        let (mut top, mut rng) = (0u64, 0x9E37_79B9u64);
        for i in 0..60_000u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let n = match rng % 10 {
                0..=5 => top + 1,
                6..=8 => top.saturating_sub(rng / 16 % 5_000),
                _ => top + if i % 500 == 0 { 9_000 } else { rng / 16 % 200 },
            };
            let fresh = !taken.contains(&n) && (n > top || i == 0 || top + 1 - n <= Window::SPAN);
            assert_eq!(w.is_new(n), fresh, "{n} after {top}");
            if fresh {
                w.add(n);
                taken.insert(n);
                top = top.max(n);
            }
        }
    }

    #[test]
    fn a_file_connection_proves_its_session() {
        let (v, h) = agree("pw", "pw");
        let (hello, nonce) = v.file_hello(7);
        assert_eq!(h.check_file_hello(&hello), Some(nonce));
        for at in 0..hello.len() {
            let mut b = hello.clone();
            b[at] ^= 1;
            assert_eq!(h.check_file_hello(&b), None);
        }
        assert_eq!(h.check_file_hello(&hello[..4]), None);
        let (other, _) = agree("pw", "pw");
        assert_eq!(other.check_file_hello(&hello), None);
    }

    /// What it costs, `cargo test --release -p uulan-core seal_speed -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn seal_speed() {
        let (v, h) = agree("pw", "pw");
        let (seal, mut open) = (h.packets(Side::Host).0, v.packets(Side::Viewer).1);
        let plain = vec![7u8; 1400];
        let mut out = Vec::new();
        let n = 1_000_000;
        let (mut sealing, mut opening) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        for _ in 0..n / 1000 {
            let t = std::time::Instant::now();
            let mut all: Vec<Vec<u8>> = (0..1000).map(|_| (seal.packet(&plain, &mut out), out.clone()).1).collect();
            sealing += t.elapsed();
            let t = std::time::Instant::now();
            assert!(all.iter_mut().all(|p| open.packet(p).is_some()));
            opening += t.elapsed();
        }
        let us = |d: std::time::Duration| d.as_secs_f64() * 1e6 / n as f64;
        println!("a 1400-byte packet: sealed in {:.2} us, opened in {:.2} us", us(sealing), us(opening));
    }
}
