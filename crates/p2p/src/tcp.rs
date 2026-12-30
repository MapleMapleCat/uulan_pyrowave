//! A way over TCP, where none over UDP leads through: networks that let no UDP out, or change ports for
//! UDP only. Both ends connect to each other from the port that they listen on, at the same time.
//! iroh's packets go over it one after the other, so what gets lost holds the later ones up.
//!
//! Where one end's network gives a connection any port, the other opens its router for many of them, all
//! from the one port there, and that end connects to it many times (as over UDP: see `punch`).

use crate::notes::{self, Notes};
use crate::punch::{between, fine, ips, opened, pace, say, some, some_of, Hears, Token, HOPS};
use crate::{card, stun};
use anyhow::Result;
use iroh::endpoint::Connection;
use iroh::Endpoint;
use netwatch::noq_udp::{RecvMeta, Transmit};
use netwatch::Detour;
use std::collections::BTreeMap;
use std::io::{self, IoSliceMut};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::tcp::OwnedWriteHalf;
use tokio::net::{TcpSocket, TcpStream};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio::time::{sleep, timeout};

/// They say what address one has, over TCP too. (Those in China that do for UDP don't.)
const SERVERS: [(&str, u16); 5] = [
    ("turn.cloud-rtc.com", 80),
    ("turn.cloudflare.com", 3478),
    ("stun.nextcloud.com", 443),
    ("stun.freeswitch.org", 3478),
    ("stun.sonetel.com", 3478),
];
/// Until two of them have.
const ASKED: Duration = Duration::from_millis(1500);
/// Both have the other's address: until they are connected. (Who hears nothing asks again after a second.)
const WITHIN: Duration = Duration::from_millis(2500);
/// Where a network counts its ports: so many of the next ones.
const NEXT: u16 = 8;
/// Where they may be any: ports that are opened for them, and connections of that end. One gets through
/// 9 of 10 times.
pub const OPENED: usize = 1024;
const MANY: usize = 128;
/// An answer takes no longer.
const ANSWERS: Duration = Duration::from_millis(700);
/// Of the addresses that end may be on, so many.
const ON: usize = 8;
/// Waiting to be sent, at most: what comes then is lost, as in a router.
pub const QUEUE: usize = 128;
/// Longer ones aren't iroh's, nor a browser's.
pub const LONGEST: usize = 2048;

/// This end's port, seen from outside as (one of) those. It is as long as the connections to the
/// servers are.
pub struct Port {
    listens: TcpSocket,
    pub port: u16,
    pub seen: Vec<SocketAddr>,
    /// Else: each connection has another one, on these.
    pub any: Vec<IpAddr>,
    _open: Vec<TcpStream>,
}

/// One of several with the same port.
pub fn socket(port: u16) -> io::Result<TcpSocket> {
    let s = TcpSocket::new_v4()?;
    s.set_reuseaddr(true)?;
    #[cfg(unix)]
    s.set_reuseport(true)?;
    // (More would only be waiting there.)
    let _ = s.set_send_buffer_size(512 << 10);
    card::keep_to(&socket2::SockRef::from(&s))?;
    s.bind((Ipv4Addr::UNSPECIFIED, port).into())?;
    Ok(s)
}

pub async fn port(ep: &Endpoint, notes: &Notes) -> Result<Port> {
    let listens = socket(0)?;
    let port = listens.local_addr()?.port();
    let names = ep.dns_resolver()?.clone();
    let mut all = JoinSet::new();
    for (host, at) in SERVERS {
        let names = names.clone();
        all.spawn(async move {
            let ip = names.lookup_ipv4(host, ASKED).await.ok()?.next()?;
            let mut s = socket(port).ok()?.connect((ip, at).into()).await.ok()?;
            Some((host, stun::over_tcp(&mut s).await?, s))
        });
    }
    let (mut seen, mut open, mut by) = (Vec::new(), Vec::new(), Vec::new());
    let _ = timeout(ASKED, async {
        while let Some(one) = all.join_next().await {
            let Ok(Some((host, addr, s))) = one else { continue };
            by.push(format!("{addr} by {host}"));
            seen.push(addr);
            open.push(s);
            if seen.len() == 2 {
                break;
            }
        }
    })
    .await;
    let all = ips(&seen);
    let seen = next(seen);
    let any = if seen.is_empty() { all } else { Vec::new() };
    let changes = if any.is_empty() { "" } else { ": its port changes" };
    notes.add(format!("TCP: port {port} is seen as {}{changes}", notes::some(&by)));
    Ok(Port { listens, port, seen, any, _open: open })
}

/// Where the next connection comes from, going by those.
fn next(mut seen: Vec<SocketAddr>) -> Vec<SocketAddr> {
    seen.sort();
    seen.dedup();
    match seen[..] {
        [a, b] if a.ip() == b.ip() && b.port() - a.port() <= NEXT => {
            (1..=NEXT).filter_map(|n| Some(SocketAddr::new(b.ip(), b.port().checked_add(n)?))).collect()
        }
        // (On several addresses it is one port everywhere, or any.)
        [a, b] if a.port() != b.port() => Vec::new(),
        _ => seen,
    }
}

/// Where a connection of an end comes from: from (one of) those, or from any port of these addresses.
#[derive(Clone, Debug, Default, PartialEq)]
struct From {
    seen: Vec<SocketAddr>,
    any: Vec<IpAddr>,
}

/// u8 3, u8 try, 12 bytes token, u8 count, then the addresses (IPv4, u16 port, big-endian); u8 count,
/// then those (IPv4) on which it may be any port.
fn message(n: u8, token: &Token, from: &From) -> Vec<u8> {
    let mut m = [&[3, n], &token[..], &[from.seen.len() as u8]].concat();
    for a in &from.seen {
        let SocketAddr::V4(a) = a else { continue };
        m.extend(a.ip().octets());
        m.extend(a.port().to_be_bytes());
    }
    m.push(from.any.len() as u8);
    for ip in &from.any {
        let IpAddr::V4(ip) = ip else { continue };
        m.extend(ip.octets());
    }
    m
}

fn read(m: &[u8], n: u8) -> Option<(Token, From)> {
    let (&[3, this], rest) = m.split_first_chunk()? else { return None };
    let (&token, rest) = rest.split_first_chunk()?;
    let (&count, rest) = rest.split_first()?;
    let (addrs, rest) = rest.split_at_checked(6 * count as usize)?;
    let seen = addrs.chunks_exact(6).take(NEXT as usize).map(|a| SocketAddr::from(([a[0], a[1], a[2], a[3]], u16::from_be_bytes([a[4], a[5]]))));
    let any = rest.get(1..).unwrap_or_default().chunks_exact(4).take(ON).map(|a| IpAddr::from([a[0], a[1], a[2], a[3]]));
    let any = any.filter(|ip| stun::public(&SocketAddr::new(*ip, 1024))).collect();
    Some((token, From { seen: seen.filter(fine).collect(), any })).filter(|_| this == n)
}

/// Is the other end there? Each says the token it was given; then the viewer takes this connection.
async fn is_it(mut s: TcpStream, mine: Token, theirs: Token, viewer: bool) -> io::Result<TcpStream> {
    s.set_nodelay(true)?;
    s.write_all(&theirs).await?;
    let mut b = Token::default();
    s.read_exact(&mut b).await?;
    if b != mine || (!viewer && s.read_u8().await? != 1) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(s)
}

/// Connects from `port` (0: any) to `to`, where the other end does the same at the same time.
/// `hops`: the first packet only opens the router here, and ends after so many.
pub async fn connect(port: u16, to: SocketAddr, hops: Option<u32>) -> io::Result<TcpStream> {
    let s = socket(port)?;
    let sock = socket2::SockRef::from(&s).try_clone()?;
    if let Some(hops) = hops {
        sock.set_ttl_v4(hops)?;
    }
    // (It is sent by then; the answer to one from there is to get there.)
    let far = async {
        sleep(Duration::from_millis(20)).await;
        let _ = sock.set_ttl_v4(64);
        drop(sock);
        std::future::pending().await
    };
    let s = tokio::select! { s = s.connect(to) => s?, () = far => unreachable!() };
    let _ = socket2::SockRef::from(&s).set_ttl_v4(64);
    Ok(s)
}

/// Opens the router here for a connection from `to` to `port`, and takes it when it comes. After a second
/// the system would send the packet again, and that one would get to the other end's router: many refuse
/// it, and with that the one here closes. So until then it is taken back and another one sent. (To
/// listen instead is no use: routers only let through what goes on from the packet that opened them.)
pub async fn open(port: u16, to: SocketAddr, hops: u32) -> TcpStream {
    const RESENT: Duration = Duration::from_millis(900);
    loop {
        let again = sleep(RESENT);
        if let Ok(Ok(s)) = timeout(RESENT, connect(port, to, Some(hops))).await {
            return s;
        }
        again.await;
    }
}

/// `n` places where the other end's connections may come from.
pub fn anywhere(ips: &[IpAddr], ports: impl Iterator<Item = u16>, n: usize) -> Vec<SocketAddr> {
    let ports = some_of(ports).into_iter().take(n);
    ports.enumerate().filter_map(|(i, p)| Some(SocketAddr::new(*ips.get(i % ips.len().max(1))?, p))).collect()
}

/// What this end does in a try.
#[derive(Debug, PartialEq)]
enum Part {
    /// Both connect to the other's port from one's own, so many times.
    Both(Vec<SocketAddr>),
    /// The router here is opened for many ports.
    Opens(Vec<IpAddr>),
    /// Connects there from many ports.
    Many(Vec<SocketAddr>),
}

fn part(here: &From, there: &From) -> Option<Part> {
    // (One port for everybody; maybe on several addresses, but not counted ones.)
    let one = |f: &From| !f.seen.is_empty() && ips(&f.seen).len() == f.seen.len();
    Some(match (&here.any[..], &there.any[..]) {
        ([], [_, ..]) if one(here) => Part::Opens(there.any.clone()),
        ([_, ..], []) if one(there) => Part::Many(there.seen.clone()),
        _ if there.seen.is_empty() && here.seen.is_empty() => return None,
        _ => Part::Both(there.seen.clone()),
    })
}

/// A connection straight to the other end, from this port here. None: there is no way. `ips`: where this
/// network is seen over UDP. `n`: the how manieth try it is.
pub async fn meet(c: &Connection, hears: &Hears, viewer: bool, n: u8, port: Port, ips: Vec<IpAddr>, notes: &Notes) -> Result<Option<TcpStream>> {
    let Port { listens, port, mut seen, mut any, _open } = port;
    let known = self::ips(&seen);
    if !any.is_empty() {
        any.extend(ips.into_iter().filter(|ip| !any.contains(ip)).collect::<Vec<_>>());
        any.truncate(ON);
    } else if known.len() > 1 {
        let port = seen[0].port();
        seen.extend(ips.into_iter().filter(|ip| !known.contains(ip)).map(|ip| SocketAddr::new(ip, port)));
        seen.truncate(ON);
    }
    let (mine, here): (Token, _) = (some()?, From { seen, any });
    let message = message(n, &mine, &here);
    let (_, (theirs, there)) = tokio::try_join!(say(c, &message), hears.that(|m| read(m, n)))?;
    let from = |f: &From| if f.seen.is_empty() { format!("any port of {}", notes::some(&f.any)) } else { notes::some(&f.seen) };
    let of = format!("TCP, try {}: {} here, {} there", n + 1, from(&here), from(&there));
    let Some(part) = part(&here, &there) else {
        notes.add(format!("{of}: no use trying"));
        return Ok(None);
    };
    // One end's router first, as over UDP: the packet doesn't get to the other's, but the next one (a
    // second later) would.
    let opens = match part {
        Part::Both(_) => viewer == (n % 2 == 0),
        Part::Opens(_) => true,
        Part::Many(_) => false,
    };
    if !opens {
        let _ = timeout(Duration::from_secs(1), hears.that(|m| opened(m, OPEN | n))).await;
    }
    let failed = Arc::new(Mutex::new(BTreeMap::<String, u32>::new()));
    let mut all = JoinSet::new();
    let (many, any) = (matches!(part, Part::Opens(_)), matches!(part, Part::Many(_)));
    let mut connects = |port: u16, to: SocketAddr, mut hops: Option<u32>| {
        let failed = failed.clone();
        all.spawn(async move {
            loop {
                let one = match hops.filter(|_| many) {
                    Some(hops) => Ok(open(port, to, hops).await),
                    // (No answer: from another port, then.)
                    None if any => timeout(ANSWERS, connect(port, to, None)).await.unwrap_or_else(|e| Err(e.into())),
                    None => connect(port, to, hops.take()).await,
                };
                let one = match one {
                    Ok(s) => is_it(s, mine, theirs, viewer).await,
                    Err(e) => Err(e),
                };
                match one {
                    Ok(s) => return s,
                    Err(e) => *failed.lock().unwrap().entry(e.kind().to_string()).or_default() += 1,
                }
                // (Refused, or too early.)
                sleep(Duration::from_millis(200)).await;
            }
        });
    };
    let hops = opens.then_some(HOPS[n as usize % 2]);
    let mut pace = pace();
    let tries = match &part {
        Part::Both(to) => {
            to.iter().for_each(|to| connects(port, *to, hops));
            to.len()
        }
        Part::Opens(ips) => {
            let ips = &between(ips.clone(), n);
            let all = anywhere(ips, 1024..=u16::MAX, OPENED * ips.len().min(2));
            for (i, to) in all.iter().enumerate() {
                connects(port, *to, hops);
                if i % 16 == 15 {
                    pace.tick().await;
                }
            }
            all.len()
        }
        Part::Many(to) => {
            for i in 0..MANY {
                connects(0, to[i % to.len()], None);
                if i % 16 == 15 {
                    pace.tick().await;
                }
            }
            MANY
        }
    };
    if opens {
        sleep(Duration::from_millis(20)).await;
        say(c, &[2, OPEN | n]).await?;
    }
    let listens = listens.listen(64)?;
    let met = async {
        loop {
            tokio::select! {
                Some(Ok(s)) = all.join_next() => return s,
                Ok((s, _)) = listens.accept() => drop(all.spawn(async move {
                    match is_it(s, mine, theirs, viewer).await {
                        Ok(s) => s,
                        Err(_) => std::future::pending().await,
                    }
                })),
                else => sleep(Duration::from_millis(50)).await,
            }
        }
    };
    let met = timeout(WITHIN, met).await;
    let how = if opens { "opened first" } else { "waited for the other" };
    let failed: Vec<_> = failed.lock().unwrap().iter().map(|(e, n)| format!("{n} × {e}")).collect();
    let end = match &met {
        Ok(s) => format!("met {}", s.peer_addr()?),
        Err(_) => "nothing got through".into(),
    };
    notes.add(format!("{of}, {tries} connection(s), {how}: {end}; failed: {}", notes::some(&failed)));
    let Ok(mut s) = met else { return Ok(None) };
    if viewer && s.write_u8(1).await.is_err() {
        return Ok(None);
    }
    Ok(Some(s))
}

/// In what `opened` says: that it is a try over TCP, not a round over UDP.
const OPEN: u8 = 0x40;

/// The packets, each after its length (u16, big-endian).
#[derive(Debug)]
pub struct Stream {
    /// What iroh takes the other end to be.
    name: SocketAddr,
    out: mpsc::Sender<Vec<u8>>,
    come: Mutex<mpsc::Receiver<Vec<u8>>>,
    _tasks: JoinSet<io::Result<()>>,
}

/// As they are sent over TCP.
pub fn framed(p: &[u8]) -> Vec<u8> {
    [&(p.len() as u16).to_be_bytes(), p].concat()
}

pub async fn send_all(mut going: mpsc::Receiver<Vec<u8>>, mut tx: OwnedWriteHalf) -> io::Result<()> {
    let mut b = Vec::new();
    while let Some(p) = going.recv().await {
        b.clear();
        b.extend(p);
        while let Some(p) = going.try_recv().ok().filter(|_| b.len() < 32 << 10) {
            b.extend(p);
        }
        tx.write_all(&b).await?;
    }
    Ok(())
}

impl Stream {
    pub fn new(s: TcpStream, name: SocketAddr) -> Stream {
        let (rx, tx) = s.into_split();
        let (out, going) = mpsc::channel(QUEUE);
        let (came, come) = mpsc::channel(QUEUE);
        let mut tasks = JoinSet::new();
        tasks.spawn(send_all(going, tx));
        tasks.spawn(async move {
            let mut rx = BufReader::with_capacity(64 << 10, rx);
            loop {
                let mut p = vec![0; rx.read_u16().await? as usize];
                rx.read_exact(&mut p).await?;
                if came.send(p).await.is_err() {
                    return Ok(());
                }
            }
        });
        Stream { name, out, come: Mutex::new(come), _tasks: tasks }
    }
}

impl Detour for Stream {
    fn poll_send(&self, _: &mut Context, t: &Transmit<'_>) -> Poll<io::Result<()>> {
        for p in t.contents.chunks(t.segment_size.unwrap_or(LONGEST).max(1)).filter(|p| p.len() <= LONGEST) {
            let _ = self.out.try_send(framed(p));
        }
        Poll::Ready(Ok(()))
    }

    fn poll_recv(&self, cx: &mut Context, bufs: &mut [IoSliceMut<'_>], meta: &mut [RecvMeta]) -> Poll<io::Result<usize>> {
        let mut come = self.come.lock().unwrap();
        let mut n = 0;
        while n < bufs.len().min(meta.len()) {
            let Poll::Ready(Some(p)) = come.poll_recv(cx) else { break };
            let Some(b) = bufs[n].get_mut(..p.len()).filter(|b| !b.is_empty()) else { continue };
            b.copy_from_slice(&p);
            meta[n] = RecvMeta::default();
            (meta[n].addr, meta[n].len, meta[n].stride) = (self.name, p.len(), p.len());
            n += 1;
        }
        if n > 0 { Poll::Ready(Ok(n)) } else { Poll::Pending }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_the_next_comes_from() {
        let at = |port| SocketAddr::from(([203, 0, 113, 5], port));
        assert_eq!(next(vec![at(5000), at(5000)]), [at(5000)]);
        assert_eq!(next(vec![at(5002), at(5000)]), (5003..=5010).map(at).collect::<Vec<_>>());
        assert_eq!(next(vec![at(5000), at(25000)]), []);
        assert_eq!(next(vec![]), []);
        let one = From { seen: vec![at(5000), at(5001)], any: vec![] };
        let any = From { seen: vec![], any: vec![at(0).ip()] };
        for f in [&one, &any, &From::default()] {
            let m = message(1, &[7; 12], f);
            assert_eq!(read(&m, 1), Some(([7; 12], f.clone())));
            assert_eq!(read(&m, 2), None);
        }
        // (Older versions don't say the last ones.)
        let m = message(1, &[7; 12], &one);
        assert_eq!(read(&m[..m.len() - 1], 1), Some(([7; 12], one.clone())));
        // Nobody is sent to a service, or to somewhere at home.
        let home: SocketAddr = "192.168.0.1:5000".parse().unwrap();
        let m = message(1, &[7; 12], &From { seen: vec![at(22), home], any: vec![home.ip()] });
        assert_eq!(read(&m, 1), Some(([7; 12], From::default())));
        // One opens many, the other connects many times; both don't know: nothing.
        let fixed = From { seen: vec![at(5000)], any: vec![] };
        assert_eq!((part(&fixed, &any), part(&any, &fixed)), (Some(Part::Opens(any.any.clone())), Some(Part::Many(vec![at(5000)]))));
        assert_eq!((part(&any, &any), part(&one, &fixed)), (None, Some(Part::Both(fixed.seen.clone()))));
        assert!(anywhere(&any.any, 1024..=u16::MAX, OPENED).len() == OPENED && anywhere(&[], 1024..=u16::MAX, OPENED).is_empty());
    }

    #[tokio::test]
    async fn packets_stay_packets() {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (a, b) = tokio::join!(TcpStream::connect(l.local_addr().unwrap()), l.accept());
        let name = SocketAddr::from(([192, 0, 2, 1], 5000));
        let (a, b) = (Stream::new(a.unwrap(), name), Stream::new(b.unwrap().0, name));
        // Two and a half in one go, as iroh sends them.
        let all: Vec<u8> = (0..3000).map(|n| n as u8).collect();
        let t = Transmit { destination: name, ecn: None, contents: &all, segment_size: Some(1200), src_ip: None };
        std::future::poll_fn(|cx| a.poll_send(cx, &t)).await.unwrap();
        let mut got = Vec::new();
        while got.iter().map(Vec::len).sum::<usize>() < all.len() {
            let (mut b0, mut b1) = ([0; 1500], [0; 1500]);
            let mut meta = [RecvMeta::default(); 2];
            let n = std::future::poll_fn(|cx| b.poll_recv(cx, &mut [IoSliceMut::new(&mut b0), IoSliceMut::new(&mut b1)], &mut meta)).await.unwrap();
            assert!(meta[..n].iter().all(|m| m.addr == name));
            got.extend([&b0, &b1].iter().zip(&meta[..n]).map(|(b, m)| b[..m.len].to_vec()));
        }
        assert_eq!(got.iter().map(Vec::len).collect::<Vec<_>>(), [1200, 1200, 600]);
        assert_eq!(got.concat(), all);
    }
}
