//! This computer's address on the internet, asked of STUN servers in China. iroh asks its own servers,
//! which are abroad: far away or unreachable from there, and behind a proxy that isn't gone past, the
//! answer would be the proxy's address. What is in China proxies leave alone, and `stun.*` as well.
//!
//! The question goes out of iroh's own port: it is that port's way through the router that counts.

use crate::names;
use iroh::dns::DnsResolver;
use iroh::{Endpoint, Watcher};
use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpStream, UdpSocket};
use tokio::sync::oneshot;
use tokio::task::JoinSet;
use tokio::time::{interval, sleep, timeout};

const SERVERS: [(&str, u16); 4] =
    [("stun.douyucdn.cn", 18000), ("stun.hitv.com", 3478), ("stun.chat.bilibili.com", 3478), ("stun.miwifi.com", 3478)];

/// Of the servers behind a name, so many are asked at most.
const EACH: usize = 4;
/// Asked again this often, which also keeps the way through the router open.
const AGAIN: Duration = Duration::from_secs(25);
/// How long the others may take once one has answered.
const OTHERS: Duration = Duration::from_millis(500);

pub const COOKIE: [u8; 4] = [0x21, 0x12, 0xA4, 0x42];
type Id = [u8; 12];

/// The questions without an answer so far.
static ASKED: Mutex<Vec<(Id, oneshot::Sender<SocketAddr>)>> = Mutex::new(Vec::new());

/// Tells `ep` its address on the internet, and when that changes, until it is closed.
pub async fn keep(ep: Endpoint) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| netwatch::set_on_stun(answered));
    let mut known = BTreeSet::new();
    // The server that answered first: the only one asked from then on, as long as it does.
    let mut quickest = None;
    let mut wait = Duration::from_secs(2);
    loop {
        let found = async {
            if let Some(s) = quickest {
                if ask(&ep, &mut known, &[s]).await.is_some() {
                    return Some(s);
                }
            }
            ask(&ep, &mut known, &SERVERS).await
        };
        tokio::select! {
            s = found => quickest = s,
            _ = ep.closed() => return,
        }
        wait = if quickest.is_some() { AGAIN } else { (wait * 2).min(AGAIN) };
        tokio::select! {
            _ = sleep(wait) => {}
            _ = moved(&ep, &known) => quickest = None,
            _ = ep.closed() => return,
        }
    }
}

/// The computer has other addresses than now, those `known` from here aside: it changed networks.
async fn moved(ep: &Endpoint, known: &BTreeSet<SocketAddr>) {
    let others = |all: iroh::EndpointAddr| all.ip_addrs().filter(|a| !known.contains(a)).copied().collect::<BTreeSet<_>>();
    let mut all = ep.watch_addr();
    let before = others(all.get());
    while let Ok(now) = all.updated().await {
        if others(now) != before {
            return;
        }
    }
    std::future::pending().await
}

/// Asks these at once; `known` becomes what they say. The one that was first.
async fn ask(ep: &Endpoint, known: &mut BTreeSet<SocketAddr>, servers: &[(&'static str, u16)]) -> Option<(&'static str, u16)> {
    let from = ep.bound_sockets().into_iter().find(|a| a.is_ipv4()).and_then(netwatch::socket_on)?;
    let names = ep.dns_resolver().ok()?;
    let mut all = JoinSet::new();
    for &s in servers {
        let (from, names) = (from.clone(), names.clone());
        all.spawn(async move { Some((s, one(&from, &names, s).await?)) });
    }
    let (mut first, mut now) = (None, BTreeSet::<SocketAddr>::new());
    loop {
        let next = match first {
            None => all.join_next().await,
            Some(_) => timeout(OTHERS, all.join_next()).await.unwrap_or(None),
        };
        let Some(answer) = next else { break };
        let Ok(Some((s, addr))) = answer else { continue };
        first = first.or(Some(s));
        // (Told at once: someone may be waiting to connect.)
        if now.insert(addr) && known.insert(addr) {
            ep.add_external_addr(addr).await;
        }
    }
    if first.is_some() {
        for old in known.difference(&now) {
            ep.remove_external_addr(old).await;
        }
        *known = now;
    }
    first
}

async fn one(from: &Arc<netwatch::UdpSocket>, names: &DnsResolver, (host, port): (&str, u16)) -> Option<SocketAddr> {
    let ip = names.lookup_ipv4(host, Duration::from_secs(4)).await.ok()?.next()?;
    for _ in 0..3 {
        let mut id = Id::default();
        getrandom::fill(&mut id).ok()?;
        let (tx, rx) = oneshot::channel();
        {
            let mut asked = ASKED.lock().unwrap();
            asked.retain(|(_, tx)| !tx.is_closed());
            asked.push((id, tx));
        }
        let _ = from.send_to(&question(&id), (ip, port).into()).await;
        if let Ok(Ok(addr)) = timeout(Duration::from_millis(500), rx).await {
            return Some(addr).filter(public);
        }
    }
    None
}

fn question(id: &Id) -> Vec<u8> {
    [&[0, 1, 0, 0], &COOKIE[..], id].concat()
}

/// Where they are, those that are found quickly. (Kept for a while.)
pub async fn servers(ep: &Endpoint) -> Vec<SocketAddr> {
    static AT: Mutex<Option<(Instant, Vec<SocketAddr>)>> = Mutex::new(None);
    if let Some((_, all)) = AT.lock().unwrap().as_ref().filter(|(when, _)| when.elapsed() < Duration::from_secs(600)) {
        return all.clone();
    }
    let Ok(names) = ep.dns_resolver() else { return Vec::new() };
    let mut all: JoinSet<Option<Vec<SocketAddr>>> = JoinSet::new();
    for (host, port) in SERVERS {
        let names = names.clone();
        all.spawn(async move { Some(names.lookup_ipv4(host, Duration::from_secs(2)).await.ok()?.map(|ip| SocketAddr::new(ip, port)).collect()) });
    }
    let mut at: Vec<Vec<SocketAddr>> = Vec::new();
    let end = sleep(Duration::from_secs(2));
    tokio::pin!(end);
    loop {
        tokio::select! {
            one = all.join_next() => match one {
                Some(Ok(Some(a))) if a.iter().any(public) => at.push(a.into_iter().filter(public).collect()),
                Some(_) => continue,
                None => break,
            },
            () = &mut end => break,
        }
        // (Two are enough to compare; more tell more.)
        let more = if at.len() < 2 { 2000 } else { 200 };
        end.as_mut().reset(tokio::time::Instant::now() + Duration::from_millis(more));
    }
    let several = at.len() > 1;
    // One of each name, then the next ones.
    let at: Vec<_> = (0..EACH).flat_map(|i| at.iter().filter_map(move |a| a.get(i).copied())).collect();
    if several {
        *AT.lock().unwrap() = Some((Instant::now(), at.clone()));
    }
    at
}

/// What the server at the other end of `s` sees it as.
pub async fn over_tcp(s: &mut TcpStream) -> Option<SocketAddr> {
    let mut id = Id::default();
    getrandom::fill(&mut id).ok()?;
    s.write_all(&question(&id)).await.ok()?;
    let mut b = vec![0; 20];
    s.read_exact(&mut b).await.ok()?;
    b.resize(20 + u16::from_be_bytes([b[2], b[3]]).min(1024) as usize, 0);
    s.read_exact(&mut b[20..]).await.ok()?;
    read(&b).filter(|(q, a)| *q == id && public(a)).map(|(_, a)| a)
}

/// What `server` says that `s`, a socket of one's own, is seen as.
pub async fn asked_from(s: &UdpSocket, server: SocketAddr) -> Option<SocketAddr> {
    seen_as(s, &[server], 1).await.pop()
}

/// The same of several, until `enough` have answered and the others had a moment.
pub async fn seen_as(s: &UdpSocket, servers: &[SocketAddr], enough: usize) -> Vec<SocketAddr> {
    seen_by(s, servers, enough).await.into_iter().map(|(_, addr)| addr).collect()
}

/// With the server that said so.
pub async fn seen_by(s: &UdpSocket, servers: &[SocketAddr], enough: usize) -> Vec<(SocketAddr, SocketAddr)> {
    let mut id = Id::default();
    let mut all = Vec::<(SocketAddr, SocketAddr)>::new();
    if getrandom::fill(&mut id).is_err() {
        return Vec::new();
    }
    let answers = async {
        let mut again = interval(Duration::from_millis(200));
        let mut b = [0; 512];
        while all.len() < servers.len() {
            tokio::select! {
                _ = again.tick() => for to in servers {
                    if !all.iter().any(|(s, _)| s == to) {
                        let _ = s.send_to(&question(&id), to).await;
                    }
                },
                Ok((n, from)) = s.recv_from(&mut b) => {
                    let Some((_, addr)) = read(&b[..n]).filter(|(q, a)| *q == id && public(a)) else { continue };
                    if !all.iter().any(|(s, _)| *s == from) {
                        all.push((from, addr));
                    }
                }
                () = sleep(Duration::from_millis(60)), if all.len() >= enough => return,
            }
        }
    };
    let _ = timeout(Duration::from_millis(650), answers).await;
    all
}

/// A STUN message came in. (Only who got the question knows its number.)
fn answered(message: &[u8]) {
    let Some((id, addr)) = read(message) else { return };
    let mut asked = ASKED.lock().unwrap();
    if let Some(i) = asked.iter().position(|(q, _)| *q == id) {
        let _ = asked.swap_remove(i).1.send(addr);
    }
}

/// Which question it answers, and the IPv4 address in it.
fn read(message: &[u8]) -> Option<(Id, SocketAddr)> {
    let (head, body) = message.split_at_checked(20)?;
    if head[..2] != [1, 1] || head[4..8] != COOKIE {
        return None;
    }
    let mut rest = body.get(..u16::from_be_bytes([head[2], head[3]]) as usize)?;
    let mut plain = None;
    while let Some((&[k0, k1, l0, l1], after)) = rest.split_first_chunk() {
        let len = u16::from_be_bytes([l0, l1]) as usize;
        let value = after.get(..len)?;
        if let &[_, 1, p0, p1, a, b, c, d] = value {
            let addr = |x: [u8; 4]| {
                let port = u16::from_be_bytes([p0 ^ x[0], p1 ^ x[1]]);
                SocketAddr::from(([a ^ x[0], b ^ x[1], c ^ x[2], d ^ x[3]], port))
            };
            match (k0, k1) {
                // XOR-MAPPED-ADDRESS, which no router on the way "corrects".
                (0, 0x20) => return Some((head[8..20].try_into().ok()?, addr(COOKIE))),
                // MAPPED-ADDRESS: all that old servers have.
                (0, 1) => plain = Some(addr([0; 4])),
                _ => {}
            }
        }
        rest = after.get(len.next_multiple_of(4)..).unwrap_or_default();
    }
    Some((head[8..20].try_into().ok()?, plain?))
}

/// An IPv4 address of the open internet.
pub fn public(a: &SocketAddr) -> bool {
    let IpAddr::V4(ip) = a.ip() else { return false };
    let [a0, a1, ..] = ip.octets();
    let shared = a0 == 100 && a1 & 0xC0 == 64;
    let outside = a0 != 0 && a0 < 224;
    a.port() != 0 && outside && !(shared || ip.is_private() || ip.is_loopback() || ip.is_link_local() || names::fake(&ip) || ip == Ipv4Addr::BROADCAST)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(attributes: &[&[u8]]) -> Vec<u8> {
        let body = attributes.concat();
        [&[1, 1, 0, body.len() as u8], &COOKIE[..], &[7; 12], &body].concat()
    }

    #[test]
    fn the_address_in_an_answer() {
        let there = SocketAddr::from(([203, 0, 113, 5], 4242));
        let plain: &[u8] = &[0, 1, 0, 8, 0, 1, 0x10, 0x92, 203, 0, 113, 5];
        let xor: &[u8] = &[0, 0x20, 0, 8, 0, 1, 0x10 ^ 0x21, 0x92 ^ 0x12, 203 ^ 0x21, 0x12, 113 ^ 0xA4, 5 ^ 0x42];
        let changed: &[u8] = &[0, 1, 0, 8, 0, 1, 0x10, 0x92, 10, 0, 0, 1];
        let name: &[u8] = &[0x80, 0x22, 0, 3, b'a', b'b', b'c', 0];
        assert_eq!(read(&message(&[plain])), Some(([7; 12], there)));
        assert_eq!(read(&message(&[name, changed, xor])), Some(([7; 12], there)));
        assert_eq!(read(&message(&[name])), None);
        // Cut short, or a question.
        let whole = message(&[name, xor]);
        assert!((0..whole.len()).all(|n| read(&whole[..n]).is_none()));
        assert_eq!(read(&[&[0, 1], &whole[2..]].concat()), None);
        assert!(public(&there));
        for no in ["10.0.0.1:1", "100.64.0.1:1", "198.18.0.7:1", "127.0.0.1:1", "0.0.0.0:1", "8.8.8.8:0"] {
            assert!(!public(&no.parse().unwrap()), "{no}");
        }
    }

    /// With nothing but these servers, iroh knows the address and tells others. (Not printed.)
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs the internet"]
    async fn known_from_stun_alone() {
        let key = iroh::SecretKey::generate();
        let ep = crate::endpoint(key, &crate::Meet::Nowhere, crate::Straight::Any, false).await.unwrap();
        let t0 = std::time::Instant::now();
        let keeping = tokio::spawn(keep(ep.clone()));
        while !ep.addr().ip_addrs().any(public) {
            assert!(t0.elapsed() < Duration::from_secs(8), "no answer");
            sleep(Duration::from_millis(1)).await;
        }
        println!("known after {:.0?}", t0.elapsed());
        // All that answered agree, or the way through this router differs by where one goes.
        sleep(Duration::from_secs(2)).await;
        println!("{} address(es)", ep.addr().ip_addrs().filter(|a| public(a)).count());
        ep.close().await;
        timeout(Duration::from_secs(1), keeping).await.expect("still asking").unwrap();
    }
}
