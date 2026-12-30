//! What the network does to this computer's ports, as others see them. Behind a home router a socket
//! has the same port for everybody. Many mobile carriers, and home lines that share an address, give it
//! another one for each place it sends to: what a server says of it is of no use to the other end then.
//!
//! These may be any. But often a line has a few blocks of ports of its own, mostly 256 each, and gets
//! the next one there: about 1800 in all were seen. (So they mustn't be used up: whoever asks for many
//! leaves the line without. A place that was sent to before may get ports from then again.)

use crate::notes::{some, Notes};
use crate::{card, stun};
use iroh::Endpoint;
use std::net::{IpAddr, SocketAddr};
use std::ops::RangeInclusive;
use std::time::{Duration, Instant};
use tokio::net::UdpSocket;
use tokio::task::JoinSet;
use tokio::time::sleep;

/// Servers that the first socket asks.
const FEW: usize = 4;
/// Sockets that ask, beside the first, and how long after one another.
const QUESTIONS: usize = 8;
const APART: Duration = Duration::from_millis(10);
/// Ports are given out in blocks of so many (or twice that, and so on).
pub const BLOCK: u16 = 256;
/// The other end is told of so many blocks, and of those from earlier times too.
pub const BLOCKS: usize = 16;
const EARLIER: Duration = Duration::from_secs(600);
/// Of those that may be any, so many are told.
pub const SEEN: usize = 32;
/// Nothing is asked again so soon.
const SAME: Duration = Duration::from_secs(2);

pub enum Net {
    /// This socket is seen as that by everybody (as several, where the network has several addresses).
    Fixed(UdpSocket, Vec<SocketAddr>),
    /// A port for each place, from a few blocks: the last one counted, then the highest of each block.
    Counts(Vec<SocketAddr>),
    /// A port for each place, somewhere in there; maybe on another address each time. Those seen so far,
    /// the last ones first.
    Any(Vec<SocketAddr>, RangeInclusive<u16>),
    /// Nobody answered: it lets no UDP through, or there is none.
    Silent,
}

/// How it is now. (Networks of several lines may answer differently each time.)
pub async fn here(ep: &Endpoint, notes: &Notes) -> Net {
    /// Where ports change: what was seen, and when.
    static SEEN: tokio::sync::Mutex<Vec<(Instant, SocketAddr)>> = tokio::sync::Mutex::const_new(Vec::new());
    let mut before = SEEN.lock().await;
    before.retain(|(when, _)| when.elapsed() < EARLIER);
    if before.last().is_some_and(|(when, _)| when.elapsed() < SAME) {
        return judge(&before.iter().map(|(_, a)| *a).collect::<Vec<_>>(), QUESTIONS);
    }
    let servers = stun::servers(ep).await;
    if servers.is_empty() {
        notes.add("STUN: no server's name could be looked up");
    }
    let (few, rest) = servers.split_at(servers.len().min(FEW));
    let mut first = Vec::new();
    // (One answer tells nothing.)
    for again in [false, true] {
        let Some(s) = card::sockets(1).pop() else {
            notes.add("STUN: no socket to ask from");
            return Net::Silent;
        };
        let (mut now, mut asked) = (stun::seen_by(&s, few, 3).await, few);
        let mut seen = known(&now);
        // Several addresses: the other servers know of more, and whether there is a port for each place
        // after all.
        if seen.len() > 1 && !rest.is_empty() {
            now.extend(stun::seen_by(&s, rest, rest.len() / 2 + 1).await);
            (seen, asked) = (known(&now), &servers);
        }
        notes.add(format!("STUN: {}", told(asked, &now)));
        let enough = now.len() > 1;
        if enough && seen.len() == 1 {
            return Net::Fixed(s, seen);
        }
        // The same address with two ports. Or several addresses: that may be as many lines, and each place
        // has its own; but if it has another one now, a carrier takes any of its addresses each time.
        let ports = seen.windows(2).any(|w| w[0].ip() == w[1].ip());
        let any = first.iter().any(|(by, a): &(SocketAddr, SocketAddr)| now.iter().any(|(b, c)| b == by && a.ip() != c.ip()));
        first.extend(now);
        if ports || any {
            break;
        }
        if enough && again {
            return Net::Fixed(s, seen);
        }
    }
    let first: Vec<_> = first.into_iter().map(|(_, a)| a).collect();
    if first.is_empty() {
        return Net::Silent;
    }
    let now = more(&others(servers), notes).await;
    before.extend(first.iter().chain(&now).map(|a| (Instant::now(), *a)));
    judge(&before.iter().map(|(_, a)| *a).collect::<Vec<_>>(), now.len())
}

fn known(now: &[(SocketAddr, SocketAddr)]) -> Vec<SocketAddr> {
    let mut seen: Vec<_> = now.iter().map(|(_, a)| *a).collect();
    seen.sort();
    seen.dedup();
    seen
}

/// For the log: what a socket was seen as, and by how many of those `asked`.
fn told(asked: &[SocketAddr], now: &[(SocketAddr, SocketAddr)]) -> String {
    let by = |a: &SocketAddr| now.iter().filter(|(_, b)| a == b).count();
    let seen: Vec<_> = known(now).iter().map(|a| format!("{a} by {}", by(a))).collect();
    let silent: Vec<_> = asked.iter().filter(|s| !now.iter().any(|(b, _)| b == *s)).collect();
    let silent = if silent.is_empty() { String::new() } else { format!("; no answer from {}", some(&silent)) };
    format!("a socket is seen as {}{silent}", if seen.is_empty() { "nothing".into() } else { seen.join(", ") })
}

/// The network keeps ports, it seemed (`seen`), but nobody gets through to them: a carrier may have an
/// address and a port for each place, always the same ones, and a few places don't show it.
pub async fn after_all(ep: &Endpoint, seen: &[SocketAddr], notes: &Notes) -> Net {
    let now = more(&others(stun::servers(ep).await), notes).await;
    any(now.iter().rev().chain(seen).copied().collect())
}

/// Those that weren't asked yet first: each may be told of another address.
fn others(mut servers: Vec<SocketAddr>) -> Vec<SocketAddr> {
    let few = servers.len().min(FEW);
    servers.rotate_left(few);
    servers
}

/// What several new sockets are seen as, in the order they asked.
pub async fn more(servers: &[SocketAddr], notes: &Notes) -> Vec<SocketAddr> {
    let mut all = JoinSet::new();
    for ((i, s), server) in card::sockets(QUESTIONS).into_iter().enumerate().zip(servers.iter().copied().cycle()) {
        all.spawn(async move {
            sleep(APART * i as u32).await;
            (i, stun::asked_from(&s, server).await)
        });
    }
    let mut seen: Vec<_> = all.join_all().await.into_iter().filter_map(|(i, at)| Some((i, at?))).collect();
    seen.sort();
    let seen: Vec<_> = seen.into_iter().map(|(_, at)| at).collect();
    notes.add(format!("STUN: {QUESTIONS} more sockets are seen as {}", some(&seen)));
    seen
}

fn block(a: &SocketAddr) -> u16 {
    a.port() / BLOCK
}

/// `seen`: in the order they were given out, the last `now` of them just now.
pub fn judge(seen: &[SocketAddr], now: usize) -> Net {
    let Some(last) = seen.last() else { return Net::Silent };
    let (earlier, latest) = seen.split_at(seen.len().saturating_sub(now));
    if latest.iter().any(|a| a.ip() != last.ip()) {
        // (Those from before may be of another network.)
        let near = |a: &&SocketAddr| latest.iter().any(|b| part(a) == part(b));
        return any(latest.iter().rev().chain(earlier.iter().rev().filter(near)).copied().collect());
    }
    let now: Vec<_> = seen[seen.len().saturating_sub(now)..].iter().filter(|a| a.ip() == last.ip()).copied().collect();
    let seen: Vec<_> = seen.iter().filter(|a| a.ip() == last.ip()).copied().collect();
    // The longest count in there. (Something else on the network may have taken one or two in between.)
    let count = |i: usize| {
        let next = |(n, at): (usize, SocketAddr), b: &SocketAddr| match b.port().wrapping_sub(at.port()) {
            1..=3 => (n + 1, *b),
            _ => (n, at),
        };
        now[i + 1..].iter().fold((1, now[i]), next)
    };
    let (long, counted) = (0..now.len()).map(count).max_by_key(|(n, _)| *n).unwrap_or((0, *last));
    let highest = |mut all: Vec<SocketAddr>, a: &SocketAddr| {
        match all.iter_mut().find(|b| block(b) == block(a)) {
            Some(b) => *b = *a.max(b),
            None => all.push(*a),
        }
        all
    };
    let mut blocks = seen.iter().rev().fold(Vec::new(), highest);
    if long >= 3 || (seen.len() >= 4 && blocks.len() * 2 <= seen.len()) {
        blocks.insert(0, counted);
        blocks.truncate(BLOCKS);
        return Net::Counts(blocks);
    }
    any(seen.into_iter().rev().collect())
}

/// Of the internet, roughly.
fn part(a: &SocketAddr) -> Option<[u8; 2]> {
    match a.ip() {
        IpAddr::V4(ip) => Some([ip.octets()[0], ip.octets()[1]]),
        IpAddr::V6(_) => None,
    }
}

/// An end whose ports may be any, going by those `seen`.
pub fn any(mut seen: Vec<SocketAddr>) -> Net {
    let (min, max) = seen.iter().fold((u16::MAX, 0), |(min, max), a| (min.min(a.port()), max.max(a.port())));
    let more = (max - min) / 8 + BLOCK;
    let all = seen.len() < 6 || max - min > u16::MAX / 2;
    // (Nobody is sent to those below: they are services'.)
    if seen.iter().any(|a| a.port() >= 1024) {
        seen.retain(|a| a.port() >= 1024);
    }
    seen.truncate(SEEN);
    Net::Any(seen, if all { 1024..=u16::MAX } else { min.saturating_sub(more).max(1024)..=max.saturating_add(more) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(port: &u16) -> SocketAddr {
        SocketAddr::from(([203, 0, 113, 5], *port))
    }

    fn judged(ports: &[u16]) -> Net {
        judge(&ports.iter().map(at).collect::<Vec<_>>(), 12)
    }

    #[test]
    fn blocks_of_ports() {
        let counts = |ports: &[u16]| match judged(ports) {
            Net::Counts(seen) => seen.iter().map(|a| a.port()).collect::<Vec<_>>(),
            _ => vec![],
        };
        // As a carrier gave them out: some of them again, the others counted.
        let real = [7184, 30200, 23742, 30055, 30064, 30201, 30202, 30135, 23463, 30203, 30205, 30206];
        assert_eq!(counts(&real), [30206, 30206, 23463, 23742, 7184]);
        // Nothing but counted ones; any of one block.
        assert_eq!(counts(&[20000, 20001, 20002, 20003]), [20003, 20003]);
        assert_eq!(counts(&[5200, 5130, 5350, 5190, 5290, 5140])[1..], [5350]);
        assert!(counts(&[60000, 2000, 31000, 45000, 12000, 27000]).is_empty());
    }

    #[test]
    fn any_ports() {
        let any = |ports: &[u16]| match judged(ports) {
            Net::Any(_, r) => r,
            _ => 0..=0,
        };
        assert_eq!(any(&[60000, 2000, 31000, 45000, 12000, 27000]), 1024..=u16::MAX);
        assert_eq!(any(&[20480, 22991, 21700, 24555, 23900, 20910]), 19715..=25320);
        // Too few to tell.
        assert_eq!(any(&[7000, 7100]), 1024..=u16::MAX);
    }

    #[test]
    fn blocks_from_before() {
        // Few answers: with those from before, it's clear. The count is of now.
        let seen = [7000, 7001, 7002, 7003, 30000, 23771, 30064, 7205, 30135, 30149];
        let Net::Counts(all) = judge(&seen.map(|p| at(&p)), 5) else { panic!() };
        assert_eq!(all[1..], [30149, 7205, 23771, 7003].map(|p| at(&p)));
        // Another network.
        let there = SocketAddr::from(([198, 51, 100, 7], 5000));
        assert!(matches!(judge(&[at(&7000), at(&7001), at(&7002), there], 1), Net::Any(seen, _) if seen == [there]));
    }

    #[test]
    fn several_addresses() {
        let on = |n: u8, port| SocketAddr::from(([203, 0, 113, n], port));
        let before = SocketAddr::from(([198, 51, 100, 7], 5000));
        let seen = [before, on(9, 4000), on(1, 7000), on(2, 7001), on(1, 7002), on(3, 60000)];
        let Net::Any(all, _) = judge(&seen, 4) else { panic!() };
        assert_eq!(all, [on(3, 60000), on(1, 7002), on(2, 7001), on(1, 7000), on(9, 4000)]);
    }
}
