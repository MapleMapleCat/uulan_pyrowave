//! Ways through routers that iroh doesn't find by itself. iroh sends from its one port to the ports it
//! is told; that isn't enough where a network changes ports (see `ports`), nor where a router takes the
//! other end's first packet, coming before this end's, for something else and gives this end another
//! port (Linux does, if it doesn't drop what nobody asked for).
//!
//! So the two tell each other over the server how their networks are, and try with new sockets, as
//! frp, EasyTier and Tailscale do:
//!  - one end keeps its port: it opens its router for the ports that the other one's next sockets may
//!    have. That's a few blocks at most, or any: then 256 sockets against 2048 ports meet soon.
//!  - both count: each sends from many sockets to the one port that the other's count will come to.
//!  - both keep theirs: one opens its router first, with a packet that ends before the other's.
//!  - nothing of that will do, or didn't at once: over TCP too (see `tcp`), at the same time.
//!
//! A web page and a host do the same, as far as a browser can (`web::plan`).
//!
//! The pair of sockets that hear of each other is iroh's from then on (`Hole`), under a name: an
//! address that means something at this end only. (One that the other end gave might be somebody else's.)

use crate::notes::{self, Notes};
use crate::ports::{self, Net, BLOCK};
use crate::tcp::{self, Stream};
use crate::{card, stun};
use anyhow::{ensure, Context as _, Result};
use iroh::endpoint::Connection;
use iroh::Endpoint;
use netwatch::Detour;
use std::collections::{HashSet, VecDeque};
use std::io::{self, IoSliceMut};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};
use std::task::{ready, Context, Poll};
use std::time::{Duration, Instant};
use tokio::net::UdpSocket;
use tokio::sync::{oneshot, watch, Notify};
use tokio::task::{AbortHandle, JoinHandle};
use tokio::time::{interval, sleep, timeout, Interval};

/// Rounds over UDP, and tries over TCP: beside them from the second one on, or at once where there is
/// nothing to try over UDP.
pub const ROUNDS: u8 = 4;
const TRIES: u8 = 2;
/// How long iroh may take to use the pair found.
const IROH: Duration = Duration::from_millis(2500);
/// A way over TCP waits so long for one over UDP: those are better.
const BETTER: Duration = Duration::from_millis(600);
/// Usually it is known by then how both networks are. If not, one of them likely lets no UDP through.
pub const LATE: Duration = Duration::from_millis(1000);
/// How long the end that asks does so: with one port on both ends, that is a few times; else until the
/// other end has opened them all, and a bit.
pub const FEW: Duration = Duration::from_millis(1200);
pub const MANY: Duration = Duration::from_millis(2000);
/// The other end goes by that one. It may be longer, by what telling takes.
const LONGER: Duration = Duration::from_millis(2500);
/// How many ports are opened after a count and before it, and after the highest seen of a block; then
/// the whole blocks. (Others behind the same address use some, too.)
const AFTER: u16 = 160;
const BEFORE: u16 = 64;
const HIGHER: u16 = 32;
/// Sockets of an end with blocks, and of one whose ports may be any.
pub const COUNTED: usize = 16;
const ANY: usize = 256;
/// Ports opened for those: with so many, one is right 98 % of the times; and as many more meanwhile.
pub const FIRST: usize = 1024;
pub const OPENED: usize = 2 * FIRST;
/// Sockets where both count, and the one after the other's count that they send to.
/// (Others here may take some meanwhile, iroh first of all.)
const BOTH: usize = 160;
const AHEAD: u16 = 112;
/// Of an end that has a port on several addresses, so many are asked.
const ON: usize = 4;
/// Asked again after so long.
const AGAIN: Duration = Duration::from_millis(250);
/// Of the packet that only opens the router here: past the routers of this end, not to the other's.
pub const HOPS: [u32; 3] = [7, 4, 10];
/// A pair is kept this long without a connection, for the next one.
const KEPT: Duration = Duration::from_secs(30);

// ---- what they tell each other ----

/// The first byte. (1: a version that was never released.)
const VERSION: u8 = 2;
pub type Token = [u8; 12];

#[derive(Clone, Debug, PartialEq)]
pub enum Theirs {
    Fixed(Vec<SocketAddr>),
    Counts(Vec<SocketAddr>),
    Any(Vec<SocketAddr>, RangeInclusive<u16>),
    Silent,
}

#[derive(Clone, Debug, PartialEq)]
struct Told {
    round: u8,
    net: Theirs,
    /// What this end's sockets are to be asked with.
    token: Token,
    /// What this end is going to know the other by: iroh there is to say that it is found here.
    name: SocketAddr,
}

impl Told {
    /// u8 version, u8 round, 12 bytes token, u8 kind (0 fixed, 1 counts, 2 any, 3 silent), u8 count, then
    /// addresses (IPv4, u16 port, big-endian): the name, and those of the kind (of any: the first and
    /// the last port, and after them u8 count and those seen). More may follow one day.
    fn message(&self) -> Vec<u8> {
        let (kind, addrs) = match &self.net {
            Theirs::Fixed(all) => (0, all.clone()),
            Theirs::Counts(all) => (1, all.clone()),
            Theirs::Any(seen, r) => (2, [*r.start(), *r.end()].map(|p| SocketAddr::new(seen[0].ip(), p)).to_vec()),
            Theirs::Silent => (3, vec![]),
        };
        let mut m = [&[VERSION, self.round], &self.token[..], &[kind, addrs.len() as u8]].concat();
        let put = |m: &mut Vec<u8>, a: SocketAddr| {
            let IpAddr::V4(ip) = a.ip() else { return };
            m.extend(ip.octets());
            m.extend(a.port().to_be_bytes());
        };
        std::iter::once(self.name).chain(addrs).for_each(|a| put(&mut m, a));
        if let Theirs::Any(seen, _) = &self.net {
            m.push(seen.len() as u8);
            seen.iter().for_each(|a| put(&mut m, *a));
        }
        m
    }

    fn read(m: &[u8]) -> Option<Told> {
        let (&[VERSION, round], rest) = m.split_first_chunk()? else { return None };
        let (&token, rest) = rest.split_first_chunk()?;
        let (&[kind, n], rest) = rest.split_first_chunk()?;
        let read = |b: &[u8]| b.chunks_exact(6).map(|a| SocketAddr::from(([a[0], a[1], a[2], a[3]], u16::from_be_bytes([a[4], a[5]])))).collect::<Vec<_>>();
        let (addrs, rest) = rest.split_at_checked(6 * (1 + n as usize))?;
        let mut addrs = read(addrs);
        let name = addrs.remove(0);
        if !addrs.iter().all(fine) || !is_name(&name) {
            return None;
        }
        // (Older versions don't say them.)
        let seen = || Some(read(rest.get(1..1 + 6 * *rest.first()? as usize)?)).filter(|s| !s.is_empty() && s.len() <= ports::SEEN && s.iter().all(fine));
        let net = match (kind, &addrs[..]) {
            (0, [_, ..]) => Theirs::Fixed(addrs),
            (1, [a, ..]) if addrs.len() <= ports::BLOCKS && addrs.iter().all(|b| a.ip() == b.ip()) => Theirs::Counts(addrs),
            (2, [a, b]) if a.port() <= b.port() => Theirs::Any(seen().unwrap_or(vec![*a]), a.port()..=b.port()),
            _ => Theirs::Silent,
        };
        Some(Told { round, net, token, name })
    }
}

/// Nobody is sent to somewhere at home, or to a service.
pub fn fine(a: &SocketAddr) -> bool {
    stun::public(a) && a.port() >= 1024
}

/// Any bytes.
pub fn some<const N: usize>() -> Result<[u8; N]> {
    let mut any = [0; N];
    getrandom::fill(&mut any)?;
    Ok(any)
}

/// The router there is open for this round.
pub fn opened(m: &[u8], round: u8) -> Option<()> {
    (m == [VERSION, round]).then_some(())
}

/// u8 5, u8 round: whoever asks has done so long enough.
const OVER: u8 = 5;

/// It is, or the other end is at a later one.
fn over(m: &[u8], round: u8) -> Option<()> {
    match m {
        [OVER, r] => *r >= round,
        _ => Told::read(m).is_some_and(|t| t.round > round),
    }
    .then_some(())
}

/// Names are addresses that nobody has (they are for examples), so none is taken for somebody else's.
const NAMES: [u8; 3] = [192, 0, 2];

fn new_name() -> Result<SocketAddr> {
    let any = some::<3>()?;
    let [a, b, c] = NAMES;
    Ok((Ipv4Addr::new(a, b, c, any[0]), u16::from_be_bytes([any[1], any[2]]) | 1024).into())
}

fn is_name(a: &SocketAddr) -> bool {
    matches!(a.ip(), IpAddr::V4(ip) if ip.octets()[..3] == NAMES) && a.port() >= 1024
}

pub async fn say(c: &Connection, message: &[u8]) -> Result<()> {
    let mut tx = c.open_uni().await?;
    tx.write_all(message).await?;
    Ok(tx.finish()?)
}

/// What the other end says, in whatever order it arrives: taken in all the time, until this is dropped.
pub struct Hears(Arc<Heard>, AbortHandle);

#[derive(Default)]
struct Heard {
    /// What nobody asked for so far.
    all: Mutex<VecDeque<Vec<u8>>>,
    more: Notify,
    gone: AtomicBool,
}

impl Hears {
    pub fn new(c: &Connection) -> Hears {
        /// Of what nobody asks for, the oldest are let go.
        const KEPT: usize = 32;
        let (c, heard) = (c.clone(), Arc::<Heard>::default());
        let to = heard.clone();
        let reads = tokio::spawn(async move {
            while let Ok(mut s) = c.accept_uni().await {
                let Ok(m) = s.read_to_end(16 << 10).await else { continue };
                let mut all = to.all.lock().unwrap();
                if all.len() >= KEPT {
                    all.pop_front();
                }
                all.push_back(m);
                drop(all);
                to.more.notify_waiters();
            }
            to.gone.store(true, Relaxed);
            to.more.notify_waiters();
        });
        Hears(heard, reads.abort_handle())
    }

    pub async fn that<T>(&self, is: impl Fn(&[u8]) -> Option<T>) -> Result<T> {
        loop {
            let more = self.0.more.notified();
            tokio::pin!(more);
            more.as_mut().enable();
            let gone = self.0.gone.load(Relaxed);
            {
                let mut all = self.0.all.lock().unwrap();
                if let Some((i, t)) = all.iter().enumerate().find_map(|(i, m)| Some((i, is(m)?))) {
                    all.remove(i);
                    return Ok(t);
                }
            }
            ensure!(!gone, "the connection is gone");
            more.await;
        }
    }
}

impl Drop for Hears {
    fn drop(&mut self) {
        self.1.abort();
    }
}

/// u8 4, then this end's notes. Returns the other end's, once both have them (or not in time).
pub async fn swap(c: &Connection, hears: &Hears, notes: &Notes) -> String {
    const NOTES: u8 = 4;
    let said = async {
        let mut tx = c.open_uni().await?;
        tx.write_all(&[&[NOTES], notes.all().as_bytes()].concat()).await?;
        tx.finish()?;
        tx.stopped().await?;
        anyhow::Ok(())
    };
    let heard = hears.that(|m| m.strip_prefix(&[NOTES]).map(notes::theirs));
    let (_, theirs) = tokio::join!(timeout(SWAP, said), timeout(SWAP, heard));
    format!("\n  the other end:{}", theirs.ok().and_then(Result::ok).unwrap_or_else(|| " said nothing".into()))
}
const SWAP: Duration = Duration::from_millis(1500);

// ---- the packets between the sockets, shaped like STUN ----

/// "Do you hear me?", from the end that chooses the pair; the answer; and that it is this pair.
const ASK: [u8; 2] = [0, 1];
const ANSWER: [u8; 2] = [1, 1];
pub const THIS: [u8; 2] = [0, 0x11];

/// `token`: what whoever gets it is to be asked with. (None: it only opens the router.)
pub fn packet(what: [u8; 2], token: Option<&Token>) -> [u8; 20] {
    let mut m = [0; 20];
    m[..2].copy_from_slice(&what);
    m[4..8].copy_from_slice(&stun::COOKIE);
    m[8..].copy_from_slice(token.unwrap_or(&[0; 12]));
    m
}

/// The next packet with `token` that one of them gets: which one, from where, and what it is.
async fn next(socks: &[UdpSocket], token: &Token) -> (usize, SocketAddr, [u8; 2]) {
    let one = std::future::poll_fn(|cx| {
        for (i, s) in socks.iter().enumerate() {
            let mut b = [0; 64];
            loop {
                let mut b = tokio::io::ReadBuf::new(&mut b);
                match s.poll_recv_from(cx, &mut b) {
                    Poll::Ready(Ok(from)) if b.filled().len() == 20 && b.filled()[8..] == token[..] => {
                        return Poll::Ready((i, from, [b.filled()[0], b.filled()[1]]));
                    }
                    // (Also that an earlier packet didn't arrive.)
                    Poll::Ready(_) => {}
                    Poll::Pending => break,
                }
            }
        }
        Poll::Pending
    });
    // (Or tokio would let it ask 128 of them at a time.)
    tokio::task::unconstrained(one).await
}

// ---- finding a pair ----

/// One end's part in a round.
struct Part {
    socks: Vec<UdpSocket>,
    /// This end chooses the pair: it sends from all its sockets to these.
    asks: Vec<SocketAddr>,
    /// The router here is opened for these.
    opens: Vec<SocketAddr>,
    /// How far the packets that open it get.
    hops: Option<u32>,
    /// The other end is told, or waits to hear, that so many are open: a router that knows its packets
    /// already may give this end another port for the answer.
    first: Option<usize>,
    /// How long it asks.
    within: Duration,
}

impl Part {
    /// For the log.
    fn shown(&self) -> String {
        let does = match self.asks.len() {
            0 => format!("opens {} place(s)", self.opens.len()),
            n => format!("asks {n} place(s)"),
        };
        let hops = self.hops.filter(|_| self.asks.is_empty()).map(|h| format!(", {h} hops far")).unwrap_or_default();
        format!("{does} from {} socket(s){hops}", self.socks.len())
    }
}

/// None: with networks like these there is nothing to try.
fn part(net: Net, theirs: &Theirs, viewer: bool, round: u8) -> Option<Part> {
    let hops = HOPS.get(round as usize).copied();
    let p = Part { socks: vec![], asks: vec![], opens: vec![], hops, first: None, within: MANY };
    // (It may be on any of several addresses.)
    let some = |to: &[SocketAddr]| (0..to.len().min(ON)).map(|i| to[(round as usize * ON + i) % to.len()]).collect();
    Some(match (net, theirs) {
        (Net::Fixed(s, _), Theirs::Fixed(to)) => {
            let asks = viewer == (round % 2 == 1);
            let to = &if round > 0 { near(to) } else { to.clone() };
            let (asks, opens) = if asks { (to.clone(), vec![]) } else { (vec![], to.clone()) };
            Part { socks: vec![s], asks, opens, hops, first: Some(to.len()), within: FEW }
        }
        (Net::Fixed(s, _), Theirs::Counts(seen)) => {
            let (opens, first) = likely(seen);
            Part { socks: vec![s], opens, first: Some(first), ..p }
        }
        (Net::Fixed(s, _), Theirs::Any(seen, ports)) => {
            let ips = between(ips(seen), round);
            // (Several addresses: more, as only what is open on the right one counts.)
            let (most, first) = if ips.len() > 1 { (2 * OPENED, 3 * FIRST) } else { (OPENED, FIRST) };
            let opens = anywhere(&ips, seen, ports.clone(), most);
            Part { socks: vec![s], first: Some(opens.len().min(first)), opens, ..p }
        }
        (Net::Counts(_), Theirs::Fixed(to)) => Part { socks: card::sockets(COUNTED), asks: some(to), first: Some(0), ..p },
        (Net::Any(..), Theirs::Fixed(to)) => Part { socks: card::sockets(ANY), asks: some(to), first: Some(0), ..p },
        (Net::Counts(_), Theirs::Counts(seen)) => {
            let to = vec![SocketAddr::new(seen[0].ip(), seen[0].port().checked_add(AHEAD)?)];
            let (asks, opens) = if viewer { (to, vec![]) } else { (vec![], to) };
            // (What comes before this end's router is open may take the very port that it was to get.)
            Part { socks: card::sockets(BOTH), asks, opens, first: Some(BOTH), ..p }
        }
        _ => return None,
    })
}

/// Between a few packets and the next few, where many are sent. (Sleeping takes longer than one says.)
pub fn pace() -> Interval {
    interval(Duration::from_millis(2))
}

/// Where the next ones of the end that saw those are, the likeliest first; and how many are in blocks
/// that were seen. (The others are next to them.)
pub fn likely(seen: &[SocketAddr]) -> (Vec<SocketAddr>, usize) {
    let last = seen[0].port();
    let mut ports: Vec<u16> = (last..=last.saturating_add(AFTER)).skip(1).collect();
    ports.extend(last.saturating_sub(BEFORE)..=last);
    for a in &seen[1..] {
        ports.extend(a.port()..=a.port().saturating_add(HIGHER));
    }
    let mut known = HashSet::new();
    ports.retain(|p| *p >= 1024 && known.insert(*p));
    let mut blocks = |to: i32| {
        for a in seen {
            let start = (a.port() / BLOCK) as i32 + to;
            let Ok(start) = u16::try_from(start * BLOCK as i32) else { continue };
            ports.extend((start..=start + (BLOCK - 1)).filter(|p| *p >= 1024 && known.insert(*p)));
        }
        ports.len()
    };
    let first = blocks(0);
    blocks(1);
    blocks(-1);
    (ports.into_iter().map(|p| SocketAddr::new(seen[0].ip(), p)).collect(), first)
}

/// The different addresses in there.
pub fn ips(seen: &[SocketAddr]) -> Vec<IpAddr> {
    let mut known = HashSet::new();
    seen.iter().map(|a| a.ip()).filter(|ip| known.insert(*ip)).collect()
}

/// Those; and once it was in vain with them, also the rest of the block that they are in: a carrier
/// takes one of it for each place, and hardly all of them were seen.
pub fn between(mut all: Vec<IpAddr>, round: u8) -> Vec<IpAddr> {
    const MOST: u32 = 16;
    if round == 0 {
        return all;
    }
    let mut blocks: Vec<([u8; 3], u8, u8)> = Vec::new();
    for ip in &all {
        let IpAddr::V4(ip) = ip else { continue };
        let [x, y, z, last] = ip.octets();
        match blocks.iter_mut().find(|b| b.0 == [x, y, z]) {
            Some((_, from, to)) => (*from, *to) = (last.min(*from), last.max(*to)),
            None => blocks.push(([x, y, z], last, last)),
        }
    }
    for ([x, y, z], from, to) in blocks {
        // (Such blocks have 2, 4, 8, … addresses, and start at a multiple of that.)
        let size = 1 << (8 - (from ^ to).leading_zeros());
        if size <= MOST {
            let start = from as u32 & !(size - 1);
            all.extend((start..start + size).map(|last| IpAddr::from([x, y, z, last as u8])));
        }
    }
    let mut known = HashSet::new();
    all.retain(|ip| known.insert(*ip));
    all
}

/// `most` places where the next ones may be of an end whose ports may be any, as many on each of `ips`.
/// First in the blocks that it was seen in: a carrier with several addresses often has a few for each
/// line on each of them. If not, these are as good as any others.
pub fn anywhere(ips: &[IpAddr], seen: &[SocketAddr], ports: RangeInclusive<u16>, most: usize) -> Vec<SocketAddr> {
    let each = |ip: &IpAddr| {
        let ip = *ip;
        let mut known = HashSet::new();
        let blocks: Vec<u16> = seen.iter().filter(|a| a.ip() == ip).map(|a| a.port() / BLOCK * BLOCK).filter(|b| known.insert(*b)).collect();
        let near = (0..BLOCK).flat_map(move |i| blocks.clone().into_iter().map(move |start| start + i));
        let mut known = HashSet::new();
        near.chain(some_of(ports.clone())).filter(move |p| *p >= 1024 && known.insert(*p)).map(move |p| SocketAddr::new(ip, p))
    };
    by_turns(ips.iter().map(each).collect()).take(most).collect()
}

/// One of each, again and again, until there are no more of any.
pub fn by_turns<T>(mut each: Vec<impl Iterator<Item = T>>) -> impl Iterator<Item = T> {
    let mut turn = 0;
    std::iter::from_fn(move || {
        while !each.is_empty() {
            turn %= each.len();
            match each[turn].next() {
                Some(one) => {
                    turn += 1;
                    return Some(one);
                }
                None => drop(each.remove(turn)),
            }
        }
        None
    })
}

/// `OPENED` of them, any.
pub fn some_of(ports: impl Iterator<Item = u16>) -> Vec<u16> {
    let mut ports: Vec<_> = ports.collect();
    let n = ports.len().min(OPENED);
    let mut any = vec![0; 4 * n];
    let _ = getrandom::fill(&mut any);
    for (i, r) in any.chunks_exact(4).enumerate() {
        let r = u32::from_le_bytes(r.try_into().unwrap()) as usize;
        let left = ports.len() - i;
        ports.swap(i, i + r % left);
    }
    ports.truncate(n);
    ports
}

/// The socket of this end that hears of one of the other end, and where that one is.
/// `opened`: the first ones are.
/// `came`: from where the first packet of the other end came, even if there is no pair after it.
async fn meet(part: Part, mine: &Token, theirs: &Token, opened: oneshot::Sender<()>, came: &Mutex<Option<SocketAddr>>) -> (UdpSocket, SocketAddr) {
    let Part { mut socks, asks, opens, hops, first, .. } = part;
    let mut opened = Some(opened);
    let chooses = !asks.is_empty();
    let heard = AtomicBool::new(false);
    let sending = async {
        let mut again = interval(AGAIN);
        loop {
            again.tick().await;
            let packet = packet(ASK, Some(theirs));
            for (n, s) in socks.iter().enumerate() {
                for to in &asks {
                    let _ = s.try_send_to(&packet, *to);
                }
                if n % 16 == 15 {
                    sleep(Duration::from_millis(1)).await;
                }
            }
            if !chooses {
                std::future::pending().await
            }
        }
    };
    let opening = async {
        let far = |hops: u32| socks.iter().for_each(|s| drop(s.set_ttl(hops)));
        if let Some(hops) = hops {
            far(hops);
        }
        // (Few of them can be sent again, should one get lost.)
        let all = opens.len() * socks.len();
        for time in 0..if all <= 2 * BOTH { 3 } else { 1 } {
            if time > 0 {
                sleep(Duration::from_millis(100)).await;
            }
            let mut pace = pace();
            // (Where there are several sockets, each is to have a port of its own for the place.)
            for n in 0..all {
                if heard.load(Relaxed) {
                    break;
                }
                let _ = socks[n % socks.len()].try_send_to(&packet(THIS, None), opens[n / socks.len()]);
                if n % 8 == 7 {
                    pace.tick().await;
                }
                if first == Some(n + 1) {
                    let _ = opened.take().map(|o| o.send(()));
                }
            }
        }
        if hops.is_some() {
            far(64);
        }
        std::future::pending().await
    };
    let hearing = async {
        loop {
            let (i, from, what) = next(&socks, mine).await;
            came.lock().unwrap().get_or_insert(from);
            match what {
                ASK => {
                    if !heard.swap(true, Relaxed) && hops.is_some() {
                        let _ = socks[i].set_ttl(64);
                    }
                    let _ = socks[i].try_send_to(&packet(ANSWER, Some(theirs)), from);
                }
                ANSWER if chooses => {
                    let _ = socks[i].try_send_to(&packet(THIS, Some(theirs)), from);
                    return (i, from);
                }
                THIS if !chooses => return (i, from),
                _ => {}
            }
        }
    };
    let (i, there) = tokio::select! {
        found = hearing => found,
        () = sending => unreachable!(),
        () = opening => unreachable!(),
    };
    (socks.swap_remove(i), there)
}

/// Whether an end whose network seems to keep ports is to do as if it didn't, after that was in vain
/// twice. Nothing tells which of the two is wrong, and with both there is nothing to try: so one does,
/// then the other, and neither if the other end's `change` anyway. (Of a page and a host, the page is
/// the `viewer`.)
pub fn doubts(round: u8, viewer: bool, changes: bool) -> bool {
    !changes && round >= 2 && viewer == (round == 2)
}

/// With their neighbours: where a carrier takes one or the other address of a block, it may well have
/// others there that nobody has told of.
pub fn near(all: &[SocketAddr]) -> Vec<SocketAddr> {
    const MOST: usize = 16;
    let block = |a: &SocketAddr| match a.ip() {
        IpAddr::V4(ip) => Some((a.port(), ip.octets().first_chunk::<3>().copied())),
        IpAddr::V6(_) => None,
    };
    let several = |a: &&SocketAddr| all.iter().any(|b| b != *a && block(a).is_some() && block(b) == block(a));
    let mut near = all.to_vec();
    for by in 1..=4 {
        for a in all.iter().filter(several) {
            let IpAddr::V4(ip) = a.ip() else { continue };
            let [x, y, z, last] = ip.octets();
            for last in [last.checked_sub(by), last.checked_add(by)].into_iter().flatten() {
                let a = SocketAddr::from(([x, y, z, last], a.port()));
                if near.len() < MOST && !near.contains(&a) {
                    near.push(a);
                }
            }
        }
    }
    near
}

/// Whether it is time for TCP too, and the addresses this end is seen as.
type Start = (bool, Vec<IpAddr>);

/// What looks for a way: one connection's, and what there is for it.
pub struct Search<'a> {
    pub ep: &'a Endpoint,
    pub c: &'a Connection,
    pub viewer: bool,
    pub hears: &'a Hears,
    pub notes: &'a Arc<Notes>,
    /// Those found, for iroh to use.
    pub holes: &'a Mutex<Vec<Arc<Hole>>>,
}

impl Search<'_> {
    /// Looks for a pair, round after round, and for a connection beside that. `net`: how the network here
    /// is. Returns when all was tried.
    pub async fn through(&self, net: JoinHandle<Net>) -> Result<()> {
        let main = self.ep.bound_sockets().into_iter().find(|a| a.is_ipv4()).and_then(netwatch::socket_on).context("no IPv4")?;
        let (start, starts) = watch::channel(None);
        tokio::try_join!(self.over_udp(&main, net, start), self.over_tcp(&main, starts)).map(drop)
    }

    fn put(&self, main: &Arc<netwatch::UdpSocket>, way: Arc<dyn Detour>, name: SocketAddr, real: SocketAddr, here: Here, by: String) {
        self.holes.lock().unwrap().push(Hole::new(main.clone(), way, name, real, here, by));
    }

    /// (Asked for ahead of time: that takes a while.)
    fn port(&self) -> JoinHandle<Result<tcp::Port>> {
        let (ep, notes) = (self.ep.clone(), self.notes.clone());
        tokio::spawn(async move { tcp::port(&ep, &notes).await })
    }

    async fn over_tcp(&self, main: &Arc<netwatch::UdpSocket>, mut starts: watch::Receiver<Option<Start>>) -> Result<()> {
        let mut port = self.port();
        if timeout(LATE, starts.wait_for(Option::is_some)).await.is_ok() {
            let _ = starts.wait_for(|s| matches!(s, Some((true, _)))).await;
        }
        for n in 0..TRIES {
            let next = if n + 1 < TRIES { self.port() } else { tokio::spawn(async { anyhow::bail!("the last one") }) };
            let port = std::mem::replace(&mut port, next).await??;
            let ips = starts.borrow().as_ref().map(|(_, ips)| ips.clone()).unwrap_or_default();
            let Some(s) = tcp::meet(self.c, self.hears, self.viewer, n, port, ips, self.notes).await? else { continue };
            // Each knows the other by a name that this one gives it.
            let (mine, real) = (new_name()?, s.peer_addr()?);
            let names = async {
                say(self.c, &name_message(n, mine)).await?;
                self.hears.that(|m| read_name(m, n)).await
            };
            let (theirs, ()) = tokio::join!(names, sleep(BETTER));
            self.put(main, Arc::new(Stream::new(s, mine)), mine, real, Here::new(self.ep, theirs?).await, format!("over TCP, try {}", n + 1));
            sleep(IROH).await;
        }
        Ok(())
    }

    async fn over_udp(&self, main: &Arc<netwatch::UdpSocket>, net: JoinHandle<Net>, start: watch::Sender<Option<Start>>) -> Result<()> {
        let Search { ep, c, viewer, hears, notes, .. } = *self;
        let mut first = Some(net.await?);
        let (mut changes, mut nothing) = (false, 0);
        for round in 0..ROUNDS {
            let net = match first.take() {
                Some(net) => net,
                None => ports::here(ep, notes).await,
            };
            let net = match net {
                Net::Fixed(_, seen) if doubts(round, viewer, changes) => {
                    notes.add(format!("round {round}: taken for a network that changes ports after all"));
                    ports::after_all(ep, &seen, notes).await
                }
                net => net,
            };
            let name = new_name()?;
            let mine = Told { round, net: (&net).into(), token: some()?, name };
            let message = mine.message();
            let (_, theirs) = tokio::try_join!(say(c, &message), hears.that(|m| Told::read(m).filter(|t| t.round == round)))?;
            changes |= round < 2 && !matches!(theirs.net, Theirs::Fixed(_));
            notes.add(format!("round {round}: {} here, {} there", mine.net.shown(), theirs.net.shown()));
            let silent = mine.net == Theirs::Silent || theirs.net == Theirs::Silent;
            let part = part(net, &theirs.net, viewer, round);
            let now = round > 0 || part.is_none() || mine.net.luck() || theirs.net.luck();
            start.send_replace(Some((now, ips(mine.net.all()))));
            let Some(part) = part else {
                notes.add(format!("round {round}: nothing to try over UDP"));
                nothing += 1;
                // (Networks of several lines may be another next time.)
                if silent || nothing > 1 {
                    return Ok(());
                }
                sleep(MANY).await;
                continue;
            };
            // (iroh, which the viewer's starts, tries where the other end says it is; and at once, when
            // there is something new.)
            let here = if viewer { None } else { Some(Here::new(ep, theirs.name).await) };
            let (within, chooses) = (part.within, !part.asks.is_empty());
            let does = part.shown();
            let began = Instant::now();
            if part.first.is_some() && chooses && timeout(MANY, hears.that(|m| opened(m, round))).await.is_err() {
                notes.add(format!("round {round}: the other end didn't say that it is open"));
            }
            let came = Mutex::new(None);
            let met = async {
                let (tell, told) = oneshot::channel();
                let opened = async {
                    if told.await.is_ok() {
                        let _ = say(c, &[VERSION, round]).await;
                    }
                    std::future::pending().await
                };
                // (Whoever asks says when it's enough.)
                let over = async {
                    if chooses || hears.that(|m| over(m, round)).await.is_err() {
                        std::future::pending().await
                    }
                    // (The last word may still be on its way.)
                    sleep(Duration::from_millis(100)).await;
                };
                tokio::select! {
                    pair = meet(part, &mine.token, &theirs.token, tell, &came) => Some(pair),
                    () = opened => unreachable!(),
                    () = over => None,
                }
            };
            let met = timeout(if chooses { within } else { within + LONGER }, met).await.ok().flatten();
            let ms = began.elapsed().as_millis();
            let end = match (&met, *came.lock().unwrap()) {
                (Some((_, real)), _) => format!("met {real} after {ms} ms"),
                (_, Some(from)) => format!("only heard {from}, {ms} ms"),
                _ => format!("heard nothing, {ms} ms"),
            };
            notes.add(format!("round {round}: {does}: {end}"));
            let Some((s, real)) = met else {
                if chooses {
                    say(c, &[OVER, round]).await?;
                }
                continue;
            };
            let pair = Arc::new(Pair { s: netwatch::UdpSocket::from_std(s.into_std()?)?, real, name });
            let here = match here {
                Some(here) => here,
                None => Here::new(ep, theirs.name).await,
            };
            self.put(main, pair.clone(), name, real, here, format!("over UDP, round {round}"));
            let used = Instant::now() + IROH;
            while chooses && Instant::now() < used {
                sleep(Duration::from_millis(50)).await;
                pair.say(&packet(THIS, Some(&theirs.token)));
            }
            // (It stays there until all is over: the other end may be on it already.)
            sleep(used.saturating_duration_since(Instant::now())).await;
            notes.add(format!("round {round}: iroh didn't use that"));
        }
        Ok(())
    }
}

/// u8 6, u8 try over TCP, the name (IPv4, u16 port).
fn name_message(n: u8, name: SocketAddr) -> Vec<u8> {
    let IpAddr::V4(ip) = name.ip() else { return Vec::new() };
    [&[6, n], &ip.octets()[..], &name.port().to_be_bytes()].concat()
}

fn read_name(m: &[u8], n: u8) -> Option<SocketAddr> {
    let &[6, this, a, b, c, d, p, q] = m else { return None };
    Some(SocketAddr::from(([a, b, c, d], u16::from_be_bytes([p, q])))).filter(|name| this == n && is_name(name))
}

impl From<&Net> for Theirs {
    fn from(n: &Net) -> Theirs {
        match n {
            Net::Fixed(_, all) => Theirs::Fixed(all.clone()),
            Net::Counts(all) => Theirs::Counts(all.clone()),
            Net::Any(seen, r) => Theirs::Any(seen.clone(), r.clone()),
            Net::Silent => Theirs::Silent,
        }
    }
}

impl Theirs {
    /// The same with the addresses.
    /// Any port on any of several addresses: whether one gets there is luck.
    pub fn luck(&self) -> bool {
        matches!(self, Theirs::Any(all, _) if ips(all).len() > 1)
    }

    /// What it was seen as.
    pub fn all(&self) -> &[SocketAddr] {
        match self {
            Theirs::Fixed(all) | Theirs::Counts(all) | Theirs::Any(all, _) => all,
            Theirs::Silent => &[],
        }
    }

    pub fn shown(&self) -> String {
        match self {
            Theirs::Silent => self.name().into(),
            Theirs::Fixed(all) | Theirs::Counts(all) => format!("{} ({})", self.name(), notes::some(all)),
            Theirs::Any(all, r) => format!("{} {}-{} ({})", self.name(), r.start(), r.end(), notes::some(all)),
        }
    }

    /// For the log.
    pub fn name(&self) -> &'static str {
        match self {
            Theirs::Fixed(_) => "fixed ports",
            Theirs::Counts(_) => "counted ports",
            Theirs::Any(..) => "any ports",
            Theirs::Silent => "no UDP",
        }
    }
}

// ---- iroh's from then on ----

/// iroh says that this end is found there, too, until it is dropped.
struct Here(Endpoint, SocketAddr);

impl Here {
    async fn new(ep: &Endpoint, name: SocketAddr) -> Here {
        ep.add_external_addr(name).await;
        Here(ep.clone(), name)
    }
}

impl Drop for Here {
    fn drop(&mut self) {
        let Here(ep, name) = self;
        let (ep, name) = (ep.clone(), *name);
        crate::runtime().spawn(async move { ep.remove_external_addr(&name).await });
    }
}

/// A way through the routers, until it is dropped: what iroh sends to `name` takes it.
pub struct Hole {
    main: Arc<netwatch::UdpSocket>,
    way: Arc<dyn Detour>,
    name: SocketAddr,
    real: SocketAddr,
    /// For the log.
    by: String,
    _here: Here,
}

/// Those there are.
static HOLES: Mutex<Vec<Weak<Hole>>> = Mutex::new(Vec::new());

impl Hole {
    fn new(main: Arc<netwatch::UdpSocket>, way: Arc<dyn Detour>, name: SocketAddr, real: SocketAddr, here: Here, by: String) -> Arc<Hole> {
        main.set_detour(name, way.clone());
        let hole = Arc::new(Hole { main, way, name, real, by, _here: here });
        let mut all = HOLES.lock().unwrap();
        all.retain(|h| h.strong_count() > 0);
        all.push(Arc::downgrade(&hole));
        hole
    }
}

impl Drop for Hole {
    fn drop(&mut self) {
        self.main.end_detour(&self.way);
    }
}

/// Keeps the way that a connection takes, if it is one of these, and a moment longer.
pub struct Keep(Option<Arc<Hole>>);

/// `there`: where iroh has the other end. With where it really is.
pub fn keep(there: SocketAddr) -> (SocketAddr, Keep) {
    let hole = HOLES.lock().unwrap().iter().filter_map(Weak::upgrade).find(|h| h.name == there);
    (hole.as_ref().map_or(there, |h| h.real), Keep(hole))
}

impl Keep {
    /// For the log: how it was found.
    pub fn by(&self) -> &str {
        self.0.as_ref().map_or("found by iroh itself", |h| &h.by)
    }
}

impl Drop for Keep {
    fn drop(&mut self) {
        if let Some(hole) = self.0.take() {
            crate::runtime().spawn(async move {
                sleep(KEPT).await;
                drop(hole);
            });
        }
    }
}

#[derive(Debug)]
struct Pair {
    s: netwatch::UdpSocket,
    real: SocketAddr,
    name: SocketAddr,
}

impl Pair {
    fn say(&self, packet: &[u8]) {
        let t = netwatch::noq_udp::Transmit { destination: self.real, ecn: None, contents: packet, segment_size: None, src_ip: None };
        let _ = self.s.try_send_noq(&t);
    }
}

impl Detour for Pair {
    fn poll_send(&self, cx: &mut Context, t: &netwatch::noq_udp::Transmit<'_>) -> Poll<io::Result<()>> {
        self.s.poll_send_noq(cx, &netwatch::noq_udp::Transmit { destination: self.real, src_ip: None, ..t.clone() })
    }

    fn poll_recv(&self, cx: &mut Context, bufs: &mut [IoSliceMut<'_>], meta: &mut [netwatch::noq_udp::RecvMeta]) -> Poll<io::Result<usize>> {
        let n = ready!(self.s.poll_recv_noq(cx, bufs, meta))?;
        for m in meta[..n].iter_mut().filter(|m| m.addr == self.real) {
            m.addr = self.name;
        }
        Poll::Ready(Ok(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_end_at_a_time_doubts_its_network() {
        for (viewers, hosts) in [(false, false), (true, false), (false, true), (true, true)] {
            let each: Vec<_> = (0..ROUNDS).map(|r| (doubts(r, true, hosts), doubts(r, false, viewers))).collect();
            assert!(each[..2] == [(false, false); 2] && each.iter().all(|(v, h)| !(*v && *h)), "{each:?}");
            // Each once, unless the other's change.
            assert_eq!((each.iter().any(|b| b.0), each.iter().any(|b| b.1)), (!hosts, !viewers));
        }
    }

    #[test]
    fn neighbours() {
        let at = |s: &str| s.split(' ').map(|a| a.parse().unwrap()).collect::<Vec<SocketAddr>>();
        let all = near(&at("203.0.113.1:7 203.0.113.4:7 198.51.100.9:7"));
        assert_eq!(all[..3], at("203.0.113.1:7 203.0.113.4:7 198.51.100.9:7"));
        assert!(at("203.0.113.0:7 203.0.113.2:7 203.0.113.3:7 203.0.113.8:7").iter().all(|a| all.contains(a)));
        assert!(all.len() == 10 && !all.contains(&at("198.51.100.10:7")[0]));
        // Two lines; two ports of one address.
        for one in ["203.0.113.1:7 198.51.100.9:7", "203.0.113.1:7 203.0.113.2:8", "203.0.113.1:7"] {
            assert_eq!(near(&at(one)), at(one));
        }
    }

    #[test]
    fn what_is_told() {
        let at = |s: &str| s.parse::<SocketAddr>().unwrap();
        let a = at("203.0.113.5:27248");
        let nets = [Theirs::Fixed(vec![a]), Theirs::Fixed(vec![a, at("198.51.100.7:2000")]), Theirs::Counts(vec![a, at("203.0.113.5:7000")]), Theirs::Any(vec![a, at("203.0.113.9:7000")], 1024..=u16::MAX), Theirs::Silent];
        for net in nets {
            let told = Told { round: 2, net, token: [7; 12], name: new_name().unwrap() };
            let m = told.message();
            assert_eq!(Told::read(&m), Some(told));
            assert_eq!(Told::read(&[&m[..], b"more"].concat()), Told::read(&m));
            // (What older versions say of any ports ends before the addresses.)
            let least = if m[14] == 2 { 16 + 3 * 6 } else { m.len() };
            assert!((0..least).all(|n| Told::read(&m[..n]).is_none()));
            assert!((least..m.len()).all(|n| matches!(Told::read(&m[..n]).unwrap().net, Theirs::Any(s, r) if s == [SocketAddr::new(a.ip(), 1024)] && r == (1024..=u16::MAX))));
        }
        // Nobody is sent to somewhere at home, or to a service.
        for no in ["192.168.0.1:27248", "127.0.0.1:27248", "203.0.113.5:53"] {
            let told = Told { round: 0, net: Theirs::Counts(vec![at(no)]), token: [7; 12], name: new_name().unwrap() };
            assert_eq!(Told::read(&told.message()), None, "{no}");
            let told = Told { round: 0, net: Theirs::Silent, token: [7; 12], name: at(no) };
            assert_eq!(Told::read(&told.message()), None, "{no}");
        }
    }

    #[test]
    fn when_a_round_is_over() {
        let told = |round| Told { round, net: Theirs::Silent, token: [7; 12], name: new_name().unwrap() }.message();
        for (m, is) in [(vec![OVER, 1], true), (vec![OVER, 0], false), (told(2), true), (told(1), false), (vec![VERSION, 1], false)] {
            assert_eq!(over(&m, 1).is_some(), is, "{m:?}");
        }
        let name = new_name().unwrap();
        assert_eq!(read_name(&name_message(1, name), 1), Some(name));
        assert!(read_name(&name_message(0, name), 1).is_none() && read_name(&name_message(1, "203.0.113.5:2000".parse().unwrap()), 1).is_none());
    }

    #[test]
    fn ports_to_open() {
        let seen = [30206, 30206, 23463].map(|p| SocketAddr::from(([203, 0, 113, 5], p)));
        let (all, first) = likely(&seen);
        let all: Vec<_> = all.iter().map(|a| a.port()).collect();
        assert_eq!(all[..2], [30207, 30208]);
        // Both blocks and after the end of the first; then those beside them.
        assert!((29952..=30366).chain(23296..=23551).all(|p| all[..first].contains(&p)));
        assert_eq!(all.iter().collect::<HashSet<_>>(), (29696..=30463).chain(23040..=23807).collect::<Vec<_>>().iter().collect());
        assert_eq!(all.len(), 6 * 256);
        let last = [65000, 1030].map(|p| SocketAddr::from(([203, 0, 113, 5], p)));
        assert!(likely(&last).0.iter().all(|a| a.port() >= 1024));
        // On several addresses: the blocks seen first, and no place twice.
        let on = |n: u8, p: u16| SocketAddr::from(([203, 0, 113, n], p));
        let seen = [on(1, 7000), on(2, 9001), on(1, 7001)];
        let all = anywhere(&ips(&seen), &seen, 1024..=u16::MAX, 4096);
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), 4096);
        assert!((6912..7168).all(|p| all[..512].contains(&on(1, p))) && (8960..9216).all(|p| all[..512].contains(&on(2, p))));
        assert_eq!(anywhere(&ips(&seen[..1]), &seen[..1], 6912..=7167, 2048).len(), 256);
        let on = |all: &[u8]| all.iter().map(|n| IpAddr::from([203, 0, 113, *n])).collect::<Vec<_>>();
        assert_eq!(between(on(&[7, 3, 5]), 0), on(&[7, 3, 5]));
        assert_eq!(between(on(&[7, 3, 5]), 1), on(&[7, 3, 5, 0, 1, 2, 4, 6]));
        assert_eq!(between(on(&[254, 255]), 1), on(&[254, 255]));
        assert_eq!(between(on(&[9]), 1), on(&[9]));
        assert_eq!(between(on(&[7, 90]), 1), on(&[7, 90]));
        assert_eq!(by_turns(vec![vec![1, 4].into_iter(), vec![2].into_iter(), vec![3, 5, 6].into_iter()]).collect::<Vec<_>>(), [1, 2, 3, 4, 5, 6]);
        let mut few = some_of(2000..=2100);
        few.sort();
        assert_eq!(few, (2000..=2100).collect::<Vec<_>>());
        let mut many = some_of(1024..=u16::MAX);
        many.sort();
        many.dedup();
        assert_eq!(many.len(), OPENED);
    }
}
