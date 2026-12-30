//! How a page and this computer get through to each other: as two uulans do (see `punch`), except that
//! a browser can only ask from its connections, some 20 addresses a second each, and can't open its
//! router for others. So all is thought out here, and the page does as told:
//!  - this end keeps its port: its router is opened for the ports the page may have, and the page asks
//!    from as many connections as it takes.
//!  - the page keeps its ports, of which it has several: this end sends to them from many sockets, and
//!    the page asks at where those may be; not many places, but there are many sockets for each.
//!  - both count: as two uulans do.
//!  - nothing of that will do, or didn't at once: over TCP too, at the same time. A browser doesn't say
//!    what port it connects from, so that is as if its ports were any: this end's router is opened for
//!    many of them, all from one port here, and the page connects many times.

use super::hub::{Hub, Sock};
use crate::notes::Notes;
use crate::ports::{self, Net, BLOCK};
use crate::punch::{anywhere, between, by_turns, doubts, fine, ips, likely, near, pace, packet, Theirs, COUNTED, FEW, FIRST, HOPS, LATE, MANY, OPENED, ROUNDS, THIS};
use crate::{card, stun, tcp};
use anyhow::Result;
use iroh::Endpoint;
use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;
use tokio::task::{JoinHandle, JoinSet};
use tokio::time::{sleep, timeout};

/// Where there is nothing to try but TCP, the page gives up after so many rounds. (Else `ROUNDS`.)
const ROUNDS_TCP: u8 = 3;
/// A browser takes so long to be connected once it got through: the page waits that much longer.
const CONNECTS: Duration = Duration::from_millis(400);
/// Where there is nothing to try, the page comes again after so long.
const AGAIN: Duration = Duration::from_millis(600);
/// Where the ports begin that it takes for connections.
const LINUX: u16 = 32768;
/// Connections of a page whose ports may be any. With two sockets here, each open for 2048 ports, that
/// gets through 98 % of the times, a second round almost always.
const ANY: usize = 64;
const TWO: usize = 2;
/// Where both ends count: connections, and the one after the other's count that they go to.
const BOTH: usize = 64;
const AHEAD: u16 = 24;
/// Sockets here for each of the page's ports, where this end counts, and those ports.
const EACH: usize = 48;
const PORTS: usize = 4;
/// The same where this end's ports may be any.
const EACH_ANY: usize = 256;
const PORTS_ANY: usize = 16;
/// Places that each of the page's connections asks at.
const PLACES: usize = 48;
const PLACES_ANY: usize = 80;

/// Connections of the page over TCP. (It can have 500 in all, those it has closed included.)
const TCP: usize = 96;
/// How long that may take.
const TCP_WITHIN: Duration = Duration::from_millis(2500);

/// What the page has found out about its network.
pub struct Page {
    /// Its connections, where each is seen as one address by everybody.
    pub own: Vec<SocketAddr>,
    /// The same where the network has several addresses, and a connection the same port on each of them,
    /// by where it goes.
    pub lines: Vec<Vec<SocketAddr>>,
    /// Else what they were seen as, in that order, the last `now` of them just now.
    pub seen: Vec<SocketAddr>,
    pub now: usize,
    /// Its addresses as websites see them, if they were asked.
    pub ip: Vec<IpAddr>,
    /// Where its system takes ports from.
    pub ports: RangeInclusive<u16>,
}

impl Page {
    /// `doubted`: its ports are not to be taken for fixed.
    fn net(&self, doubted: bool) -> Theirs {
        let some = |all: &[SocketAddr]| all.iter().filter(|a| fine(a)).copied().collect::<Vec<_>>();
        let own = some(&self.each().concat());
        match some(&self.seen) {
            _ if !own.is_empty() && !doubted => Theirs::Fixed(own),
            seen if !seen.is_empty() => (&ports::judge(&seen, self.now)).into(),
            _ if !own.is_empty() => (&ports::any(own)).into(),
            _ => Theirs::Silent,
        }
    }

    /// Its connections, each with where it may be.
    fn each(&self) -> Vec<Vec<SocketAddr>> {
        let some = |all: &Vec<SocketAddr>| all.iter().filter(|a| fine(a)).copied().collect();
        if self.lines.is_empty() { self.own.iter().map(|a| some(&vec![*a])).collect() } else { self.lines.iter().map(some).collect() }
    }
}

/// Of an end whose ports may be any.
pub type Seen = (Vec<SocketAddr>, RangeInclusive<u16>);

/// What it is to do now.
#[derive(Default)]
pub struct Plan {
    /// Say again how it is, with so many connections of its own.
    pub more: usize,
    pub any: Option<Seen>,
    /// Where each of its own connections is to ask.
    pub own: Vec<Vec<SocketAddr>>,
    /// So many new ones, and where they ask.
    pub new: (usize, Vec<SocketAddr>),
    /// The same beside those, over TCP.
    pub also: (usize, Vec<SocketAddr>),
    /// There is no more to try after this.
    pub last: bool,
    /// How long it may take.
    pub within: Duration,
    /// To be held as long.
    pub held: Vec<Arc<Sock>>,
}

/// What is kept of a page from one round to the next.
pub struct Mind {
    pub notes: Arc<Notes>,
    /// What it said last time, if that was that ports here may be any and the page should come again.
    any: Option<Seen>,
    /// This end's port for TCP: asked for ahead of time, as that takes a while.
    port: Option<JoinHandle<Result<tcp::Port>>>,
    /// How the network here is, if that wasn't known in time.
    net: Option<JoinHandle<Net>>,
    /// It lets no UDP through.
    silent: bool,
    /// There was nothing to try.
    nothing: bool,
}

impl Mind {
    pub fn new() -> Mind {
        Mind { notes: Notes::new(), any: None, port: None, net: None, silent: false, nothing: false }
    }

    async fn net(&mut self, ep: &Endpoint) -> Net {
        if self.silent {
            return Net::Silent;
        }
        let (ep, notes) = (ep.clone(), self.notes.clone());
        let mut net = self.net.take().unwrap_or_else(|| tokio::spawn(async move { ports::here(&ep, &notes).await }));
        match timeout(LATE, &mut net).await {
            Ok(net) => {
                let net = net.unwrap_or(Net::Silent);
                self.silent = matches!(net, Net::Silent);
                net
            }
            Err(_) => {
                self.net = Some(net);
                Net::Silent
            }
        }
    }

    fn port(&mut self, ep: &Endpoint) -> JoinHandle<Result<tcp::Port>> {
        let (ep, notes) = (ep.clone(), self.notes.clone());
        self.port.take().unwrap_or_else(|| tokio::spawn(async move { tcp::port(&ep, &notes).await }))
    }
}

/// Opens this end's router for the page, as far as that goes, and says what the page is to do.
pub async fn round(hub: &Arc<Hub>, ep: &Endpoint, page: &Page, round: u8, mind: &mut Mind) -> Plan {
    let notes = mind.notes.clone();
    // (Asked for now, it is there for the next round.)
    let port = mind.port(ep);
    let net = match mind.any.take() {
        // (Then it doesn't matter.)
        _ if page.net(false) == Theirs::Silent => Net::Silent,
        Some((seen, range)) => Net::Any(seen, range),
        None => match mind.net(ep).await {
            Net::Fixed(_, seen) if doubts(round, false, page.own.is_empty() && page.lines.is_empty()) => {
                notes.add(format!("round {round}: this network taken for one that changes ports after all"));
                ports::after_all(ep, &seen, &notes).await
            }
            net => net,
        },
    };
    let doubted = doubts(round, true, !matches!(net, Net::Fixed(..)));
    let theirs = page.net(doubted);
    notes.add(format!("round {round}: {} here, {} there{}", Theirs::from(&net).shown(), theirs.shown(), if doubted { ", after all" } else { "" }));
    let luck = theirs.luck() || Theirs::from(&net).luck();
    let mut plan = over_udp(hub, ep, page, net, theirs.clone(), round, &notes).await;
    if let Some(any) = &plan.any {
        (mind.any, mind.port) = (Some(any.clone()), Some(port));
        return plan;
    }
    let nothing = plan.own.is_empty() && plan.new.0 == 0;
    plan.last = round + 1 >= if nothing { ROUNDS_TCP } else { ROUNDS };
    // Beside UDP every other time: from the second one on, or at once where UDP is luck.
    let tries = if nothing { round } else { round / 2 };
    if nothing || (round % 2 == 1) != luck {
        if let Some(at) = over_tcp(hub, port, page, &theirs, tries, &notes).await {
            plan.also = (TCP, at);
            plan.within = plan.within.max(TCP_WITHIN);
        } else if nothing {
            // (It may look different once more: networks of several lines do.)
            plan.last = std::mem::replace(&mut mind.nothing, true);
            plan.within = AGAIN;
        }
    } else {
        mind.port = Some(port);
    }
    plan.within += CONNECTS;
    notes.add(format!("round {round}: {}{}", plan.shown(), if plan.last { ", the last one" } else { "" }));
    plan
}

impl Plan {
    /// For the log.
    fn shown(&self) -> String {
        let mut all = Vec::new();
        if !self.own.is_empty() {
            all.push(format!("{} connection(s) of the page's ask at up to {} place(s)", self.own.len(), self.own.iter().map(Vec::len).max().unwrap_or(0)));
        }
        for ((n, at), over) in [(&self.new, "UDP"), (&self.also, "TCP")] {
            if *n > 0 {
                all.push(format!("{n} new ones over {over} at {}", crate::notes::some(at)));
            }
        }
        let all = if all.is_empty() { "nothing to try".into() } else { all.join(", ") };
        format!("{all}; {} socket(s) here, {} ms", self.held.len(), self.within.as_millis())
    }
}

async fn over_udp(hub: &Arc<Hub>, ep: &Endpoint, page: &Page, net: Net, theirs: Theirs, round: u8, notes: &Notes) -> Plan {
    let hops = HOPS.get(round as usize).copied();
    let plan = Plan { within: MANY, ..Plan::default() };
    let listen = |all: Vec<_>| all.into_iter().map(|s| hub.listen(s)).collect::<Vec<_>>();
    // Of the page's connections that keep their ports the first few, and all places where those may be,
    // each with whose it is.
    let each = page.each();
    let places = |n: usize| -> Vec<_> { each.iter().take(n).enumerate().flat_map(|(k, all)| all.iter().map(move |a| (k, *a))).collect() };
    match (net, theirs) {
        (Net::Fixed(s, at), Theirs::Fixed(_)) => {
            let socks = listen(vec![s]);
            let near = |all: &Vec<SocketAddr>| if round > 0 { near(all) } else { all.clone() };
            let all: Vec<_> = each.iter().flat_map(near).map(|a| (0, a)).collect();
            let first = all.len();
            open(&socks, all, hops, first).await;
            Plan { own: vec![near(&at); each.len()], within: FEW, held: socks, ..plan }
        }
        (Net::Fixed(s, at), Theirs::Counts(seen)) => {
            let socks = listen(vec![s]);
            let (opens, first) = likely(&seen);
            open(&socks, opens.into_iter().map(|a| (0, a)).collect(), hops, first).await;
            Plan { new: (COUNTED, at), held: socks, ..plan }
        }
        (Net::Fixed(s, mut at), Theirs::Any(seen, range)) => {
            // (Several addresses: more, as far as time goes.)
            let ips = between(ips(&seen), round);
            let most = if ips.len() > 1 { OPENED * 3 / 2 } else { OPENED };
            at.truncate(TWO * 2);
            let mut socks = vec![s];
            if let (Some(s), servers) = (card::sockets(TWO - 1).pop(), stun::servers(ep).await) {
                if let Some(a) = stun::seen_as(&s, &servers, 1).await.pop() {
                    socks.push(s);
                    // (It is on as many.)
                    let all: Vec<_> = if at.len() > 1 { at.iter().map(|b| SocketAddr::new(b.ip(), a.port())).collect() } else { vec![a] };
                    at.extend(all);
                }
            }
            let socks = listen(socks);
            let one = |i| anywhere(&ips, &seen, range.clone(), most).into_iter().map(move |a| (i, a));
            let opens = by_turns((0..socks.len()).map(one).collect()).collect();
            let first = FIRST * socks.len();
            open(&socks, opens, hops, first).await;
            Plan { new: (ANY, at), held: socks, ..plan }
        }
        (Net::Counts(before), Theirs::Fixed(_)) => {
            // (Each place takes `EACH` of the ports here, of which there aren't many.)
            let to = places(if page.lines.is_empty() { PORTS } else { 1 });
            let socks = listen(card::sockets(EACH));
            let opens: Vec<_> = to.iter().flat_map(|(_, a)| (0..socks.len()).map(move |i| (i, *a))).collect();
            let all = opens.len();
            open(&socks, opens, hops, all).await;
            // Where the count is now tells what came in between.
            let after = ports::more(&stun::servers(ep).await, notes).await;
            let mut own = vec![Vec::new(); to.last().map_or(0, |(k, _)| k + 1)];
            // (A browser asks at twenty a second. So of each place's ports only some, from the middle.)
            let some = if to.len() > PORTS { PLACES / to.len().min(PLACES) } else { PLACES };
            for (n, (k, _)) in to.iter().enumerate() {
                own[*k].extend(guess(&before, &after, n).into_iter().skip(if some < PLACES { PLACES / 4 } else { 0 }).take(some));
            }
            Plan { own, within: Duration::from_millis(3000), held: socks, ..plan }
        }
        (Net::Any(seen, range), Theirs::Fixed(_)) => {
            if each.len() < PORTS_ANY {
                return Plan { more: PORTS_ANY - each.len(), any: Some((seen, range)), ..plan };
            }
            let mut to = places(PORTS_ANY);
            to.truncate(PORTS_ANY * 4);
            let socks = listen(card::sockets(EACH_ANY));
            let opens: Vec<_> = (0..socks.len()).flat_map(|i| to.iter().map(move |(_, a)| (i, *a))).collect();
            let first = opens.len() / 3;
            open(&socks, opens, hops, first).await;
            let ips = between(ips(&seen), round);
            let some = |_| crate::punch::some_of(range.clone()).into_iter().take(PLACES_ANY).zip(ips.iter().cycle()).map(|(p, ip)| SocketAddr::new(*ip, p)).collect();
            Plan { own: (0..PORTS_ANY).map(some).collect(), within: Duration::from_millis(5000), held: socks, ..plan }
        }
        (Net::Counts(here), Theirs::Counts(there)) => {
            let ahead = |a: &SocketAddr| Some(SocketAddr::new(a.ip(), a.port().checked_add(AHEAD)?));
            let (Some(here), Some(there)) = (ahead(&here[0]), ahead(&there[0])) else { return plan };
            let socks = listen(card::sockets(BOTH));
            let opens: Vec<_> = (0..socks.len()).map(|i| (i, there)).collect();
            let all = opens.len();
            open(&socks, opens, hops, all).await;
            Plan { new: (BOTH, vec![here]), held: socks, ..plan }
        }
        _ => plan,
    }
}

/// Opens this end's router for the page's connections over TCP: where they are to go, if that is any
/// use. `n`: the how manieth time.
async fn over_tcp(hub: &Arc<Hub>, port: JoinHandle<Result<tcp::Port>>, page: &Page, theirs: &Theirs, n: u8, notes: &Arc<Notes>) -> Option<Vec<SocketAddr>> {
    // Websites are asked over TCP too: it's likely one of those. (Unless a proxy asked.)
    // Unless that is one of the several it has over UDP: then any of them, a website knows but one.
    let mut ips = page.ip.clone();
    let (udp, block) = (crate::punch::ips(theirs.all()), |ip: &IpAddr| match ip {
        IpAddr::V4(ip) => ip.octets()[..3].to_vec(),
        IpAddr::V6(_) => vec![],
    });
    let several = udp.len() > 1 && ips.iter().any(|a| udp.iter().any(|b| block(a) == block(b)));
    if ips.is_empty() || several || n >= 2 {
        ips.extend(udp);
    }
    let mut known = HashSet::new();
    ips.retain(|ip| stun::public(&SocketAddr::new(*ip, 1024)) && known.insert(*ip));
    ips.truncate(8);
    let ips = between(ips, if several { 1 } else { n });
    let here = port.await.ok()?.inspect_err(|e| notes.add(format!("TCP: {e:#}"))).ok()?;
    // (This end's port has to be one, whoever asks.)
    let at = here.seen.clone();
    if ips.is_empty() || at.is_empty() || crate::punch::ips(&at).len() != at.len() {
        notes.add(format!("TCP, try {}: no use trying, {}", n + 1, if ips.is_empty() { "the page's address isn't known" } else { "ports here aren't fixed" }));
        return None;
    }
    // Many routers leave the ports as they are, if they do so over UDP.
    let kept = n % 2 == 0 && !matches!(theirs, Theirs::Any(..));
    let range = if kept { page.ports.clone() } else { 1024..=u16::MAX };
    // (Linux, and so Android, gives connections only every other one, as long as there are any.)
    let each = if kept && *range.start() == LINUX { 2 } else { 1 };
    let most = if kept && ips.len() == 1 { tcp::OPENED } else { 2 * tcp::OPENED };
    let to = tcp::anywhere(&ips, range.step_by(each), most);
    let (tell, told) = oneshot::channel();
    let (hub, notes) = (hub.clone(), notes.clone());
    tokio::spawn(async move {
        let (mut all, mut pace) = (JoinSet::new(), pace());
        let hops = HOPS[n as usize % 2];
        for (i, to) in to.into_iter().enumerate() {
            let port = here.port;
            all.spawn(async move { (tcp::open(port, to, hops).await, to) });
            if i % 16 == 15 {
                pace.tick().await;
            }
        }
        // (A connection that comes before its place is open is refused, and may keep it from being opened.)
        sleep(Duration::from_millis(20)).await;
        let _ = tell.send(());
        let _ = timeout(TCP_WITHIN + CONNECTS + Duration::from_secs(1), async {
            while let Some(one) = all.join_next().await {
                let Ok((s, from)) = one else { continue };
                notes.add(format!("TCP, try {}: {from} is connected", n + 1));
                hub.stream(s, from);
            }
        })
        .await;
        drop(here);
    });
    let _ = told.await;
    Some(at)
}

/// Sends from those sockets to those places, for the router here to let answers in: with packets that
/// end after `hops`. Returns when the `first` are on their way; the others follow.
pub async fn open(socks: &[Arc<Sock>], opens: Vec<(usize, SocketAddr)>, hops: Option<u32>, first: usize) {
    let (tell, told) = oneshot::channel();
    let socks = socks.to_vec();
    tokio::spawn(async move {
        let mut tell = Some(tell);
        let far = |hops: u32| socks.iter().for_each(|s| s.hops(hops));
        if let Some(hops) = hops {
            far(hops);
        }
        // (Few of them can be sent again, should one get lost.)
        let times = if opens.len() <= 2 * BOTH { 3 } else { 1 };
        for time in 0..times {
            let mut pace = pace();
            for (n, (i, to)) in opens.iter().enumerate() {
                socks[*i].opens(&packet(THIS, None), *to);
                if n % 8 == 7 {
                    pace.tick().await;
                }
                if n + 1 == first {
                    let _ = tell.take().map(|t| t.send(()));
                }
            }
            if time + 1 < times {
                sleep(Duration::from_millis(100)).await;
            }
        }
        if hops.is_some() {
            far(64);
        }
    });
    let _ = told.await;
}

/// Where sockets here are seen from the page's address number `k`, where this end counts: `EACH` sent to
/// each of its addresses, one after the other. `before` and `after`: what others were seen as then.
fn guess(before: &[SocketAddr], after: &[SocketAddr], k: usize) -> Vec<SocketAddr> {
    let last = before[0];
    let counts = after.iter().any(|a| a.ip() == last.ip() && (1..=EACH as u16 * 8).contains(&a.port().wrapping_sub(last.port())));
    // (Something else on this network may have taken a few in between.)
    let from = last.port().saturating_add((k * EACH) as u16 + 4);
    let next = (from..=u16::MAX).take(if counts { PLACES * 2 / 3 } else { PLACES / 6 });
    // The others are anywhere in the blocks.
    let blocks: HashSet<u16> = before[1..].iter().chain(after).filter(|a| a.ip() == last.ip()).map(|a| a.port() / BLOCK).collect();
    let any = blocks.into_iter().flat_map(|b| b * BLOCK..=b * BLOCK + (BLOCK - 1)).filter(|p| *p >= 1024);
    let mut known = HashSet::new();
    let all = next.chain(shuffled(any.collect())).filter(|p| known.insert(*p)).take(PLACES);
    all.map(|p| SocketAddr::new(last.ip(), p)).collect()
}

fn shuffled(mut all: Vec<u16>) -> Vec<u16> {
    let mut any = vec![0; 2 * all.len()];
    let _ = getrandom::fill(&mut any);
    let mut by: Vec<_> = any.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).zip(all.drain(..)).collect();
    by.sort();
    by.into_iter().map(|(_, p)| p).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_this_end_counts() {
        let at = |p: u16| SocketAddr::from(([203, 0, 113, 5], p));
        // 192 ports were given out one after the other, some to others.
        let (before, after) = ([at(30206), at(30206), at(23742)], [at(30405), at(30406), at(23750)]);
        for k in 0..PORTS {
            let all = guess(&before, &after, k);
            assert_eq!(all.len(), PLACES);
            let first = 30207 + (k * EACH) as u16;
            // Whether nobody took one or a dozen in between.
            for others in [0, 12] {
                let real = first + others..first + others + EACH as u16;
                assert!(all.iter().filter(|a| real.contains(&a.port())).count() >= 20, "{k} {others}");
            }
            assert!(all.iter().any(|a| a.port() / BLOCK == 23742 / BLOCK));
        }
        // They come from anywhere in the blocks.
        let all = guess(&before, &[at(23900), at(30001)], 0);
        assert_eq!(all.len(), PLACES);
        assert!(all.iter().filter(|a| a.port() / BLOCK == 23742 / BLOCK).count() > 2);
    }
}
