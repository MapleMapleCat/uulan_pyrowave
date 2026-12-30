//! 外网直连: a session between two computers behind different routers, straight from one to the other.
//! iroh finds the way through the routers; for that the two exchange their addresses over a server:
//! iroh's public ones, and one's own (iroh-relay) beside them. Nothing of the session goes over that:
//! without a straight way there is no connection.
//!
//! Both ends are bridges to ports of their own computer, so uulan's protocol, encryption included, is
//! the same as on a LAN: the viewer connects to the `Way`'s ports, and the `Door` connects to the
//! host's. A TCP connection is a QUIC stream, a UDP packet a datagram with a byte before it: which of
//! the viewer's sockets it is from or for.

mod card;
mod names;
mod notes;
mod ports;
mod punch;
mod servers;
mod stun;
mod tcp;
#[cfg(any(target_os = "macos", windows, target_os = "linux"))]
mod web;

use anyhow::{anyhow, bail, Context, Result};
use iroh::endpoint::transports::{FourTuple, PathSelection, PathSelectionContext, PathSelector};
use iroh::endpoint::{presets, ConnectOptions, Connection, Controller, ControllerFactory, Incoming, QuicTransportConfig, RecvStream, SendStream};
use iroh::dns::DnsResolver;
use iroh::defaults::prod::default_relay_map;
use iroh::{Endpoint, EndpointAddr, EndpointId, RelayMode, RelayUrl, SecretKey, TransportAddr, Watcher};
use notes::Notes;
use std::any::Any;
use std::collections::HashMap;
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpSocket, TcpStream, UdpSocket};
use tokio::runtime::Runtime;
use tokio::sync::{oneshot, watch, OnceCell};
use tokio::task::{AbortHandle, JoinHandle, JoinSet};

/// The control connection and the packets.
const SESSION: &[u8] = b"uulan/session/1";
/// File connections, apart: they are to leave room for the picture, which paces itself.
const FILES: &[u8] = b"uulan/files/1";

/// How long the two may take to meet at the server: packets to one abroad get lost a lot.
const MEET: Duration = Duration::from_secs(20);
/// One's own servers have so long before iroh's are asked too. (crates/web/page/far.js: the same.)
const HEAD_START: Duration = Duration::from_secs(1);
/// How often the host looks where its own servers are now (a record is asked for again only when its
/// time is over), and when nobody could tell.
const LOOK_AGAIN: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 60 });
const NOT_TOLD: Duration = Duration::from_secs(10);
/// And then to find a straight way.
const FIND: Duration = Duration::from_secs(30);
/// How long a connection lasts without one (a computer changing networks).
const LOST: Duration = Duration::from_secs(3);
/// Connections a host has at a time; whoever makes them hasn't said the password yet.
const VIEWERS: usize = 8;
/// uulan's packets for tunnels, encrypted.
const LONGEST: usize = 1224;
/// Room for those, the byte before them and QUIC's own (at most 38), from the first one on.
const MTU: u16 = LONGEST as u16 + 1 + 38;
/// The viewer has two sockets, a new session two others.
const SOCKETS: usize = 32;

fn runtime() -> &'static Runtime {
    static RT: OnceLock<Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_name("p2p").enable_all().build().expect("threads for p2p")
    })
}

/// No limit from QUIC: uulan sets the bitrate by what the line carries, and takes loss that isn't
/// congestion for what it is. (Cubic and BBR3 hold a 10 Mbit/s picture back for seconds at 2 % loss.)
#[derive(Clone, Debug)]
struct Unlimited;

impl Unlimited {
    /// In flight: 100 Mbit/s at 300 ms.
    const WINDOW: u64 = 4 << 20;
}

impl Controller for Unlimited {
    fn on_congestion_event(&mut self, _: Instant, _: Instant, _: bool, _: bool, _: u64, _: u64) {}
    fn on_mtu_update(&mut self, _: u16) {}
    fn window(&self) -> u64 {
        Self::WINDOW
    }
    fn initial_window(&self) -> u64 {
        Self::WINDOW
    }
    fn clone_box(&self) -> Box<dyn Controller> {
        Box::new(self.clone())
    }
    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

impl ControllerFactory for Unlimited {
    fn build(self: Arc<Self>, _: Instant, _: u16) -> Box<dyn Controller> {
        Box::new(Unlimited)
    }
}

fn transport(alpn: &[u8]) -> QuicTransportConfig {
    let t = QuicTransportConfig::builder().initial_mtu(MTU).min_mtu(MTU);
    if alpn == FILES {
        return t.build();
    }
    // (`send_window` is for streams only: what is copied over the control connection mustn't flood
    // the line either.)
    t.congestion_controller_factory(Arc::new(Unlimited))
        .send_window(256 << 10)
        .datagram_send_buffer_size(4 << 20)
        .datagram_receive_buffer_size(Some(8 << 20))
        .build()
}

/// Why a computer isn't reached (in the error of `Way::find`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NoWay {
    /// It isn't where one asks for it.
    NotThere,
    /// It is, but the networks let nothing straight through.
    NotStraight,
}

impl std::fmt::Display for NoWay {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            NoWay::NotThere => "not to be found",
            NoWay::NotStraight => "no straight way",
        })
    }
}

/// What the door is known by that `key` opens.
pub fn id_of(key: [u8; 32]) -> String {
    SecretKey::from_bytes(&key).public().to_string()
}

/// Where an endpoint is found.
#[derive(Clone, Debug, PartialEq)]
enum Meet {
    /// At iroh's public servers, each computer at the nearest; which one that is, is looked up there too.
    Public,
    /// At the nearest of these, and nothing of iroh's.
    At(Vec<RelayUrl>),
    #[cfg(test)]
    Nowhere,
}

/// `server`, as from `Door::address`: which of iroh's the computer is at, if it says that; and the
/// place besides those.
fn places(server: &str) -> Result<(Option<RelayUrl>, Option<RelayUrl>)> {
    let url = |s: &str| if s.is_empty() { Ok(None) } else { s.parse::<RelayUrl>().map(Some).map_err(|e| anyhow!("{s}: {e:#}")) };
    let said = url(server)?;
    let irohs = said.as_ref().and_then(|u| u.host_str()).is_none_or(|h| h.trim_end_matches('.').ends_with(".iroh.link"));
    Ok(if irohs { (said, url(servers::OURS)?) } else { (None, said) })
}

/// Of the ways there are, the quickest straight one; never a relay.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Straight {
    Any,
    /// Only by addresses of the open internet: UULAN_P2P_FAR, to try at home what happens away from it.
    Far,
    /// As if none led there.
    #[cfg(test)]
    None,
}

impl Straight {
    fn wanted() -> Straight {
        if std::env::var_os("UULAN_P2P_FAR").is_some() { Straight::Far } else { Straight::Any }
    }

    fn takes(&self, p: &FourTuple) -> bool {
        let FourTuple::Ip { remote, .. } = p else { return false };
        match self {
            Straight::Any => true,
            Straight::Far => internets(remote.ip()),
            #[cfg(test)]
            Straight::None => false,
        }
    }
}

/// An address of the open internet, not of a private network.
fn internets(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(a) => !(a.is_private() || a.is_loopback() || a.is_link_local() || names::fake(&a)),
        IpAddr::V6(a) => a.segments()[0] & 0xE000 == 0x2000,
    }
}

/// Whether the way to `there` leads out of the network this computer is in. (Neighbours have
/// addresses of the internet too, with IPv6.)
fn outside(there: IpAddr) -> bool {
    let there = there.to_canonical();
    // Which address packets to there leave from. (Nothing is sent.)
    let from = || {
        let any: IpAddr = if there.is_ipv4() { Ipv4Addr::UNSPECIFIED.into() } else { Ipv6Addr::UNSPECIFIED.into() };
        let s = std::net::UdpSocket::bind((any, 0)).ok()?;
        s.connect((there, 9)).ok()?;
        Some(s.local_addr().ok()?.ip())
    };
    internets(there) && !from().is_some_and(|here| neighbours(here, there))
}

fn neighbours(a: IpAddr, b: IpAddr) -> bool {
    match (a, b) {
        (IpAddr::V4(a), IpAddr::V4(b)) => a.octets()[..3] == b.octets()[..3],
        (IpAddr::V6(a), IpAddr::V6(b)) => a.segments()[..4] == b.segments()[..4],
        _ => false,
    }
}

impl PathSelector for Straight {
    fn select(&self, ctx: &PathSelectionContext<'_>) -> PathSelection {
        let rtt = |p: Option<Duration>| p.unwrap_or(Duration::MAX);
        let ways = || ctx.paths().filter(|p| self.takes(p.network_path()));
        let mut to = PathSelection::none();
        let Some(best) = ways().min_by_key(|p| rtt(p.stats().map(|s| s.rtt))) else { return to };
        // Not back and forth between two as good.
        let now = ways().find(|p| Some(p.network_path()) == ctx.current());
        let stay = now.filter(|n| rtt(n.stats().map(|s| s.rtt)) <= rtt(best.stats().map(|s| s.rtt)) + Duration::from_millis(5));
        to.set(stay.as_ref().unwrap_or(&best));
        to
    }
}

async fn endpoint(key: SecretKey, meet: &Meet, ways: Straight, host: bool) -> Result<Endpoint> {
    card::use_it();
    let mut b = match meet {
        Meet::Public => Endpoint::builder(presets::N0),
        Meet::At(all) => Endpoint::builder(presets::Minimal).relay_mode(RelayMode::Custom(all.iter().cloned().collect())),
        #[cfg(test)]
        Meet::Nowhere => Endpoint::builder(presets::Minimal).relay_mode(RelayMode::Disabled),
    };
    b = b.secret_key(key).dns_resolver(names::resolver()).path_selector(Arc::new(ways)).transport_config(transport(SESSION));
    if host {
        b = b.alpns(vec![SESSION.to_vec(), FILES.to_vec()]);
    }
    let ep = b.bind().await.map_err(|e| anyhow!("{e:#}"))?;
    #[cfg(test)]
    if *meet == Meet::Nowhere {
        return Ok(ep);
    }
    tokio::spawn(stun::keep(ep.clone()));
    Ok(ep)
}

/// Where the other end is, if the connection goes straight there.
fn straight(c: &Connection) -> Option<SocketAddr> {
    c.paths().iter().find(|p| p.is_selected()).and_then(|p| match p.remote_addr() {
        TransportAddr::Ip(a) => Some(SocketAddr::new(a.ip().to_canonical(), a.port())),
        _ => None,
    })
}

/// What stands behind `server` (https://…), and whether two computers can find each other there. Err:
/// what is wrong with it, for the user.
pub fn try_server(server: &str) -> Vec<(String, Result<(), &'static str>)> {
    let Ok(server) = server.parse::<RelayUrl>() else { return vec![(server.into(), Err(NO_ANSWER))] };
    runtime().block_on(async {
        let all = servers::behind(&names::resolver(), &server).await.unwrap_or_else(|| servers::itself(&server));
        if all.is_empty() {
            return vec![(servers::shown(&server), Err("没查到 TXT 记录"))];
        }
        let itself = all == [server.clone()];
        let tried = all.into_iter().map(|s| (servers::shown(&s), tokio::spawn(try_one(s)))).collect::<Vec<_>>();
        let mut out = Vec::new();
        for (name, one) in tried {
            let works = one.await.unwrap_or(Err(NO_ANSWER));
            let nothing = itself && server.domain().is_some() && works == Err(NO_ANSWER);
            out.push((name, if nothing { Err("没查到 TXT 记录，也连不上这个服务器") } else { works }));
        }
        out
    })
}

const NO_ANSWER: &str = "连不上，请检查地址、端口和证书";

async fn try_one(server: RelayUrl) -> Result<(), &'static str> {
    let ep = endpoint(SecretKey::generate(), &Meet::At(vec![server]), Straight::Any, false).await.map_err(|_| NO_ANSWER)?;
    let works = if tokio::time::timeout(Duration::from_secs(8), ep.online()).await.is_ok() {
        Ok(())
    } else {
        let denied = ep.home_relay_status().get().iter().any(|s| s.auth_denied_reason().is_some());
        Err(if denied { "这个服务器不让 uulan 使用" } else { NO_ANSWER })
    };
    ep.close().await;
    works
}

async fn until_straight(c: &Connection, within: Duration) -> Option<SocketAddr> {
    let end = Instant::now() + within;
    while c.close_reason().is_none() && Instant::now() < end {
        if let Some(a) = straight(c) {
            return Some(a);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    None
}

/// How the network here is: found out while the two meet.
fn how_it_is(ep: &Endpoint, notes: &Arc<Notes>) -> JoinHandle<ports::Net> {
    let (ep, notes) = (ep.clone(), notes.clone());
    tokio::spawn(async move {
        // (It asks the system: that may take a moment.)
        let (ep2, notes2) = (ep.clone(), notes.clone());
        tokio::task::spawn_blocking(move || notes2.who(&ep2));
        ports::here(&ep, &notes).await
    })
}

/// Waits for a straight way, and looks for one where iroh can't (see `punch`). `net`: how the network
/// here is. With what the other end goes on to say.
async fn look(ep: &Endpoint, c: &Connection, viewer: bool, net: JoinHandle<ports::Net>, notes: &Arc<Notes>) -> (Option<(SocketAddr, punch::Keep)>, punch::Hears) {
    let (hears, holes) = (punch::Hears::new(c), Mutex::default());
    let search = punch::Search { ep, c, viewer, hears: &hears, notes, holes: &holes };
    let there = tokio::select! {
        there = until_straight(c, FIND) => there,
        // (Without IPv4 it's all iroh's.)
        Ok(()) = search.through(net) => straight(c),
    };
    let found = there.map(punch::keep);
    match &found {
        Some((real, keep)) => notes.add(format!("straight to {real}, {}; {}", keep.by(), paths(c))),
        None => notes.add(format!("no straight way; {}", c.close_reason().map_or(paths(c), |e| format!("closed: {e:#}")))),
    }
    (found, hears)
}

/// For the log: those iroh has to the other end.
fn paths(c: &Connection) -> String {
    let one = |p: &iroh::endpoint::Path| {
        let to = match p.remote_addr() {
            TransportAddr::Relay(url) => format!("server {}", servers::shown(url)),
            TransportAddr::Ip(a) => a.to_string(),
            other => format!("{other:?}"),
        };
        format!("{to} {} ms", p.rtt().as_millis())
    };
    let all: Vec<_> = c.paths().iter().map(|p| one(&p)).collect();
    format!("iroh's ways: {}", all.join(", "))
}

/// How a connection goes, looked at all the time (`watch`).
struct Going {
    /// Straight there.
    ok: Arc<AtomicBool>,
    /// Over the internet. It may turn out later that the two are in the same network, or no longer.
    outside: Arc<AtomicBool>,
}

/// `there`: where it goes so far. Closes it when it no longer goes straight there.
fn watch(c: Connection, there: SocketAddr) -> Going {
    let mut at = there.ip();
    let going = Going { ok: Arc::new(AtomicBool::new(true)), outside: Arc::new(AtomicBool::new(outside(at))) };
    let (ok, out) = (going.ok.clone(), going.outside.clone());
    tokio::spawn(async move {
        let mut last = Instant::now();
        while c.close_reason().is_none() {
            let there = straight(&c);
            ok.store(there.is_some(), Relaxed);
            if let Some(there) = there {
                last = Instant::now();
                if at != there.ip() {
                    at = there.ip();
                    out.store(outside(at), Relaxed);
                }
            } else if last.elapsed() > LOST {
                c.close(1u32.into(), b"no straight way any more");
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        ok.store(false, Relaxed);
    });
    going
}

async fn carry(mut tcp: TcpStream, tx: SendStream, rx: RecvStream) {
    let _ = tcp.set_nodelay(true);
    let _ = tokio::io::copy_bidirectional(&mut tcp, &mut tokio::io::join(rx, tx)).await;
}

fn local() -> SocketAddr {
    (Ipv4Addr::LOCALHOST, 0).into()
}

/// A loopback socket with room for a burst of the picture.
fn udp() -> Result<UdpSocket> {
    let s = std::net::UdpSocket::bind(local())?;
    let r = socket2::SockRef::from(&s);
    let _ = [8, 6, 4, 2].iter().any(|mb| r.set_recv_buffer_size(mb << 20).is_ok());
    let _ = r.set_send_buffer_size(2 << 20);
    s.set_nonblocking(true)?;
    Ok(UdpSocket::from_std(s)?)
}

/// What comes in on `s`, on over the connection, `from` telling which socket's it is (None: nobody's).
async fn send_on(s: &UdpSocket, c: &Connection, ok: &AtomicBool, mut from: impl FnMut(SocketAddr) -> Option<u8>) {
    let mut b = vec![0u8; 1 + 2048];
    loop {
        match s.recv_from(&mut b[1..]).await {
            Ok((n, a)) => {
                if let Some(k) = from(a).filter(|_| ok.load(Relaxed)) {
                    b[0] = k;
                    let _ = c.send_datagram(b[..=n].to_vec().into());
                }
            }
            // (Windows: an earlier packet found nobody at the other port.)
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
            Err(_) => return,
        }
    }
}

// ---- the host ----

/// The host behind a `Door`.
pub trait Inside: Send + Sync + 'static {
    /// Its TCP and its UDP port on this computer.
    fn ports(&self) -> (u16, u16);
    /// The connection from `local`, a port of this computer, that is about to be made is `viewer`'s,
    /// until the value returned is dropped. `outside`: whether it comes over the internet, at the time.
    fn enters(&self, local: SocketAddr, viewer: SocketAddr, outside: Arc<AtomicBool>) -> Box<dyn Any + Send>;
    fn log(&self, line: &str);
}

/// Those a host has let in, by whichever endpoint.
#[derive(Clone)]
struct Guests {
    inside: Arc<dyn Inside>,
    now: Arc<AtomicUsize>,
}

impl Guests {
    async fn come(self, ep: Endpoint) {
        while let Some(i) = ep.accept().await {
            if self.now.load(Relaxed) >= VIEWERS {
                i.refuse();
                continue;
            }
            self.now.fetch_add(1, Relaxed);
            let (ep, me) = (ep.clone(), self.clone());
            tokio::spawn(async move {
                let from = i.remote_addr();
                if let Err(why) = let_in(&ep, i, &me.inside).await {
                    me.inside.log(&format!("p2p: {from:?}: {why:#}"));
                }
                me.now.fetch_sub(1, Relaxed);
            });
        }
    }
}

/// Lets viewers in that come straight from elsewhere, until it is dropped.
pub struct Door {
    ep: Endpoint,
    /// `open`'s, if it is none of iroh's.
    server: Option<RelayUrl>,
    beside: Option<AbortHandle>,
    /// The same for web pages.
    #[cfg(any(target_os = "macos", windows, target_os = "linux"))]
    _pages: Option<web::Pages>,
}

impl Door {
    /// `key`: this computer's; others find it by its `id_of`. `server`: where they find it besides
    /// iroh's public ones (https://…, also a name with others behind it: `servers`), or "".
    pub fn open(key: [u8; 32], server: &str, inside: Arc<dyn Inside>) -> Result<Door> {
        let (_, own) = places(server)?;
        let mut door = Door::with(key, inside, Meet::Public, own.clone(), Straight::wanted())?;
        door.server = own.filter(|_| !server.is_empty());
        Ok(door)
    }

    fn with(key: [u8; 32], inside: Arc<dyn Inside>, meet: Meet, own: Option<RelayUrl>, ways: Straight) -> Result<Door> {
        let (_on, secret) = (runtime().enter(), SecretKey::from_bytes(&key));
        let ep = runtime().block_on(endpoint(secret.clone(), &meet, ways, true))?;
        let (tell, at) = watch::channel(Vec::new());
        #[cfg(any(target_os = "macos", windows, target_os = "linux"))]
        let pages = web::open(&key, ep.clone(), at, ways, inside.clone())
            .inspect_err(|e| inside.log(&format!("web: no pages from elsewhere: {e:#}")))
            .ok();
        #[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
        drop(at);
        let guests = Guests { inside, now: Arc::default() };
        tokio::spawn(guests.clone().come(ep.clone()));
        let beside = own.map(|own| tokio::spawn(beside(own, secret, ways, guests, ep.clone(), tell)).abort_handle());
        Ok(Door {
            ep,
            server: None,
            beside,
            #[cfg(any(target_os = "macos", windows, target_os = "linux"))]
            _pages: pages,
        })
    }

    /// What a viewer needs to get here: whose door it is, and the server it is met at (none so far: "").
    pub fn address(&self) -> (String, String) {
        let server = self.server.clone().or_else(|| self.ep.addr().relay_urls().next().cloned());
        (self.ep.id().to_string(), server.map(|u| u.to_string()).unwrap_or_default())
    }
}

impl Drop for Door {
    fn drop(&mut self) {
        if let Some(b) = &self.beside {
            b.abort();
        }
        let ep = self.ep.clone();
        runtime().spawn(async move { ep.close().await });
    }
}

/// Closed when it is dropped.
struct Closing(Endpoint);

impl Drop for Closing {
    fn drop(&mut self) {
        let ep = self.0.clone();
        runtime().spawn(async move { ep.close().await });
    }
}

/// The door at the servers behind `own`, wherever they are at the time; `tell` says where. An endpoint
/// of its own: one stays at a single server, and this computer is to be found at iroh's all the time,
/// too. Sessions aren't touched when the servers change.
async fn beside(own: RelayUrl, key: SecretKey, ways: Straight, guests: Guests, usual: Endpoint, tell: watch::Sender<Vec<RelayUrl>>) {
    let mut door: Option<Closing> = None;
    loop {
        let told = match usual.dns_resolver() {
            Ok(names) => servers::behind(names, &own).await,
            Err(_) => None,
        };
        let again = if told.is_some() { LOOK_AGAIN } else { NOT_TOLD };
        let before = tell.borrow().clone();
        // (Nobody can tell: where they were, if that is known.)
        let now = told.or_else(|| before.is_empty().then(|| servers::itself(&own))).unwrap_or_else(|| before.clone());
        if now != before {
            match &door {
                Some(Closing(ep)) => {
                    for new in now.iter().filter(|s| !before.contains(s)) {
                        ep.insert_relay(new.clone(), Arc::new(new.clone().into())).await;
                    }
                    for old in before.iter().filter(|s| !now.contains(s)) {
                        ep.remove_relay(old).await;
                    }
                }
                None => match endpoint(key.clone(), &Meet::At(now.clone()), ways, true).await {
                    Ok(ep) => {
                        tokio::spawn(guests.clone().come(ep.clone()));
                        door = Some(Closing(ep));
                    }
                    Err(e) => {
                        guests.inside.log(&format!("p2p: no door at {}: {e:#}", servers::shown(&own)));
                        tokio::time::sleep(NOT_TOLD).await;
                        continue;
                    }
                },
            }
            guests.inside.log(&match &now[..] {
                [] => format!("p2p: {} tells of no servers any more", servers::shown(&own)),
                all => format!("p2p: also met at {}", all.iter().map(servers::shown).collect::<Vec<_>>().join(", ")),
            });
            tell.send_replace(now);
        }
        tokio::time::sleep(again).await;
    }
}

async fn let_in(ep: &Endpoint, i: Incoming, inside: &Arc<dyn Inside>) -> Result<()> {
    // (What iroh's servers answer too late looks like someone new.)
    let Some(first) = i.decrypt() else {
        i.ignore();
        return Ok(());
    };
    let files = first.alpns().is_some_and(|mut a| a.any(|a| a.is_ok_and(|a| a == FILES)));
    let alpn = if files { FILES } else { SESSION };
    let config = ep.create_server_config_builder(vec![alpn.to_vec()]).set_transport_config(transport(alpn)).build();
    let notes = Notes::new();
    let net = (!files).then(|| how_it_is(ep, &notes));
    // (A viewer tries several times at once.)
    let Ok(c) = tokio::time::timeout(MEET, i.accept_with(Arc::new(config))?).await.context("no handshake")? else { return Ok(()) };
    notes.add(format!("a viewer asks to come in; {}", paths(&c)));
    let (viewer, _keep) = match net {
        // (For files there is a way already.)
        None => match until_straight(&c, LOST).await {
            Some(there) => punch::keep(there),
            None => return Ok(c.close(1u32.into(), b"no straight way")),
        },
        Some(net) => {
            let (found, hears) = look(ep, &c, false, net, &notes).await;
            let Some(found) = found else {
                let theirs = punch::swap(&c, &hears, &notes).await;
                c.close(1u32.into(), b"no straight way");
                bail!("no straight way to a viewer:{}{theirs}", notes.all());
            };
            let (c, inside) = (c.clone(), inside.clone());
            tokio::spawn(async move {
                let theirs = punch::swap(&c, &hears, &notes).await;
                inside.log(&format!("p2p: a viewer is in:{}{theirs}", notes.all()));
            });
            found
        }
    };
    let going = watch(c.clone(), viewer);
    let (tcp, media) = inside.ports();
    let packets = (!files).then(|| tokio::spawn(packets_in(c.clone(), going.ok, media)));
    while let Ok((tx, rx)) = c.accept_bi().await {
        let s = TcpSocket::new_v4()?;
        s.bind(local())?;
        let is_viewers = inside.enters(s.local_addr()?, viewer, going.outside.clone());
        tokio::spawn(async move {
            if let Ok(s) = s.connect((Ipv4Addr::LOCALHOST, tcp).into()).await {
                carry(s, tx, rx).await;
            }
            drop(is_viewers);
        });
    }
    if let Some(p) = packets {
        p.abort();
    }
    Ok(())
}

/// The viewer's packets, to the host's UDP port from a socket of their own for each of the viewer's.
async fn packets_in(c: Connection, ok: Arc<AtomicBool>, port: u16) -> Result<()> {
    let mut socks: HashMap<u8, Arc<UdpSocket>> = HashMap::new();
    let mut back = JoinSet::new();
    loop {
        let d = c.read_datagram().await?;
        let Some((&k, body)) = d.split_first() else { continue };
        if !socks.contains_key(&k) {
            if socks.len() >= SOCKETS {
                continue;
            }
            let s = Arc::new(udp()?);
            s.connect((Ipv4Addr::LOCALHOST, port)).await?;
            let (s2, c, ok) = (s.clone(), c.clone(), ok.clone());
            back.spawn(async move { send_on(&s2, &c, &ok, |_| Some(k)).await });
            socks.insert(k, s);
        }
        let _ = socks[&k].send(body).await;
    }
}

// ---- the viewer ----

/// A straight way to a computer, until it is dropped: ports of this computer that lead to its.
pub struct Way {
    pub tcp: SocketAddr,
    pub udp: SocketAddr,
    /// Where it is.
    pub there: SocketAddr,
    /// How long finding it took.
    pub took: Duration,
    /// How it was found, for the log.
    pub how: String,
    c: Connection,
    _end: oneshot::Sender<()>,
}

impl Way {
    /// To the computer whose door is `id`, met at `server` (`Door::address`) or at iroh's.
    pub fn find(id: &str, server: &str) -> Result<Way> {
        let to = EndpointAddr::new(id.parse::<EndpointId>().map_err(|e| anyhow!("{e:#}"))?);
        let (irohs, own) = places(server)?;
        // It is at one of iroh's. Which one, it may have said once; asking all of them at once takes no
        // longer than that, and looking it up does.
        let all = irohs.into_iter().chain(default_relay_map().urls::<Vec<_>>());
        Way::to(all.fold(to, EndpointAddr::with_relay_url), viewer(Meet::Public), own)
    }

    fn to(to: EndpointAddr, from: impl Future<Output = Result<Own>>, own: Option<RelayUrl>) -> Result<Way> {
        let t0 = Instant::now();
        let (end, ended) = oneshot::channel::<()>();
        runtime().block_on(async {
            let notes = Notes::new();
            let why = |no: NoWay, notes: String| anyhow!("after {:.1?}:{notes}", t0.elapsed()).context(no);
            let usual = from.await?;
            let net = how_it_is(&usual.ep, &notes);
            let met = tokio::time::timeout(MEET, meet_somewhere(usual.clone(), to, own, &notes)).await;
            let (own, to, c) = match met.context("no answer in time").flatten() {
                Ok(met) => met,
                Err(e) => {
                    notes.add(format!("not met: {e:#}"));
                    notes.who(&usual.ep);
                    return Err(why(NoWay::NotThere, notes.all()));
                }
            };
            notes.add(format!("met; {}", paths(&c)));
            let (found, hears) = look(&own.ep, &c, true, net, &notes).await;
            let Some((there, keep)) = found else {
                let theirs = punch::swap(&c, &hears, &notes).await;
                c.close(1u32.into(), b"no straight way");
                return Err(why(NoWay::NotStraight, notes.all() + &theirs));
            };
            let how = notes.all();
            // (The host's log has this end's notes too.)
            let c2 = c.clone();
            tokio::spawn(async move { punch::swap(&c2, &hears, &notes).await });
            let Own { ep, used } = own;
            let ok = watch(c.clone(), there).ok;
            let l = TcpListener::bind(local()).await?;
            let s = udp()?;
            let way = Way { tcp: l.local_addr()?, udp: s.local_addr()?, there, took: t0.elapsed(), how, c: c.clone(), _end: end };
            tokio::spawn(async move {
                tokio::select! {
                    _ = ended => {}
                    _ = c.closed() => {}
                    _ = connections(l, &ep, &c, to) => {}
                    _ = packets(s, &c, ok) => {}
                }
                // (The session's last words are on their way.)
                tokio::time::sleep(Duration::from_millis(300)).await;
                c.close(0u32.into(), b"");
                drop((used, keep));
            });
            Ok(way)
        })
    }

    /// Whether it still leads there.
    pub fn open(&self) -> bool {
        self.c.close_reason().is_none()
    }
}

/// Met at one's own servers; at iroh's, where those don't lead to it (soon enough). From where, to where,
/// and the connection.
async fn meet_somewhere(usual: Own, to: EndpointAddr, own: Option<RelayUrl>, notes: &Notes) -> Result<(Own, EndpointAddr, Connection)> {
    let (id, names): (_, DnsResolver) = (to.id, usual.ep.dns_resolver()?.clone());
    let at_own = async {
        let own = own.context("no other server")?;
        let all = servers::behind(&names, &own).await.unwrap_or_else(|| servers::itself(&own));
        anyhow::ensure!(!all.is_empty(), "nobody tells of other servers");
        let to = all.iter().cloned().fold(EndpointAddr::new(id), EndpointAddr::with_relay_url);
        let own = viewer(Meet::At(all)).await?;
        let c = meet(&own.ep, &to, notes).await?;
        anyhow::Ok((own, to, c))
    };
    let at_irohs = async {
        let c = meet(&usual.ep, &to, notes).await?;
        anyhow::Ok((usual, to, c))
    };
    tokio::pin!(at_own, at_irohs);
    match tokio::time::timeout(HEAD_START, &mut at_own).await {
        Ok(Ok(met)) => return Ok(met),
        Ok(Err(_)) => return at_irohs.await,
        Err(_) => {}
    }
    tokio::select! {
        Ok(met) = &mut at_own => Ok(met),
        Ok(met) = &mut at_irohs => Ok(met),
        else => bail!("at no server"),
    }
}

/// A connection over the server, the quickest of several: one that lost packets asks again ever later.
async fn meet(ep: &Endpoint, to: &EndpointAddr, notes: &Notes) -> Result<Connection> {
    let t0 = Instant::now();
    let mut all = JoinSet::new();
    let mut next = tokio::time::interval(Duration::from_secs(3));
    let at = notes::some(&to.relay_urls().map(servers::shown).collect::<Vec<_>>());
    let mut times = 0;
    loop {
        tokio::select! {
            _ = next.tick() => {
                times += 1;
                notes.add(format!("asks for it at {at}{}", if times > 1 { ", again" } else { "" }));
                let (ep, to) = (ep.clone(), to.clone());
                all.spawn(async move { ep.connect(to, SESSION).await });
            }
            Some(one) = all.join_next() => match one? {
                // (The question where it is may have got lost.)
                Err(e) if !all.is_empty() || t0.elapsed() < Duration::from_secs(5) => notes.add(format!("not at {at}: {e:#}")),
                one => return Ok(one?),
            },
        }
    }
}

/// An endpoint of a viewer.
#[derive(Clone)]
struct Own {
    ep: Endpoint,
    /// Held by whoever uses it.
    used: Arc<()>,
}

impl Own {
    async fn new(meet: &Meet, ways: Straight) -> Result<Own> {
        Ok(Own { ep: endpoint(SecretKey::generate(), meet, ways, false).await?, used: Arc::default() })
    }
}

/// This program's own, for looking for computers there: kept from the first time on.
static OWN: tokio::sync::Mutex<Vec<(Meet, Own)>> = tokio::sync::Mutex::const_new(Vec::new());

async fn viewer(meet: Meet) -> Result<Own> {
    let mut all = OWN.lock().await;
    if let Some((_, own)) = all.iter().find(|(m, _)| *m == meet) {
        return Ok(own.clone());
    }
    let own = Own::new(&meet, Straight::wanted()).await?;
    all.push((meet.clone(), own.clone()));
    if cfg!(any(target_os = "android", target_os = "ios")) {
        tokio::spawn(put_away(meet));
    }
    Ok(own)
}

/// Closes it once it wasn't used for a minute or two: it talks to its server all the time, which
/// costs a phone's battery.
async fn put_away(meet: Meet) {
    let mut idle = false;
    loop {
        tokio::time::sleep(Duration::from_secs(60)).await;
        let mut all = OWN.lock().await;
        let Some(i) = all.iter().position(|(m, _)| *m == meet) else { return };
        let was = std::mem::replace(&mut idle, Arc::strong_count(&all[i].1.used) == 1);
        if was && idle {
            let (_, own) = all.remove(i);
            drop(all);
            return own.ep.close().await;
        }
    }
}

/// Once, before anything else here: `vm` is the JavaVM, `context` a global reference to the app's
/// Context, never let go of.
///
/// # Safety
/// Both have to be what they are said to be.
#[cfg(target_os = "android")]
pub unsafe fn on_android(vm: *mut std::ffi::c_void, context: *mut std::ffi::c_void) {
    unsafe { iroh::dns::install_android_jni_context(vm, context) };
}

/// The phone is on another network, or its app was asleep. `network`: its number (`card::NETWORK`) where
/// it isn't the one that the system would choose, because of a VPN; else 0.
#[cfg(any(target_os = "android", target_os = "ios"))]
pub fn network_changed(network: u64) {
    card::NETWORK.store(network, Relaxed);
    runtime().spawn(async {
        let all: Vec<_> = OWN.lock().await.iter().map(|(_, own)| own.ep.clone()).collect();
        for ep in all {
            ep.network_change().await;
        }
    });
}

/// The first is the session's control connection, the others are for files.
async fn connections(l: TcpListener, ep: &Endpoint, c: &Connection, to: EndpointAddr) -> Result<()> {
    let files = Arc::new(OnceCell::<Connection>::new());
    let mut first = true;
    loop {
        let (tcp, _) = l.accept().await?;
        if std::mem::take(&mut first) {
            let (tx, rx) = c.open_bi().await?;
            tokio::spawn(carry(tcp, tx, rx));
            continue;
        }
        let (files, ep, to) = (files.clone(), ep.clone(), to.clone());
        tokio::spawn(async move {
            let c = files.get_or_try_init(|| for_files(&ep, to)).await?;
            let (tx, rx) = c.open_bi().await?;
            carry(tcp, tx, rx).await;
            anyhow::Ok(())
        });
    }
}

async fn for_files(ep: &Endpoint, to: EndpointAddr) -> Result<Connection> {
    let opts = ConnectOptions::new().with_transport_config(transport(FILES));
    let c = ep.connect_with_opts(to, FILES, opts).await.map_err(|e| anyhow!("{e:#}"))?.await?;
    let there = until_straight(&c, FIND).await.context("no straight way")?;
    watch(c.clone(), there);
    Ok(c)
}

/// The packets of the viewer's sockets, and the host's back to the one that each is for.
async fn packets(s: UdpSocket, c: &Connection, ok: Arc<AtomicBool>) {
    // By their number: the last ones, the newest in place of the oldest.
    let socks = Mutex::new((Vec::<SocketAddr>::new(), 0usize));
    let number = |a: SocketAddr| {
        let (v, next) = &mut *socks.lock().unwrap();
        if let Some(k) = v.iter().position(|x| *x == a) {
            return Some(k as u8);
        }
        let k = *next % SOCKETS;
        *next += 1;
        if k < v.len() {
            v[k] = a;
        } else {
            v.push(a);
        }
        Some(k as u8)
    };
    let back = async {
        while let Ok(d) = c.read_datagram().await {
            let Some((&k, body)) = d.split_first() else { continue };
            let to = socks.lock().unwrap().0.get(k as usize).copied();
            if let Some(to) = to {
                let _ = s.send_to(body, to).await;
            }
        }
    };
    tokio::select! {
        _ = send_on(&s, c, &ok, number) => {}
        _ = back => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    /// The two meet at iroh's servers, but no straight way is good enough: nothing gets through.
    #[test]
    #[ignore = "needs the internet"]
    fn a_relay_alone_is_no_way() {
        struct Nobody;
        impl Inside for Nobody {
            fn ports(&self) -> (u16, u16) {
                panic!("let in over a relay")
            }
            fn enters(&self, _: SocketAddr, _: SocketAddr, _: Arc<AtomicBool>) -> Box<dyn Any + Send> {
                panic!("let in over a relay")
            }
            fn log(&self, line: &str) {
                println!("host: {line}");
            }
        }
        let door = Door::with(SecretKey::generate().to_bytes(), Arc::new(Nobody), Meet::Public, None, Straight::None).unwrap();
        std::thread::sleep(Duration::from_secs(4));
        assert!(door.address().1.starts_with("https://"));
        let t0 = Instant::now();
        let way = Way::to(door.ep.addr(), Own::new(&Meet::Public, Straight::None), None);
        let why = way.err().unwrap();
        println!("viewer: {why:#} after {:.1?}", t0.elapsed());
        assert_eq!(why.downcast_ref(), Some(&NoWay::NotStraight));
        std::thread::sleep(Duration::from_secs(2));
    }

    #[test]
    fn only_a_way_out_of_this_network_counts_as_outside() {
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        for here in ["127.0.0.1", "192.168.1.5", "10.1.2.3", "172.20.0.4", "169.254.3.3", "::1", "fe80::1", "fd00::1", "::ffff:192.168.1.5"] {
            assert!(!outside(ip(here)), "{here}");
        }
        for there in ["203.0.113.7", "100.100.1.1", "2001:db8:1:2::7", "::ffff:203.0.113.7"] {
            assert!(outside(ip(there)), "{there}");
        }
        // With IPv6, those in the same home share the first half.
        assert!(neighbours(ip("2001:db8:1:2::5"), ip("2001:db8:1:2:aa::7")));
        assert!(!neighbours(ip("2001:db8:1:2::5"), ip("2001:db8:1:3::7")) && !neighbours(ip("198.51.100.7"), ip("203.0.113.7")));
    }

    #[test]
    fn where_to_meet() {
        let ours = || (!servers::OURS.is_empty()).then(|| servers::OURS.parse::<RelayUrl>().unwrap());
        let irohs = "https://aps1-1.relay.n0.iroh.link";
        assert_eq!(places("").unwrap(), (None, ours()));
        assert_eq!(places(irohs).unwrap(), (Some(irohs.parse().unwrap()), ours()));
        assert_eq!(places("https://relay.example.com").unwrap(), (None, Some("https://relay.example.com".parse().unwrap())));
    }

    /// A server of one's own, on this computer. (A program apart: as a dependency iroh-relay's server
    /// would change how iroh itself is built here.)
    struct Relay(std::process::Child, RelayUrl);

    impl Relay {
        fn new(name: &str) -> Relay {
            let program = std::env::var_os("UULAN_IROH_RELAY").expect("UULAN_IROH_RELAY: the path of iroh-relay");
            let port = std::net::TcpListener::bind(local()).unwrap().local_addr().unwrap().port();
            let config = std::env::temp_dir().join(format!("uulan-test-relay-{}-{name}.toml", std::process::id()));
            std::fs::write(&config, format!("http_bind_addr = \"127.0.0.1:{port}\"\nenable_metrics = false\n")).unwrap();
            let child = std::process::Command::new(program).arg("--config-path").arg(&config).spawn().unwrap();
            while std::net::TcpStream::connect(("127.0.0.1", port)).is_err() {
                std::thread::sleep(Duration::from_millis(50));
            }
            let _ = std::fs::remove_file(config);
            Relay(child, format!("http://127.0.0.1:{port}").parse().unwrap())
        }
    }

    impl Drop for Relay {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    /// Behind the name there is one server, then another: who only knows the name finds the computer.
    #[test]
    #[ignore = "needs iroh-relay"]
    fn the_servers_behind_a_name_change() {
        let name: RelayUrl = "https://servers.test".parse().unwrap();
        let (first, second) = (Relay::new("first"), Relay::new("second"));
        let tell = |s: &Relay| servers::TOLD.lock().unwrap().insert("servers.test".into(), vec![s.1.clone()]);
        tell(&first);
        let host = Arc::new(Echo::new());
        let door = Door::with([5; 32], host.clone(), Meet::Nowhere, Some(name.clone()), Straight::Any).unwrap();
        let find = || Way::to(EndpointAddr::new(door.ep.id()), viewer(Meet::Nowhere), Some(name.clone()));
        let way = find().unwrap();
        println!("at the first after {:.1?}", way.took);

        tell(&second);
        std::thread::sleep(Duration::from_secs(2));
        drop(first);
        let again = find().unwrap();
        println!("at the second after {:.1?}", again.took);
        // Who came before stays.
        std::thread::sleep(LOST + Duration::from_secs(1));
        assert!(way.open() && again.open());
        let mut c = std::net::TcpStream::connect(way.tcp).unwrap();
        c.write_all(b"hello").unwrap();
        let mut b = [0u8; 5];
        host.tcp.accept().unwrap().0.read_exact(&mut b).unwrap();
        assert_eq!(&b, b"hello");
    }

    /// Nobody named a server: the two meet at `servers::OURS`.
    #[test]
    #[ignore = "needs the internet"]
    fn met_at_ours() {
        let key = SecretKey::generate().to_bytes();
        let ours = runtime().block_on(servers::behind(&names::resolver(), &servers::OURS.parse().unwrap())).unwrap();
        let _door = Door::open(key, "", Arc::new(Echo::new())).unwrap();
        std::thread::sleep(Duration::from_secs(4));
        let way = Way::find(&id_of(key), "").unwrap();
        println!("at {ours:?} after {:.1?}: {}", way.took, way.how);
        assert!(ours.iter().any(|s| way.how.contains(&servers::shown(s))));
    }

    /// One's own server is gone: the two meet at iroh's.
    #[test]
    #[ignore = "needs iroh-relay and the internet"]
    fn without_ones_own_server() {
        let server = Relay::new("gone");
        servers::TOLD.lock().unwrap().insert("gone.test".into(), vec![server.1.clone()]);
        let name: RelayUrl = "https://gone.test".parse().unwrap();
        let door = Door::with(SecretKey::generate().to_bytes(), Arc::new(Echo::new()), Meet::Public, Some(name.clone()), Straight::wanted()).unwrap();
        runtime().block_on(door.ep.online());
        std::thread::sleep(Duration::from_secs(2));
        // (As a program that knows nothing yet.)
        let find = || {
            runtime().block_on(async { OWN.lock().await.clear() });
            Way::to(EndpointAddr::new(door.ep.id()), viewer(Meet::Public), Some(name.clone())).unwrap().took
        };
        let with = find();
        drop(server);
        let without = [find(), find()];
        println!("with it: {with:.1?}, without: {without:.1?}");
        assert!(with < HEAD_START && without.iter().all(|t| *t > HEAD_START));
        let nobody = Way::find(&id_of([9; 32]), "").err().unwrap();
        println!("nobody: {nobody:#}");
        assert_eq!(nobody.downcast_ref(), Some(&NoWay::NotThere));
        println!("no server: {:?}", try_server("https://relay.invalid"));
    }

    /// A host that answers with what it gets, and from where it was told that comes.
    struct Echo {
        tcp: std::net::TcpListener,
        udp: std::net::UdpSocket,
        viewers: Mutex<HashMap<SocketAddr, SocketAddr>>,
    }

    impl Echo {
        fn new() -> Echo {
            Echo {
                tcp: std::net::TcpListener::bind(local()).unwrap(),
                udp: std::net::UdpSocket::bind(local()).unwrap(),
                viewers: Mutex::default(),
            }
        }
    }

    impl Inside for Echo {
        fn ports(&self) -> (u16, u16) {
            (self.tcp.local_addr().unwrap().port(), self.udp.local_addr().unwrap().port())
        }
        fn enters(&self, local: SocketAddr, viewer: SocketAddr, outside: Arc<AtomicBool>) -> Box<dyn Any + Send> {
            assert!(!outside.load(Relaxed), "{viewer} is this computer");
            self.viewers.lock().unwrap().insert(local, viewer);
            Box::new(())
        }
        fn log(&self, line: &str) {
            eprintln!("{line}");
        }
    }

    #[test]
    fn a_session_goes_through() {
        let host = Arc::new(Echo::new());
        let door = Door::with([7; 32], host.clone(), Meet::Nowhere, None, Straight::Any).unwrap();
        let to = door.ep.addr();
        assert_eq!(door.address().0, id_of([7; 32]));
        let way = Way::to(to, Own::new(&Meet::Nowhere, Straight::Any), None).unwrap();
        let mut b = [0u8; 2048];

        // The control connection, and one for files: the host knows whose they are.
        for _ in 0..2 {
            let mut c = std::net::TcpStream::connect(way.tcp).unwrap();
            c.write_all(b"hello").unwrap();
            let (mut s, from) = host.tcp.accept().unwrap();
            assert!(host.viewers.lock().unwrap().contains_key(&from));
            s.read_exact(&mut b[..5]).unwrap();
            s.write_all(b"welcome").unwrap();
            c.read_exact(&mut b[..7]).unwrap();
            assert_eq!(&b[..7], b"welcome");
            // Closed here, over there too.
            drop(c);
            assert_eq!(s.read(&mut b).unwrap(), 0);
        }

        // Packets as long as uulan's are, from two sockets: the host tells them apart.
        let socks = [(); 2].map(|_| std::net::UdpSocket::bind(local()).unwrap());
        host.udp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        for (i, s) in socks.iter().enumerate() {
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            s.send_to(&[i as u8; LONGEST], way.udp).unwrap();
            let (n, from) = host.udp.recv_from(&mut b).unwrap();
            assert_eq!((n, b[0]), (LONGEST, i as u8));
            host.udp.send_to(&[i as u8 + 10; LONGEST], from).unwrap();
        }
        for (i, s) in socks.iter().enumerate() {
            assert_eq!((s.recv(&mut b).unwrap(), b[0]), (LONGEST, i as u8 + 10));
        }

        // The host closes its door: the viewer hears of it.
        drop(door);
        let t0 = Instant::now();
        while way.open() {
            assert!(t0.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
