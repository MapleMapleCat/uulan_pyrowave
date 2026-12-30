//! One connection of a browser: WebRTC's data channels, over DTLS and SCTP. Channel 0 carries the
//! session's UDP packets, unordered and never repeated; each of the others is a TCP connection to the
//! host (the control connection, a file connection), made when the browser first uses it.
//!
//! What the picture may use of the line is uulan's business, so SCTP is to pass packets on as they
//! come (see vendor/sctp-proto). The channels share the line with it as TCP would.

use super::hub::{Got, Hub, Sock};
use crate::{udp, LONGEST};
use anyhow::{anyhow, bail, Result};
use dimpl::{Dtls, DtlsCertificate, Output};
use sctp_proto::{
    Association, AssociationHandle, DatagramEvent, Endpoint, EndpointConfig, Event, Payload, PayloadProtocolIdentifier, ReliabilityType,
    ServerConfig, StreamEvent, TransportConfig,
};
use std::any::Any;
use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpStream, UdpSocket};
use tokio::sync::mpsc;
use tokio::time::sleep_until;

/// The channel of the packets.
const PACKETS: u16 = 0;
/// A page has a control connection and a file connection, and new ones when it connects again.
const PIPES: usize = 8;
/// What waits here of the others before more is read from the host.
const AHEAD: usize = 32 << 10;
/// What waits for the host before the browser is held up.
const BEHIND: usize = 1 << 20;
/// Browsers say something every 2.5 s.
const GONE: Duration = Duration::from_secs(12);
/// Until the first channel is there.
const STARTS: Duration = Duration::from_secs(15);

/// This computer's certificate: made anew each time, and told to the browser with the addresses.
pub struct Identity {
    certificate: DtlsCertificate,
    config: Arc<dimpl::Config>,
}

impl Identity {
    pub fn new() -> Result<Identity> {
        let provider = dimpl::crypto::rust_crypto::default_provider();
        let certificate = dimpl::certificate::generate_self_signed_certificate_with(&provider, dimpl::crypto::SignatureScheme::ECDSA_SECP256R1_SHA256)
            .map_err(|e| anyhow!("a certificate: {e}"))?;
        let config = dimpl::Config::builder()
            .with_crypto_provider(provider)
            .mtu(1200)
            // (The browser's address is known to be its own.)
            .use_server_cookie(false)
            .require_client_certificate(false)
            .build()
            .map_err(|e| anyhow!("DTLS: {e}"))?;
        Ok(Identity { certificate, config: Arc::new(config) })
    }

    /// As in an SDP: AB:CD:…
    pub fn fingerprint(&self) -> String {
        let d = ring::digest::digest(&ring::digest::SHA256, &self.certificate.certificate);
        d.as_ref().iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(":")
    }
}

/// SCTP over whatever carries it.
struct Sctp {
    endpoint: Endpoint,
    assoc: Option<(AssociationHandle, Association)>,
}

/// (It wants an address.)
fn there() -> SocketAddr {
    (Ipv4Addr::LOCALHOST, 5000).into()
}

impl Sctp {
    fn new() -> Sctp {
        let mut config = EndpointConfig::default();
        config.max_payload_size(LONGEST as u32);
        let mut server = ServerConfig::default();
        let transport = TransportConfig::default()
            .with_max_receive_buffer_size(4 << 20)
            .with_max_receive_message_size(256 << 10)
            .with_rto_initial_ms(500)
            // (Browsers answer up to 200 ms late.)
            .with_rto_min_ms(300)
            .with_rto_max_ms(3000);
        server.transport = Arc::new(transport);
        Sctp { endpoint: Endpoint::new(Arc::new(config), Some(Arc::new(server))), assoc: None }
    }

    fn input(&mut self, now: Instant, packet: &[u8]) {
        match self.endpoint.handle(now, there(), None, None, packet.to_vec().into()) {
            Some((h, DatagramEvent::NewAssociation(a))) if self.assoc.is_none() => self.assoc = Some((h, a)),
            Some((_, DatagramEvent::AssociationEvent(e))) => {
                if let Some((_, a)) = &mut self.assoc {
                    a.handle_event(e);
                }
            }
            _ => {}
        }
    }

    /// What is to be sent now, packet by packet.
    fn output(&mut self, now: Instant, mut send: impl FnMut(&[u8])) {
        let mut all = |t: sctp_proto::Transmit| {
            if let Payload::RawEncode(v) = t.payload {
                v.iter().for_each(|p| send(p));
            }
        };
        while let Some(t) = self.endpoint.poll_transmit() {
            all(t);
        }
        let Some((h, a)) = &mut self.assoc else { return };
        while let Some(t) = a.poll_transmit(now) {
            all(t);
        }
        while let Some(e) = a.poll_endpoint_event() {
            if let Some(e) = self.endpoint.handle_event(*h, e) {
                a.handle_event(e);
            }
        }
    }
}

/// A channel that is a TCP connection to the host.
struct Pipe {
    tcp: TcpStream,
    /// For the host.
    out: Vec<u8>,
    sent: usize,
    /// The host has said all.
    ended: bool,
    _is_viewers: Box<dyn Any + Send>,
}

enum Did {
    /// The host's bytes of that channel are in the buffer (0: it has closed the connection).
    Read(u16, usize),
    Wrote,
}

/// The next thing that a TCP connection has done.
async fn pipes(all: &mut BTreeMap<u16, Pipe>, room: bool, b: &mut [u8]) -> Did {
    std::future::poll_fn(|cx| {
        for (id, p) in all.iter_mut() {
            if p.sent < p.out.len() {
                match std::pin::Pin::new(&mut p.tcp).poll_write(cx, &p.out[p.sent..]) {
                    Poll::Ready(Ok(n)) if n > 0 => {
                        p.sent += n;
                        if p.sent == p.out.len() {
                            p.out.clear();
                            p.sent = 0;
                        }
                        return Poll::Ready(Did::Wrote);
                    }
                    Poll::Ready(_) => {
                        // Gone: reading tells.
                        p.out.clear();
                        p.sent = 0;
                    }
                    Poll::Pending => {}
                }
            }
            if room && !p.ended {
                let mut b = ReadBuf::new(b);
                if let Poll::Ready(r) = std::pin::Pin::new(&mut p.tcp).poll_read(cx, &mut b) {
                    let n = if r.is_ok() { b.filled().len() } else { 0 };
                    return Poll::Ready(Did::Read(*id, n));
                }
            }
        }
        Poll::Pending
    })
    .await
}

struct Peer<'a> {
    hub: &'a Hub,
    dtls: Dtls,
    sctp: Sctp,
    /// Where the browser last spoke from.
    at: (Arc<Sock>, SocketAddr),
    pipes: BTreeMap<u16, Pipe>,
    /// Sealed, to be sent.
    ready: Vec<Vec<u8>>,
    up: bool,
    over: bool,
    b: Vec<u8>,
}

/// Until the browser goes. (Nothing of it is worth a word before it has begun: a page tries many.)
pub async fn run(hub: &Hub, mut rx: mpsc::Receiver<Got>) -> Result<()> {
    let Some(first) = rx.recv().await else { return Ok(()) };
    let mut dtls = Dtls::new_12(hub.dtls.config.clone(), hub.dtls.certificate.clone(), Instant::now());
    dtls.set_active(false);
    // (It has no random number before that.)
    dtls.handle_timeout(Instant::now()).map_err(|e| anyhow!("DTLS: {e}"))?;
    let mut p = Peer {
        hub,
        dtls,
        sctp: Sctp::new(),
        at: (first.on.clone(), first.from),
        pipes: BTreeMap::new(),
        ready: Vec::new(),
        up: false,
        over: false,
        b: vec![0; 4096],
    };
    let media = udp()?;
    media.connect((Ipv4Addr::LOCALHOST, hub.inside.ports().1)).await?;
    let (mut from_media, mut from_tcp) = (vec![0u8; 2048], vec![0u8; 8 * LONGEST]);
    let began = Instant::now();
    let mut heard = began;
    p.take(first, &media)?;
    loop {
        let next = p.go_on()?;
        for b in p.ready.drain(..) {
            p.at.0.send(&b, p.at.1).await;
        }
        if p.over {
            return Ok(());
        }
        let quiet = if p.up { heard + GONE } else { began + STARTS };
        if Instant::now() > quiet {
            p.goodbye().await;
            return if p.up { Err(anyhow!("nothing heard for {} s", GONE.as_secs())) } else { Ok(()) };
        }
        let room = p.room();
        tokio::select! {
            got = rx.recv() => {
                let Some(got) = got else { return Ok(()) };
                heard = Instant::now();
                p.take(got, &media)?;
                // (Those that are here already, together.)
                for _ in 0..64 {
                    let Ok(got) = rx.try_recv() else { break };
                    p.take(got, &media)?;
                }
            }
            n = media.recv(&mut from_media), if p.up => {
                if let Ok(n) = n {
                    p.packet(&from_media[..n]);
                }
                for _ in 0..32 {
                    let Ok(n) = media.try_recv(&mut from_media) else { break };
                    p.packet(&from_media[..n]);
                }
            }
            did = pipes(&mut p.pipes, room, &mut from_tcp) => match did {
                Did::Read(id, 0) => p.ended(id),
                Did::Read(id, n) => p.pipe(id, &from_tcp[..n]),
                Did::Wrote => p.read_all(&media)?,
            },
            () = sleep_until(next.min(quiet + Duration::from_millis(1)).into()) => {}
        }
    }
}

impl Peer<'_> {
    fn take(&mut self, got: Got, media: &UdpSocket) -> Result<()> {
        if let Err(e) = self.dtls.handle_packet(&got.packet) {
            if self.up {
                // (One that was changed on the way is no reason to end.)
                return Ok(());
            }
            bail!("DTLS: {e}");
        }
        if got.from != self.at.1 || !Arc::ptr_eq(&got.on, &self.at.0) {
            self.at = (got.on, got.from);
        }
        self.unseal(media)
    }

    /// What DTLS has for the wire and for SCTP; and what that has for the host.
    fn unseal(&mut self, media: &UdpSocket) -> Result<()> {
        let now = Instant::now();
        loop {
            match self.dtls.poll_output(&mut self.b) {
                Output::Packet(p) => self.ready.push(p.to_vec()),
                Output::BufferTooSmall { needed } => self.b.resize(needed, 0),
                Output::ApplicationData(d) => self.sctp.input(now, d),
                Output::CloseNotify => self.over = true,
                Output::Timeout(_) => break,
                _ => {}
            }
        }
        self.events(media)
    }

    fn events(&mut self, media: &UdpSocket) -> Result<()> {
        loop {
            let Some((_, a)) = &mut self.sctp.assoc else { return Ok(()) };
            let Some(e) = a.poll() else { break };
            match e {
                Event::Connected => {
                    let mut s = a.open_stream(PACKETS, PayloadProtocolIdentifier::Binary).map_err(|e| anyhow!("SCTP: {e}"))?;
                    s.set_reliability_params(true, ReliabilityType::Rexmit, 0).map_err(|e| anyhow!("SCTP: {e}"))?;
                    self.up = true;
                }
                Event::HandshakeFailed { reason } => bail!("SCTP: {reason}"),
                Event::AssociationLost { .. } => self.over = true,
                Event::Stream(StreamEvent::Opened { .. }) => while a.accept_stream().is_some() {},
                Event::Stream(StreamEvent::Finished { id } | StreamEvent::Stopped { id, .. }) => drop(self.pipes.remove(&id)),
                _ => {}
            }
        }
        self.read_all(media)
    }

    /// What the browser sent, on to the host.
    fn read_all(&mut self, media: &UdpSocket) -> Result<()> {
        let Some((_, a)) = &mut self.sctp.assoc else { return Ok(()) };
        for id in a.stream_ids() {
            if self.pipes.get(&id).is_some_and(|p| p.out.len() - p.sent > BEHIND) {
                continue;
            }
            loop {
                let Ok(Some(chunks)) = a.stream(id).and_then(|mut s| s.read()) else { break };
                let mut b = vec![0; chunks.len()];
                let n = chunks.read(&mut b).map_err(|e| anyhow!("SCTP: {e}"))?;
                b.truncate(n);
                if id == PACKETS {
                    let _ = media.try_send(&b);
                    continue;
                }
                if !self.pipes.contains_key(&id) {
                    if self.pipes.len() >= PIPES {
                        break;
                    }
                    self.pipes.insert(id, to_host(self.hub, self.at.1)?);
                }
                self.pipes.get_mut(&id).unwrap().out.extend(b);
            }
        }
        Ok(())
    }

    /// Whether more of the TCP connections is to be read.
    fn room(&self) -> bool {
        self.up && self.sctp.assoc.as_ref().is_some_and(|(_, a)| a.pending_bytes() < AHEAD)
    }

    /// A packet from the host.
    fn packet(&mut self, b: &[u8]) {
        if let Some((_, a)) = self.sctp.assoc.as_mut().filter(|_| b.len() <= LONGEST) {
            let _ = a.stream(PACKETS).and_then(|mut s| s.write_with_ppi(b, PayloadProtocolIdentifier::Binary));
        }
    }

    /// The host's bytes for a channel: no message longer than a packet, or it would hold those up.
    fn pipe(&mut self, id: u16, b: &[u8]) {
        let Some((_, a)) = &mut self.sctp.assoc else { return };
        let Ok(mut s) = a.stream(id) else { return };
        for part in b.chunks(LONGEST) {
            let _ = s.write_with_ppi(part, PayloadProtocolIdentifier::Binary);
        }
    }

    /// The host has closed the connection: so is the channel, once everything has arrived.
    fn ended(&mut self, id: u16) {
        if let Some(p) = self.pipes.get_mut(&id) {
            p.ended = true;
        }
        if let Some((_, a)) = &mut self.sctp.assoc {
            let _ = a.stream(id).and_then(|mut s| s.close());
        }
    }

    /// All that is due; when there is more to do at the latest.
    fn go_on(&mut self) -> Result<Instant> {
        let now = Instant::now();
        let mut next = now + Duration::from_secs(1);
        if let Some((_, a)) = &mut self.sctp.assoc {
            if a.poll_timeout().is_some_and(|t| t <= now) {
                a.handle_timeout(now);
            }
        }
        let (dtls, ready, b) = (&mut self.dtls, &mut self.ready, &mut self.b);
        self.sctp.output(now, |p| {
            let _ = dtls.send_application_data(p);
            // (It keeps no more than a few.)
            while let Output::Packet(p) = dtls.poll_output(b) {
                ready.push(p.to_vec());
            }
        });
        if let Some(t) = self.sctp.assoc.as_ref().and_then(|(_, a)| a.poll_timeout()) {
            next = next.min(t);
        }
        let _ = self.dtls.handle_timeout(now);
        loop {
            match self.dtls.poll_output(&mut self.b) {
                Output::Packet(p) => self.ready.push(p.to_vec()),
                Output::BufferTooSmall { needed } => self.b.resize(needed, 0),
                Output::ApplicationData(d) => self.sctp.input(now, d),
                Output::CloseNotify => self.over = true,
                Output::Timeout(t) => {
                    next = next.min(t);
                    break;
                }
                _ => {}
            }
        }
        Ok(next.max(now + Duration::from_millis(1)))
    }

    async fn goodbye(&mut self) {
        let _ = self.dtls.close();
        while let Output::Packet(p) = self.dtls.poll_output(&mut self.b) {
            self.at.0.send(p, self.at.1).await;
        }
    }
}

/// A TCP connection to the host, for the browser at `viewer`. (On this computer it is there at once.)
fn to_host(hub: &Hub, viewer: SocketAddr) -> Result<Pipe> {
    let s = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None)?;
    s.bind(&SocketAddr::from((Ipv4Addr::LOCALHOST, 0)).into())?;
    let local = s.local_addr()?.as_socket().ok_or_else(|| anyhow!("no address"))?;
    let outside = Arc::new(AtomicBool::new(crate::outside(viewer.ip())));
    let is_viewers = hub.inside.enters(local, SocketAddr::new(viewer.ip().to_canonical(), viewer.port()), outside);
    s.connect(&SocketAddr::from((Ipv4Addr::LOCALHOST, hub.inside.ports().0)).into())?;
    s.set_nonblocking(true)?;
    let tcp = TcpStream::from_std(s.into())?;
    let _ = tcp.set_nodelay(true);
    Ok(Pipe { tcp, out: Vec::new(), sent: 0, ended: false, _is_viewers: is_viewers })
}
