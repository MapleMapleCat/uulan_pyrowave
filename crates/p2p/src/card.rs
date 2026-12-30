//! iroh's packets go out of the network card itself, past proxies (Surge, Clash and the like) that
//! take over the routes: these send each packet on by where it goes, so the other computer would see
//! another address than the one iroh found out, and the way through the routers would never open.

use netwatch::{BindOptions, IpFamily};
use socket2::SockRef;
use std::io;
use std::net::{Ipv4Addr, UdpSocket};
#[cfg(any(target_os = "macos", windows, target_os = "linux"))]
use std::net::{IpAddr, Ipv6Addr, SocketAddr};
use std::sync::Once;

/// Every UDP socket iroh opens from now on (each time anew: the card may have changed).
pub fn use_it() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        netwatch::set_default_bind_options(BindOptions::new().configure_socket(|s, family| match index() {
            Some(card) => bind(&SockRef::from(&s), family, card),
            None => Ok(()),
        }));
    });
}

/// IPv4 sockets of one's own there, up to `n` of them.
pub fn sockets(n: usize) -> Vec<tokio::net::UdpSocket> {
    let card = index();
    let one = |_| {
        let s = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
        s.set_nonblocking(true)?;
        if let Some(card) = card {
            bind(&SockRef::from(&s), IpFamily::V4, card)?;
        }
        tokio::net::UdpSocket::from_std(s)
    };
    more_files();
    (0..n).map_while(|i| one(i).ok()).collect()
}

/// This computer's addresses there, IPv4 and IPv6: those it goes to the internet from.
#[cfg(any(target_os = "macos", windows, target_os = "linux"))]
pub fn here() -> (Option<IpAddr>, Option<IpAddr>) {
    // (Nothing is sent. Any addresses out there do.)
    let from = |any: IpAddr, to: SocketAddr| {
        let s = UdpSocket::bind((any, 0)).ok()?;
        to_card(&s, any)?;
        s.connect(to).ok()?;
        Some(s.local_addr().ok()?.ip()).filter(|a| !a.is_unspecified() && !a.is_loopback())
    };
    let four = from(Ipv4Addr::UNSPECIFIED.into(), ([223, 5, 5, 5], 53).into());
    let six = from(Ipv6Addr::UNSPECIFIED.into(), ([0x2400, 0x3200, 0, 0, 0, 0, 0, 1], 53).into());
    // (Others than those of the open internet are of no use to anybody far away.)
    (four, six.filter(|a| matches!(a, IpAddr::V6(a) if a.segments()[0] & 0xE000 == 0x2000)))
}

/// For the log: the card, its addresses, and what has the routes if that isn't it.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub fn shown() -> String {
    let name = |i: &netdev::Interface| i.friendly_name.clone().unwrap_or_else(|| i.name.clone());
    let routes = netdev::get_default_interface().ok();
    let Some(card) = index().and_then(|n| netdev::get_interfaces().into_iter().find(|i| i.index == n)) else {
        return format!("no card of its own, by {}", routes.as_ref().map_or("nothing".into(), name));
    };
    let four: Vec<_> = card.ipv4.iter().map(|a| a.addr().to_string()).collect();
    let six = card.ipv6.iter().filter(|a| a.addr().segments()[0] & 0xE000 == 0x2000).count();
    let taken = routes.filter(|r| r.index != card.index).map(|r| format!(", past {} that has the routes", name(&r))).unwrap_or_default();
    format!("by {} {} with {six} IPv6 address(es){taken}", name(&card), four.join(" "))
}

#[cfg(any(target_os = "android", target_os = "ios"))]
pub fn shown() -> String {
    match NETWORK.load(std::sync::atomic::Ordering::Relaxed) {
        0 => "by the system's network".into(),
        n => format!("by network {n}, past the VPN"),
    }
}

/// A socket at one of them.
#[cfg(any(target_os = "macos", windows, target_os = "linux"))]
pub fn at(ip: IpAddr) -> io::Result<tokio::net::UdpSocket> {
    let s = UdpSocket::bind((ip, 0))?;
    to_card(&s, ip);
    s.set_nonblocking(true)?;
    tokio::net::UdpSocket::from_std(s)
}

#[cfg(any(target_os = "macos", windows, target_os = "linux"))]
fn to_card(s: &UdpSocket, ip: IpAddr) -> Option<()> {
    let family = if ip.is_ipv4() { IpFamily::V4 } else { IpFamily::V6 };
    index().map_or(Some(()), |card| bind(&SockRef::from(s), family, card).ok())
}

/// That IPv4 socket, too.
pub fn keep_to(s: &SockRef<'_>) -> io::Result<()> {
    index().map_or(Ok(()), |card| bind(s, IpFamily::V4, card))
}

/// A Mac app may only have 256 open, sockets included, unless it asks for more.
fn more_files() {
    #[cfg(unix)]
    unsafe {
        let mut l: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut l) == 0 && l.rlim_cur < 4096 {
            l.rlim_cur = l.rlim_max.min(4096);
            libc::setrlimit(libc::RLIMIT_NOFILE, &l);
        }
    }
}

/// (`NETWORK` says which.)
#[cfg(target_os = "android")]
fn index() -> Option<u32> {
    Some(0)
}

/// (An app isn't let see the routes there.)
#[cfg(target_os = "ios")]
fn index() -> Option<u32> {
    Some(NETWORK.load(std::sync::atomic::Ordering::Relaxed) as u32).filter(|n| *n != 0)
}

/// The card that leads to the internet. None: only something virtual does (a VPN), so as the system
/// decides. (Looking takes a millisecond or more, too long for each of a thousand sockets.)
#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn index() -> Option<u32> {
    use std::time::{Duration, Instant};
    static LAST: std::sync::Mutex<Option<(Instant, Option<u32>)>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap();
    match *last {
        Some((when, card)) if when.elapsed() < Duration::from_secs(1) => card,
        _ => {
            let card = look();
            *last = Some((Instant::now(), card));
            card
        }
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn look() -> Option<u32> {
    let real = |i: &netdev::Interface| i.is_up() && i.is_physical() && i.gateway.is_some() && !i.ipv4.is_empty();
    if let Some(i) = netdev::get_default_interface().ok().filter(real) {
        return Some(i.index);
    }
    netdev::get_interfaces().into_iter().find(real).map(|i| i.index)
}

#[cfg(target_vendor = "apple")]
fn bind(s: &SockRef<'_>, family: IpFamily, card: u32) -> io::Result<()> {
    let card = std::num::NonZeroU32::new(card);
    match family {
        IpFamily::V4 => s.bind_device_by_index_v4(card),
        IpFamily::V6 => s.bind_device_by_index_v6(card),
    }
}

#[cfg(windows)]
fn bind(s: &SockRef<'_>, family: IpFamily, card: u32) -> io::Result<()> {
    use std::os::windows::io::AsRawSocket;
    use windows::Win32::Networking::WinSock::{setsockopt, IPPROTO_IP, IPPROTO_IPV6, IPV6_UNICAST_IF, IP_UNICAST_IF, SOCKET};
    // (Only the IPv4 one is in network byte order.)
    let (level, name, card) = match family {
        IpFamily::V4 => (IPPROTO_IP.0, IP_UNICAST_IF, card.to_be()),
        IpFamily::V6 => (IPPROTO_IPV6.0, IPV6_UNICAST_IF, card),
    };
    let raw = SOCKET(s.as_raw_socket() as usize);
    match unsafe { setsockopt(raw, level, name, Some(&card.to_ne_bytes())) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

/// The network to use, told by the app: Android's own number for it (`Network.getNetworkHandle`), on
/// an iPhone the card's (`NWInterface.index`). 0: as the system decides.
#[cfg(any(target_os = "android", target_os = "ios"))]
pub static NETWORK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(target_os = "android")]
fn bind(s: &SockRef<'_>, _: IpFamily, _: u32) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    #[link(name = "android")]
    unsafe extern "C" {
        fn android_setsocknetwork(network: u64, fd: std::ffi::c_int) -> std::ffi::c_int;
    }
    let network = NETWORK.load(std::sync::atomic::Ordering::Relaxed);
    if network != 0 {
        // (Refused by a VPN that lets nothing past it: then through it.)
        unsafe { android_setsocknetwork(network, s.as_raw_fd()) };
    }
    Ok(())
}

#[cfg(not(any(target_vendor = "apple", windows, target_os = "android")))]
fn bind(_: &SockRef<'_>, _: IpFamily, _: u32) -> io::Result<()> {
    Ok(())
}
