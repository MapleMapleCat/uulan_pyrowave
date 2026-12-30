//! The devices this one has had encrypted sessions with (`known_devices.json`): where they were, so
//! that nobody there can make it send the password in the clear by posing as an older uulan; and
//! their addresses on the private network they share with this one (Tailscale and the like), and
//! their door for 外网直连, so that they are found away from home too.

use crate::code::Code;
use serde::{Deserialize, Serialize};
use std::net::Ipv4Addr;
use std::path::PathBuf;
use std::sync::Mutex;

const KEEP: usize = 64;
const KEEP_ADDRS: usize = 6;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Device {
    /// `device::id()`.
    id: String,
    port: u16,
    /// Where it answered, the last first.
    addrs: Vec<Ipv4Addr>,
    /// The names it was connected to by, if not by address.
    names: Vec<String>,
    /// Its addresses on private networks that reach beyond the LAN, as it told them.
    far: Vec<Ipv4Addr>,
    door: DoorAt,
}

/// Where a device lets viewers in from other networks (`uulan_p2p::Door::address`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DoorAt {
    /// "": it doesn't.
    pub id: String,
    pub relay: String,
}

/// Newest first.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
struct Devices(Vec<Device>);

impl Devices {
    fn met(&mut self, host: &str, addr: Option<Ipv4Addr>, port: u16, id: &str, far: &[Ipv4Addr], door: &DoorAt) {
        let here = |d: &Device| addr.is_some_and(|a| d.addrs.contains(&a));
        let was = self.0.iter().position(|d| d.port == port && if id.is_empty() { here(d) } else { d.id == id });
        let mut d = was.map(|i| self.0.remove(i)).unwrap_or_default();
        // The address is this one's now.
        for x in self.0.iter_mut().filter(|x| x.port == port) {
            x.addrs.retain(|a| Some(*a) != addr);
        }
        d.id = id.to_string();
        d.port = port;
        d.addrs.retain(|a| Some(*a) != addr);
        d.addrs.splice(0..0, addr);
        d.addrs.truncate(KEEP_ADDRS);
        if host.parse::<Ipv4Addr>().is_err() && !d.names.iter().any(|n| n == host) {
            d.names.insert(0, host.to_string());
            d.names.truncate(KEEP_ADDRS);
        }
        d.far = far.iter().copied().take(KEEP_ADDRS).collect();
        d.door = door.clone();
        self.0.insert(0, d);
        self.0.truncate(KEEP);
    }

    fn encrypts(&self, host: &str, addr: Ipv4Addr, port: u16) -> bool {
        let here = |d: &Device| d.addrs.contains(&addr) || d.far.contains(&addr) || d.names.iter().any(|n| n == host);
        self.0.iter().any(|d| d.port == port && here(d))
    }

    /// `id`: the device's, if known (it may have another address since).
    fn at(&self, host: &str, port: u16, id: &str) -> Option<&Device> {
        let addr = host.parse::<Ipv4Addr>().ok();
        let there = |d: &Device| addr.is_some_and(|a| d.addrs.contains(&a)) || d.names.iter().any(|n| n == host);
        self.0.iter().find(|d| d.port == port && if id.is_empty() { there(d) } else { d.id == id })
    }

    fn door(&self, host: &str, port: u16, id: &str) -> Option<DoorAt> {
        self.at(host, port, id).map(|d| d.door.clone()).filter(|d| !d.id.is_empty())
    }

    fn code(&self, host: &str, port: u16, id: &str) -> Option<Code> {
        self.at(host, port, id).filter(|d| !d.door.id.is_empty())?.names.iter().find_map(|n| Code::parse(n))
    }

    /// (A device that only moved keeps its other addresses.)
    fn forget(&mut self, host: &str, port: u16) {
        match host.parse::<Ipv4Addr>() {
            Ok(addr) => {
                self.0.retain_mut(|d| {
                    let there = d.port == port && d.addrs.contains(&addr);
                    if d.port == port {
                        d.addrs.retain(|a| *a != addr);
                        d.far.retain(|a| *a != addr);
                    }
                    !(there && d.addrs.is_empty())
                });
            }
            Err(_) => self.0.retain(|d| d.port != port || !d.names.iter().any(|n| n == host)),
        }
    }
}

static LOCK: Mutex<()> = Mutex::new(());

fn path() -> Option<PathBuf> {
    Some(crate::config::data_dir()?.join("known_devices.json"))
}

fn load() -> Devices {
    path().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

fn update(f: impl FnOnce(&mut Devices)) {
    let _g = LOCK.lock().unwrap();
    let before = load();
    let mut now = before.clone();
    f(&mut now);
    if now == before {
        return;
    }
    if let (Some(p), Ok(b)) = (path(), serde_json::to_vec_pretty(&now)) {
        if let Err(e) = crate::config::write_atomic(&p, &b) {
            crate::crumb(&format!("known devices: {e}"));
        }
    }
}

/// An encrypted session with the device `id` at `addr` (`host` as the user has it) began; `far`: its
/// addresses beyond the LAN. None: it was reached through its door. (Nothing on this computer itself
/// is kept: tests, tunnels.)
pub fn met(host: &str, addr: Option<Ipv4Addr>, port: u16, id: &str, far: &[Ipv4Addr], door: &DoorAt) {
    if !addr.is_some_and(|a| a.is_loopback()) {
        update(|d| d.met(host, addr, port, id, far, door));
    }
}

/// How the device that the user has as `host` is reached from another network, if it can be.
pub fn door(host: &str, port: u16) -> Option<DoorAt> {
    let id = crate::config::Config::load().host(host, port).map(|h| h.id.clone()).unwrap_or_default();
    load().door(host, port, &id)
}

/// The same for one that is known by its code only.
#[cfg(feature = "p2p")]
pub fn door_of(code: &Code) -> DoorAt {
    let id = uulan_p2p::id_of(code.key());
    // (Met before: where it was met spares a lookup.)
    let met = load().0.into_iter().map(|d| d.door).find(|d| d.id == id && code.server.is_empty());
    met.unwrap_or(DoorAt { id, relay: code.server.clone() })
}

#[cfg(feature = "p2p")]
pub use uulan_p2p::try_server;

/// A saved device that can be reached from another network.
#[derive(Clone, Debug, PartialEq)]
pub struct Reachable {
    pub addr: String,
    pub port: u16,
    /// If it was ever connected to by that.
    pub code: Option<Code>,
}

/// Those of the saved devices that can.
pub fn reachable(hosts: &[crate::config::SavedHost]) -> Vec<Reachable> {
    let d = load();
    let one = |h: &crate::config::SavedHost| {
        let code = Code::parse(&h.addr).or_else(|| d.code(&h.addr, h.port, &h.id));
        let door = code.is_some() || d.door(&h.addr, h.port, &h.id).is_some();
        door.then(|| Reachable { addr: h.addr.clone(), port: h.port, code })
    };
    hosts.iter().filter_map(one).collect()
}

/// Whether the device there was known to encrypt: then it is never spoken to without.
pub fn encrypts(host: &str, addr: Ipv4Addr, port: u16) -> bool {
    load().encrypts(host, addr, port)
}

/// These were removed from the list of devices (`Config::save`).
pub fn forget(hosts: &[(String, u16)]) {
    if !hosts.is_empty() {
        update(|d| hosts.iter().for_each(|(h, port)| d.forget(h, *port)));
    }
}

/// Where to look for known devices that aren't on this LAN.
pub fn far_away() -> Vec<(Ipv4Addr, u16)> {
    let mut v: Vec<_> = load().0.iter().flat_map(|d| d.far.iter().map(|a| (*a, d.port))).collect();
    v.truncate(16);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devices_are_known_where_they_are_now() {
        let at = |n| Ipv4Addr::new(10, 0, 0, n);
        let far = [Ipv4Addr::new(100, 64, 0, 9)];
        let (door, none) = (DoorAt { id: "d".into(), relay: String::new() }, DoorAt::default());
        let mut d = Devices::default();
        d.met("10.0.0.1", Some(at(1)), 47800, "mac", &far, &door);
        assert!(d.encrypts("", at(1), 47800) && d.encrypts("", far[0], 47800));
        assert!(!d.encrypts("", at(1), 47900) && !d.encrypts("", at(2), 47800));
        // It got another address, and another device its old one.
        d.met("10.0.0.2", Some(at(2)), 47800, "mac", &far, &door);
        d.met("pc.local", Some(at(1)), 47800, "pc", &[], &none);
        assert_eq!((d.door("10.0.0.2", 47800, ""), d.door("10.0.0.1", 47800, ""), d.door("pc.local", 47800, "")), (Some(door.clone()), None, None));
        // It moved again, and only its discovery reply said so.
        assert_eq!((d.door("10.0.0.3", 47800, "mac"), d.door("10.0.0.2", 47800, "pc")), (Some(door), None));
        assert_eq!(d.0.iter().map(|d| (d.id.as_str(), d.addrs.clone())).collect::<Vec<_>>(), [("pc", vec![at(1)]), ("mac", vec![at(2)])]);
        // By its name, whatever address that leads to now.
        assert!(d.encrypts("pc.local", at(7), 47800));
        d.forget("10.0.0.2", 47800);
        assert!(!d.encrypts("", at(2), 47800) && d.encrypts("", at(1), 47800));
        d.forget("pc.local", 47800);
        assert!(!d.encrypts("pc.local", at(1), 47800));
        assert_eq!(serde_json::from_slice::<Devices>(&serde_json::to_vec(&d).unwrap()).unwrap(), d);
    }

    /// Met by its code only: it has no address until it is met at one.
    #[test]
    fn a_device_known_by_its_code() {
        let (code, door) = ("100000000008", DoorAt { id: "d".into(), relay: "r".into() });
        let mut d = Devices::default();
        d.met("10.0.0.1", Some(Ipv4Addr::new(10, 0, 0, 1)), 47800, "pc", &[], &DoorAt::default());
        d.met(code, None, 47800, "mac", &[], &door);
        assert_eq!((d.door(code, 47800, ""), d.door("10.0.0.9", 47800, "mac")), (Some(door.clone()), Some(door.clone())));
        // Another one forgotten: it stays. At home it is the same device.
        d.forget("10.0.0.1", 47800);
        assert_eq!(d.0.len(), 1);
        d.met("10.0.0.2", Some(Ipv4Addr::new(10, 0, 0, 2)), 47800, "mac", &[], &door);
        assert_eq!((d.0.len(), d.door("10.0.0.2", 47800, "")), (1, Some(door.clone())));
        assert_eq!(d.code("10.0.0.2", 47800, "").map(|c| c.address()).as_deref(), Some(code));
        d.forget(code, 47800);
        assert!(d.0.is_empty());
    }
}
