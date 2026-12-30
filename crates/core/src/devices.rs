//! 设备页: every computer once, in the area where it is reached now. 局域网: found on this network, or
//! only known at an address; 外网: elsewhere, known by its 设备码 or met before with 外网直连 on.

use crate::code::Code;
use crate::config::{Config, SavedHost};
use crate::discovery::{Found, FAR};
use crate::known::Reachable;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Device {
    /// In 外网.
    pub far: bool,
    /// It can be reached from another network.
    pub door: bool,
    /// Its 设备码, if it was ever connected to by that.
    pub code: Option<Code>,
    /// Where it answers now (indices), the best way first; none: it wasn't found.
    pub found: Vec<usize>,
    /// What is saved for it (indices), an entry with a password first. Several: saved before computers
    /// were known by their id.
    pub saved: Vec<usize>,
}

impl Device {
    /// Where to connect to.
    pub fn target(&self, hosts: &[SavedHost], found: &[Found]) -> (String, u16) {
        match (self.found.first(), self.saved.first()) {
            (Some(f), _) => (found[*f].addr.to_string(), found[*f].port),
            (None, Some(h)) => (hosts[*h].addr.clone(), hosts[*h].port),
            (None, None) => (String::new(), crate::proto::DEFAULT_PORT),
        }
    }

    /// "": it has none that anybody typed.
    pub fn name(&self, hosts: &[SavedHost], found: &[Found]) -> String {
        let found = self.found.iter().map(|f| &found[*f].name);
        found.chain(self.saved.iter().map(|h| &hosts[*h].name)).find(|n| !n.is_empty()).cloned().unwrap_or_default()
    }

    pub fn os(&self, hosts: &[SavedHost], found: &[Found]) -> Option<u8> {
        self.found.first().map(|f| found[*f].os).or_else(|| self.saved.iter().find_map(|h| hosts[*h].os))
    }
}

impl Config {
    /// `reachable`: which of the saved ones can be reached from outside (`known::reachable`). `looked`:
    /// `found` is what a search came back with; before that, what is saved at an address stays in 局域网.
    pub fn devices(&self, found: &[Found], reachable: &[Reachable], looked: bool) -> Vec<Device> {
        let mut all: Vec<Device> = Vec::new();
        for (i, f) in found.iter().enumerate() {
            let same = |d: &&mut Device| {
                let k = &found[d.found[0]];
                !f.id.is_empty() && k.id == f.id && k.port == f.port
            };
            match all.iter_mut().find(same) {
                Some(d) => d.found.push(i),
                None => all.push(Device { far: f.via == FAR, found: vec![i], ..Device::default() }),
            }
        }
        for (i, h) in self.hosts.iter().enumerate() {
            let outside = reachable.iter().find(|r| r.addr == h.addr && r.port == h.port);
            let code = outside.and_then(|r| r.code.clone());
            let known = |id: &str, port: u16| !h.id.is_empty() && id == h.id && port == h.port;
            let same = |d: &&mut Device| {
                d.found.iter().any(|k| known(&found[*k].id, found[*k].port) || self.saved_for(&found[*k], found) == Some(i))
                    || d.saved.iter().any(|k| known(&self.hosts[*k].id, self.hosts[*k].port))
            };
            match all.iter_mut().find(same) {
                Some(d) => {
                    d.door |= outside.is_some();
                    d.code = d.code.take().or(code);
                    d.saved.push(i);
                }
                None => all.push(Device { door: outside.is_some(), code, saved: vec![i], ..Device::default() }),
            }
        }
        for d in &mut all {
            d.saved.sort_by_key(|i| self.hosts[*i].password.is_empty());
            if d.found.is_empty() {
                let by_code = d.saved.iter().any(|i| Code::parse(&self.hosts[*i].addr).is_some());
                d.far = d.door && (looked || by_code);
            }
        }
        all.sort_by_key(|d| d.far);
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::{DEFAULT_PORT, OS_MAC, OS_WINDOWS};

    fn found(addr: &str, id: &str, via: &'static str) -> Found {
        Found {
            addr: addr.parse().unwrap(),
            port: DEFAULT_PORT,
            version: 1,
            name: format!("found {id}"),
            displays: Vec::new(),
            via,
            mac_via: "",
            os: OS_WINDOWS,
            caps: 0,
            id: id.into(),
        }
    }

    fn saved(addr: &str, id: &str, password: &str) -> SavedHost {
        SavedHost { addr: addr.into(), port: DEFAULT_PORT, name: format!("saved {addr}"), password: password.into(), os: Some(OS_MAC), id: id.into(), ..SavedHost::default() }
    }

    #[test]
    fn every_computer_once_and_where_it_is() {
        const CODE: &str = "100000000008";
        let cfg = Config {
            hosts: vec![
                saved(CODE, "pc", ""),
                saved("192.168.1.20", "pc", "secret"),
                saved("10.0.0.9", "office", "x"),
                saved("192.168.1.30", "", "x"),
                saved("192.168.1.99", "", "x"),
            ],
            ..Config::default()
        };
        let door = |a: &str| Reachable { addr: a.into(), port: DEFAULT_PORT, code: Code::parse(a) };
        let doors = [door(CODE), door("10.0.0.9")];
        let list = |found: &[Found], looked| {
            let all = cfg.devices(found, &doors, looked);
            all.into_iter().map(|d| (d.far, d.door, d.target(&cfg.hosts, found).0, d.saved)).collect::<Vec<_>>()
        };
        let at = |s: &str| s.to_string();

        // At home: the PC on two cards, a computer from before ids, and one that is only on a VPN.
        let home = [found("192.168.1.21", "pc", "有线"), found("192.168.1.22", "pc", "Wi-Fi"), found("192.168.1.30", "nas", ""), found("100.64.0.7", "vpn", FAR)];
        assert_eq!(list(&home, true), [
            (false, true, at("192.168.1.21"), vec![1, 0]),
            (false, false, at("192.168.1.30"), vec![3]),
            (false, false, at("192.168.1.99"), vec![4]),
            (true, false, at("100.64.0.7"), vec![]),
            (true, true, at("10.0.0.9"), vec![2]),
        ]);
        // Elsewhere: what has no door can't be anywhere but at home.
        assert_eq!(list(&[], true), [
            (false, false, at("192.168.1.30"), vec![3]),
            (false, false, at("192.168.1.99"), vec![4]),
            (true, true, at("192.168.1.20"), vec![1, 0]),
            (true, true, at("10.0.0.9"), vec![2]),
        ]);
        // Nobody knows yet: the office computer isn't said to be away.
        assert_eq!(list(&[], false).iter().map(|d| (d.0, d.3[0])).collect::<Vec<_>>(), [(false, 2), (false, 3), (false, 4), (true, 1)]);

        let pc = &cfg.devices(&home, &doors, true)[0];
        assert_eq!((pc.name(&cfg.hosts, &home), pc.os(&cfg.hosts, &home)), (at("found pc"), Some(OS_WINDOWS)));
        assert_eq!(pc.code.as_ref().map(|c| c.address()), Some(at(CODE)));
    }
}
