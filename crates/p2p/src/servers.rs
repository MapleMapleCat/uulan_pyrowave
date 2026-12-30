//! Servers besides iroh's public ones, where two computers find each other quicker or at all: one's
//! own, or `OURS`. Behind a name there may be others, told in its TXT records: "uulan=1.2.3.4:8443",
//! "uulan=relay.example.com". Those can be changed at any time, and are taken over within minutes,
//! while the name in people's 设备码 stays the same. The name itself is never said to such a server.

use iroh::dns::DnsResolver;
use iroh::RelayUrl;
use std::time::Duration;

/// Where uulan looks for them if nobody says another place: a name, https://…; "": there are none. It only
/// tells where they are, and is none itself. (crates/web/page/far.js has it too.)
pub const OURS: &str = "https://uulan.grok.eat";
/// What a record that is meant for uulan begins with.
const FOR_US: &str = "uulan=";
/// Servers behind a name, at most.
const MOST: usize = 4;

/// What `server` stands for without a record.
pub fn itself(server: &RelayUrl) -> Vec<RelayUrl> {
    if OURS.parse().is_ok_and(|ours: RelayUrl| ours == *server) { Vec::new() } else { vec![server.clone()] }
}

/// The servers `server` stands for; None: nobody could be asked.
pub async fn behind(names: &DnsResolver, server: &RelayUrl) -> Option<Vec<RelayUrl>> {
    let itself = || Some(itself(server));
    let Some(name) = server.domain() else { return itself() };
    #[cfg(test)]
    if let Some(told) = TOLD.lock().unwrap().get(name) {
        return Some(told.clone());
    }
    let told = match names.lookup_txt(name, Duration::from_secs(6)).await {
        Ok(all) => all.map(|r| r.to_string()).collect::<Vec<_>>(),
        Err(_) => return None,
    };
    let all = told_in(&told);
    if all.is_empty() { itself() } else { Some(all) }
}

/// The servers in these records.
fn told_in(records: &[String]) -> Vec<RelayUrl> {
    let ours = records.iter().filter_map(|r| {
        let (head, rest) = r.trim().split_at_checked(FOR_US.len())?;
        head.eq_ignore_ascii_case(FOR_US).then_some(rest)
    });
    let mut all = Vec::new();
    for one in ours.flat_map(|r| r.split([' ', ',', ';'])).filter(|s| !s.is_empty()) {
        let one = one.trim_start_matches("https://");
        let Ok(url) = format!("https://{one}").parse::<RelayUrl>() else { continue };
        if !one.contains("://") && !all.contains(&url) && all.len() < MOST {
            all.push(url);
        }
    }
    all
}

/// Names and what is behind them, in tests.
#[cfg(test)]
pub static TOLD: std::sync::Mutex<std::collections::BTreeMap<String, Vec<RelayUrl>>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For people: without the https://.
pub fn shown(server: &RelayUrl) -> String {
    let port = server.port().map(|p| format!(":{p}")).unwrap_or_default();
    format!("{}{port}", server.host_str().unwrap_or_default().trim_end_matches('.'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_as_people_write_them() {
        let told = |r: &[&str]| told_in(&r.iter().map(|r| r.to_string()).collect::<Vec<_>>()).iter().map(shown).collect::<Vec<_>>();
        assert_eq!(told(&["v=spf1 -all", "uulan=192.0.2.1:8443"]), ["192.0.2.1:8443"]);
        assert_eq!(told(&["uulan=192.0.2.1:8443 https://relay.example.com/", " UULAN=relay.example.com,[2001:db8::1]:8443"]), [
            "192.0.2.1:8443",
            "relay.example.com",
            "[2001:db8::1]:8443"
        ]);
        assert!(told(&["uulan=", "uulan", "uulan=http://192.0.2.1", "uulans=192.0.2.1", "备案"]).is_empty());
        assert_eq!(told(&["uulan=1.example.com 2.example.com 3.example.com 4.example.com 5.example.com"]).len(), MOST);
    }

    #[test]
    fn the_page_looks_at_the_same_place() {
        let page = include_str!("../../web/page/far.js");
        assert!(page.contains(&format!("\nconst OURS = '{}';", OURS.trim_start_matches("https://"))));
    }

    #[test]
    fn ours_is_no_server_itself() {
        let other: RelayUrl = "https://relay.example.com".parse().unwrap();
        assert_eq!(itself(&other), [other.clone()]);
        assert!(OURS.is_empty() || itself(&OURS.parse().unwrap()).is_empty());
    }

    /// (A name without a record of ours, and an address, are servers themselves.)
    #[test]
    #[ignore = "needs the internet"]
    fn names_without_records() {
        let of = |s: &str| {
            let server = s.parse().unwrap();
            crate::runtime().block_on(async { behind(&crate::names::resolver(), &server).await })
        };
        for s in ["https://example.com", "https://nothing.invalid", "https://192.0.2.1:8443"] {
            assert_eq!(of(s), Some(vec![s.parse().unwrap()]), "{s}");
        }
    }
}
