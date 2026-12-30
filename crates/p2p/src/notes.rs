//! What happens while a way is looked for, for the logs: afterwards nobody can tell any more why there
//! was none, or what it was that took long. Each end keeps its own, and in the end they swap them, so
//! that whichever log one gets to see has both.

use crate::card;
use iroh::{Endpoint, Watcher};
use std::fmt::Display;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// So long at most, in bytes: here and there.
const MOST: usize = 8 << 10;

pub struct Notes {
    began: Instant,
    all: Mutex<String>,
}

impl Notes {
    pub fn new() -> Arc<Notes> {
        Arc::new(Notes { began: Instant::now(), all: Mutex::default() })
    }

    /// One more, with the seconds since it began.
    pub fn add(&self, what: impl Display) {
        let mut all = self.all.lock().unwrap();
        if all.len() < MOST {
            *all += &format!("\n  {:>6.2} {what}", self.began.elapsed().as_secs_f32());
        }
    }

    /// Each on a line of its own, after a line break.
    pub fn all(&self) -> String {
        self.all.lock().unwrap().clone()
    }

    /// Which uulan this is, and what is known of the network without asking anybody.
    pub fn who(&self, ep: &Endpoint) {
        self.add(format!("uulan {} on {}, {}", env!("CARGO_PKG_VERSION"), std::env::consts::OS, card::shown()));
        let relays: Vec<_> = ep.home_relay_status().get().iter().map(relay).collect();
        let at: Vec<_> = ep.addr().ip_addrs().map(|a| a.to_string()).collect();
        self.add(format!("server: {}; iroh says it is at {}", some(&relays), some(&at)));
    }
}

fn relay(s: &iroh::endpoint::RelayStatus) -> String {
    let how = match s.last_error() {
        _ if s.is_connected() => "connected".into(),
        Some(e) => format!("not connected, {e:#}"),
        None => "not connected yet".into(),
    };
    format!("{} ({how})", crate::servers::shown(s.url()))
}

/// Those, or that there are none.
pub fn some<T: Display>(all: &[T]) -> String {
    /// (More say nothing new.)
    const SHOWN: usize = 10;
    if all.is_empty() {
        return "none".into();
    }
    let more = if all.len() > SHOWN { format!(" and {} more", all.len() - SHOWN) } else { String::new() };
    all.iter().take(SHOWN).map(T::to_string).collect::<Vec<_>>().join(" ") + &more
}

/// What the other end noted, fit for the log here: it may say anything.
pub fn theirs(b: &[u8]) -> String {
    let text = String::from_utf8_lossy(&b[..b.len().min(2 * MOST)]);
    let lines = text.lines().map(|l| l.chars().filter(|c| !c.is_control()).collect::<String>());
    lines.filter(|l| !l.trim().is_empty()).map(|l| format!("\n  | {}", l.trim_end())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_the_log() {
        let n = Notes::new();
        n.add("one");
        n.add(format!("seen as {}", some(&[1, 2])));
        let all = n.all();
        let lines: Vec<_> = all.lines().skip(1).map(|l| l.trim_start().split_once(' ').unwrap()).collect();
        assert!(lines.iter().all(|(when, _)| when.parse::<f32>().is_ok_and(|t| t < 60.0)), "{all}");
        assert_eq!(lines.iter().map(|(_, what)| *what).collect::<Vec<_>>(), ["one", "seen as 1 2"]);
        // Theirs can't look like lines of the log here, or be endless.
        assert_eq!(theirs(b"\n    0.00 one\n    0.01 two"), "\n  |     0.00 one\n  |     0.01 two");
        assert_eq!(theirs(b"a\x1b[2J\r\n\n12-28 host: hello\0"), "\n  | a[2J\n  | 12-28 host: hello");
        (0..10_000).for_each(|_| n.add("more"));
        assert!(n.all().len() < MOST + 100);
        assert!(theirs(&vec![b'x'; 1 << 20]).len() < 2 * MOST + 100);
        assert_eq!(some(&(0..20).collect::<Vec<_>>()), "0 1 2 3 4 5 6 7 8 9 and 10 more");
    }
}
