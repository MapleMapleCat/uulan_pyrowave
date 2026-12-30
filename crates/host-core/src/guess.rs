//! Wrong passwords: whoever sends several has to wait before the next, longer each time, so that
//! a password can't be found by trying. An attempt counts from its start (many at once don't get in
//! before the first is judged) until it turns out right.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::time::{Duration, Instant};

/// Mistyped now and then.
const FREE: u32 = 5;
const FIRST_WAIT: Duration = Duration::from_secs(10);
const MAX_WAIT: Duration = Duration::from_secs(10 * 60);
/// No longer held against an address after this long.
const FORGET: Duration = Duration::from_secs(60 * 60);
/// From all addresses together within `FORGET`, since one attacker can have many: those of the
/// open internet, and those here.
const PUBLIC: usize = 20;
const HERE: usize = 60;
/// Addresses that had the right password: attacks from others don't lock them out.
const KEEP: usize = 64;

#[derive(Default)]
pub struct Guesses {
    from: HashMap<IpAddr, (u32, Instant)>,
    /// Of strangers, here and of the open internet.
    all: [Vec<Instant>; 2],
    known: VecDeque<IpAddr>,
}

fn wait_after(n: u32) -> Duration {
    match n.checked_sub(FREE) {
        None => Duration::ZERO,
        Some(over) => FIRST_WAIT.saturating_mul(1 << over.min(10)).min(MAX_WAIT),
    }
}

impl Guesses {
    /// An attempt from `ip` begins; an error: how long until it may.
    pub fn begin(&mut self, ip: IpAddr, public: bool, now: Instant) -> Result<(), Duration> {
        self.from.retain(|_, (_, t)| now.duration_since(*t) < FORGET);
        let all = &mut self.all[public as usize];
        all.retain(|t| now.duration_since(*t) < FORGET);
        let left = |since: Instant, wait: Duration| wait.saturating_sub(now.duration_since(since));
        let wait = self.from.get(&ip).map_or(Duration::ZERO, |(n, t)| left(*t, wait_after(*n)));
        let stranger = !self.known.contains(&ip);
        let wait = wait.max(match all.first() {
            Some(t) if stranger && all.len() >= if public { PUBLIC } else { HERE } => left(*t, FORGET),
            _ => Duration::ZERO,
        });
        if !wait.is_zero() {
            return Err(wait.max(Duration::from_secs(1)));
        }
        let e = self.from.entry(ip).or_insert((0, now));
        *e = (e.0 + 1, now);
        if stranger {
            all.push(now);
        }
        Ok(())
    }

    /// It was the right password.
    pub fn right(&mut self, ip: IpAddr, public: bool) {
        self.from.remove(&ip);
        if !self.known.contains(&ip) {
            self.all[public as usize].pop();
            self.known.push_front(ip);
            self.known.truncate(KEEP);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guessing_takes_longer_and_longer() {
        let mut g = Guesses::default();
        let (t0, ip) = (Instant::now(), |n| IpAddr::from([10, 0, 0, n]));
        let at = |s: u64| t0 + Duration::from_secs(s);
        for _ in 0..FREE {
            assert_eq!(g.begin(ip(1), false, at(0)), Ok(()));
        }
        assert_eq!(g.begin(ip(1), false, at(4)), Err(Duration::from_secs(6)));
        // Others aren't held up by it.
        assert_eq!(g.begin(ip(2), false, at(4)), Ok(()));
        assert_eq!(g.begin(ip(1), false, at(10)), Ok(()));
        assert_eq!(g.begin(ip(1), false, at(20)), Err(Duration::from_secs(10)));
        // One that is right starts over.
        assert_eq!(g.begin(ip(1), false, at(30)), Ok(()));
        g.right(ip(1), false);
        assert_eq!(g.begin(ip(1), false, at(30)), Ok(()));

        // A day of trying from one address, and from as many as one likes.
        let tries = |many: bool, public: bool| {
            let mut g = Guesses::default();
            (0..86_400u64).filter(|s| g.begin(IpAddr::from([198, 51, (s / 256 % 256 * many as u64) as u8, (s % 256 * many as u64) as u8]), public, at(*s)).is_ok()).count()
        };
        assert!(tries(false, true) < 200, "{}", tries(false, true));
        for (public, most) in [(true, PUBLIC), (false, HERE)] {
            assert!(tries(true, public) <= 25 * most, "{}", tries(true, public));
        }
    }

    #[test]
    fn an_attack_does_not_lock_out_who_was_here_before() {
        let mut g = Guesses::default();
        let (now, mine, new) = (Instant::now(), IpAddr::from([10, 0, 0, 1]), IpAddr::from([10, 0, 0, 2]));
        assert_eq!(g.begin(mine, false, now), Ok(()));
        g.right(mine, false);
        for n in 0..HERE {
            assert_eq!(g.begin(IpAddr::from([10, 0, 1, n as u8]), false, now), Ok(()));
        }
        assert!(g.begin(new, false, now).is_err());
        assert_eq!(g.begin(mine, false, now), Ok(()));
        // The open internet is counted apart.
        assert_eq!(g.begin(IpAddr::from([198, 51, 100, 1]), true, now), Ok(()));
    }

    #[test]
    fn many_at_once_count_from_their_start() {
        let mut g = Guesses::default();
        let now = Instant::now();
        assert_eq!((0..100).filter(|_| g.begin(IpAddr::from([10, 0, 0, 1]), false, now).is_ok()).count(), FREE as usize);
    }
}
