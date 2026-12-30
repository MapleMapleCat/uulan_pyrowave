//! The bitrate for a viewer far away (over the internet), from its reports every 500 ms. On a LAN
//! the bitrate asked for usually fits, and a long round trip means a full link
//! ([`super::controller`], [`super::pace`]). Here the round trip is long to begin with, some packets
//! get lost whatever is sent, and what the link carries has to be found out:
//!
//! - It starts at [`START_KBPS`] and goes up by a sixth each time until packets begin to queue. Only
//!   while the picture uses it: a still screen says nothing about the link.
//! - From then on it stays: at 85 % of what the link carried, for [`HOLD_US`]. Then the link is
//!   asked for more with repair packets on top ([`FarLink::pad`]), and the picture gets it only once
//!   that went well: a try too many costs the picture nothing. Each one that failed doubles the time
//!   to the next.
//! - So as not to wait for that, at the start and while the screen is still, a train of packets goes
//!   out now and then ([`FarLink::probe`]): how far apart they arrive is what the link carries.
//! - Full shows in the round trip: packets that queue take longer than the least it took lately, and
//!   than it varies on this link anyway (mobile data: by 10 ms and more). Then the bitrate goes to what arrived meanwhile, and a bit below for the queue to empty.
//! - Loss alone counts only when it is far more than this link usually has: it is repaired
//!   (`uulan_core::fec`), and slowing down doesn't make it less. Where a cut shows just that, the
//!   bitrate goes back up ([`FarLink::for_nothing`]).

use std::collections::VecDeque;
use uulan_core::proto::FAR_RTT_US;

pub const START_KBPS: u32 = 8_000;
const FLOOR_KBPS: u32 = 500;
/// Of that for the picture, at the least.
pub const LEAST_VIDEO_KBPS: u32 = 300;
/// The least round trip is looked for this far back: a path can change.
const WINDOW_US: u64 = 30_000_000;
/// Packets are sent this much faster than the bitrate: a frame shouldn't take its whole interval, but
/// not all of it should hit the narrowest hop at once.
const PACE: f64 = 2.5;
/// And no faster than this times what the link carries, once that is known: what is too much waits
/// here, where a newer picture takes its place, and not in a router that drops it.
const PACE_KNOWN: f64 = 1.2;
/// Region updates keep to a slow link by waiting for the last ones to be sent, so that has to take as
/// long as it does on the link.
const PACE_REGIONS: f64 = 1.15;
/// Of what the link carries. The rest is for pictures bigger than the others.
const SETTLE: f64 = 0.85;
/// Before the link is asked for more, and the longest that gets.
const HOLD_US: u64 = 8_000_000;
const HOLD_MAX_US: u64 = 30_000_000;
/// How much more at most, in the first try and after others that went well; and what of it all the
/// picture gets then, so that it never fills the link to the brink.
const PADS: [f64; 3] = [0.15, 0.25, 0.35];
const PROVEN: f64 = 0.92;
/// A train is sent this much faster than the bitrate it is to prove, and never faster than that.
const PROBE_PACE: f64 = 1.2;
const PROBE_MAX_KBPS: f64 = 200_000.0;
/// Between trains, once the first ones are through; longer while they show nothing new.
const PROBE_EVERY_US: u64 = 5_000_000;
const PROBE_SELDOM_US: u64 = 30_000_000;
/// After the first train that didn't get through as fast as it was sent, or was torn apart: that may
/// have been the moment.
const PROBE_AGAIN_US: u64 = 300_000;
/// So many trains at most so soon after each other because one said nothing.
const PROBES_AT_START: u32 = 4;
/// After the link was full right after a train said it wasn't (some let a short burst through at any
/// speed): that long without.
const PROBE_FOOLED_US: u64 = 60_000_000;

/// What a report says about the link.
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    /// 0: no ping came back.
    pub rtt_min_us: u64,
    pub rtt_p95_us: u64,
    pub expected: u32,
    pub missing: u32,
    /// Sent by the host since the last two, repair packets too; and since the last one.
    pub sent_kbps: u32,
    pub now_kbps: u32,
}

/// How a train of packets arrived.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Train {
    pub id: u32,
    /// Of `count` sent.
    pub got: u32,
    pub count: u32,
    /// Those after the first, and the time from the first to the last.
    pub bytes: u32,
    pub span_us: u32,
}

#[derive(Debug)]
pub struct FarLink {
    max_kbps: u32,
    kbps: f64,
    /// Least round trips by the time they were reported.
    rtts: VecDeque<(u64, u64)>,
    queue_us: u64,
    /// What a round trip is longer than the least when nothing queues, and its 95th percentile longer
    /// than that.
    noise_us: f64,
    spread_us: f64,
    reports: u32,
    /// Until the first sign of a full link.
    starting: bool,
    /// What it was full at.
    full_at: f64,
    /// The most it carried before it got full, and whether it does again.
    carried: f64,
    again: bool,
    /// After a cut, until the queue is gone.
    settling: bool,
    next_raise_us: u64,
    /// The next try with more, and how long one is put off for; the one under way: how much, and since
    /// when; and how many went well in a row.
    hold_until_us: u64,
    hold_us: u64,
    trying: Option<(f64, u64)>,
    went_well: usize,
    /// The viewer takes repair packets.
    repairs: bool,
    next_cut_us: u64,
    /// Whether that is because of a try.
    tried: bool,
    /// The loss this link usually has; and lately, for how much to repair.
    usual_loss: f64,
    loss: f64,
    much_loss: u32,
    /// Cuts in a row that didn't make the queue shorter, and before them the bitrate, what was sent and
    /// the queue.
    in_vain: u32,
    before: (f64, f64, u64),
    /// The picture uses the bitrate.
    used: bool,
    /// The train on its way: its number, the bitrate it is to prove, and since when.
    train: Option<(u32, f64, u64)>,
    trains: u32,
    next_train_us: u64,
    train_every_us: u64,
    /// What a train last raised the bitrate to, and when; and trains in a row that got less through.
    raised: (f64, u64),
    less: u32,
    /// What that first train got through (kbit/s).
    first: Option<f64>,
    /// The first cut was a guess: a train is to say what the link carries.
    unsure: bool,
    /// It was a big one (`Adaptation::starts_anew`).
    pub anew: bool,
    /// The share of packets lost lately; and the last cut because of loss alone.
    lately: f64,
    loss_cut: Option<LossCut>,
}

/// A cut because packets got lost, though none queued.
#[derive(Debug)]
struct LossCut {
    at: u64,
    kbps: f64,
    /// The share lost before; what was sent since, and lost of that.
    share: f64,
    since: (u32, u32),
}

impl FarLink {
    /// `rtt_us`: as far as known, 0 = not at all.
    pub fn new(max_kbps: u32, rtt_us: u64, now_us: u64) -> FarLink {
        FarLink {
            max_kbps: max_kbps.max(FLOOR_KBPS),
            kbps: START_KBPS.min(max_kbps).max(FLOOR_KBPS) as f64,
            rtts: (rtt_us > 0).then_some((now_us, rtt_us)).into_iter().collect(),
            queue_us: 0,
            noise_us: 0.0,
            spread_us: 0.0,
            reports: 2,
            starting: true,
            full_at: f64::INFINITY,
            carried: 0.0,
            again: false,
            settling: false,
            hold_until_us: 0,
            hold_us: HOLD_US,
            trying: None,
            went_well: 0,
            repairs: true,
            next_raise_us: 0,
            next_cut_us: 0,
            tried: false,
            usual_loss: 0.01,
            loss: 0.01,
            much_loss: 0,
            in_vain: 0,
            before: (0.0, 0.0, 0),
            used: false,
            train: None,
            trains: 0,
            next_train_us: 0,
            train_every_us: PROBE_EVERY_US,
            raised: (0.0, 0),
            less: 0,
            first: None,
            unsure: false,
            anew: false,
            lately: 0.0,
            loss_cut: None,
        }
    }

    /// For everything sent, repair packets too.
    pub fn kbps(&self) -> u32 {
        self.kbps as u32
    }

    /// The round trip without queues.
    pub fn rtt_us(&self) -> u64 {
        self.rtts.iter().map(|(_, r)| *r).min().unwrap_or(0)
    }

    pub fn loss(&self) -> f64 {
        if self.full() { self.loss.min(self.usual_loss) } else { self.loss }
    }

    /// The link carries less than was asked for, as far as is known.
    pub fn held_down(&self) -> bool {
        self.full_at.is_finite() && self.kbps < self.max_kbps as f64 * 0.95
    }

    /// Repair packets to send on top of what the loss calls for, for each packet of the picture: does
    /// the link carry more?
    pub fn pad(&self) -> f64 {
        self.trying.map_or(0.0, |(pad, _)| pad)
    }

    /// It can't carry what it gets: what gets lost is no longer the link's usual loss, and repairing it
    /// would fill it even more.
    pub fn full(&self) -> bool {
        self.in_vain > 0 || self.much_loss > 0 || self.queue_us > (self.rtt_us() / 4).clamp(15_000, 40_000)
    }

    pub fn takes_repair(&mut self, yes: bool) {
        self.repairs = yes;
    }

    pub fn pace_mbps(&self, regions: bool) -> u32 {
        let all = self.kbps * (1.0 + self.pad());
        // (While a queue empties, no more than what comes out of it.)
        let known = if self.settling { 1.0 } else { PACE_KNOWN };
        let rate = if regions { all * PACE_REGIONS } else { (all * PACE).min(self.full_at.max(all) * known) };
        (rate / 1000.0).round().max(2.0) as u32
    }

    /// Whether to send a train of packets now: its number, and how fast (kbit/s).
    pub fn probe(&mut self, now_us: u64) -> Option<(u32, u32)> {
        if self.train.is_some_and(|(_, _, at)| now_us.saturating_sub(at) < 2 * self.rtt_us() + 1_000_000) {
            return None;
        }
        let wanted = self.starting || !self.used || self.unsure;
        if !wanted || self.in_vain > 0 || self.queue_us > 15_000 || now_us < self.next_train_us {
            return None;
        }
        let aim = (self.kbps * if self.starting { 3.0 } else { 2.0 }).min(self.max_kbps as f64);
        self.trains += 1;
        self.train = Some((self.trains, aim, now_us));
        // (Its answer may get lost, or the viewer be too old for one.)
        self.next_train_us = now_us + self.train_every_us;
        Some((self.trains, (aim * PROBE_PACE).min(PROBE_MAX_KBPS) as u32))
    }

    pub fn on_train(&mut self, t: &Train, now_us: u64) {
        let Some((_, aim, _)) = self.train.take_if(|(id, _, _)| *id == t.id) else { return };
        self.unsure = false;
        let sent = (aim * PROBE_PACE).min(PROBE_MAX_KBPS);
        let mut got = t.bytes as f64 * 8_000.0 / t.span_us.max(1) as f64;
        // Many lost say nothing, unless the rest came much slower too: more than a narrow link holds.
        let lost = t.got * 5 < t.count * 4 && (t.got < 5 || got > sent * 0.6);
        if lost || t.span_us == 0 || self.in_vain > 0 {
            if self.starting && self.trains < PROBES_AT_START {
                self.next_train_us = now_us + PROBE_AGAIN_US;
            }
            return;
        }
        let all = got > sent * 0.85;
        let sure = all || self.first.is_some();
        // (A train can only be held up, never sped up: the better one is right.)
        got = got.max(self.first.unwrap_or(0.0));
        // (Room for the queue of a key frame to empty.)
        let fits = if all { aim } else { got * 0.8 };
        let old = self.kbps;
        if fits > old && fits < old * 1.1 && !self.starting && !all {
            // As good as what it is.
            self.less = 0;
        } else if fits > old {
            (self.less, self.settling) = (0, false);
            self.kbps = fits.min(self.max_kbps as f64);
            self.raised = (self.kbps, now_us);
            // Reports from before it say nothing about it.
            self.next_raise_us = now_us + self.rtt_us() + 700_000;
        } else if self.starting && !all {
            // Less than it began with. The next reports are still about what was sent before.
            self.kbps = fits.max(FLOOR_KBPS as f64);
            self.next_cut_us = now_us + self.rtt_us() + 1_500_000;
        } else if !self.used && fits < old * 0.7 {
            // The path got narrower meanwhile. (One train alone may just have been held up.)
            self.less += 1;
            if self.less < 2 {
                self.next_train_us = now_us + 1_000_000;
                return;
            }
            (self.less, self.settling) = (0, false);
            self.kbps = fits.max(FLOOR_KBPS as f64);
        } else {
            self.less = 0;
        }
        if all && self.starting && self.kbps < self.max_kbps as f64 {
            self.next_train_us = now_us;
            return;
        }
        if self.starting && !sure {
            self.first = Some(got);
            self.next_train_us = now_us + PROBE_AGAIN_US;
            return;
        }
        self.full_at = if all { f64::INFINITY } else { got.max(self.kbps) };
        (self.carried, self.again) = (got.max(self.kbps), false);
        self.starting = false;
        self.hold_until_us = self.hold_until_us.max(now_us + self.hold_us);
        let new = self.first.take().is_some() || (self.kbps - old).abs() > old * 0.1;
        self.train_every_us = if new { PROBE_EVERY_US } else { (self.train_every_us * 2).min(PROBE_SELDOM_US) };
        self.next_train_us = now_us + self.train_every_us;
    }

    pub fn on_report(&mut self, r: &Report, now_us: u64) {
        let share = if r.expected > 0 { r.missing.min(r.expected) as f64 / r.expected as f64 } else { 0.0 };
        if r.rtt_min_us > 0 {
            self.rtts.retain(|(t, _)| now_us.saturating_sub(*t) < WINDOW_US);
            self.rtts.push_back((now_us, r.rtt_min_us));
        }
        let base = self.rtt_us();
        let usual = base + self.noise_us as u64;
        // A report of nothing but loss: the pings got lost in the same queue.
        // A round trip that was never short is a queue and not jitter; while that grows, the longest
        // is the latest one. (Behind one frame of the picture a ping waits a few ms, and all of a
        // report's may: they go out every third frame.)
        let queue = match r.rtt_min_us {
            0 => self.queue_us,
            min if min > usual + 8_000 && min > usual + self.queue_us => {
                r.rtt_p95_us.saturating_sub(self.spread_us as u64).max(min) - usual
            }
            min => min.saturating_sub(usual),
        };
        // Next to nothing on its way: whatever makes the round trip longer (Wi-Fi asleep between two
        // packets, somebody else's download), sending less doesn't make it shorter.
        let little = self.kbps * 0.15;
        let still = (r.now_kbps as f64) < little && (r.expected as f64) * 1200.0 * 8.0 / 500.0 < little;
        let last = std::mem::replace(&mut self.queue_us, queue);
        let full = queue > (base / 4).clamp(15_000, 40_000);
        if r.rtt_min_us > 0 && (still || !full) {
            self.reports += 1;
            let k = if still { 0.1 } else { 0.05 };
            // (On the way up to a full link it is rather the first of a queue.)
            if still || !self.starting {
                self.noise_us += (((r.rtt_min_us - base) as f64).min(15_000.0) - self.noise_us) * k;
            }
            // (The first few tell the most.)
            let k = (1.0 / self.reports as f64).max(k);
            self.spread_us += ((r.rtt_p95_us.saturating_sub(r.rtt_min_us) as f64).min(40_000.0) - self.spread_us) * k;
        }
        if still {
            (self.used, self.in_vain, self.much_loss, self.trying) = (false, 0, 0, None);
            return;
        }
        // (Loss that has nothing to do with what is sent doesn't get less with it.)
        let busy = r.sent_kbps as f64 > self.kbps * 0.4;
        let much = busy && r.expected >= 50 && share > (2.0 * self.usual_loss + 0.05).max(0.1);
        self.much_loss = if much { self.much_loss + 1 } else { 0 };
        let filling = queue > (base / 8).clamp(7_500, 20_000);
        if r.expected >= 20 {
            self.lately += (share - self.lately) * 0.4;
        }
        self.loss_cut.take_if(|c| full || now_us - c.at > 12_000_000);
        // (Reports of before are still coming in.)
        if let Some(c) = self.loss_cut.as_mut().filter(|c| now_us - c.at > base + 500_000) {
            c.since = (c.since.0 + r.expected, c.since.1 + r.missing.min(r.expected));
        }
        // What a full link drops isn't to be repaired: that would fill it even more.
        if r.expected >= 20 && !filling && last < 40_000 {
            // Up quickly, down slowly: too much repair costs little, too little a round trip.
            // (All of a sudden a lot: rather a queue that overflowed.)
            let k = if share > self.loss { 0.4 } else { 0.05 } * (r.expected as f64 / 200.0).min(1.0);
            self.loss += (share.min(if much { 0.05 } else { 0.2 }) - self.loss) * k;
        }
        // (During a try the longest round trips count too: they show the queue a report earlier.)
        let late = r.rtt_p95_us.saturating_sub(usual + self.spread_us as u64);
        let grows = late > (base / 4).clamp(15_000, 30_000).max(self.spread_us as u64);
        if (filling || grows || self.much_loss > 0) && self.trying.is_some() {
            // It doesn't carry more. How fast the queue grew says what it does carry; and a bit less
            // than that for a second, for the queue to empty.
            self.failed(now_us);
            let grew = queue.max(late).saturating_sub(last) as f64 / 500_000.0;
            self.full_at = (r.sent_kbps as f64 * (1.0 - share) / (1.0 + grew)).clamp(self.kbps * 0.9, self.kbps * 1.5);
            if self.used {
                self.kbps = self.kbps.min(self.full_at * 0.8);
                self.settling = true;
                self.next_raise_us = now_us + base + 700_000;
            }
            self.carried = self.full_at;
            (self.next_cut_us, self.tried) = (self.next_cut_us.max(now_us + base + 700_000), true);
        }

        // (It began with more than the link carries by far: every moment longer only fills it up.)
        if full || self.much_loss >= 2 || self.much_loss > 0 && self.starting && share > 0.5 {
            // Emptying already: it only takes time. And with little on its way, one report is no proof.
            let emptying = full && last.saturating_sub(queue) > (last / 5).max(5_000);
            // (No try did that, the link got narrower.)
            let narrower = self.tried && share > 0.25;
            if (now_us >= self.next_cut_us || narrower) && !emptying && (busy || last >= queue / 2) {
                if full {
                    self.cut(r, share, last, base, now_us);
                } else if !self.for_nothing(now_us) {
                    self.loss_cut = Some(LossCut { at: now_us, kbps: self.kbps, share: self.lately, since: (0, 0) });
                    self.cut(r, share, last, base, now_us);
                }
            }
            return;
        }
        self.in_vain = 0;
        if r.expected >= 50 {
            self.usual_loss += (share - self.usual_loss) * 0.05;
        }
        // (A report comes every 500 ms, a bit less or more.)
        if self.starting && queue > 5_000 && last > 5_000 {
            // About full. Another big step would overflow the queue before that showed here.
            self.starting = false;
            // (The step before that surely went through.)
            (self.full_at, self.carried) = (self.kbps, self.kbps / 1.17);
            self.hold_until_us = now_us + self.hold_us;
        }
        self.used = r.sent_kbps as f64 > self.kbps * 0.6;
        if filling || self.much_loss > 0 || now_us < self.next_raise_us {
            return;
        }
        let max = self.max_kbps as f64;
        // More got through than it was thought to carry (an encoder does as it likes now and then).
        let proven = r.sent_kbps as f64 * (1.0 - share) * SETTLE;
        if proven > self.kbps * 1.15 && last < 5_000 && self.trying.is_none() {
            self.settling = false;
            self.kbps = proven.min(max);
            self.full_at = self.full_at.max(proven / SETTLE);
            self.next_raise_us = now_us + base + 700_000;
        } else if self.settling {
            // Where it stays.
            self.settling = false;
            self.kbps = (self.full_at * SETTLE).clamp(self.kbps, max);
        } else if !self.used {
            self.trying = None;
        } else if self.starting {
            self.kbps = (self.kbps * 1.17).min(max);
            // What it does shows a round trip later, and in the report after that.
            self.next_raise_us = now_us + base + 700_000;
        } else if self.kbps < max && now_us >= self.hold_until_us {
            match self.trying {
                None if self.repairs => {
                    // Just past what it carried once; further only if it does again.
                    let goal = self.carried * if self.again { 1.08 } else { 1.04 };
                    let most = PADS[self.went_well.min(PADS.len() - 1)];
                    self.trying = Some(((goal / self.kbps - 1.0).clamp(0.06, most), now_us));
                }
                // (The picture itself has to try it.)
                None => self.went_up(self.kbps * 1.08, 1.0, now_us + base + 2_500_000),
                Some((pad, at)) if now_us - at >= base + 1_400_000 => {
                    self.trying = None;
                    // (A picture that needs less than it has proves nothing.)
                    if r.sent_kbps as f64 > self.kbps * 0.8 {
                        self.went_up(self.kbps * (1.0 + pad), PROVEN, now_us + base + 400_000);
                    } else {
                        self.hold_until_us = now_us + self.hold_us;
                    }
                }
                Some(_) => {}
            }
        }
    }

    /// The link carries `kbps`, and the picture gets this `share` of it.
    fn went_up(&mut self, kbps: f64, share: f64, next_us: u64) {
        self.kbps = (kbps * share).min(self.max_kbps as f64);
        self.full_at = self.full_at.max(kbps);
        self.again |= kbps >= self.carried;
        self.carried = self.carried.max(kbps);
        (self.hold_until_us, self.hold_us) = (next_us, HOLD_US);
        self.went_well += 1;
    }

    /// It doesn't, for now.
    fn failed(&mut self, now_us: u64) {
        (self.trying, self.went_well, self.again) = (None, 0, false);
        self.hold_until_us = now_us + self.hold_us;
        self.hold_us = (self.hold_us * 2).min(HOLD_MAX_US);
    }

    /// Whether as much gets lost as before the last cut for that: then the link loses it anyway, and
    /// the bitrate is what it was.
    fn for_nothing(&mut self, now_us: u64) -> bool {
        let same = |c: &mut LossCut| c.since.0 >= 100 && c.since.1 as f64 > c.since.0 as f64 * c.share * 0.6;
        let Some(c) = self.loss_cut.take_if(same) else { return false };
        let share = (c.since.1 as f64 / c.since.0 as f64).min(0.25);
        (self.usual_loss, self.loss) = (self.usual_loss.max(share), self.loss.max(share));
        self.kbps = self.kbps.max(c.kbps * 0.95);
        self.full_at = self.full_at.max(self.kbps / SETTLE);
        (self.in_vain, self.much_loss, self.settling) = (0, 0, false);
        self.next_cut_us = now_us + self.rtt_us() + 700_000;
        self.next_raise_us = self.next_cut_us;
        true
    }

    /// The link is full. `last`: the queue at the report before.
    fn cut(&mut self, r: &Report, share: f64, last: u64, base: u64, now_us: u64) {
        let queue = self.queue_us;
        if self.in_vain == 0 {
            self.before = (self.kbps, r.sent_kbps as f64, queue);
        } else if self.in_vain >= 3 && queue * 5 > self.before.2 * 4 && (r.sent_kbps as f64) < self.before.1 / 2.0 {
            // Half the bitrate changed nothing: the way itself got longer.
            self.rtts = VecDeque::from([(now_us, r.rtt_min_us.max(1))]);
            self.kbps = self.before.0 * 0.9;
            (self.full_at, self.in_vain, self.queue_us, self.settling) = (self.before.0, 0, 0, false);
            return;
        }
        // As much as got through (what the queue grew by hasn't yet), unless the picture didn't need
        // more; and less while a long queue empties.
        let arrived = r.sent_kbps as f64 * (1.0 - share) / (1.0 + queue.saturating_sub(last) as f64 / 1e6);
        // (Many lost: that was all it carries, though pictures were held back meanwhile.)
        let filled = r.sent_kbps as f64 > self.kbps * 0.7 || share > 0.15;
        // (All at once only while nothing is known: later on it may be a moment without a network.)
        let least = match (self.in_vain, share > 0.4) {
            (_, true) if self.starting => 0.1,
            (0, _) => 0.5,
            (_, true) => 0.3,
            _ => 0.6,
        };
        let least = self.kbps * least;
        let fits = if filled { arrived.clamp(least, self.kbps) } else { self.kbps * 0.85 };
        if self.in_vain == 0 {
            self.full_at = fits;
            (self.trying, self.went_well, self.again, self.tried) = (None, 0, false, false);
            if self.starting {
                self.carried = fits;
                self.unsure = true;
                self.anew = share > 0.4;
                self.next_train_us = now_us + base + 700_000;
            }
            // (With many lost that is only a rough guess, and rather too little.)
            (self.hold_until_us, self.hold_us) = (now_us + if share > 0.15 { HOLD_US / 2 } else { HOLD_US }, HOLD_US);
        }
        // (The queue didn't get shorter: it was still too much.)
        self.full_at = self.full_at.min(fits);
        self.in_vain += 1;
        (self.starting, self.settling) = (false, true);
        let empty = if queue > 80_000 { 0.72 } else { 0.88 };
        self.kbps = (fits * empty).max(FLOOR_KBPS as f64);
        let (raised, at) = self.raised;
        if now_us.saturating_sub(at) < 2 * base + 3_000_000 && self.kbps < raised * 0.65 {
            (self.next_train_us, self.raised) = (now_us + PROBE_FOOLED_US, (0.0, 0));
        }
        // (What was lost before the first cut is still sent again.)
        self.next_cut_us = now_us + base + if self.in_vain == 1 && !self.anew { 1_100_000 } else { 700_000 };
        self.next_raise_us = now_us + base + 1_200_000;
    }
}

/// Whether the viewer is far away. Always when it comes over the internet: however short the round trip
/// is there, the link isn't one's own. Otherwise (a VPN) by the least round trip of each report: far when
/// all of the first 3 s were long, close again with the first short one (then only the link was full).
#[derive(Debug)]
pub struct Distance {
    least_us: u64,
    reports: u32,
}

impl Distance {
    /// `rtt_us`: what is known already, 0 = nothing.
    pub fn new(rtt_us: u64) -> Distance {
        Distance { least_us: if rtt_us == 0 { u64::MAX } else { rtt_us }, reports: 0 }
    }

    /// Some: it just became clear. The round trip, 0 = close.
    pub fn on_report(&mut self, rtt_min_us: u64, far: bool, outside: bool) -> Option<u64> {
        if rtt_min_us == 0 {
            return None;
        }
        self.least_us = self.least_us.min(rtt_min_us);
        self.reports += 1;
        if outside {
            return (!far).then_some(rtt_min_us);
        }
        if far {
            return (rtt_min_us < FAR_RTT_US / 2).then_some(0);
        }
        (self.reports >= 6 && self.least_us > FAR_RTT_US).then_some(self.least_us)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A link of `mbit` with `rtt_ms`, that loses `loss`, and a queue of 150 ms before it. The
    /// bitrate in each half second, and the longest the queue was after the first 10 s.
    fn over(link: &mut dyn FnMut(f64) -> (f64, f64, f64), secs: u32, max: u32) -> (Vec<f64>, f64) {
        let mut far = FarLink::new(max, (link(0.0).1 * 1000.0) as u64, 0);
        let (mut queue, mut worst) = (0.0f64, 0.0f64);
        let mut rates = Vec::new();
        // The reports lag behind by one.
        let mut late = Report::default();
        for i in 0..secs * 2 {
            let t = i as f64 / 2.0;
            let (mbit, rtt, loss) = link(t);
            let sent = far.kbps() as f64 * (1.0 + far.pad());
            let before = queue;
            queue += (sent / 1000.0 / mbit - 1.0) * 500.0;
            let dropped = (queue - 150.0).max(0.0) / 500.0;
            let least = queue.clamp(0.0, 150.0);
            queue = least;
            if t > 10.0 {
                worst = worst.max(queue);
            }
            let expected = (sent * 500.0 / 8.0 / 1376.0) as u32;
            let r = Report {
                rtt_min_us: ((rtt + least.min(before)) * 1000.0) as u64,
                rtt_p95_us: ((rtt + least.max(before) + 3.0) * 1000.0) as u64,
                expected,
                missing: (expected as f64 * (loss + dropped)) as u32,
                sent_kbps: sent as u32,
                now_kbps: sent as u32,
            };
            far.on_report(&std::mem::replace(&mut late, r), (i as u64 + 1) * 500_000);
            rates.push(far.kbps() as f64 / 1000.0);
        }
        (rates, worst)
    }

    fn average(v: &[f64]) -> f64 {
        v.iter().sum::<f64>() / v.len() as f64
    }

    #[test]
    fn it_finds_what_the_link_carries() {
        for (mbit, rtt, loss) in [(30.0, 50.0, 0.01), (10.0, 50.0, 0.01), (30.0, 60.0, 0.05), (20.0, 200.0, 0.02), (4.0, 120.0, 0.0)] {
            let (rates, worst) = over(&mut |_| (mbit, rtt, loss), 60, 50_000);
            let late = average(&rates[40..]);
            assert!(late > mbit * 0.75 && late < mbit * 1.02, "{mbit} Mbit/s, {rtt} ms, {loss}: {late} {rates:?}");
            assert!(worst < 140.0, "{mbit} Mbit/s, {rtt} ms: a queue of {worst} ms");
        }
        // More than was asked for: all of that, soon.
        let (rates, _) = over(&mut |_| (200.0, 40.0, 0.02), 20, 40_000);
        assert!(rates[24..].iter().all(|r| *r == 40.0), "{rates:?}");
    }

    #[test]
    fn a_very_bad_link_is_no_dead_one() {
        // Far less than it begins with: found within three seconds, and kept to.
        let (rates, worst) = over(&mut |_| (1.5, 80.0, 0.03), 60, 50_000);
        assert!(rates[6..].iter().all(|r| *r < 1.9) && worst < 140.0, "{worst} {rates:?}");
        assert!(average(&rates[40..]) > 0.9, "{rates:?}");
        // One packet in eight gets lost, whatever is sent: no reason to send less and less.
        let (rates, _) = over(&mut |_| (12.0, 80.0, 0.12), 60, 50_000);
        assert!(average(&rates[20..]) > 7.0, "{rates:?}");
    }

    #[test]
    fn it_follows_a_link_that_changes() {
        // 30 Mbit/s, 8 for a while, 30 again.
        let (rates, _) = over(&mut |t| (if (30.0..60.0).contains(&t) { 8.0 } else { 30.0 }, 50.0, 0.01), 120, 50_000);
        assert!(average(&rates[80..118]) < 8.5, "{rates:?}");
        assert!(average(&rates[200..]) > 20.0, "{rates:?}");
        // A detour of 80 ms: no queue, though it looks like one.
        let (rates, _) = over(&mut |t| (30.0, if t < 30.0 { 50.0 } else { 130.0 }, 0.0), 80, 25_000);
        assert!(average(&rates[120..]) > 18.0, "{rates:?}");
    }

    #[test]
    fn a_still_screen_proves_nothing() {
        let mut far = FarLink::new(50_000, 50_000, 0);
        for i in 1..40 {
            // Now and then the pings take longer, as on Wi-Fi.
            let late = if i % 3 == 0 { 20_000 } else { 0 };
            let r = Report { rtt_min_us: 50_000 + late, rtt_p95_us: 55_000 + 2 * late, expected: 10, sent_kbps: 300, now_kbps: 300, ..Default::default() };
            far.on_report(&r, i * 500_000);
        }
        assert_eq!(far.kbps(), START_KBPS);
    }

    #[test]
    fn a_ping_behind_a_frame_is_no_queue() {
        let mut far = FarLink::new(50_000, 50_000, 0);
        for i in 1..80u64 {
            let late = if i % 4 == 0 { 6_000 } else { 0 };
            let kbps = far.kbps();
            let r = Report { rtt_min_us: 50_000 + late, rtt_p95_us: 70_000, expected: 500, missing: 5, sent_kbps: kbps, now_kbps: kbps };
            far.on_report(&r, i * 500_000);
        }
        assert_eq!(far.kbps(), 50_000);
        // The picture stops while a queue empties: not all of the bitrate is gone with it.
        let r = Report { rtt_min_us: 90_000, rtt_p95_us: 110_000, expected: 500, missing: 5, sent_kbps: 26_000, now_kbps: 100 };
        far.on_report(&r, 40_000_000);
        assert!(far.kbps() > 30_000, "{}", far.kbps());
    }

    /// A train as `probe` asked for, over a link of `mbit`.
    fn train((id, kbps): (u32, u32), mbit: f64) -> Train {
        let count = 60;
        let bytes = (count - 1) * 1200;
        Train { id, got: count, count, bytes, span_us: (bytes as f64 * 8.0 / mbit.min(kbps as f64 / 1000.0)) as u32 }
    }

    #[test]
    fn trains_of_packets_find_it_without_a_picture() {
        // Two round trips to all that was asked for.
        let mut far = FarLink::new(40_000, 50_000, 0);
        for i in 0..2 {
            let kbps = far.probe(i * 60_000).expect("a train");
            assert_eq!(far.probe(i * 60_000 + 1), None, "one at a time");
            far.on_train(&train(kbps, 200.0), i * 60_000 + 50_000);
        }
        assert_eq!((far.kbps(), far.probe(200_000)), (40_000, None));

        // A narrow link: what it carries, less some.
        let mut far = FarLink::new(40_000, 50_000, 0);
        let kbps = far.probe(0).unwrap();
        far.on_train(&train(kbps, 15.0), 50_000);
        assert!((11_000..14_000).contains(&far.kbps()), "{}", far.kbps());
        // One more to be sure, also when that one is held up.
        assert_eq!(far.probe(100_000), None);
        let kbps = far.probe(50_000 + PROBE_AGAIN_US).unwrap();
        far.on_train(&train(kbps, 4.0), 400_000);
        assert!((11_000..14_000).contains(&far.kbps()), "{}", far.kbps());
        assert_eq!(far.probe(400_000 + PROBE_AGAIN_US), None);
        // It got wider: found while the screen is still.
        let at = 400_000 + PROBE_EVERY_US;
        let kbps = far.probe(at).unwrap();
        far.on_train(&train(kbps, 100.0), at + 50_000);
        assert!(far.kbps() > 20_000, "{}", far.kbps());
        // Narrow again: not at the first train that says so.
        let was = far.kbps();
        let at = at + 50_000 + PROBE_EVERY_US;
        let kbps = far.probe(at).unwrap();
        far.on_train(&train(kbps, 5.0), at + 50_000);
        assert_eq!(far.kbps(), was);
        let kbps = far.probe(at + 1_100_000).unwrap();
        far.on_train(&train(kbps, 5.0), at + 1_150_000);
        assert!(far.kbps() < 5_000, "{}", far.kbps());
        // Only the first train was held up.
        let mut far = FarLink::new(40_000, 50_000, 0);
        let kbps = far.probe(0).unwrap();
        far.on_train(&train(kbps, 10.0), 50_000);
        let kbps = far.probe(50_000 + PROBE_AGAIN_US).unwrap();
        far.on_train(&train(kbps, 200.0), 400_000);
        assert!(far.kbps() > 20_000, "{}", far.kbps());
        // Too much of it lost: says nothing.
        let mut far = FarLink::new(40_000, 50_000, 0);
        let kbps = far.probe(0).unwrap();
        far.on_train(&Train { got: 30, ..train(kbps, 200.0) }, 50_000);
        assert_eq!(far.kbps(), START_KBPS);
        // Asked again soon, but not for ever.
        let again = (1..20).filter(|i| {
            let at = i * 400_000;
            far.probe(at).inspect(|p| far.on_train(&Train { got: 1, span_us: 0, ..train(*p, 200.0) }, at + 50_000)).is_some()
        });
        assert_eq!(again.collect::<Vec<_>>(), [1, 2, 3, 16]);
    }

    #[test]
    fn a_link_that_lets_bursts_through_is_not_believed_again() {
        let mut far = FarLink::new(40_000, 50_000, 0);
        let kbps = far.probe(0).unwrap();
        far.on_train(&train(kbps, 200.0), 50_000);
        let raised = far.kbps();
        // The picture then fills it.
        for i in 1..=6u64 {
            let queue = i * 40_000;
            let r = Report { rtt_min_us: 50_000 + queue, rtt_p95_us: 60_000 + queue, expected: 700, missing: 0, sent_kbps: raised, now_kbps: raised };
            far.on_report(&r, i * 500_000);
        }
        assert!(far.kbps() < raised);
        let still = Report { rtt_min_us: 50_000, rtt_p95_us: 52_000, ..Default::default() };
        for i in 7..100 {
            far.on_report(&still, i * 500_000);
            assert_eq!(far.probe(i * 500_000), None, "{i}");
        }
    }

    #[test]
    fn far_or_only_full() {
        // A full LAN: the first round trip was short.
        let mut d = Distance::new(3_000);
        assert!([40_000, 60_000, 60_000, 60_000, 60_000, 60_000, 60_000].iter().all(|r| d.on_report(*r, false, false).is_none()));
        let mut d = Distance::new(0);
        let far: Vec<_> = [40_000, 38_000, 0, 41_000, 60_000, 45_000, 40_000].iter().map(|r| d.on_report(*r, false, false)).collect();
        assert_eq!(far[..6], [None; 6]);
        assert_eq!(far[6], Some(38_000));
        assert_eq!((d.on_report(20_000, true, false), d.on_report(3_000, true, false)), (None, Some(0)));
        // Over the internet: far at once, and however short the round trip; until it is the LAN after all.
        let mut d = Distance::new(4_000);
        assert_eq!((d.on_report(0, false, true), d.on_report(4_000, false, true)), (None, Some(4_000)));
        assert_eq!((d.on_report(3_000, true, true), d.on_report(3_000, true, false)), (None, Some(0)));
    }
}
