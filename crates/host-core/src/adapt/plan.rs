//! How many pictures a second a far link is worth: fewer that are sharp and arrive evenly rather
//! than as many as the screen shows with next to nothing in each, or smaller ones. Whole pictures
//! only; region updates hardly take anything (`stream::RegionRates`).
//!
//! Measured with the Mac's encoder on a page of text with a video in it (2.2 MP): at 6 Mbit/s 60
//! pictures a second come out as sharp as 120 do at 10, and below 30 it doesn't get sharper any
//! more, only jerkier.

/// The least it goes down to, unless even less was asked for. From there on the picture gets smaller.
pub const LEAST_FPS: u32 = 30;
/// Up only with this much to spare, for this long (500 ms each): every change shows.
const SPARE: f64 = 1.15;
const UP_AFTER: u32 = 12;
/// The first trains of packets take that long to tell what the link carries.
const LOOK_FIRST: u32 = 3;

/// What `fps` pictures a second of this size take to be sharp while much of them moves (kbit/s).
pub fn need_kbps(fps: u32, (w, h): (u32, u32), hevc: bool) -> u32 {
    const HD: f64 = 1920.0 * 1080.0;
    // Two pictures close in time have more in common, but there are more of them; and the bigger the
    // picture, the less there is to each pixel.
    let bits = 0.02 + 0.01 * fps as f64 / 60.0;
    let pixels = HD * (w as f64 * h as f64 / HD).powf(0.75);
    (bits * pixels * fps as f64 / 1000.0 * if hevc { 1.0 } else { 1.4 }) as u32
}

#[derive(Debug)]
pub struct FramePlan {
    size: (u32, u32),
    hevc: bool,
    /// The rates to choose from, up to what was asked for.
    rates: Vec<u32>,
    at: usize,
    ticks: u32,
    short: u32,
    ample: u32,
}

impl FramePlan {
    /// `rates`: ascending.
    pub fn new(size: (u32, u32), hevc: bool, rates: &[u32]) -> FramePlan {
        let least = LEAST_FPS.min(*rates.last().unwrap_or(&LEAST_FPS));
        let rates: Vec<u32> = rates.iter().copied().filter(|r| *r >= least).collect();
        FramePlan { size, hevc, at: rates.len() - 1, rates, ticks: 0, short: 0, ample: 0 }
    }

    pub fn fps(&self) -> u32 {
        self.rates[self.at]
    }

    /// What the lowest rate takes with the picture this much smaller: with less than that only an even
    /// smaller one helps.
    pub fn least_kbps(&self, scale: f64) -> u32 {
        let side = |n: u32| (n as f64 * scale) as u32;
        need_kbps(self.rates[0], (side(self.size.0), side(self.size.1)), self.hevc)
    }

    /// Every 500 ms: the bitrate for the picture. Whether the rate changed.
    pub fn tick(&mut self, kbps: u32) -> bool {
        let fits = |fps: u32, spare: f64| need_kbps(fps, self.size, self.hevc) as f64 * spare <= kbps as f64;
        let best = |spare: f64| self.rates.iter().rposition(|r| fits(*r, spare)).unwrap_or(0);
        self.ticks += 1;
        // (A bit less than it should have is no reason yet.)
        let short = self.at > 0 && !fits(self.fps(), 0.92);
        self.short = if short { self.short + 1 } else { 0 };
        self.ample = if best(SPARE) > self.at { self.ample + 1 } else { 0 };
        let was = self.at;
        if self.ticks < LOOK_FIRST {
            return false;
        }
        if self.short >= 2 || short && !fits(self.fps(), 0.6) {
            self.at = best(1.0);
        } else if self.ample >= UP_AFTER {
            self.at = best(SPARE);
        }
        if self.at != was {
            (self.short, self.ample) = (0, 0);
        }
        self.at != was
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HD: (u32, u32) = (1920, 1080);
    const RATES: [u32; 9] = [30, 40, 48, 60, 72, 90, 100, 120, 144];

    fn after(p: &mut FramePlan, kbps: u32, ticks: u32) -> u32 {
        (0..ticks).for_each(|_| {
            p.tick(kbps);
        });
        p.fps()
    }

    #[test]
    fn as_many_pictures_as_the_bitrate_makes_sharp() {
        let fps = |size, kbps| after(&mut FramePlan::new(size, true, &RATES), kbps, 10);
        assert_eq!([1_000, 2_300, 4_000, 7_000, 20_000].map(|k| fps(HD, k)), [30, 40, 60, 90, 144]);
        // 4K takes more, but not four times that.
        assert_eq!([4_000, 11_000, 40_000].map(|k| fps((3840, 2160), k)), [30, 60, 144]);
        // A smaller picture gets by with less.
        let p = FramePlan::new(HD, true, &RATES);
        assert!(p.least_kbps(0.5) < p.least_kbps(0.75) && p.least_kbps(0.75) < p.least_kbps(1.0) * 7 / 10);
        // H.264 as well.
        assert!(need_kbps(60, HD, false) > need_kbps(60, HD, true));
        // Never more, or less, than was asked for.
        assert_eq!(after(&mut FramePlan::new(HD, true, &[30, 40, 48, 60]), 50_000, 30), 60);
        assert_eq!(after(&mut FramePlan::new(HD, true, &[15]), 500, 30), 15);
    }

    #[test]
    fn down_at_once_and_up_only_when_it_lasts() {
        let mut p = FramePlan::new(HD, true, &RATES);
        assert_eq!(after(&mut p, 20_000, 20), 144);
        assert_eq!(after(&mut p, 4_000, 2), 60);
        // A little more or less changes nothing.
        for kbps in [3_600, 4_400, 3_500, 5_000, 4_000] {
            assert_eq!(after(&mut p, kbps, 4), 60, "{kbps}");
        }
        assert_eq!(after(&mut p, 12_000, UP_AFTER - 1), 60);
        assert_eq!(after(&mut p, 12_000, 1), 120);
    }
}
