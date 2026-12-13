//! QUIC-style Datagram Packetization Layer Path MTU Discovery (DPLPMTUD, RFC 8899 / RFC 9000 §14.3).
//!
//! Probes the forward video path (Host -> Client) using padded `U_MTU_PROBE` datagrams sent with
//! IPv4 Don't Fragment (`DF=1`) and confirmed by tiny 14-byte `U_MTU_ACK` replies.
//!
//! Design properties:
//! - Starts at `BASE_UDP_PAYLOAD` (1400 B -> 1376 B video payload), 100% compatible with legacy peers
//!   that silently ignore `U_MTU_PROBE`.
//! - Ascends a real-world LAN/Wi-Fi/Jumbo ladder (`1472`, `2272`, `4044`, `8972`, `16356` UDP bytes),
//!   then binary-refines `(low, high)` down to `MIN_BINARY_STEP` (128 B).
//! - Local OS `EMSGSIZE` / `WSAEMSGSIZE` fails a candidate immediately with 0 retries and 0 wire
//!   traffic, so standard 1500 MTU NICs converge to 1472 B (1448 B video payload) in 1 RTT.
//! - Mid-session MTU shrink is detected both immediately (`EMSGSIZE` on send) and passively
//!   (consecutive full-body NACKs on oversized frames or periodic validation probe timeout),
//!   falling back cleanly to `BASE_UDP_PAYLOAD`.

use crate::proto::{BASE_UDP_PAYLOAD, MAX_PAYLOAD, PMTUD_MAX_UDP_PAYLOAD, VIDEO_HEADER};
use std::collections::VecDeque;
use std::io;
use std::net::UdpSocket;
use std::time::{Duration, Instant};

/// Candidate UDP payload sizes (IPv4 packet = udp_len + 28, video payload = udp_len - 24):
/// - 1472: 1500 IPv4 MTU (standard Ethernet & Wi-Fi -> 1448 B video payload)
/// - 2272: 2300 IPv4 MTU (802.11 / tunnel bridges -> 2248 B video payload)
/// - 4044: 4072 IPv4 MTU (4088 L2 NIC jumbo mode -> 4020 B video payload)
/// - 8972: 9000 IPv4 MTU (Gigabit/2.5G/10G Jumbo Frame -> 8948 B video payload)
/// - 16356: 16384 IPv4 MTU (Thunderbolt/USB4/loopback -> 16332 B video payload)
const PROBE_LADDER: &[usize] = &[1472, 2272, 4044, 8972, PMTUD_MAX_UDP_PAYLOAD];

/// Fallback candidate if `1472` fails locally with `EMSGSIZE` (e.g. 1492 PPPoE MTU).
const PPPOE_UDP_PAYLOAD: usize = 1464;

/// Stop binary search once `(high - low) < MIN_BINARY_STEP`.
const MIN_BINARY_STEP: usize = 128;

/// Retries for the very first probe (`1472`) before concluding legacy peer or MTU < 1500.
const FIRST_PROBE_MAX_TRIES: u8 = 3;
/// Retries per candidate during active upward / binary search once peer PMTUD support is confirmed.
const SEARCH_PROBE_MAX_TRIES: u8 = 2;
/// Consecutive validation probe failures before falling back to `BASE_UDP_PAYLOAD`.
const VALIDATE_MAX_TRIES: u8 = 3;

/// Periodic path validation interval when operating above `BASE_UDP_PAYLOAD` (RFC 8899 §5.3).
const VALIDATE_INTERVAL: Duration = Duration::from_secs(30);
/// Periodic raise attempt interval when converged below `PMTUD_MAX_UDP_PAYLOAD`.
const RAISE_INTERVAL: Duration = Duration::from_secs(60);
/// Cooldown after a blackhole fallback before probing upward again.
const BLACKHOLE_COOLDOWN: Duration = Duration::from_secs(15);
/// Time window for counting consecutive oversized-frame full-body NACKs.
const BLACKHOLE_WINDOW: Duration = Duration::from_secs(2);
/// Distinct oversized frames with full-body loss within `BLACKHOLE_WINDOW` to declare blackhole.
const BLACKHOLE_FRAME_THRESHOLD: usize = 3;

/// Enables or disables IPv4 Don't Fragment (`DF`) on `sock`.
pub fn set_dont_fragment(sock: &UdpSocket, enable: bool) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawSocket;
        use windows::Win32::Networking::WinSock::{
            setsockopt, WSAGetLastError, IPPROTO_IP, IP_DONTFRAGMENT, SOCKET,
        };
        let raw = SOCKET(sock.as_raw_socket() as usize);
        let val: u32 = if enable { 1 } else { 0 };
        let rc = unsafe { setsockopt(raw, IPPROTO_IP.0, IP_DONTFRAGMENT, Some(&val.to_ne_bytes())) };
        if rc == 0 {
            Ok(())
        } else {
            let err = unsafe { WSAGetLastError() };
            Err(io::Error::from_raw_os_error(err.0))
        }
    }
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    {
        use std::os::unix::io::AsRawFd;
        let fd = sock.as_raw_fd();
        let val: libc::c_int = if enable { 1 } else { 0 };
        let rc = unsafe {
            libc::setsockopt(
                fd,
                libc::IPPROTO_IP,
                libc::IP_DONTFRAG,
                &val as *const libc::c_int as *const libc::c_void,
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::unix::io::AsRawFd;
        let fd = sock.as_raw_fd();
        let val: libc::c_int = if enable {
            libc::IP_PMTUDISC_DO
        } else {
            libc::IP_PMTUDISC_DONT
        };
        let rc = unsafe {
            libc::setsockopt(
                fd,
                libc::IPPROTO_IP,
                libc::IP_MTU_DISCOVER,
                &val as *const libc::c_int as *const libc::c_void,
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(not(any(
        windows,
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "linux",
        target_os = "android"
    )))]
    {
        let _ = (sock, enable);
        Ok(())
    }
}

/// Returns `true` when `err` is OS-level `EMSGSIZE` / `WSAEMSGSIZE` (packet exceeds local/path MTU with DF=1).
pub fn is_msg_too_long(err: &io::Error) -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::Networking::WinSock::WSAEMSGSIZE;
        err.raw_os_error() == Some(WSAEMSGSIZE.0)
    }
    #[cfg(unix)]
    {
        err.raw_os_error() == Some(libc::EMSGSIZE)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = err;
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmtudState {
    /// Idle (not started yet, or cooling down after a blackhole).
    Base,
    /// Actively probing upward along the ladder / binary search.
    Searching,
    /// Converged on `active_udp_payload`.
    SearchComplete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeCmd {
    pub probe_id: u32,
    pub udp_len: usize,
}

#[derive(Clone, Copy, Debug)]
struct InFlight {
    probe_id: u32,
    udp_len: usize,
    sent_at: Instant,
    tries: u8,
    max_tries: u8,
    is_validation: bool,
}

/// Host-side DPLPMTUD controller (owned by the UDP send thread).
pub struct Pmtud {
    state: PmtudState,
    started: bool,
    /// Whether the peer has ever returned a valid `U_MTU_ACK` in this session.
    peer_confirmed: bool,
    /// Current confirmed UDP payload size (always `>= BASE_UDP_PAYLOAD` and `<= PMTUD_MAX_UDP_PAYLOAD`).
    active: usize,
    /// Next index into `PROBE_LADDER` while stepping upward.
    ladder_idx: usize,
    /// Lower bound (confirmed working) during binary search.
    search_low: usize,
    /// Upper bound (known failed) during binary search; `None` while still ascending the ladder.
    search_high: Option<usize>,
    /// Next candidate UDP payload queued to send immediately.
    next_candidate: Option<usize>,
    /// Currently outstanding probe awaiting `U_MTU_ACK` or timeout.
    inflight: Option<InFlight>,
    /// Monotonic probe sequence id.
    next_probe_id: u32,
    /// When to next validate the enlarged MTU (if `active > BASE_UDP_PAYLOAD`).
    validate_at: Option<Instant>,
    /// When to next attempt raising MTU (or resuming after blackhole cooldown).
    raise_at: Option<Instant>,
    /// Smoothed RTT hint in microseconds (0 = unknown).
    rtt_us: u64,
    /// Recent distinct oversized frames that suffered full-body NACKs: `(frame_id, when)`.
    blackhole_frames: VecDeque<(u32, Instant)>,
}

impl Default for Pmtud {
    fn default() -> Self {
        Self::new()
    }
}

impl Pmtud {
    pub fn new() -> Self {
        Self {
            state: PmtudState::Base,
            started: false,
            peer_confirmed: false,
            active: BASE_UDP_PAYLOAD,
            ladder_idx: 0,
            search_low: BASE_UDP_PAYLOAD,
            search_high: None,
            next_candidate: None,
            inflight: None,
            next_probe_id: 1,
            validate_at: None,
            raise_at: None,
            rtt_us: 0,
            blackhole_frames: VecDeque::with_capacity(8),
        }
    }

    /// Resets all state for a new session.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Begins probing once the viewer's UDP endpoint is known (`U_HELLO`).
    pub fn start(&mut self, now: Instant) {
        if self.started {
            return;
        }
        self.started = true;
        self.begin_search(now);
    }

    pub fn state(&self) -> PmtudState {
        self.state
    }

    /// Current active UDP datagram payload size (includes the 24-byte video header).
    pub fn active_udp_payload(&self) -> usize {
        self.active
    }

    /// Current active video fragment payload size (`active_udp_payload() - VIDEO_HEADER`).
    pub fn active_video_payload(&self) -> usize {
        self.active - VIDEO_HEADER
    }

    /// True when operating above the baseline 1400 B UDP payload (requires DF=1 on data packets).
    pub fn is_enlarged(&self) -> bool {
        self.active > BASE_UDP_PAYLOAD
    }

    /// Updates RTT hint (microseconds) for adaptive probe timeout.
    pub fn set_rtt_us(&mut self, rtt_us: u64) {
        if rtt_us > 0 {
            self.rtt_us = rtt_us;
        }
    }

    fn probe_timeout(&self, first_probe: bool) -> Duration {
        let base_us = if self.rtt_us > 0 {
            self.rtt_us.saturating_mul(3)
        } else if first_probe {
            80_000
        } else {
            50_000
        };
        let min_us = if first_probe { 80_000 } else { 25_000 };
        let max_us = if first_probe { 250_000 } else { 200_000 };
        Duration::from_micros(base_us.clamp(min_us, max_us))
    }

    fn begin_search(&mut self, _now: Instant) {
        self.state = PmtudState::Searching;
        self.inflight = None;
        self.validate_at = None;
        self.raise_at = None;
        self.search_low = self.active;
        self.search_high = None;
        self.ladder_idx = PROBE_LADDER
            .iter()
            .position(|&s| s > self.active)
            .unwrap_or(PROBE_LADDER.len());
        if self.ladder_idx < PROBE_LADDER.len() {
            self.next_candidate = Some(PROBE_LADDER[self.ladder_idx]);
        } else {
            self.finish_search(_now);
        }
    }

    fn finish_search(&mut self, now: Instant) {
        self.state = PmtudState::SearchComplete;
        self.inflight = None;
        self.next_candidate = None;
        self.validate_at = if self.active > BASE_UDP_PAYLOAD {
            Some(now + VALIDATE_INTERVAL)
        } else {
            None
        };
        self.raise_at = if self.active < PMTUD_MAX_UDP_PAYLOAD {
            Some(now + RAISE_INTERVAL)
        } else {
            None
        };
    }

    fn compute_next_binary(&self) -> Option<usize> {
        let high = self.search_high?;
        if high <= self.search_low || high - self.search_low < MIN_BINARY_STEP {
            return None;
        }
        // Align down to 4 bytes so video payload stays 4-byte aligned.
        let mid = ((self.search_low + high) / 2) & !3;
        if mid > self.search_low && mid < high {
            Some(mid)
        } else {
            None
        }
    }

    fn advance_after_failure(&mut self, failed_len: usize, local_emsgsize: bool, now: Instant) {
        self.inflight = None;

        // Special case: very first probe (`1472`) before peer PMTUD support is confirmed.
        if !self.peer_confirmed {
            if local_emsgsize && failed_len > PPPOE_UDP_PAYLOAD {
                // Local interface itself rejected 1472 (e.g. 1492 PPPoE): try 1464 once.
                self.search_high = Some(failed_len);
                self.next_candidate = Some(PPPOE_UDP_PAYLOAD);
                return;
            }
            // Either legacy viewer (doesn't answer U_MTU_PROBE) or path < 1492: stay at BASE.
            self.finish_search(now);
            return;
        }

        // Peer supports PMTUD: record upper bound and refine with binary search.
        self.search_high = Some(match self.search_high {
            Some(h) => h.min(failed_len),
            None => failed_len,
        });
        if let Some(next) = self.compute_next_binary() {
            self.next_candidate = Some(next);
        } else {
            self.finish_search(now);
        }
    }

    /// Returns the next probe to send right now, if any.
    ///
    /// Callers should loop while this returns `Some(cmd)` *when* `send_probe` hits local
    /// `EMSGSIZE` (after calling `on_probe_emsgsize`), so local NIC limits resolve in 0 RTTs.
    pub fn poll_probe(&mut self, now: Instant) -> Option<ProbeCmd> {
        if !self.started {
            return None;
        }

        // 1. Check timeout on an in-flight probe.
        if let Some(inf) = self.inflight {
            let timeout = self.probe_timeout(!self.peer_confirmed && !inf.is_validation);
            if now.saturating_duration_since(inf.sent_at) < timeout {
                return None;
            }
            if inf.tries < inf.max_tries {
                let id = self.alloc_probe_id();
                self.inflight = Some(InFlight {
                    probe_id: id,
                    udp_len: inf.udp_len,
                    sent_at: now,
                    tries: inf.tries + 1,
                    max_tries: inf.max_tries,
                    is_validation: inf.is_validation,
                });
                return Some(ProbeCmd {
                    probe_id: id,
                    udp_len: inf.udp_len,
                });
            }
            // Exhausted retries.
            if inf.is_validation {
                // Periodic validation failed: path MTU likely shrank silently.
                self.enter_blackhole(now);
                return None;
            }
            self.advance_after_failure(inf.udp_len, false, now);
        }

        // 2. Check cooldown / periodic validation / periodic raise timers.
        match self.state {
            PmtudState::Base => {
                if self.raise_at.is_some_and(|t| now >= t) {
                    self.begin_search(now);
                } else {
                    return None;
                }
            }
            PmtudState::SearchComplete => {
                if self.validate_at.is_some_and(|t| now >= t) && self.active > BASE_UDP_PAYLOAD {
                    let id = self.alloc_probe_id();
                    self.inflight = Some(InFlight {
                        probe_id: id,
                        udp_len: self.active,
                        sent_at: now,
                        tries: 1,
                        max_tries: VALIDATE_MAX_TRIES,
                        is_validation: true,
                    });
                    return Some(ProbeCmd {
                        probe_id: id,
                        udp_len: self.active,
                    });
                }
                if self.raise_at.is_some_and(|t| now >= t) && self.active < PMTUD_MAX_UDP_PAYLOAD {
                    self.begin_search(now);
                } else {
                    return None;
                }
            }
            PmtudState::Searching => {}
        }

        // 3. Emit queued search candidate.
        if let Some(udp_len) = self.next_candidate.take() {
            let id = self.alloc_probe_id();
            let max_tries = if self.peer_confirmed {
                SEARCH_PROBE_MAX_TRIES
            } else {
                FIRST_PROBE_MAX_TRIES
            };
            self.inflight = Some(InFlight {
                probe_id: id,
                udp_len,
                sent_at: now,
                tries: 1,
                max_tries,
                is_validation: false,
            });
            return Some(ProbeCmd {
                probe_id: id,
                udp_len,
            });
        }

        None
    }

    /// Called when sending a `U_MTU_PROBE` fails immediately with local `EMSGSIZE` / `WSAEMSGSIZE`.
    pub fn on_probe_emsgsize(&mut self, probe_id: u32, now: Instant) {
        let Some(inf) = self.inflight else { return };
        if inf.probe_id != probe_id {
            return;
        }
        if inf.is_validation {
            self.enter_blackhole(now);
        } else {
            self.advance_after_failure(inf.udp_len, true, now);
        }
    }

    /// Called when `U_MTU_ACK(probe_id, udp_len)` arrives from the viewer.
    /// Returns `Some(new_active_udp_len)` if the active UDP payload increased.
    pub fn on_ack(&mut self, probe_id: u32, udp_len: usize, now: Instant) -> Option<usize> {
        let inf = self.inflight?;
        if inf.probe_id != probe_id || inf.udp_len != udp_len {
            return None;
        }
        self.inflight = None;
        self.peer_confirmed = true;
        self.blackhole_frames.clear();

        if inf.is_validation {
            self.validate_at = Some(now + VALIDATE_INTERVAL);
            return None;
        }

        let prev = self.active;
        if udp_len > self.active && udp_len <= PMTUD_MAX_UDP_PAYLOAD {
            self.active = udp_len;
        }
        self.search_low = self.search_low.max(udp_len);

        // Decide next search step: keep ascending ladder until we hit a ceiling, then binary search.
        if self.search_high.is_none() {
            self.ladder_idx = PROBE_LADDER
                .iter()
                .position(|&s| s > self.search_low)
                .unwrap_or(PROBE_LADDER.len());
            if self.ladder_idx < PROBE_LADDER.len() {
                self.next_candidate = Some(PROBE_LADDER[self.ladder_idx]);
            } else {
                self.finish_search(now);
            }
        } else if let Some(next) = self.compute_next_binary() {
            self.next_candidate = Some(next);
        } else {
            self.finish_search(now);
        }

        (self.active > prev).then_some(self.active)
    }

    /// Called when sending a normal video datagram (with `DF=1`) hits `EMSGSIZE`.
    /// Returns `Some(old_active)` if we fell back from an enlarged MTU to `BASE_UDP_PAYLOAD`.
    pub fn on_send_emsgsize(&mut self, failed_udp_len: usize, now: Instant) -> Option<usize> {
        if failed_udp_len > BASE_UDP_PAYLOAD && self.active > BASE_UDP_PAYLOAD {
            return Some(self.enter_blackhole(now));
        }
        None
    }

    /// Passive blackhole detector fed by incoming `U_NACK`s on oversized frames.
    /// `full_body_loss`: true when the NACK asks for the whole frame (`idx.is_empty()`) or all
    /// full-size fragments (`idx.len() >= count - 1` with `count >= 2`).
    /// Returns `Some(old_active)` if blackhole fallback triggered.
    pub fn on_oversized_nack(
        &mut self,
        frame_id: u32,
        frame_chunk_size: usize,
        full_body_loss: bool,
        now: Instant,
    ) -> Option<usize> {
        if !full_body_loss || self.active <= BASE_UDP_PAYLOAD || frame_chunk_size <= MAX_PAYLOAD {
            return None;
        }
        while self
            .blackhole_frames
            .front()
            .is_some_and(|(_, t)| now.saturating_duration_since(*t) > BLACKHOLE_WINDOW)
        {
            self.blackhole_frames.pop_front();
        }
        if !self.blackhole_frames.iter().any(|(fid, _)| *fid == frame_id) {
            self.blackhole_frames.push_back((frame_id, now));
        }
        if self.blackhole_frames.len() >= BLACKHOLE_FRAME_THRESHOLD {
            return Some(self.enter_blackhole(now));
        }
        None
    }

    /// Clears blackhole suspicion when normal oversized progress is observed (e.g. client delivered
    /// newer frames via `U_HELLO` / `U_TELEMETRY` without total loss).
    pub fn note_progress(&mut self) {
        self.blackhole_frames.clear();
    }

    fn enter_blackhole(&mut self, now: Instant) -> usize {
        let old = self.active;
        self.active = BASE_UDP_PAYLOAD;
        self.state = PmtudState::Base;
        self.inflight = None;
        self.next_candidate = None;
        self.search_low = BASE_UDP_PAYLOAD;
        self.search_high = None;
        self.validate_at = None;
        self.raise_at = Some(now + BLACKHOLE_COOLDOWN);
        self.blackhole_frames.clear();
        old
    }

    /// How long the send thread should wait before polling `poll_probe` again.
    pub fn next_timer_wait(&self, now: Instant) -> Option<Duration> {
        if !self.started {
            return None;
        }
        if self.next_candidate.is_some() {
            return Some(Duration::ZERO);
        }
        if let Some(inf) = self.inflight {
            let timeout = self.probe_timeout(!self.peer_confirmed && !inf.is_validation);
            let deadline = inf.sent_at + timeout;
            return Some(deadline.saturating_duration_since(now));
        }
        let next = match (self.validate_at, self.raise_at) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        next.map(|t| t.saturating_duration_since(now))
    }

    fn alloc_probe_id(&mut self) -> u32 {
        let id = self.next_probe_id;
        self.next_probe_id = self.next_probe_id.wrapping_add(1).max(1);
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs a simulated link with a fixed maximum UDP payload (`path_max_udp`),
    /// where `local_nic_max_udp` returns instant `EMSGSIZE` and intermediate drops time out.
    fn run_sim(path_max_udp: usize, local_nic_max_udp: usize, legacy_peer: bool) -> (Pmtud, usize) {
        let mut t = Instant::now();
        let mut p = Pmtud::new();
        p.set_rtt_us(1_000);
        p.start(t);
        let mut probes_sent = 0usize;
        for _ in 0..200 {
            if let Some(cmd) = p.poll_probe(t) {
                probes_sent += 1;
                if cmd.udp_len > local_nic_max_udp {
                    p.on_probe_emsgsize(cmd.probe_id, t);
                } else if !legacy_peer && cmd.udp_len <= path_max_udp {
                    t += Duration::from_millis(1);
                    p.on_ack(cmd.probe_id, cmd.udp_len, t);
                }
                continue;
            }
            if p.state() == PmtudState::SearchComplete {
                break;
            }
            let wait = p.next_timer_wait(t).unwrap_or(Duration::from_millis(10));
            t += wait + Duration::from_millis(1);
        }
        (p, probes_sent)
    }

    #[test]
    fn converges_immediately_on_standard_1500_mtu_nic() {
        let (p, _sent) = run_sim(1472, 1472, false);
        assert_eq!(p.state(), PmtudState::SearchComplete);
        assert_eq!(p.active_udp_payload(), 1472);
        assert_eq!(p.active_video_payload(), 1448);
        assert!(p.is_enlarged());
    }

    #[test]
    fn converges_on_1500_switch_behind_9000_nic() {
        let (p, _sent) = run_sim(1472, 8972, false);
        assert_eq!(p.state(), PmtudState::SearchComplete);
        assert_eq!(p.active_udp_payload(), 1472);
        assert_eq!(p.active_video_payload(), 1448);
    }

    #[test]
    fn converges_on_9000_jumbo_frame_lan() {
        let (p, _sent) = run_sim(8972, 8972, false);
        assert_eq!(p.state(), PmtudState::SearchComplete);
        assert_eq!(p.active_udp_payload(), 8972);
        assert_eq!(p.active_video_payload(), 8948);
    }

    #[test]
    fn converges_on_16k_thunderbolt_or_loopback() {
        let (p, _sent) = run_sim(PMTUD_MAX_UDP_PAYLOAD, PMTUD_MAX_UDP_PAYLOAD, false);
        assert_eq!(p.state(), PmtudState::SearchComplete);
        assert_eq!(p.active_udp_payload(), PMTUD_MAX_UDP_PAYLOAD);
        assert_eq!(p.active_video_payload(), PMTUD_MAX_UDP_PAYLOAD - VIDEO_HEADER);
    }

    #[test]
    fn binary_refines_intermediate_custom_mtu() {
        // E.g. 4500-byte IPv4 MTU => 4472-byte UDP payload.
        let (p, _sent) = run_sim(4472, 8972, false);
        assert_eq!(p.state(), PmtudState::SearchComplete);
        assert!(
            p.active_udp_payload() >= 4344 && p.active_udp_payload() <= 4472,
            "got {}",
            p.active_udp_payload()
        );
        assert_eq!(p.active_udp_payload() % 4, 0);
    }

    #[test]
    fn legacy_viewer_stays_at_base_and_never_sees_jumbo_probes() {
        let mut t = Instant::now();
        let mut p = Pmtud::new();
        p.set_rtt_us(1_000);
        p.start(t);
        let mut max_probed = 0usize;
        for _ in 0..50 {
            if let Some(cmd) = p.poll_probe(t) {
                max_probed = max_probed.max(cmd.udp_len);
                continue;
            }
            if p.state() == PmtudState::SearchComplete {
                break;
            }
            t += p.next_timer_wait(t).unwrap() + Duration::from_millis(1);
        }
        assert_eq!(p.state(), PmtudState::SearchComplete);
        assert_eq!(p.active_udp_payload(), BASE_UDP_PAYLOAD);
        assert!(!p.is_enlarged());
        assert_eq!(max_probed, 1472, "must not probe > 1472 on unconfirmed peer");
    }

    #[test]
    fn blackhole_from_oversized_nacks_falls_back_to_base_and_recovers() {
        let (mut p, _) = run_sim(8972, 8972, false);
        assert_eq!(p.active_udp_payload(), 8972);
        let mut t = Instant::now();
        assert_eq!(p.on_oversized_nack(10, 8948, true, t), None);
        assert_eq!(p.on_oversized_nack(11, 8948, true, t), None);
        // Duplicate NACK for frame 11 doesn't double-count.
        assert_eq!(p.on_oversized_nack(11, 8948, true, t), None);
        // 3rd distinct oversized frame triggers fallback.
        assert_eq!(p.on_oversized_nack(12, 8948, true, t), Some(8972));
        assert_eq!(p.active_udp_payload(), BASE_UDP_PAYLOAD);
        assert_eq!(p.state(), PmtudState::Base);

        // During cooldown, no probes go out.
        t += Duration::from_secs(5);
        assert!(p.poll_probe(t).is_none());

        // After cooldown, re-probing resumes.
        t += BLACKHOLE_COOLDOWN;
        let cmd = p.poll_probe(t).expect("should resume probing after cooldown");
        assert_eq!(cmd.udp_len, 1472);
    }

    #[test]
    fn immediate_emsgsize_on_data_send_falls_back_to_base() {
        let (mut p, _) = run_sim(8972, 8972, false);
        assert_eq!(p.active_udp_payload(), 8972);
        let t = Instant::now();
        assert_eq!(p.on_send_emsgsize(8972, t), Some(8972));
        assert_eq!(p.active_udp_payload(), BASE_UDP_PAYLOAD);
    }

    #[test]
    fn validation_timeout_falls_back_to_base() {
        let mut t = Instant::now();
        let mut p = Pmtud::new();
        p.set_rtt_us(1_000);
        p.start(t);
        // Converge to 1472 via local EMSGSIZE on 2272.
        loop {
            if let Some(cmd) = p.poll_probe(t) {
                if cmd.udp_len > 1472 {
                    p.on_probe_emsgsize(cmd.probe_id, t);
                } else {
                    p.on_ack(cmd.probe_id, cmd.udp_len, t);
                }
                continue;
            }
            if p.state() == PmtudState::SearchComplete {
                break;
            }
        }
        assert_eq!(p.active_udp_payload(), 1472);

        // Fast-forward to validation timer; drop all validation probes.
        t += VALIDATE_INTERVAL + Duration::from_millis(1);
        for _ in 0..10 {
            let _ = p.poll_probe(t);
            if p.active_udp_payload() == BASE_UDP_PAYLOAD {
                break;
            }
            t += Duration::from_millis(100);
        }
        assert_eq!(p.active_udp_payload(), BASE_UDP_PAYLOAD);
    }

    #[test]
    fn os_set_dont_fragment_toggles_cleanly() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        set_dont_fragment(&sock, true).expect("enable DF should succeed on IPv4 socket");
        set_dont_fragment(&sock, false).expect("disable DF should succeed on IPv4 socket");
    }
}
