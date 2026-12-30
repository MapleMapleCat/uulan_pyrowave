//! Sound for a far viewer: Opus at a tenth of what the plain samples take, 5 ms a packet. On a LAN it
//! stays as it is, which costs nothing there and saves 2.5 ms.

use opus_pure::{Application, OpusDecoder, OpusEncoder};

pub const RATE: u32 = 48_000;
/// Frames in a packet.
pub const FRAMES: usize = 240;
/// Where 5 ms packets of music are hard to tell from the original.
const BITS: i32 = 160_000;
/// Longer than this after the sound before it: the source paused.
const PAUSE_US: u64 = 10_000;

/// Packs what the host captures, in pieces of any length.
pub struct Encoder {
    opus: OpusEncoder,
    channels: usize,
    /// Not a whole packet yet, and when it was captured.
    rest: Vec<i16>,
    rest_us: u64,
}

impl Encoder {
    /// `None`: not the kind of sound that is packed.
    pub fn new(rate: u32, channels: u8) -> Option<Encoder> {
        if rate != RATE || !(1..=2).contains(&channels) {
            return None;
        }
        let mut opus = OpusEncoder::new(RATE as i32, channels as usize, Application::RestrictedLowDelay).ok()?;
        opus.bitrate_bps = BITS;
        Some(Encoder { opus, channels: channels as usize, rest: Vec::new(), rest_us: 0 })
    }

    pub fn channels(&self) -> u8 {
        self.channels as u8
    }

    /// `pcm`: interleaved, whole frames. `out` gets each packet and its capture time.
    pub fn push(&mut self, pcm: &[i16], capture_us: u64, mut out: impl FnMut(&[u8], u64)) {
        let us = |samples: usize| (samples / self.channels) as u64 * 1_000_000 / RATE as u64;
        if capture_us > self.rest_us + us(self.rest.len()) + PAUSE_US {
            self.rest.clear();
        }
        self.rest_us = capture_us.saturating_sub(us(self.rest.len()));
        self.rest.extend_from_slice(pcm);
        let mut packet = [0u8; 1000];
        let mut done = 0;
        for part in self.rest.chunks_exact(FRAMES * self.channels) {
            if let Ok(n) = self.opus.encode_s16(part, FRAMES, &mut packet) {
                out(&packet[..n], self.rest_us + us(done));
            }
            done += part.len();
        }
        self.rest_us += us(done);
        self.rest.drain(..done);
    }
}

pub struct Decoder {
    opus: OpusDecoder,
    channels: usize,
}

impl Decoder {
    pub fn new(rate: u32, channels: usize) -> Option<Decoder> {
        Some(Decoder { opus: OpusDecoder::new(rate as i32, channels).ok()?, channels })
    }

    /// The `frames` of the next packet; an empty one was lost: what may have been in it. Silence if it
    /// makes no sense.
    pub fn packet(&mut self, packet: &[u8], frames: usize) -> Vec<i16> {
        let mut pcm = vec![0; frames * self.channels];
        if self.opus.decode_s16(packet, frames, &mut pcm).is_err() {
            pcm.fill(0);
        }
        pcm
    }
}
