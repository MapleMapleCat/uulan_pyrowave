//! What a page needs to be let in by an iroh relay server, where it meets a computer far away
//! (page/far.js): browsers have ed25519 only lately, and no BLAKE3.

use ed25519_dalek::{Signer, SigningKey};

/// As in iroh-relay, src/protos/handshake.rs.
const CHALLENGE: &str = "iroh-relay handshake v1 challenge signature";

/// The public key of `secret`, by which others know it, and its signature of the server's challenge.
pub fn name(secret: &[u8; 32], challenge: &[u8]) -> [u8; 96] {
    let key = SigningKey::from_bytes(secret);
    let mut out = [0; 96];
    out[..32].copy_from_slice(key.verifying_key().as_bytes());
    out[32..].copy_from_slice(&key.sign(&blake3::derive_key(CHALLENGE, challenge)).to_bytes());
    out
}
