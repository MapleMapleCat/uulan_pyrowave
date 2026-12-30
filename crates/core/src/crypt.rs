//! What `secure` is made of: ring's, and RustCrypto's in a browser, for which ring doesn't build
//! without a C compiler.

#[cfg(not(target_arch = "wasm32"))]
pub use hard::*;
#[cfg(target_arch = "wasm32")]
pub use soft::*;

/// AES-256-GCM's.
pub const TAG: usize = 16;
pub type Nonce = [u8; 12];

#[cfg(not(target_arch = "wasm32"))]
mod hard {
    use super::{Nonce, TAG};
    use ring::rand::SecureRandom;
    use ring::{aead, digest, hkdf, hmac};

    /// From the system's random numbers.
    pub fn fill(b: &mut [u8]) {
        ring::rand::SystemRandom::new().fill(b).expect("the system's random numbers");
    }

    pub fn sha256(b: &[u8]) -> [u8; 32] {
        digest::digest(&digest::SHA256, b).as_ref().try_into().unwrap()
    }

    pub fn hmac(key: &[u8; 32], m: &[u8]) -> [u8; 32] {
        hmac::sign(&hmac::Key::new(hmac::HMAC_SHA256, key), m).as_ref().try_into().unwrap()
    }

    pub fn hmac_is(key: &[u8; 32], m: &[u8], tag: &[u8]) -> bool {
        hmac::verify(&hmac::Key::new(hmac::HMAC_SHA256, key), m, tag).is_ok()
    }

    /// HKDF-SHA256.
    #[derive(Clone)]
    pub struct Prk(hkdf::Prk);

    impl Prk {
        pub fn extract(salt: &[u8], secret: &[u8]) -> Prk {
            Prk(hkdf::Salt::new(hkdf::HKDF_SHA256, salt).extract(secret))
        }

        pub fn expand(&self, label: &[&[u8]]) -> [u8; 32] {
            let mut key = [0; 32];
            self.0.expand(label, hkdf::HKDF_SHA256).and_then(|okm| okm.fill(&mut key)).expect("one key long");
            key
        }
    }

    pub struct Aead(aead::LessSafeKey);

    impl Aead {
        pub fn new(key: &[u8; 32]) -> Aead {
            Aead(aead::LessSafeKey::new(aead::UnboundKey::new(&aead::AES_256_GCM, key).expect("32 bytes")))
        }

        /// Seals `b` in place. A nonce is for one message.
        pub fn seal(&self, nonce: Nonce, bound: &[u8], b: &mut [u8]) -> [u8; TAG] {
            let tag = self.0.seal_in_place_separate_tag(aead::Nonce::assume_unique_for_key(nonce), aead::Aad::from(bound), b);
            tag.expect("a short message").as_ref().try_into().unwrap()
        }

        /// Opens `b`, the tag at its end, in place: how long it is then.
        pub fn open(&self, nonce: Nonce, bound: &[u8], b: &mut [u8]) -> Option<usize> {
            Some(self.0.open_in_place(aead::Nonce::assume_unique_for_key(nonce), aead::Aad::from(bound), b).ok()?.len())
        }
    }
}

#[cfg(any(target_arch = "wasm32", test))]
mod soft {
    use super::{Nonce, TAG};
    use aes_gcm::aead::AeadInPlace;
    use aes_gcm::KeyInit;
    use hmac::Mac;
    use sha2::{Digest, Sha256};

    #[cfg(target_arch = "wasm32")]
    pub use crate::wasm::random as fill;

    pub fn sha256(b: &[u8]) -> [u8; 32] {
        Sha256::digest(b).into()
    }

    fn mac(key: &[u8; 32], m: &[u8]) -> hmac::Hmac<Sha256> {
        <hmac::Hmac<Sha256> as Mac>::new_from_slice(key).expect("any length").chain_update(m)
    }

    pub fn hmac(key: &[u8; 32], m: &[u8]) -> [u8; 32] {
        mac(key, m).finalize().into_bytes().into()
    }

    pub fn hmac_is(key: &[u8; 32], m: &[u8], tag: &[u8]) -> bool {
        mac(key, m).verify_slice(tag).is_ok()
    }

    #[derive(Clone)]
    pub struct Prk(hkdf::Hkdf<Sha256>);

    impl Prk {
        pub fn extract(salt: &[u8], secret: &[u8]) -> Prk {
            Prk(hkdf::Hkdf::new(Some(salt), secret))
        }

        pub fn expand(&self, label: &[&[u8]]) -> [u8; 32] {
            let mut key = [0; 32];
            self.0.expand_multi_info(label, &mut key).expect("one key long");
            key
        }
    }

    pub struct Aead(aes_gcm::Aes256Gcm);

    impl Aead {
        pub fn new(key: &[u8; 32]) -> Aead {
            Aead(aes_gcm::Aes256Gcm::new(key.into()))
        }

        pub fn seal(&self, nonce: Nonce, bound: &[u8], b: &mut [u8]) -> [u8; TAG] {
            self.0.encrypt_in_place_detached(&nonce.into(), bound, b).expect("a short message").into()
        }

        pub fn open(&self, nonce: Nonce, bound: &[u8], b: &mut [u8]) -> Option<usize> {
            let (b, tag) = b.split_at_mut_checked(b.len().checked_sub(TAG)?)?;
            self.0.decrypt_in_place_detached(&nonce.into(), bound, b, (&*tag).into()).ok()?;
            Some(b.len())
        }
    }
}

/// `fill` for spake2.
pub struct Rng;

impl rand_core::CryptoRng for Rng {}
impl rand_core::RngCore for Rng {
    fn next_u32(&mut self) -> u32 {
        rand_core::impls::next_u32_via_fill(self)
    }
    fn next_u64(&mut self) -> u64 {
        rand_core::impls::next_u64_via_fill(self)
    }
    fn fill_bytes(&mut self, b: &mut [u8]) {
        fill(b);
    }
    fn try_fill_bytes(&mut self, b: &mut [u8]) -> Result<(), rand_core::Error> {
        fill(b);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{hard, soft};

    /// A page and a host have to come to the same.
    #[test]
    fn both_do_the_same() {
        let (key, text) = ([7; 32], b"a message of some length, more than one block".to_vec());
        assert_eq!(hard::sha256(&text), soft::sha256(&text));
        let tag = hard::hmac(&key, &text);
        assert_eq!(tag, soft::hmac(&key, &text));
        assert!(hard::hmac_is(&key, &text, &tag) && soft::hmac_is(&key, &text, &tag));
        assert!(!hard::hmac_is(&key, &text, &tag[1..]) && !soft::hmac_is(&key, &text, &tag[1..]));
        let label: [&[u8]; 2] = [b"one", b"two"];
        assert_eq!(hard::Prk::extract(&key, &text).expand(&label), soft::Prk::extract(&key, &text).expand(&label));
        let (a, b) = (hard::Aead::new(&key), soft::Aead::new(&key));
        let (mut x, mut y) = (text.clone(), text.clone());
        let (s, t) = (a.seal([1; 12], b"head", &mut x), b.seal([1; 12], b"head", &mut y));
        assert_eq!((&x, s), (&y, t));
        x.extend(s);
        let sealed = x.clone();
        assert_eq!(b.open([1; 12], b"head", &mut x), Some(text.len()));
        assert_eq!(x[..text.len()], text);
        assert_eq!(b.open([1; 12], b"tail", &mut sealed.clone()), None);
        assert_eq!(b.open([1; 12], b"", &mut [0; 9]), None);
    }
}
