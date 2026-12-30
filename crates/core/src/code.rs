//! 设备码: by what a computer is found from anywhere (外网直连) without having met it before. Twelve
//! digits, the last one a check, and the server where it is met if that isn't iroh's:
//! `482 915 073 613`, `482 915 073 613@relay.example.com`.
//!
//! The digits are all there is to it: both ends make the computer's iroh key from them, so there is
//! nowhere to register them and nothing to look up. Who knows them can reach the computer, or stand in
//! its place, but gets no further without the password, and doesn't learn it either (crate::secure).

use std::fmt;

/// Digits of a code.
pub const LEN: usize = 12;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Code {
    digits: [u8; LEN],
    /// Where the computer is met besides iroh's servers: https://… (`config::check_server`), or "".
    pub server: String,
}

/// What the last digit has to make of all of them (Luhn): 0. No single wrong digit does, and hardly
/// any two that changed places.
fn sum(digits: &[u8]) -> u8 {
    let one = |(i, d): (usize, &u8)| if i % 2 == 1 { d * 2 / 10 + d * 2 % 10 } else { *d };
    digits.iter().rev().enumerate().map(one).sum::<u8>() % 10
}

/// The digits of what looks like nothing but a code, right or wrong.
fn only_digits(typed: &str) -> Option<Vec<u8>> {
    let digits = typed.chars().filter(|c| !c.is_whitespace() && *c != '-').map(|c| c.to_digit(10).map(|d| d as u8));
    digits.collect::<Option<Vec<u8>>>().filter(|d| !d.is_empty())
}

/// Where the web viewer is for everybody (tools/package-web.sh): it finds computers by their code.
pub const PAGE: &str = "https://uu.grok.eat/";

impl Code {
    /// Opens the page for this computer. (What comes after the # isn't sent to the website.)
    pub fn link(&self) -> String {
        format!("{PAGE}#{}", self.address())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn random() -> Code {
        // (90 billion of them.)
        let n = 10_000_000_000 + u64::from_le_bytes(crate::secure::random()) % 90_000_000_000;
        let mut digits = [0; LEN];
        for (i, d) in digits[..LEN - 1].iter_mut().rev().enumerate() {
            *d = (n / 10u64.pow(i as u32) % 10) as u8;
        }
        digits[LEN - 1] = (10 - sum(&digits)) % 10;
        Code { digits, server: String::new() }
    }

    /// As typed, spaces and all, or as a link.
    pub fn parse(typed: &str) -> Option<Code> {
        let typed = typed.trim().strip_prefix(PAGE).map_or(typed, |rest| rest.trim_start_matches('#'));
        let (digits, server) = typed.split_once('@').unwrap_or((typed, ""));
        let digits: [u8; LEN] = only_digits(digits)?.try_into().ok()?;
        let server = crate::config::check_server(server).ok()?;
        (digits[0] != 0 && sum(&digits) == 0).then_some(Code { digits, server })
    }

    /// Whether that was meant to be a code, but isn't one.
    pub fn mistyped(typed: &str) -> bool {
        only_digits(typed.split('@').next().unwrap_or_default()).is_some() && Code::parse(typed).is_none()
    }

    pub fn met_at(self, server: String) -> Code {
        Code { server, ..self }
    }

    /// Whether both are the same computer's, wherever it is met.
    pub fn same(&self, other: &Code) -> bool {
        self.digits == other.digits
    }

    /// To keep, and in place of an address: without the spaces.
    pub fn address(&self) -> String {
        self.to_string().replace(' ', "")
    }

    /// The computer's key for iroh. (Slowly made: its public half, which others see, isn't to give
    /// the digits away.)
    #[cfg(not(target_arch = "wasm32"))]
    pub fn key(&self) -> [u8; 32] {
        let mut key = [0; 32];
        let rounds = std::num::NonZeroU32::new(200_000).unwrap();
        ring::pbkdf2::derive(ring::pbkdf2::PBKDF2_HMAC_SHA256, rounds, b"uulan device code", &self.digits.map(|d| d + b'0'), &mut key);
        key
    }
}

impl fmt::Display for Code {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for (i, d) in self.digits.iter().enumerate() {
            let space = if i > 0 && i % 3 == 0 { " " } else { "" };
            write!(f, "{space}{d}")?;
        }
        match self.server.strip_prefix("https://") {
            Some(s) => write!(f, "@{s}"),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_as_people_type_them() {
        let c = Code::random();
        assert_eq!((c.to_string().len(), c.address().len()), (15, 12));
        for typed in [c.to_string(), c.address(), format!("  {} ", c.to_string().replace(' ', "-"))] {
            assert_eq!(Code::parse(&typed).as_ref(), Some(&c), "{typed}");
            assert!(!Code::mistyped(&typed));
        }
        let own = Code { server: "https://relay.example.com:8443".into(), ..c.clone() };
        assert_eq!(own.to_string(), format!("{c}@relay.example.com:8443"));
        assert_eq!(Code::parse(&own.address()), Some(own.clone()));
        // The page takes the rest of its address for a code (parseCode in crates/web/page/far.js).
        for c in [&c, &own] {
            let link = c.link();
            let (page, typed) = link.split_once('#').unwrap();
            assert_eq!((page, Code::parse(typed).as_ref(), Code::parse(&link).as_ref()), (PAGE, Some(c), Some(c)));
            assert!(typed.bytes().all(|b| b.is_ascii_alphanumeric() || b"@.:-".contains(&b)), "{typed}");
        }
        // The same computer, wherever it is met. Another one otherwise.
        assert_eq!(own.key(), c.key());
        assert_ne!(Code::random().key(), c.key());

        // One digit wrong, one missing, a server that is none.
        for i in 0..LEN {
            let mut wrong = c.clone();
            wrong.digits[i] = (wrong.digits[i] + 1) % 10;
            assert!(Code::mistyped(&wrong.to_string()), "{c} {wrong}");
        }
        assert!(Code::mistyped(&c.address()[1..]) && Code::mistyped(&format!("{c}@relay")));
        for address in ["", "192.168.1.20", "192.168.1.20:47800", "pc-2", "pc.local", "fe80::1"] {
            assert!(Code::parse(address).is_none() && !Code::mistyped(address), "{address}");
        }
    }

    /// Other versions must make the same of it.
    #[test]
    fn the_key_of_a_code() {
        let c = Code::parse("100 000 000 008").unwrap();
        let hex: String = c.key().iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "570a6f33313735a8a2eedad0dcb843e441f88867db5ee232da8fe702fad03393");
    }
}
