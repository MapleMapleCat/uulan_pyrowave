//! Networking related utilities

pub mod interfaces;
pub mod ip;
mod ip_family;
pub mod netmon;
#[cfg(not(wasm_browser))]
mod udp;

pub use self::ip_family::IpFamily;
// uulan: for `Detour`.
#[cfg(not(wasm_browser))]
pub use noq_udp;
#[cfg(not(wasm_browser))]
pub use self::udp::{
    set_default_bind_options, set_on_stun, socket_on, BindOptions, Detour, SocketRef, UdpSender, UdpSocket,
};
