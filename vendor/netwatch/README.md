> **uulan 的副本**：netwatch 0.20.3（MIT OR Apache-2.0，<https://github.com/n0-computer/net-tools>），改动都在 `src/udp.rs` 里，标着 `uulan:`。`set_default_bind_options` 让 iroh 的 UDP 直接走真网卡，iroh 自己提供这个设置后（[iroh#4406](https://github.com/n0-computer/iroh/pull/4406)）可以删掉；`socket_on` 和 `set_on_stun` 用来从 iroh 的端口收发 STUN；`Detour`、`set_detour` 和 `from_std` 让发往某个地址的包改走 uulan 自己打通的端口（`crates/p2p/src/punch.rs`）。

# Netwatch

`netwatch` is a cross-platform library for monitoring of networking interfaces
and route changes.

Used in [iroh](https://github.com/n0-computer/iroh), created with love by the
[n0 team](https://n0.computer/).

# License

This project is licensed under either of

 * Apache License, Version 2.0, ([LICENSE-APACHE](LICENSE-APACHE) or
   http://www.apache.org/licenses/LICENSE-2.0)
 * MIT license ([LICENSE-MIT](LICENSE-MIT) or
   http://opensource.org/licenses/MIT)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this project by you, as defined in the Apache-2.0 license,
shall be dual licensed as above, without any additional terms or conditions.
