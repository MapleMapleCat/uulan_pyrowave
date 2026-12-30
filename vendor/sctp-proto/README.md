> **uulan 的副本**：sctp-proto 0.11.0（MIT OR Apache-2.0，<https://github.com/algesten/sctp-proto>），测试文件没有带上，改动都标着 `uulan:`。画面走的是乱序、不重传的数据通道，码率由 uulan 自己控制，所以这类数据不受 SCTP 拥塞窗口限制，丢了也不缩小窗口；其余数据照旧。

# SCTP-proto

A pure Rust implementation of SCTP in Sans-IO style, by Rain Liu and Martin Algesten.
