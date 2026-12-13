//! PyroWave 编解码器统一的错误类型。
//!
//! 所有对外 API 都返回 [`Result`]；调用方可以通过 [`Error`] 区分
//! “配置错误”“帧内容错误”“码流损坏”“功能未支持”等不同失败原因。

use std::fmt;

/// PyroWave 编解码器可能返回的错误。
#[derive(Debug)]
pub enum Error {
    /// 编码器/解码器构造参数不合法，例如尺寸为 0、4:2:0 尺寸为奇数。
    InvalidConfig(String),
    /// 输入帧的平面尺寸、格式或数值范围不符合要求。
    InvalidFrame(String),
    /// 收到的码流结构不完整或字段非法。
    InvalidBitstream(&'static str),
    /// 当前实现或当前平台不支持请求的特性。
    Unsupported(&'static str),
    /// 目标缓冲区容量不足。
    BufferTooSmall {
        /// 本次操作所需的最小字节数。
        needed: usize,
        /// 调用方实际提供的可用字节数。
        available: usize,
    },
    /// 码率控制预算连固定帧头都无法容纳。
    BudgetTooSmall {
        /// 单帧允许的最小字节预算（至少需容纳固定帧头）。
        minimum: usize,
        /// 调用方请求的目标字节预算。
        requested: usize,
    },
    /// Vulkan 后端初始化或执行失败。
    Gpu(String),
    /// 底层 I/O（PWV1 容器读写）失败。
    Io(std::io::Error),
}

impl fmt::Display for Error {
    /// 把错误转换成适合日志和 UI 显示的一行文本。
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // 每个分支都保留原始上下文，避免丢失具体出错位置。
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid PyroWave configuration: {msg}"),
            Self::InvalidFrame(msg) => write!(f, "invalid PyroWave frame: {msg}"),
            Self::InvalidBitstream(msg) => write!(f, "invalid PyroWave bitstream: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported PyroWave feature: {msg}"),
            Self::BufferTooSmall { needed, available } => {
                write!(f, "buffer too small: need {needed} bytes, have {available}")
            }
            Self::BudgetTooSmall { minimum, requested } => {
                write!(
                    f,
                    "rate-control budget too small: minimum {minimum}, requested {requested}"
                )
            }
            Self::Gpu(msg) => write!(f, "PyroWave Vulkan backend: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for Error {
    /// 仅 I/O 错误有底层 source；其余错误本身就是最具体的说明。
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    /// 允许在容器读写代码里直接使用 `?` 转换 I/O 错误。
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// 本 crate 的便捷 `Result` 别名。
pub type Result<T> = std::result::Result<T, Error>;
