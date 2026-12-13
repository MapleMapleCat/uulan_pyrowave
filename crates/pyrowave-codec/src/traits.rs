//! 可插拔 codec 接口。
//!
//! uulan 的会话层只依赖 [`FrameEncoder`] / [`FrameDecoder`] 两个 trait，
//! 具体实现由 [`CodecRegistry`] 按名字创建。这样新增编码器不需要改
//! 网络/UI 代码，也不会把 codec 类型泄漏到协议层。

use std::sync::Arc;

use crate::decoder::{DecodedFrame, Decoder, DecoderOptions, PushStatus};
use crate::encoder::{EncodedFrame, Encoder};
use crate::error::Result;
use crate::format::{VideoInfo, YcbcrFrame};

/// 帧编码器的统一接口。
pub trait FrameEncoder: Send {
    /// 返回该编码器绑定的视频描述。
    fn info(&self) -> &VideoInfo;
    /// 在硬字节预算下编码一帧。
    fn encode(&mut self, frame: &YcbcrFrame, target_bytes: usize) -> Result<EncodedFrame>;
}

/// 帧解码器/收包聚合器的统一接口。
pub trait FrameDecoder: Send {
    /// 返回该解码器绑定的视频描述。
    fn info(&self) -> &VideoInfo;
    /// 输入一个或多个拼接的包。
    fn push_packet(&mut self, data: &[u8]) -> Result<PushStatus>;
    /// 如果可出帧则解码并返回。
    fn take_frame(&mut self, allow_partial: bool) -> Result<Option<DecodedFrame>>;
    /// 清空当前收包状态。
    fn reset(&mut self);
}

impl FrameEncoder for Encoder {
    /// 转发到具体实现，避免与固有方法同名解析冲突。
    fn info(&self) -> &VideoInfo {
        Encoder::info(self)
    }

    /// 在硬预算下编码一帧。
    fn encode(&mut self, frame: &YcbcrFrame, target_bytes: usize) -> Result<EncodedFrame> {
        Encoder::encode(self, frame, target_bytes)
    }
}

impl FrameDecoder for Decoder {
    /// 转发到具体实现。
    fn info(&self) -> &VideoInfo {
        Decoder::info(self)
    }

    /// 输入一个或多个拼接的包。
    fn push_packet(&mut self, data: &[u8]) -> Result<PushStatus> {
        Decoder::push_packet(self, data)
    }

    /// 如果可出帧则解码并返回。
    fn take_frame(&mut self, allow_partial: bool) -> Result<Option<DecodedFrame>> {
        Decoder::take_frame(self, allow_partial)
    }

    /// 清空当前收包状态。
    fn reset(&mut self) {
        Decoder::reset(self)
    }
}

/// 一个 codec 的编码器/解码器实例对。
pub struct CodecPair {
    /// 编码器。
    pub encoder: Box<dyn FrameEncoder>,
    /// 解码器。
    pub decoder: Box<dyn FrameDecoder>,
}

/// codec 工厂：按视频描述创建一对编解码器。
pub trait CodecFactory: Send + Sync {
    /// 注册名（例如 `"pyrowave"`）。
    fn name(&self) -> &'static str;
    /// 创建实例。
    fn create(&self, info: &VideoInfo) -> Result<CodecPair>;
}

/// 内置原生 PyroWave codec 工厂。
pub struct PyroWaveFactory;

impl CodecFactory for PyroWaveFactory {
    /// 注册名固定为 `pyrowave`。
    fn name(&self) -> &'static str {
        "pyrowave"
    }

    /// 创建默认配置的编码器/解码器对。
    fn create(&self, info: &VideoInfo) -> Result<CodecPair> {
        // 编码器/解码器都使用默认配置；线程池由全局 Rayon 提供。
        Ok(CodecPair {
            encoder: Box::new(Encoder::new(*info)?),
            decoder: Box::new(Decoder::with_options(*info, DecoderOptions::default())?),
        })
    }
}

/// 注册表里的一个 codec 描述。
#[derive(Clone)]
pub struct CodecDescriptor {
    /// 注册名。
    pub name: &'static str,
    /// 工厂。
    pub factory: Arc<dyn CodecFactory>,
}

/// codec 注册表。
#[derive(Default)]
pub struct CodecRegistry {
    /// 已注册的 codec 描述列表（按注册顺序线性查找，先注册者优先命中）。
    descriptors: Vec<CodecDescriptor>,
}

impl CodecRegistry {
    /// 空注册表。
    pub fn new() -> Self {
        Self::default()
    }

    /// 带内置 PyroWave 的注册表。
    pub fn with_builtin() -> Self {
        let mut registry = Self::new();
        registry.register(Arc::new(PyroWaveFactory));
        registry
    }

    /// 注册一个工厂；同名时保留先注册的（查找时先命中）。
    pub fn register(&mut self, factory: Arc<dyn CodecFactory>) {
        self.descriptors.push(CodecDescriptor {
            name: factory.name(),
            factory,
        });
    }

    /// 遍历已注册的 codec 名。
    pub fn names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.descriptors.iter().map(|descriptor| descriptor.name)
    }

    /// 按名字创建 codec 对；找不到返回 `Unsupported`。
    pub fn create(&self, name: &str, info: &VideoInfo) -> Result<CodecPair> {
        let descriptor = self
            .descriptors
            .iter()
            .find(|descriptor| descriptor.name == name)
            .ok_or(crate::error::Error::Unsupported(
                "requested codec is not registered",
            ))?;
        descriptor.factory.create(info)
    }
}
