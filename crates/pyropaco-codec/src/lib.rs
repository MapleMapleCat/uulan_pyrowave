//! PyroPaCo（HT-PyroPaCo v2）编解码器：复用 `uulan-pyrowave` 的小波变换、自适应量化、
//! CSF/RDO、几何布局与分包协议，将 32×32 块熵编码升级为面向高码率高帧率（4K 4:4:4 @ 400–600 Mbps）
//! 的 **16-槽并行 6-bit 限长 2×2 Quad VLC + 位平面融合精确计费 + 整块 HT/Raw 单遍打包**，
//! 并提供完整的 CPU / Vulkan Compute 端到端编解码接口。
//!
//! # 快速示例
//!
//! ```
//! use uulan_pyropaco::{encode_frame, decode_bitstream, ChromaSubsampling, Plane, VideoInfo, YcbcrFrame};
//!
//! let info = VideoInfo::new(128, 128, ChromaSubsampling::Chroma444);
//! let frame = YcbcrFrame::new(info, [
//!     Plane::new(128, 128),
//!     Plane::new(128, 128),
//!     Plane::new(128, 128),
//! ]).unwrap();
//! let encoded = encode_frame(info, &frame, 64 * 1024).unwrap();
//! let decoded = decode_bitstream(info, &encoded.to_bitstream(), false).unwrap();
//! assert_eq!(decoded.len(), 1);
//! ```

pub mod block_codec;
pub mod decoder;
pub mod encoder;
pub mod entropy;
#[cfg(feature = "vulkan")]
pub mod gpu;

pub use decoder::{Decoder, DecoderOptions};
pub use encoder::{EncodeStats, Encoder, EncoderOptions};

// 常用类型直接从 uulan_pyrowave 重导出，方便调用方统一使用。
pub use uulan_pyrowave::{
    Acceleration, ChromaSiting, ChromaSubsampling, CodecDescriptor, CodecFactory, CodecPair,
    CodecRegistry, ColorOptions, ColorPrimaries, DecodedFrame, EncodedBlock, EncodedFrame, Error,
    FrameDecoder, FrameEncoder, Geometry, Plane, Precision, PushStatus, Result, RgbFrameRef,
    RgbImage8, RgbOrder, SequenceHeader, TdcConfig, TransferFunction, VideoInfo, YcbcrFrame,
    YcbcrRange, YcbcrTransform,
};

/// 注册名常量（用于 [`CodecRegistry`]）。
pub const CODEC_NAME: &str = "pyropaco";

/// 可插拔 PyroPaCo codec 工厂（实现 [`uulan_pyrowave::CodecFactory`]）。
#[derive(Clone, Copy, Debug, Default)]
pub struct PyroPaCoFactory;

impl CodecFactory for PyroPaCoFactory {
    fn name(&self) -> &'static str {
        CODEC_NAME
    }

    fn create(&self, info: &VideoInfo) -> Result<CodecPair> {
        let encoder = Encoder::new(*info)?;
        let decoder = Decoder::new(*info)?;
        Ok(CodecPair {
            encoder: Box::new(encoder),
            decoder: Box::new(decoder),
        })
    }
}

/// 创建一个同时注册了 `"pyrowave"`（v1）与 `"pyropaco"`（HT-v2）的 [`CodecRegistry`]。
pub fn registry_with_pyropaco() -> CodecRegistry {
    let mut registry = CodecRegistry::with_builtin();
    registry.register(std::sync::Arc::new(PyroPaCoFactory));
    registry
}

/// 便捷单帧编码函数（创建临时 `Encoder`，`sequence = 0`）。
pub fn encode_frame(
    info: VideoInfo,
    frame: &YcbcrFrame,
    target_bytes: usize,
) -> Result<EncodedFrame> {
    Encoder::new(info)?.encode(frame, target_bytes)
}

/// 便捷单帧解码函数（将完整码流喂入临时 `Decoder` 并取出帧）。
pub fn decode_bitstream(
    info: VideoInfo,
    data: &[u8],
    allow_partial: bool,
) -> Result<Vec<DecodedFrame>> {
    let mut decoder = Decoder::new(info)?;
    decoder.push_packet(data)?;
    let mut frames = Vec::new();
    while let Some(frame) = decoder.take_frame(allow_partial)? {
        frames.push(frame);
    }
    Ok(frames)
}
