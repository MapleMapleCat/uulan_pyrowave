//! PyroWave v1 帧内编解码器的原生 Rust 实现。
//!
//! 模块按算法层次拆分，彼此只通过明确的数据结构交互：
//!
//! - [`bitstream`]：v1 sequence/32x32 块头、位域打包与 PWV1 磁盘头；
//! - [`container`]：PWV1 单/多帧测试容器读写器；
//! - [`mod@format`]：视频静态描述（`VideoInfo`）、8-bit 平面与 YCbCr/NV12 帧容器；
//! - [`error`]：统一的 [`Error`] 与 [`Result`] 类型；
//! - [`dwt`]：CDF 9/7 不可逆小波与 JPEG2000 对称延拓；
//! - [`quant`]：8x8 块自适应量化、控制字与 RD 统计；
//! - [`rdo`]：128 桶 / 16 子区的整帧率失真优化；
//! - [`encoder`] / [`decoder`]：帧级编码/解码与抗丢包聚合；
//! - [`geometry`]：码流块索引、子带尺寸与 RDO 分区的唯一来源；
//! - [`color`]：RGB ↔ YCbCr、NV12 等 API 边界转换；
//! - [`accel`]：CPU / Vulkan 后端与小波精度档位选择；
//! - `gpu`：原生 Vulkan compute 后端（缩放/色彩转换、补边、DWT、量化、RDO、熵打包与逆 DWT）；
//! - [`traits`]：可插拔 codec 接口。
//!
//! 所有帧平面统一使用 8-bit `u8` 紧密存储，直通 Vulkan `R8_UNORM` 2D 纹理。
//!
//! # 示例
//!
//! ```
//! # use uulan_pyrowave::{encode_frame, decode_bitstream, ChromaSubsampling, Plane, VideoInfo, YcbcrFrame};
//! let info = VideoInfo::new(128, 128, ChromaSubsampling::Chroma420);
//! let y = Plane::new(128, 128);
//! let cb = Plane::new(64, 64);
//! let cr = Plane::new(64, 64);
//! let frame = YcbcrFrame::new(info, [y, cb, cr]).unwrap();
//! let encoded = encode_frame(info, &frame, 256 * 1024).unwrap();
//! let packets = encoded.packetize(1200);
//! let decoded = decode_bitstream(info, &encoded.to_bitstream(), false).unwrap();
//! assert_eq!(decoded.len(), 1);
//! ```

pub mod accel;
pub mod bitstream;
pub mod color;
pub mod container;
pub mod decoder;
pub mod dwt;
pub mod encoder;
pub mod error;
pub mod format;
pub mod geometry;
#[cfg(feature = "vulkan")]
pub mod gpu;
pub mod quant;
pub mod rdo;
pub mod traits;

// 常用类型在 crate 根导出，方便 uulan 只写 `use uulan_pyrowave::*`。
pub use accel::{Acceleration, Precision};
pub use bitstream::{BlockHeader, Pwv1Header, SequenceHeader};
pub use color::{ColorOptions, RgbFrameRef, RgbImage8, RgbOrder};
pub use container::{Pwv1Reader, Pwv1Writer};
pub use decoder::{DecodedFrame, Decoder, DecoderOptions, PushStatus};
pub use encoder::{EncodedBlock, EncodedFrame, Encoder, EncoderOptions, TdcConfig};
pub use error::{Error, Result};
pub use format::{
    ChromaSiting, ChromaSubsampling, ColorPrimaries, Plane, TransferFunction, VideoInfo,
    YcbcrFrame, YcbcrRange, YcbcrTransform,
};
pub use geometry::{Geometry, DECOMPOSITION_LEVELS};
pub use traits::{
    CodecDescriptor, CodecFactory, CodecPair, CodecRegistry, FrameDecoder, FrameEncoder,
    PyroWaveFactory,
};

/// 用临时编码器编码一帧（测试/工具便捷函数）。
///
/// 会新建一个 sequence=0 的编码器；连续多帧应复用 [`Encoder`] 以推进
/// sequence 计数器。
pub fn encode_frame(
    info: VideoInfo,
    frame: &YcbcrFrame,
    target_bytes: usize,
) -> Result<EncodedFrame> {
    Encoder::new(info)?.encode(frame, target_bytes)
}

/// 解码一个完整码流缓冲区中的帧。
///
/// 缓冲区应包含 start-of-frame 头和对应的 32x32 块包。`allow_partial`
/// 为真时，缺块按全零系数处理，可能返回一帧不完整但可显示的图像。
pub fn decode_bitstream(
    info: VideoInfo,
    data: &[u8],
    allow_partial: bool,
) -> Result<Vec<DecodedFrame>> {
    // 复用同一个解码器，支持一个缓冲区里包含多个 sequence（当前实现
    // 只会保留最后一个 sequence 的块，返回其中一帧）。
    let mut decoder = Decoder::new(info)?;
    decoder.push_packet(data)?;
    let mut frames = Vec::new();
    // take_frame 在不可出帧时返回 None；正常情况下这里最多一帧。
    while let Some(frame) = decoder.take_frame(allow_partial)? {
        frames.push(frame);
    }
    Ok(frames)
}
