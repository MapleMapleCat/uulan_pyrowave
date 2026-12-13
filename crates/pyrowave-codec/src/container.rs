//! PWV1 原始磁盘容器：全局头 + 长度前缀帧序列。
//!
//! 这是 PyroWave v1 规范定义的最简磁盘/流式交换格式，字节布局如下：
//!
//! ```text
//! +-----------------------------------------------+
//! | 24 字节 Pwv1Header（魔数 "PWV1" + 序列元数据） |
//! +-----------------------------------------------+
//! | 4 字节 u32 LE: frame_0_len (> 0)              |
//! | frame_0_len 字节: 第 0 帧完整 v1 码流          |
//! +-----------------------------------------------+
//! | 4 字节 u32 LE: frame_1_len (> 0)              |
//! | frame_1_len 字节: 第 1 帧完整 v1 码流          |
//! +-----------------------------------------------+
//! | ...                                           |
//! +-----------------------------------------------+
//! ```
//!
//! 该容器不携带帧索引表或时间戳；需要随机寻址、音视频复用或时间戳的场景
//! （例如 MKV/MP4）应由上层封装器处理。

use std::io::{Read, Write};

use crate::bitstream::Pwv1Header;
use crate::encoder::EncodedFrame;
use crate::error::{Error, Result};

/// PWV1 容器顺序写入器。
///
/// 构造时即写出 24 字节 [`Pwv1Header`]，之后每调用一次 [`Self::write_frame`] 或
/// [`Self::write_frame_bytes`] 追加一帧的 4 字节小端长度前缀与原始码流。
pub struct Pwv1Writer<W: Write> {
    /// 底层字节输出目标（文件、内存缓冲等）。
    inner: W,
    /// 已写出的 24 字节全局头副本。
    header: Pwv1Header,
    /// 累计成功写出的帧数。
    frames_written: u64,
}

impl<W: Write> Pwv1Writer<W> {
    /// 创建写入器并立即写出 24 字节全局头。
    ///
    /// 底层写入失败时返回 [`Error::Io`]。
    pub fn new(mut inner: W, header: Pwv1Header) -> Result<Self> {
        // 全局头必须先落盘，后续各帧才能携带合法的流上下文。
        inner.write_all(&header.to_bytes())?;
        Ok(Self {
            inner,
            header,
            frames_written: 0,
        })
    }

    /// 返回当前容器使用的全局头。
    pub fn header(&self) -> &Pwv1Header {
        &self.header
    }

    /// 返回自创建以来累计成功写出的帧数。
    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    /// 写入一个 [`EncodedFrame`]（序列化为包含 sequence 头与全部块包的完整 v1 码流）。
    ///
    /// 若单帧字节数超过 `u32::MAX`，返回 [`Error::InvalidFrame`] 且不写入任何字节。
    pub fn write_frame(&mut self, frame: &EncodedFrame) -> Result<()> {
        let bytes = frame.to_bitstream();
        // 容器长度前缀固定为 4 字节无符号小端整数，先做上界检查避免静默截断。
        let len = u32::try_from(bytes.len())
            .map_err(|_| Error::InvalidFrame("frame too large for PWV1".into()))?;
        self.inner.write_all(&len.to_le_bytes())?;
        self.inner.write_all(&bytes)?;
        self.frames_written += 1;
        Ok(())
    }

    /// 写入任意原始帧字节（调用方负责保证其为合法的 v1 帧码流）。
    ///
    /// 长度超过 `u32::MAX` 时返回 [`Error::InvalidFrame`]。
    pub fn write_frame_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        // 与 write_frame 一致：限制在 4 字节无符号长度前缀可表达范围内。
        let len = u32::try_from(bytes.len())
            .map_err(|_| Error::InvalidFrame("frame too large for PWV1".into()))?;
        self.inner.write_all(&len.to_le_bytes())?;
        self.inner.write_all(bytes)?;
        self.frames_written += 1;
        Ok(())
    }

    /// 消耗写入器并取出底层 writer（例如 `Vec<u8>` 或文件句柄）。
    pub fn into_inner(self) -> W {
        self.inner
    }
}

/// PWV1 容器顺序读取器。
///
/// 构造时读取并严格校验 24 字节 [`Pwv1Header`]，之后通过 [`Self::read_frame`]
/// 逐帧取出原始 v1 码流字节，交由 [`crate::decoder::Decoder`] 解码。
pub struct Pwv1Reader<R: Read> {
    /// 底层字节输入源。
    inner: R,
    /// 已解析并校验通过的全局头。
    header: Pwv1Header,
}

impl<R: Read> Pwv1Reader<R> {
    /// 读取并解析 24 字节全局头。
    ///
    /// 输入不足 24 字节时返回 [`Error::Io`]（`UnexpectedEof`）；魔数、版本、保留位或
    /// 参考位深非法时返回 [`Error::InvalidBitstream`]。
    pub fn new(mut inner: R) -> Result<Self> {
        let mut header_bytes = [0u8; Pwv1Header::SIZE];
        // 全局头不完整时直接返回 I/O 错误。
        inner.read_exact(&mut header_bytes)?;
        let header = Pwv1Header::from_bytes(&header_bytes)?;
        Ok(Self { inner, header })
    }

    /// 返回已解析的全局头。
    pub fn header(&self) -> &Pwv1Header {
        &self.header
    }

    /// 读取下一帧的原始码流字节；到达文件末尾（EOF）时返回 `Ok(None)`。
    ///
    /// # 边界与错误处理
    ///
    /// - 在读取 4 字节长度前缀阶段遇到 `UnexpectedEof` 视为流结束并返回 `Ok(None)`；
    /// - 若长度前缀为 `0`（v1 合法帧至少包含 8 字节 sequence 头），返回 [`Error::InvalidBitstream`]；
    /// - 若长度前缀非零但后续帧体字节不足 `len`，返回 [`Error::Io`]（`UnexpectedEof`）。
    pub fn read_frame(&mut self) -> Result<Option<Vec<u8>>> {
        let mut len_bytes = [0u8; 4];
        // 先读 4 字节小端帧长度；流尾无更多字节时按正常 EOF 结束。
        match self.inner.read_exact(&mut len_bytes) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(err) => return Err(err.into()),
        }
        let len = u32::from_le_bytes(len_bytes) as usize;
        // 长度为 0 不是合法帧（v1 每帧至少有 8 字节 sequence 头）。
        if len == 0 {
            return Err(Error::InvalidBitstream("empty PWV1 frame"));
        }
        // 按前缀声明的精确长度读取整帧载荷；若数据截断则向上抛出 UnexpectedEof。
        let mut frame = vec![0u8; len];
        self.inner.read_exact(&mut frame)?;
        Ok(Some(frame))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::Pwv1Header;
    use crate::format::{ChromaSubsampling, VideoInfo};

    /// 全局头和两帧必须能完整往返。
    #[test]
    fn header_and_frames_roundtrip() {
        let info = VideoInfo::new(640, 360, ChromaSubsampling::Chroma420);
        let header = Pwv1Header::new(&info, 60, 1, 8);
        let mut bytes = Vec::new();
        {
            let mut writer = Pwv1Writer::new(&mut bytes, header).unwrap();
            writer.write_frame_bytes(&[1, 2, 3, 4]).unwrap();
            writer.write_frame_bytes(&[5, 6]).unwrap();
        }
        let mut reader = Pwv1Reader::new(bytes.as_slice()).unwrap();
        assert_eq!(reader.header().sequence.width, 640);
        assert_eq!(reader.read_frame().unwrap().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(reader.read_frame().unwrap().unwrap(), vec![5, 6]);
        // 再读一次应得到 EOF。
        assert!(reader.read_frame().unwrap().is_none());
    }
}
