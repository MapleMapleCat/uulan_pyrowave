//! PyroWave v1 码流头与 PWV1 磁盘头。
//!
//! 所有头部字段均按 v1 规范以**小端字节序（little-endian）**手工按位打包，
//! 不依赖 Rust 结构体的内存对齐或位域布局。
//!
//! # v1 码流包头与对齐规则
//!
//! 码流由若干顺序拼接的包组成，分为两类，头部均固定为 **8 字节**（2 个 `u32` 小端字）：
//! - **Sequence / Start-of-Frame 头**（[`SequenceHeader`]，8 字节，`word0[31] = 1`）：
//!   每帧开头一个，描述帧尺寸、3 位回绕帧序号、非空 32×32 块总数与色彩元数据；
//! - **32×32 系数块头**（[`BlockHeader`]，8 字节，`word0[31] = 0`）：
//!   每个非空 32×32 系数块一个，后接该块的载荷字；载荷按 **4 字节（32-bit word）** 对齐，
//!   由 `payload_words` 给出包含 8 字节块头在内的总 32 位字数（因此最小为 2）。
//!
//! 解码器/收包器只需检查包首 4 字节小端字最高位（即第 4 个字节 `data[3] & 0x80`，
//! 见 [`is_extended_header`]）即可区分扩展包（sequence 头）与普通系数块。
//!
//! # PWV1 磁盘容器头
//!
//! [`Pwv1Header`] 固定为 **24 字节**，以 4 字节魔数 `b"PWV1"` 开头，复用 sequence 头的
//! 尺寸与色彩位域（但强制将 `extended` / `sequence` / `total_blocks` / `code` 清零），
//! 并在末尾附带帧率分子/分母、参考位深与版本号。

use crate::error::{Error, Result};
use crate::format::{
    ChromaSiting, ChromaSubsampling, ColorPrimaries, TransferFunction, VideoInfo, YcbcrRange,
    YcbcrTransform,
};

/// sequence header 的固定字节数（2 个小端 `u32`，8 字节对齐基准）。
pub const SEQUENCE_HEADER_SIZE: usize = 8;
/// 32×32 系数块头的固定字节数（2 个小端 `u32`，占 `payload_words` 中的 2 个字）。
pub const BLOCK_HEADER_SIZE: usize = 8;

/// `extended` 扩展包（`word0[31] = 1`）的 2 位 `code`：全量帧 start-of-frame（值为 `0`）。
pub const EXTENDED_CODE_START_OF_FRAME: u8 = 0;
/// `extended` 扩展包（`word0[31] = 1`）的 2 位 `code`：小波域时域差分帧（TDC，值为 `1`）。
///
/// TDC 帧允许按 32×32 块粒度混合传输：
/// - 未传输块（Skip）：解码端原地保留上一帧小波系数；
/// - `is_tdc = true`：残差累加到上一帧系数；
/// - `is_tdc = false, ballot != 0`：帧内覆写该块系数；
/// - `is_tdc = false, ballot == 0, payload_words == 2`：显式清零（CLEAR）该块系数。
pub const EXTENDED_CODE_TDC_FRAME: u8 = 1;

/// `BlockHeader` 中 `block_index` 的 23 位掩码（`word1[30:8]`；`word1[31]` 为 `is_tdc` 标志）。
pub const BLOCK_INDEX_MASK: u32 = 0x007f_ffff;

/// 解码端 `block_offsets` 哨兵：空块 / 缺失块（关键帧中清零，TDC 帧中原地保留上一帧系数）。
pub const BLOCK_OFFSET_EMPTY: u32 = u32::MAX;

/// 每帧的 start-of-frame / sequence 头（8 字节，2 个小端 `u32`）。
///
/// # v1 位域排布（小端 `word0` = `bytes[0..4]`，`word1` = `bytes[4..8]`）
///
/// - `word0`:
///   - `bits [13:0]`（14 位）：`width_minus_1`（实际宽度 `1..=16384`）
///   - `bits [27:14]`（14 位）：`height_minus_1`（实际高度 `1..=16384`）
///   - `bits [30:28]`（3 位）：`sequence`（帧序号，模 8 回绕）
///   - `bit  [31]`（1 位）：`extended`（恒为 `1`，标识扩展包）
/// - `word1`:
///   - `bits [23:0]`（24 位）：`total_blocks`（本帧非空 32×32 块数，上限 `2^24 - 1`）
///   - `bits [25:24]`（2 位）：`code`（固定为 [`EXTENDED_CODE_START_OF_FRAME`] = `0`）
///   - `bit  [26]`（1 位）：`chroma`（`0` = 4:2:0，`1` = 4:4:4）
///   - `bit  [27]`（1 位）：`color_primaries`（`0` = sRGB/BT.709，`1` = BT.2020）
///   - `bit  [28]`（1 位）：`transfer_function`（`0` = sRGB，`1` = PQ）
///   - `bit  [29]`（1 位）：`ycbcr_transform`（`0` = BT.709，`1` = BT.2020 NCL）
///   - `bit  [30]`（1 位）：`ycbcr_range`（`0` = Full，`1` = Limited）
///   - `bit  [31]`（1 位）：`chroma_siting`（`0` = Center，`1` = Left）
///
/// `total_blocks` 告诉解码器这一帧预期收到多少个非空 32×32 块，
/// 用于判断整帧是否到齐以及是否触发 partial decode。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceHeader {
    /// 显示宽度（`1..=16384`，码流中以 `width - 1` 编码于 14 位）。
    pub width: u32,
    /// 显示高度（`1..=16384`，码流中以 `height - 1` 编码于 14 位）。
    pub height: u32,
    /// 3 位回绕帧序号（`0..=7`，用于在乱序/丢包网络中区分相邻帧）。
    pub sequence: u8,
    /// 本帧实际发送的非空 32×32 块数量（24 位无符号整数；TDC 帧含 Intra/TDC/CLEAR 块总数）。
    pub total_blocks: u32,
    /// 是否为小波域时域差分帧（`false` = 全量关键帧 `code=0`，`true` = TDC 帧 `code=1`）。
    pub tdc: bool,
    /// 色度子采样方式（1 位）。
    pub chroma: ChromaSubsampling,
    /// 色彩原色标准（1 位）。
    pub color_primaries: ColorPrimaries,
    /// 光电传递函数（1 位）。
    pub transfer_function: TransferFunction,
    /// RGB ↔ YCbCr 转换矩阵（1 位）。
    pub ycbcr_transform: YcbcrTransform,
    /// YCbCr 量化范围（1 位）。
    pub ycbcr_range: YcbcrRange,
    /// 4:2:0 色度采样位置元数据（1 位）。
    pub chroma_siting: ChromaSiting,
}

impl SequenceHeader {
    /// 从 [`VideoInfo`] 构造全量帧（keyframe）sequence 头。
    ///
    /// `sequence` 会被截断到 3 位；`total_blocks` 在编码完成后才能确定，
    /// 因此调用方通常先完成块打包再构造最终头。
    pub fn new(info: &VideoInfo, sequence: u8, total_blocks: u32) -> Self {
        Self::with_tdc(info, sequence, total_blocks, false)
    }

    /// 从 [`VideoInfo`] 构造 sequence 头，可指定是否为小波域时域差分帧（`tdc = true`）。
    pub fn with_tdc(info: &VideoInfo, sequence: u8, total_blocks: u32, tdc: bool) -> Self {
        Self {
            width: info.width,
            height: info.height,
            // 只保留码流实际能表达的 3 位序号。
            sequence: sequence & 0x7,
            total_blocks,
            tdc,
            chroma: info.chroma,
            color_primaries: info.color_primaries,
            transfer_function: info.transfer_function,
            ycbcr_transform: info.ycbcr_transform,
            ycbcr_range: info.ycbcr_range,
            chroma_siting: info.chroma_siting,
        }
    }

    /// 还原成 [`VideoInfo`]（不包含 total_blocks/sequence 这类帧级字段）。
    pub fn info(&self) -> VideoInfo {
        VideoInfo {
            width: self.width,
            height: self.height,
            chroma: self.chroma,
            color_primaries: self.color_primaries,
            transfer_function: self.transfer_function,
            ycbcr_transform: self.ycbcr_transform,
            ycbcr_range: self.ycbcr_range,
            chroma_siting: self.chroma_siting,
        }
    }

    /// 按 v1 小端位域打包为 8 字节。
    ///
    /// 超出位宽的字段会被掩码截断（`width`/`height` 减 1 后截断为 14 位，
    /// `sequence` 截断为 3 位，`total_blocks` 截断为 24 位），且始终置 `extended = 1`。
    pub fn to_bytes(&self) -> [u8; SEQUENCE_HEADER_SIZE] {
        // word0：width_minus_1[13:0] | height_minus_1[27:14] | sequence[30:28] | extended[31]=1
        let width_minus_1 = self.width.saturating_sub(1) & 0x3fff;
        let height_minus_1 = self.height.saturating_sub(1) & 0x3fff;
        let word0 = width_minus_1
            | (height_minus_1 << 14)
            | (((self.sequence & 0x7) as u32) << 28)
            | (1 << 31);
        // word1：total_blocks[23:0] | code[25:24] | 6 个 1-bit 视频可用性标志[31:26]
        let code = if self.tdc {
            EXTENDED_CODE_TDC_FRAME
        } else {
            EXTENDED_CODE_START_OF_FRAME
        };
        let word1 = (self.total_blocks & 0x00ff_ffff)
            | ((code as u32) << 24)
            | ((self.chroma as u32) << 26)
            | ((self.color_primaries as u32) << 27)
            | ((self.transfer_function as u32) << 28)
            | ((self.ycbcr_transform as u32) << 29)
            | ((self.ycbcr_range as u32) << 30)
            | ((self.chroma_siting as u32) << 31);
        let mut out = [0u8; SEQUENCE_HEADER_SIZE];
        // 码流规范统一采用小端 32 位字。
        out[0..4].copy_from_slice(&word0.to_le_bytes());
        out[4..8].copy_from_slice(&word1.to_le_bytes());
        out
    }

    /// 解析 8 字节 sequence 头。
    ///
    /// 校验输入长度至少 8 字节、`extended` 位为 1，以及 `code` 等于
    /// [`EXTENDED_CODE_START_OF_FRAME`]；不满足时返回 [`Error::InvalidBitstream`]。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        // 不足 8 字节无法读取完整头。
        if bytes.len() < SEQUENCE_HEADER_SIZE {
            return Err(Error::InvalidBitstream("truncated sequence header"));
        }
        let word0 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let word1 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        // 非 extended 包属于普通 32×32 系数块头，不能当 sequence 头解析。
        if word0 >> 31 == 0 {
            return Err(Error::InvalidBitstream(
                "sequence header lacks extended bit",
            ));
        }
        // 定义 code=0（全量 start-of-frame）与 code=1（TDC 时域差分帧），其余 2..=3 保留。
        let code = ((word1 >> 24) & 0x3) as u8;
        let tdc = match code {
            EXTENDED_CODE_START_OF_FRAME => false,
            EXTENDED_CODE_TDC_FRAME => true,
            _ => return Err(Error::InvalidBitstream("unknown extended packet code")),
        };
        // 宽高在码流里存的是减一值（0..=16383 -> 1..=16384）。
        let width = (word0 & 0x3fff) + 1;
        let height = ((word0 >> 14) & 0x3fff) + 1;
        let sequence = ((word0 >> 28) & 0x7) as u8;
        let total_blocks = word1 & 0x00ff_ffff;
        // 下面六个视频可用性字段位于 word1[31:26]，各自占 1 位。
        let chroma = match (word1 >> 26) & 1 {
            0 => ChromaSubsampling::Chroma420,
            _ => ChromaSubsampling::Chroma444,
        };
        let color_primaries = match (word1 >> 27) & 1 {
            0 => ColorPrimaries::Srgb,
            _ => ColorPrimaries::Bt2020,
        };
        let transfer_function = match (word1 >> 28) & 1 {
            0 => TransferFunction::Srgb,
            _ => TransferFunction::Pq,
        };
        let ycbcr_transform = match (word1 >> 29) & 1 {
            0 => YcbcrTransform::Bt709,
            _ => YcbcrTransform::Bt2020,
        };
        let ycbcr_range = match (word1 >> 30) & 1 {
            0 => YcbcrRange::Full,
            _ => YcbcrRange::Limited,
        };
        let chroma_siting = match (word1 >> 31) & 1 {
            0 => ChromaSiting::Center,
            _ => ChromaSiting::Left,
        };
        Ok(Self {
            width,
            height,
            sequence,
            total_blocks,
            tdc,
            chroma,
            color_primaries,
            transfer_function,
            ycbcr_transform,
            ycbcr_range,
            chroma_siting,
        })
    }
}

/// 每个 32×32 系数块的 8 字节头（2 个小端 `u32`）。
///
/// # v1 位域排布（小端 `word0` = `bytes[0..4]`，`word1` = `bytes[4..8]`）
///
/// - `word0`:
///   - `bits [15:0]`（16 位）：`ballot`（块内 16 个 8×8 子块的非空位图，按 4×4 行优先，`bit (y*4 + x)` 对应子块 `(x, y)`）
///   - `bits [27:16]`（12 位）：`payload_words`（整个块包的 32 位字数，**包含本 8 字节头**，故字节长度 = `payload_words * 4`，4 字节对齐）
///   - `bits [30:28]`（3 位）：`sequence`（3 位回绕帧序号，与同帧 [`SequenceHeader::sequence`] 匹配）
///   - `bit  [31]`（1 位）：`extended`（普通系数块固定为 `0`；为 `1` 时表示该 8 字节实际为扩展头）
/// - `word1`:
///   - `bits [7:0]`（8 位）：`quant_code`（基础量化索引，已经过 RDO 调整，解码端据此恢复步长）
///   - `bits [31:8]`（24 位）：`block_index`（全局 32×32 块索引，映射到 [`crate::geometry::Geometry::blocks32`]）
///
/// 紧随块头之后的载荷由每个置位 `ballot` 子块对应的控制字与系数位流按 4 字节（32-bit word）对齐写出，
/// 网络层可直接按 `payload_words * 4` 切包而无需解析内部系数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockHeader {
    /// 16 个 8×8 子块的“非空”位图（16 位，按 4×4 行优先排列）。
    pub ballot: u16,
    /// 该 32×32 包的总 32 位字数（12 位，含 8 字节块头即至少 2 个字，对应字节数 `payload_words * 4`）。
    pub payload_words: u16,
    /// 3 位回绕帧序号（`0..=7`）。
    pub sequence: u8,
    /// 扩展包标志（普通系数块为 `false`；`true` 表示应改用 [`SequenceHeader::from_bytes`] 解析）。
    pub extended: bool,
    /// 8 位基础量化码（已叠加 RDO 的 `q` 偏移）。
    pub quant_code: u8,
    /// 全局 32×32 块索引（23 位 `word1[30:8]`，唯一确定该块所属分量、层级、子带与网格坐标）。
    pub block_index: u32,
    /// 时域差分标志（`word1[31]`）：`false` = 帧内覆写（`ballot == 0` 时为清零），`true` = 残差累加。
    pub is_tdc: bool,
}

impl BlockHeader {
    /// 构造普通帧内系数块头（`extended = false, is_tdc = false`）。
    ///
    /// `sequence` 会自动掩码截断到 3 位。
    pub fn new(
        ballot: u16,
        payload_words: u16,
        sequence: u8,
        quant_code: u8,
        block_index: u32,
    ) -> Self {
        Self::with_tdc(ballot, payload_words, sequence, quant_code, block_index, false)
    }

    /// 构造可指定 `is_tdc` 的系数块头（`extended = false`）。
    pub fn with_tdc(
        ballot: u16,
        payload_words: u16,
        sequence: u8,
        quant_code: u8,
        block_index: u32,
        is_tdc: bool,
    ) -> Self {
        Self {
            ballot,
            payload_words,
            sequence: sequence & 0x7,
            extended: false,
            quant_code,
            block_index: block_index & BLOCK_INDEX_MASK,
            is_tdc,
        }
    }

    /// 按小端位域打包为 8 字节。
    ///
    /// `payload_words` 截断为 12 位，`sequence` 截断为 3 位，`block_index` 截断为 23 位，`is_tdc` 占 `word1[31]`。
    pub fn to_bytes(&self) -> [u8; BLOCK_HEADER_SIZE] {
        // word0：ballot[15:0] | payload_words[27:16] | sequence[30:28] | extended[31]
        let word0 = (self.ballot as u32)
            | (((self.payload_words & 0x0fff) as u32) << 16)
            | (((self.sequence & 0x7) as u32) << 28)
            | ((self.extended as u32) << 31);
        // word1：quant_code[7:0] | block_index[30:8] | is_tdc[31]
        let word1 = (self.quant_code as u32)
            | ((self.block_index & BLOCK_INDEX_MASK) << 8)
            | ((self.is_tdc as u32) << 31);
        let mut out = [0u8; BLOCK_HEADER_SIZE];
        out[0..4].copy_from_slice(&word0.to_le_bytes());
        out[4..8].copy_from_slice(&word1.to_le_bytes());
        out
    }

    /// 解析 8 字节块头；输入不足 8 字节时返回 [`Error::InvalidBitstream`]。
    ///
    /// 注意：本函数不会拒绝 `extended == true` 的包头，调用方应先用 [`is_extended_header`]
    /// 或检查返回的 `header.extended` 字段来分流 sequence 头。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < BLOCK_HEADER_SIZE {
            return Err(Error::InvalidBitstream("truncated block header"));
        }
        let word0 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let word1 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        Ok(Self {
            ballot: (word0 & 0xffff) as u16,
            payload_words: ((word0 >> 16) & 0x0fff) as u16,
            sequence: ((word0 >> 28) & 0x7) as u8,
            extended: (word0 >> 31) != 0,
            quant_code: (word1 & 0xff) as u8,
            block_index: (word1 >> 8) & BLOCK_INDEX_MASK,
            is_tdc: (word1 >> 31) != 0,
        })
    }
}

/// PWV1 原始磁盘格式的全局头（固定 24 字节，8 字节对齐）。
///
/// # 24 字节磁盘布局（多字节整数字段均为小端）
///
/// | 字节偏移 | 长度 | 字段 | 说明 |
/// | --- | --- | --- | --- |
/// | `0..4` | 4 | `magic` | 固定 ASCII 字节 `b"PWV1"`（[`Self::MAGIC`]） |
/// | `4..12` | 8 | `sequence` | 复用 [`SequenceHeader`] 位域，但 `extended`/`sequence`/`total_blocks`/`code` 必须为 `0` |
/// | `12..16` | 4 | `frame_rate_num` | 帧率分子（`u32` LE） |
/// | `16..20` | 4 | `frame_rate_den` | 帧率分母（`u32` LE；`0` 表示帧间无时间关系） |
/// | `20` | 1 | `reference_bit_depth` | 参考位深：仅允许 `0`（未指定/任意精度）、`8`、`10`、`16` |
/// | `21` | 1 | `header_version` | 头部版本号，v1 固定为 `1` |
/// | `22..24` | 2 | `reserved` | 对齐填充字节，必须全为 `0` |
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pwv1Header {
    /// 复用 sequence 头来描述静态尺寸与色彩信息（磁盘序列化时帧级字段会被清零）。
    pub sequence: SequenceHeader,
    /// 帧率分子（如 60、30000）。
    pub frame_rate_num: u32,
    /// 帧率分母（如 1、1001）；`0` 表示帧之间没有时间关系（静帧序列）。
    pub frame_rate_den: u32,
    /// 参考位深：`0`（任意精度）、`8`、`10` 或 `16`。
    pub reference_bit_depth: u8,
}

impl Pwv1Header {
    /// 全局头固定字节数（24 字节）。
    pub const SIZE: usize = 24;
    /// 文件魔数 `PWV1`（按字节顺序存储为 `[0x50, 0x57, 0x56, 0x31]`）。
    pub const MAGIC: [u8; 4] = *b"PWV1";

    /// 构造 PWV1 全局头；`sequence` 与 `total_blocks` 初始化为 0（写入时亦会强制清零）。
    pub fn new(
        info: &VideoInfo,
        frame_rate_num: u32,
        frame_rate_den: u32,
        reference_bit_depth: u8,
    ) -> Self {
        Self {
            sequence: SequenceHeader::new(info, 0, 0),
            frame_rate_num,
            frame_rate_den,
            reference_bit_depth,
        }
    }

    /// 打包为 24 字节 PWV1 磁盘头。
    ///
    /// 会按规范清除内嵌 `sequence` 头中的 `extended`/`sequence`/`total_blocks`/`code` 位，
    /// 写入固定版本号 `1` 并将末尾 2 字节保留位保持为 `0`。
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        // offset 0..4：固定魔数 "PWV1"，用于文件类型识别。
        out[0..4].copy_from_slice(&Self::MAGIC);
        let mut sequence = self.sequence.to_bytes();
        // offset 4..12：PWV1 规定 extended/sequence/total_blocks/code 必须为 0：
        // - word0 保留 bits[27:0]（宽/高减一），清零 bit31（extended）和 bits[30:28]（sequence）；
        // - word1 保留 bits[31:26]（6 个色彩/采样标志位），清零 bits[25:0]（code 与 total_blocks）。
        let mut word0 = u32::from_le_bytes(sequence[0..4].try_into().unwrap());
        word0 &= 0x0fff_ffff;
        sequence[0..4].copy_from_slice(&word0.to_le_bytes());
        let mut word1 = u32::from_le_bytes(sequence[4..8].try_into().unwrap());
        word1 &= 0xfc00_0000;
        sequence[4..8].copy_from_slice(&word1.to_le_bytes());
        out[4..12].copy_from_slice(&sequence);
        // offset 12..20：小端帧率分子与分母。
        out[12..16].copy_from_slice(&self.frame_rate_num.to_le_bytes());
        out[16..20].copy_from_slice(&self.frame_rate_den.to_le_bytes());
        // offset 20：参考位深；offset 21：header_version 固定为 1；offset 22..24 保持 0 填充。
        out[20] = self.reference_bit_depth;
        out[21] = 1;
        out
    }

    /// 解析 24 字节 PWV1 全局头。
    ///
    /// 严格校验长度、魔数 `PWV1`、版本号为 `1`、末尾 2 字节保留位为 `0`、
    /// 参考位深合法，以及内嵌 sequence 头的保留字段全为 `0`。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < Self::SIZE {
            return Err(Error::InvalidBitstream("truncated PWV1 header"));
        }
        if bytes[0..4] != Self::MAGIC {
            return Err(Error::InvalidBitstream("bad PWV1 magic"));
        }
        // header_version 必须为 1。
        if bytes[21] != 1 {
            return Err(Error::InvalidBitstream("unsupported PWV1 header version"));
        }
        // offset 22..24 的 2 字节保留填充必须为 0，确保前向兼容校验严格。
        if bytes[22] != 0 || bytes[23] != 0 {
            return Err(Error::InvalidBitstream("PWV1 reserved bytes are not zero"));
        }
        Self::validate_bit_depth(bytes[20])?;
        let mut sequence_bytes = [0u8; 8];
        sequence_bytes.copy_from_slice(&bytes[4..12]);
        // 磁盘头里 extended 位被清零；在副本上临时置回 bit31，
        // 以便复用 SequenceHeader::from_bytes 解析尺寸、色彩标志并校验 code == 0。
        sequence_bytes[3] |= 0x80;
        let sequence = SequenceHeader::from_bytes(&sequence_bytes)?;
        // 再次确认磁盘头里被保留的 sequence、total_blocks 与 code 字段确实为 0。
        if sequence.sequence != 0 || sequence.total_blocks != 0 || sequence.tdc {
            return Err(Error::InvalidBitstream(
                "PWV1 reserved sequence fields are not zero",
            ));
        }
        Ok(Self {
            sequence,
            frame_rate_num: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            frame_rate_den: u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            reference_bit_depth: bytes[20],
        })
    }

    /// 校验 PWV1 参考位深：仅允许 `0`（任意精度）、`8`、`10`、`16`。
    fn validate_bit_depth(value: u8) -> Result<()> {
        if matches!(value, 0 | 8 | 10 | 16) {
            Ok(())
        } else {
            Err(Error::InvalidBitstream("invalid PWV1 reference bit depth"))
        }
    }
}

/// 解析一个 8 字节块头；等价于 [`BlockHeader::from_bytes`]，便于外部代码表达意图。
pub fn parse_block_header(data: &[u8]) -> Result<BlockHeader> {
    BlockHeader::from_bytes(data)
}

/// 快速判断至少 4 字节的前缀是否属于 extended 包（如 sequence 头）。
///
/// `extended` 标志位于小端 `word0` 的 bit 31，即字节流中第 4 个字节 `data[3]` 的最高位（`0x80`）。
/// 长度不足 4 字节时返回 `false`。
pub fn is_extended_header(data: &[u8]) -> bool {
    data.len() >= 4 && (data[3] & 0x80) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// sequence 头必须能完整往返所有字段。
    #[test]
    fn sequence_header_roundtrip() {
        let info = VideoInfo {
            width: 1920,
            height: 1080,
            chroma: ChromaSubsampling::Chroma444,
            color_primaries: ColorPrimaries::Bt2020,
            transfer_function: TransferFunction::Pq,
            ycbcr_transform: YcbcrTransform::Bt2020,
            ycbcr_range: YcbcrRange::Limited,
            chroma_siting: ChromaSiting::Left,
        };
        let header = SequenceHeader::new(&info, 6, 1234);
        let bytes = header.to_bytes();
        // extended 位应位于第 4 字节最高位。
        assert_eq!(bytes[3] & 0x80, 0x80);
        let parsed = SequenceHeader::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.width, 1920);
        assert_eq!(parsed.height, 1080);
        assert_eq!(parsed.sequence, 6);
        assert_eq!(parsed.total_blocks, 1234);
        assert_eq!(parsed.chroma, ChromaSubsampling::Chroma444);
        assert_eq!(parsed.color_primaries, ColorPrimaries::Bt2020);
        assert_eq!(parsed.transfer_function, TransferFunction::Pq);
        assert_eq!(parsed.ycbcr_transform, YcbcrTransform::Bt2020);
        assert_eq!(parsed.ycbcr_range, YcbcrRange::Limited);
        assert_eq!(parsed.chroma_siting, ChromaSiting::Left);
    }

    /// 块头的 ballot/payload_words/序号/索引都必须往返。
    #[test]
    fn block_header_roundtrip() {
        let header = BlockHeader::new(0xabcd, 300, 6, 0x9a, 0x12_3456);
        let parsed = BlockHeader::from_bytes(&header.to_bytes()).unwrap();
        assert_eq!(parsed.ballot, 0xabcd);
        assert_eq!(parsed.payload_words, 300);
        assert_eq!(parsed.sequence, 6);
        assert!(!parsed.extended);
        assert_eq!(parsed.quant_code, 0x9a);
        assert_eq!(parsed.block_index, 0x12_3456);
        assert!(!parsed.is_tdc);

        // TDC 块头与 SequenceHeader::with_tdc 往返验证。
        let tdc_blk = BlockHeader::with_tdc(0x00ff, 42, 3, 0x55, 0x7f_1234, true);
        let parsed_tdc = BlockHeader::from_bytes(&tdc_blk.to_bytes()).unwrap();
        assert_eq!(parsed_tdc.ballot, 0x00ff);
        assert_eq!(parsed_tdc.payload_words, 42);
        assert_eq!(parsed_tdc.sequence, 3);
        assert_eq!(parsed_tdc.quant_code, 0x55);
        assert_eq!(parsed_tdc.block_index, 0x7f_1234);
        assert!(parsed_tdc.is_tdc);

        let info = VideoInfo::new(1920, 1080, ChromaSubsampling::Chroma420);
        let tdc_seq = SequenceHeader::with_tdc(&info, 5, 777, true);
        let parsed_seq = SequenceHeader::from_bytes(&tdc_seq.to_bytes()).unwrap();
        assert!(parsed_seq.tdc);
        assert_eq!(parsed_seq.total_blocks, 777);
        assert_eq!(parsed_seq.sequence, 5);
    }

    /// PWV1 磁盘头里的保留字段必须被清零。
    #[test]
    fn pwv1_reserved_bits_are_zero() {
        let info = VideoInfo::new(640, 360, ChromaSubsampling::Chroma420);
        let mut sequence = SequenceHeader::new(&info, 5, 99);
        sequence.width = 640;
        let header = Pwv1Header {
            sequence,
            frame_rate_num: 60,
            frame_rate_den: 1,
            reference_bit_depth: 8,
        };
        let bytes = header.to_bytes();
        let word0 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let word1 = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(word0 >> 28, 0, "sequence/extended must be zero");
        assert_eq!(word1 & 0x00ff_ffff, 0, "total_blocks must be zero");
        assert_eq!((word1 >> 24) & 0x3, 0, "code must be zero");
        let parsed = Pwv1Header::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.sequence.width, 640);
        assert_eq!(parsed.frame_rate_num, 60);
        assert_eq!(parsed.reference_bit_depth, 8);
    }
}
