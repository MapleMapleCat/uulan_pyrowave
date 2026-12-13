//! 基础图像格式与平面容器。
//!
//! 帧平面统一采用 8-bit `u8` 紧密行优先存储，直通 Vulkan `R8_UNORM` 2D 纹理，
//! 避免 CPU 侧 `u8 ↔ f32` 转换和 4× 内存带宽开销。

use crate::error::{Error, Result};

/// PyroWave v1 允许的最大图像边长（14 位 `width_minus_1` 字段）。
pub const MAX_IMAGE_DIMENSION: u32 = 1 << 14;

/// 色度采样方式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ChromaSubsampling {
    /// 4:2:0：Cb/Cr 在水平和垂直方向各减半。
    #[default]
    Chroma420 = 0,
    /// 4:4:4：三个分量分辨率相同。
    Chroma444 = 1,
}

impl ChromaSubsampling {
    /// 计算色度平面的宽高。
    ///
    /// 4:2:0 返回 `(width / 2, height / 2)`；4:4:4 原样返回。
    /// 调用方需保证 4:2:0 的尺寸为偶数。
    pub fn chroma_dimensions(self, width: u32, height: u32) -> (u32, u32) {
        // 4:2:0 的色度平面在两个方向都减半，4:4:4 不变。
        match self {
            Self::Chroma420 => (width / 2, height / 2),
            Self::Chroma444 => (width, height),
        }
    }

    /// 是否为 4:2:0。
    pub fn is_420(self) -> bool {
        matches!(self, Self::Chroma420)
    }
}

/// 色度采样点相对亮度像素的位置（仅作为码流元数据，不影响系数解码）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ChromaSiting {
    /// 色度采样位于 2x2 亮度块中心。
    #[default]
    Center = 0,
    /// 色度采样与左侧亮度像素对齐。
    Left = 1,
}

/// YCbCr 量化范围。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum YcbcrRange {
    /// Full range：Y/Cb/Cr 使用完整 `[0, 1]`。
    #[default]
    Full = 0,
    /// Limited range：典型为 16–235 / 16–240。
    Limited = 1,
}

/// 色彩原色（与传递函数、YCbCr 矩阵分开保存）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ColorPrimaries {
    /// sRGB / BT.709 原色。
    #[default]
    Srgb = 0,
    /// BT.2020 原色（HDR10 常见）。
    Bt2020 = 1,
}

/// 传递函数。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum TransferFunction {
    /// sRGB / BT.709 伽马。
    #[default]
    Srgb = 0,
    /// PQ（SMPTE ST 2084）。
    Pq = 1,
}

/// RGB → YCbCr 使用的矩阵。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum YcbcrTransform {
    /// BT.709 非恒定亮度矩阵。
    #[default]
    Bt709 = 0,
    /// BT.2020 非恒定亮度（NCL）矩阵。
    Bt2020 = 1,
}

/// 一个视频序列的静态描述。
///
/// 这些字段由每帧的 start-of-frame 头携带，在同一个 sequence 内不得变化。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoInfo {
    /// 显示宽度（1..=16384）。
    pub width: u32,
    /// 显示高度（1..=16384）。
    pub height: u32,
    /// 色度采样方式。
    pub chroma: ChromaSubsampling,
    /// 色彩原色。
    pub color_primaries: ColorPrimaries,
    /// 传递函数。
    pub transfer_function: TransferFunction,
    /// YCbCr 矩阵。
    pub ycbcr_transform: YcbcrTransform,
    /// 量化范围。
    pub ycbcr_range: YcbcrRange,
    /// 色度采样位置。
    pub chroma_siting: ChromaSiting,
}

impl VideoInfo {
    /// 以最常用的 SDR 默认值创建序列描述。
    ///
    /// 默认使用 sRGB/BT.709、full range、中心色度采样。
    pub fn new(width: u32, height: u32, chroma: ChromaSubsampling) -> Self {
        // 这里只填默认元数据；调用方可在返回后按片源修改 HDR/limited 等字段。
        Self {
            width,
            height,
            chroma,
            color_primaries: ColorPrimaries::Srgb,
            transfer_function: TransferFunction::Srgb,
            ycbcr_transform: YcbcrTransform::Bt709,
            ycbcr_range: YcbcrRange::Full,
            chroma_siting: ChromaSiting::Center,
        }
    }

    /// 校验尺寸和色度采样约束。
    ///
    /// PyroWave v1 把宽高限制在 14 位字段范围内；4:2:0 要求宽高都为偶数，
    /// 否则色度平面无法按半分辨率对齐。
    pub fn validate(&self) -> Result<()> {
        // 尺寸不能为 0，否则后续对齐和 DWT 都无意义。
        if self.width == 0 || self.height == 0 {
            return Err(Error::InvalidConfig(
                "width and height must be non-zero".into(),
            ));
        }
        // 码流头只有 14 位 width_minus_1 / height_minus_1。
        if self.width > MAX_IMAGE_DIMENSION || self.height > MAX_IMAGE_DIMENSION {
            return Err(Error::InvalidConfig(format!(
                "dimensions {}x{} exceed the PyroWave limit of {MAX_IMAGE_DIMENSION}",
                self.width, self.height
            )));
        }
        // 4:2:0 的色度平面尺寸是 floor(width/2)，因此必须保证能整除。
        if self.chroma.is_420() && (!self.width.is_multiple_of(2) || !self.height.is_multiple_of(2))
        {
            return Err(Error::InvalidConfig(
                "4:2:0 requires even width and height".into(),
            ));
        }
        Ok(())
    }

    /// 返回色度平面尺寸。
    pub fn chroma_dimensions(&self) -> (u32, u32) {
        self.chroma.chroma_dimensions(self.width, self.height)
    }
}

/// 单个 8-bit 无符号平面（`0..=255`）。
///
/// `data` 按行优先紧密排列，长度必须等于 `width * height`。
#[derive(Clone, Debug, Default)]
pub struct Plane {
    /// 平面宽度（样本数）。
    pub width: usize,
    /// 平面高度（行数）。
    pub height: usize,
    /// 行优先的 8-bit 样本。
    pub data: Vec<u8>,
}

impl Plane {
    /// 创建全零平面。
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; width * height],
        }
    }

    /// 用已有的 `Vec<u8>` 创建平面，并校验长度。
    pub fn with_data(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        if data.len() != width * height {
            return Err(Error::InvalidFrame(format!(
                "plane is {} samples, expected {}x{} = {}",
                data.len(),
                width,
                height,
                width * height
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// 从带行跨距的 8 位无符号切片复制构造紧密平面。
    ///
    /// `stride` 是源数据每行的字节数，允许大于 `width`。
    pub fn from_u8(width: usize, height: usize, stride: usize, data: &[u8]) -> Result<Self> {
        if width == 0 || height == 0 || stride < width || data.len() < stride * height {
            return Err(Error::InvalidFrame("invalid u8 plane geometry".into()));
        }
        let mut out = vec![0u8; width * height];
        if stride == width {
            out.copy_from_slice(&data[..width * height]);
        } else {
            for y in 0..height {
                let src = &data[y * stride..y * stride + width];
                let dst = &mut out[y * width..(y + 1) * width];
                dst.copy_from_slice(src);
            }
        }
        Ok(Self {
            width,
            height,
            data: out,
        })
    }

    /// 复制为 8 位样本向量。
    pub fn to_u8(&self) -> Vec<u8> {
        self.data.clone()
    }

    /// 读取一个样本；调用方必须保证坐标在范围内。
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.width + x]
    }

    /// 读取一个样本；越界时返回 0。
    #[inline]
    pub fn get_or_zero(&self, x: usize, y: usize) -> u8 {
        if x < self.width && y < self.height {
            self.data[y * self.width + x]
        } else {
            0
        }
    }
}

/// 三个 8-bit YCbCr 平面。
///
/// 色度平面尺寸由 [`VideoInfo::chroma`] 决定；4:2:0 时是亮度的一半。
#[derive(Clone, Debug)]
pub struct YcbcrFrame {
    /// 该帧的静态描述。
    pub info: VideoInfo,
    /// 顺序固定为 Y、Cb、Cr。
    pub planes: [Plane; 3],
}

impl YcbcrFrame {
    /// 构造并校验一帧。
    pub fn new(info: VideoInfo, planes: [Plane; 3]) -> Result<Self> {
        let frame = Self { info, planes };
        // 构造即校验，避免把尺寸不一致的帧传入编码器。
        frame.validate()?;
        Ok(frame)
    }

    /// 校验亮度/色度平面尺寸与 `info` 一致。
    pub fn validate(&self) -> Result<()> {
        self.info.validate()?;
        let width = self.info.width as usize;
        let height = self.info.height as usize;
        // 亮度必须是全分辨率。
        if self.planes[0].width != width || self.planes[0].height != height {
            return Err(Error::InvalidFrame(format!(
                "luma plane is {}x{}, expected {width}x{height}",
                self.planes[0].width, self.planes[0].height
            )));
        }
        // 两个色度平面共享同一组期望尺寸。
        let (cw, ch) = self.info.chroma_dimensions();
        for (index, plane) in self.planes.iter().enumerate().skip(1) {
            if plane.width != cw as usize || plane.height != ch as usize {
                return Err(Error::InvalidFrame(format!(
                    "plane {index} is {}x{}, expected {cw}x{ch}",
                    plane.width, plane.height
                )));
            }
        }
        Ok(())
    }

    /// 按分量索引取平面（0=Y，1=Cb，2=Cr）。
    pub fn plane(&self, component: usize) -> &Plane {
        &self.planes[component]
    }

    /// 从 NV12 图像构造一帧（仅 4:2:0）。
    ///
    /// `y` 是亮度平面；`uv` 是 Cb/Cr 交错平面，每行 `width / 2` 组
    /// `(Cb, Cr)`。两个平面都允许 stride 大于逻辑宽度。
    pub fn from_nv12(
        info: VideoInfo,
        y: &[u8],
        y_stride: usize,
        uv: &[u8],
        uv_stride: usize,
    ) -> Result<Self> {
        // NV12 的定义就是 4:2:0；4:4:4 请走平面接口。
        if !info.chroma.is_420() {
            return Err(Error::Unsupported("NV12 requires 4:2:0 chroma"));
        }
        let width = info.width as usize;
        let height = info.height as usize;
        let (cw, ch) = info.chroma_dimensions();
        let cw = cw as usize;
        let ch = ch as usize;
        // UV 每行有 cw 组，每组 2 字节；stride 至少要容纳一整行。
        if uv_stride < cw * 2 || uv.len() < uv_stride * ch {
            return Err(Error::InvalidFrame("invalid NV12 chroma geometry".into()));
        }

        // 亮度直接复用 u8 平面复制。
        let luma = Plane::from_u8(width, height, y_stride, y)?;
        let mut cb = Plane::new(cw, ch);
        let mut cr = Plane::new(cw, ch);
        // 把交错的 UV 拆成两个独立 8-bit 色度平面。
        for row in 0..ch {
            let src_row = &uv[row * uv_stride..row * uv_stride + cw * 2];
            let cb_row = &mut cb.data[row * cw..(row + 1) * cw];
            let cr_row = &mut cr.data[row * cw..(row + 1) * cw];
            for col in 0..cw {
                cb_row[col] = src_row[col * 2];
                cr_row[col] = src_row[col * 2 + 1];
            }
        }
        Self::new(info, [luma, cb, cr])
    }

    /// 转换为 NV12（仅 4:2:0）。
    ///
    /// 返回 `(亮度平面, 交错 Cb/Cr 平面)`，两个平面都是紧密行优先布局。
    pub fn to_nv12(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        self.validate()?;
        if !self.info.chroma.is_420() {
            return Err(Error::Unsupported("NV12 requires 4:2:0 chroma"));
        }
        let luma = self.planes[0].data.clone();
        let cw = self.planes[1].width;
        let ch = self.planes[1].height;
        let mut uv = vec![0u8; cw * ch * 2];
        for (dst, (&cb, &cr)) in uv
            .chunks_exact_mut(2)
            .zip(self.planes[1].data.iter().zip(&self.planes[2].data))
        {
            dst[0] = cb;
            dst[1] = cr;
        }
        Ok((luma, uv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 验证 NV12 拆分/重组在 8 位整数域完全可逆。
    #[test]
    fn nv12_roundtrip() {
        let info = VideoInfo::new(64, 48, ChromaSubsampling::Chroma420);
        let y: Vec<u8> = (0..64 * 48).map(|i| (i * 7 % 256) as u8).collect();
        let uv: Vec<u8> = (0..32 * 24 * 2).map(|i| (i * 11 % 256) as u8).collect();
        let frame = YcbcrFrame::from_nv12(info, &y, 64, &uv, 64).unwrap();
        let (y2, uv2) = frame.to_nv12().unwrap();
        assert_eq!(y, y2);
        assert_eq!(uv, uv2);
    }
}
