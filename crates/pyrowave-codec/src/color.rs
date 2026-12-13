//! RGB ↔ YCbCr 颜色空间转换与重采样边界。
//!
//! 编解码器内部统一处理 8-bit 平面 YCbCr（[`YcbcrFrame`]）；本模块负责采集端
//! RGB(A)/BGR(A) 到 YCbCr 的打包转换，以及解码端 YCbCr 到 RGB8 的还原。
//! 若源/目标是半平面 NV12（4:2:0），请直接使用 [`YcbcrFrame::from_nv12`] 与
//! [`YcbcrFrame::to_nv12`]。
//!
//! # 矩阵标准（NCL 非恒定亮度）
//!
//! PyroWave v1 码流头仅用 1 位编码矩阵，支持两种现代广播/HDR 标准（不包含传统标清 BT.601
//! `Kr=0.299, Kg=0.587, Kb=0.114`）：
//! - **BT.709**（[`YcbcrTransform::Bt709`]）：`Kr = 0.2126`, `Kg = 0.7152`, `Kb = 0.0722`；
//! - **BT.2020 NCL**（[`YcbcrTransform::Bt2020`]）：`Kr = 0.2627`, `Kg = 0.6780`, `Kb = 0.0593`。
//!
//! # 量化范围（Range）与 4:2:0 色度采样位置（Siting）
//!
//! - **Full range**：`Y ∈ [0, 1]`，`Cb/Cr ∈ [0, 1]`（中性灰在 `0.5`）；
//! - **Limited range**：按标称位深 `bits ∈ 8..=16`（步进 `shift = 1 << (bits - 8)`）将
//!   `Y` 映射到 `[16, 235] * shift / (2^bits - 1)`，将 `Cb/Cr` 映射到以 `128 * shift`
//!   为中心、总跨度 `224 * shift`（即 `[16, 240] * shift`）的归一化区间；
//! - **4:2:0 色度采样**：[`RgbFrameRef::to_ycbcr`] 对每个 2×2 像素块取平均，
//!   [`YcbcrFrame::to_rgb8`] 以 `(x + 0.5) * 0.5 - 0.5` 做双线性上采样，二者均对应
//!   [`crate::format::ChromaSiting::Center`]（2×2 亮度块中心）。

use crate::error::{Error, Result};
use crate::format::{
    ChromaSubsampling, Plane, TransferFunction, VideoInfo, YcbcrFrame, YcbcrRange, YcbcrTransform,
};

/// 8 位 RGB(A) 像素在内存中的通道字节顺序。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RgbOrder {
    /// 字节顺序为 `R, G, B`（`bpp = 3`）或 `R, G, B, A`（`bpp = 4`）。
    #[default]
    Rgb,
    /// 字节顺序为 `B, G, R`（`bpp = 3`）或 `B, G, R, A`（`bpp = 4`，Windows DXGI/GDI 采集常见）。
    Bgr,
}

/// RGB ↔ YCbCr 颜色转换参数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorOptions {
    /// RGB ↔ YCbCr 非恒定亮度矩阵（BT.709 或 BT.2020 NCL）。
    pub transform: YcbcrTransform,
    /// 量化范围（Full 或 Limited）。
    pub range: YcbcrRange,
    /// 标称位深（钳制到 `8..=16`），仅在 [`YcbcrRange::Limited`] 下用于计算偏移与缩放常量。
    pub bit_depth: u8,
}

impl Default for ColorOptions {
    /// 默认 SDR 参数：BT.709 矩阵、Full range、8 位标称位深。
    fn default() -> Self {
        Self {
            transform: YcbcrTransform::Bt709,
            range: YcbcrRange::Full,
            bit_depth: 8,
        }
    }
}

impl ColorOptions {
    /// 从 [`VideoInfo`] 提取矩阵与量化范围；`bit_depth` 默认置为 8（HDR10 场景可按需改为 10）。
    pub fn from_info(info: &VideoInfo) -> Self {
        Self {
            transform: info.ycbcr_transform,
            range: info.ycbcr_range,
            bit_depth: 8,
        }
    }
}

/// 借用的 8 位打包 RGB/RGBA/BGR/BGRA 图像视图。
///
/// 支持带行对齐填充的 `stride`（`stride >= width * bpp`），转换时仅读取前 3 个颜色通道，
/// 当 `bpp == 4` 时第 4 字节（Alpha/填充通道）会被忽略。
#[derive(Clone, Copy, Debug)]
pub struct RgbFrameRef<'a> {
    /// 图像宽度（像素）。
    pub width: usize,
    /// 图像高度（像素）。
    pub height: usize,
    /// 每行字节跨距（允许大于 `width * bpp`）。
    pub stride: usize,
    /// 每像素字节数：仅支持 `3`（RGB/BGR）或 `4`（RGBA/BGRA）。
    pub bpp: usize,
    /// 内存通道顺序。
    pub order: RgbOrder,
    /// 原始交错像素字节切片，长度至少为 `stride * height`。
    pub data: &'a [u8],
}

impl<'a> RgbFrameRef<'a> {
    /// 校验宽高、`stride`、`bpp` 与切片长度并构造借用视图。
    ///
    /// 几何非法时返回 [`Error::InvalidFrame`]，通道数非 3/4 时返回 [`Error::Unsupported`]。
    pub fn new(
        width: usize,
        height: usize,
        stride: usize,
        bpp: usize,
        order: RgbOrder,
        data: &'a [u8],
    ) -> Result<Self> {
        // stride 至少覆盖一行；数据长度至少覆盖所有行。
        if width == 0 || height == 0 || stride < width * bpp || data.len() < stride * height {
            return Err(Error::InvalidFrame("invalid RGB image geometry".into()));
        }
        // 只支持 3 字节 RGB/BGR 与 4 字节 RGBA/BGRA。
        if bpp != 3 && bpp != 4 {
            return Err(Error::Unsupported("RGB images must have 3 or 4 channels"));
        }
        Ok(Self {
            width,
            height,
            stride,
            bpp,
            order,
            data,
        })
    }

    /// 按 [`Self::order`] 解包单个像素 `(x, y)`，并归一化到 `[0.0, 1.0]`。
    #[inline]
    fn pixel(&self, x: usize, y: usize) -> (f32, f32, f32) {
        let base = y * self.stride + x * self.bpp;
        // 按通道顺序取出 R/G/B；若 bpp == 4，第 4 字节 alpha 忽略不参与转换。
        let (r, g, b) = match self.order {
            RgbOrder::Rgb => (self.data[base], self.data[base + 1], self.data[base + 2]),
            RgbOrder::Bgr => (self.data[base + 2], self.data[base + 1], self.data[base]),
        };
        let inv = 1.0 / 255.0;
        (r as f32 * inv, g as f32 * inv, b as f32 * inv)
    }

    /// 转换为平面 8-bit [`YcbcrFrame`]。
    ///
    /// - 亮度 `Y` 始终逐像素计算；
    /// - `4:4:4`：色度 `Cb`/`Cr` 逐像素计算；
    /// - `4:2:0`：要求宽高均为偶数，对每个 2×2 像素块先求 RGB 均值再做矩阵转换，
    ///   色度采样位置对应 [`crate::format::ChromaSiting::Center`]。
    ///
    /// 返回帧的 [`VideoInfo`] 会自动填入 `options.transform` 与 `options.range`。
    pub fn to_ycbcr(&self, chroma: ChromaSubsampling, options: ColorOptions) -> Result<YcbcrFrame> {
        // 4:2:0 不能处理奇数尺寸。
        if chroma.is_420() && (!self.width.is_multiple_of(2) || !self.height.is_multiple_of(2)) {
            return Err(Error::InvalidFrame(
                "4:2:0 requires even image dimensions".into(),
            ));
        }
        let mut info = VideoInfo::new(self.width as u32, self.height as u32, chroma);
        info.ycbcr_transform = options.transform;
        info.ycbcr_range = options.range;

        // 亮度始终逐像素计算并量化到 8-bit。
        let mut y_plane = Plane::new(self.width, self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                let (r, g, b) = self.pixel(x, y);
                let (luma, _, _) = rgb_to_ycbcr(r, g, b, options);
                y_plane.data[y * self.width + x] = quantize_unit(luma);
            }
        }

        let (cw, ch) = info.chroma_dimensions();
        let cw = cw as usize;
        let ch = ch as usize;
        let mut cb_plane = Plane::new(cw, ch);
        let mut cr_plane = Plane::new(cw, ch);

        match chroma {
            ChromaSubsampling::Chroma444 => {
                // 4:4:4：色度与亮度同分辨率。
                for y in 0..self.height {
                    for x in 0..self.width {
                        let (r, g, b) = self.pixel(x, y);
                        let (_, cb, cr) = rgb_to_ycbcr(r, g, b, options);
                        cb_plane.data[y * cw + x] = quantize_unit(cb);
                        cr_plane.data[y * cw + x] = quantize_unit(cr);
                    }
                }
            }
            ChromaSubsampling::Chroma420 => {
                // 4:2:0：对每个 2x2 亮度块求平均，再转换到色度。
                for cy in 0..ch {
                    for cx in 0..cw {
                        let mut r = 0.0f32;
                        let mut g = 0.0f32;
                        let mut b = 0.0f32;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let (pr, pg, pb) = self.pixel(cx * 2 + dx, cy * 2 + dy);
                                r += pr;
                                g += pg;
                                b += pb;
                            }
                        }
                        // 平均后仍为线性 RGB，再走同一个矩阵。
                        let (_, cb, cr) = rgb_to_ycbcr(r * 0.25, g * 0.25, b * 0.25, options);
                        cb_plane.data[cy * cw + cx] = quantize_unit(cb);
                        cr_plane.data[cy * cw + cx] = quantize_unit(cr);
                    }
                }
            }
        }

        YcbcrFrame::new(info, [y_plane, cb_plane, cr_plane])
    }
}

/// 拥有所有权的 8 位紧密 RGB 图像（固定 `R, G, B` 三通道交错，无行填充）。
#[derive(Clone, Debug)]
pub struct RgbImage8 {
    /// 图像宽度（像素）。
    pub width: usize,
    /// 图像高度（像素）。
    pub height: usize,
    /// 紧密行优先 RGB 三通道交错数据，长度为 `width * height * 3`。
    pub data: Vec<u8>,
}

impl YcbcrFrame {
    /// 把平面 YCbCr 帧转换为 8 位紧密 RGB 图像（[`RgbImage8`]）。
    ///
    /// - `4:4:4`：直接逐像素查表转换；
    /// - `4:2:0`：按中心色度采样位置（[`crate::format::ChromaSiting::Center`]）对 `Cb`/`Cr`
    ///   做双线性上采样，即将亮度像素中心 `(x + 0.5, y + 0.5)` 映射到色度采样网格坐标
    ///   `((x + 0.5) * 0.5 - 0.5, (y + 0.5) * 0.5 - 0.5)` 后插值（边缘钳制）。
    pub fn to_rgb8(&self, options: ColorOptions) -> Result<RgbImage8> {
        self.validate()?;
        let width = self.info.width as usize;
        let height = self.info.height as usize;
        let mut data = vec![0u8; width * height * 3];
        let chroma_420 = self.info.chroma.is_420();

        for y in 0..height {
            for x in 0..width {
                let luma = self.planes[0].data[y * width + x] as f32 / 255.0;
                let (cb, cr) = if chroma_420 {
                    // 4:2:0 的色度采样中心落在 2x2 亮度块中心：
                    // (x+0.5)/2 - 0.5 把亮度坐标映射到色度坐标。
                    let cx = (x as f32 + 0.5) * 0.5 - 0.5;
                    let cy = (y as f32 + 0.5) * 0.5 - 0.5;
                    (
                        sample_bilinear(&self.planes[1], cx, cy),
                        sample_bilinear(&self.planes[2], cx, cy),
                    )
                } else {
                    (
                        self.planes[1].data[y * width + x] as f32 / 255.0,
                        self.planes[2].data[y * width + x] as f32 / 255.0,
                    )
                };
                let (r, g, b) = ycbcr_to_rgb(luma, cb, cr, options);
                let base = (y * width + x) * 3;
                // RGB 输出固定三通道交错。
                data[base] = quantize_unit(r);
                data[base + 1] = quantize_unit(g);
                data[base + 2] = quantize_unit(b);
            }
        }

        Ok(RgbImage8 {
            width,
            height,
            data,
        })
    }
}

/// 把 `[0.0, 1.0]` 归一化浮点值钳制并四舍五入量化为 8 位无符号整数（`0..=255`）。
#[inline]
fn quantize_unit(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

/// 在 8-bit 平面坐标 `(x, y)` 处执行双线性采样，返回归一化 `[0.0, 1.0]` 值。
///
/// 越界采样点采用边缘钳制（clamp-to-edge），防止图像四边色度渗黑或越界；
/// 空平面退化为中性灰 `0.5`。
fn sample_bilinear(plane: &Plane, x: f32, y: f32) -> f32 {
    // 空平面返回中点灰，避免后续除零/越界。
    if plane.width == 0 || plane.height == 0 {
        return 0.5;
    }
    let x0 = x.floor() as isize;
    let y0 = y.floor() as isize;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    // 四个相邻采样点均钳制到 [0, width-1] × [0, height-1]。
    let sample = |sx: isize, sy: isize| -> f32 {
        let sx = sx.clamp(0, plane.width as isize - 1) as usize;
        let sy = sy.clamp(0, plane.height as isize - 1) as usize;
        plane.data[sy * plane.width + sx] as f32 / 255.0
    };
    let a = sample(x0, y0);
    let b = sample(x0 + 1, y0);
    let c = sample(x0, y0 + 1);
    let d = sample(x0 + 1, y0 + 1);
    // 可分离双线性插值：先沿 X 水平插值，再沿 Y 垂直插值。
    (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy
}

/// 返回指定 NCL 矩阵的 `(Kr, Kg, Kb)` 亮度权重系数（满足 `Kr + Kg + Kb = 1`）。
///
/// - [`YcbcrTransform::Bt709`]（ITU-R BT.709）：`(0.2126, 0.7152, 0.0722)`；
/// - [`YcbcrTransform::Bt2020`]（ITU-R BT.2020 NCL）：`(0.2627, 0.6780, 0.0593)`。
///
/// 注：PyroWave v1 规范不携带 BT.601（`0.299 / 0.587 / 0.114`）矩阵枚举。
#[inline]
fn matrix(options: ColorOptions) -> (f32, f32, f32) {
    match options.transform {
        // ITU-R BT.709。
        YcbcrTransform::Bt709 => (0.2126, 0.7152, 0.0722),
        // ITU-R BT.2020 非恒定亮度（NCL）。
        YcbcrTransform::Bt2020 => (0.2627, 0.6780, 0.0593),
    }
}

/// 返回量化范围仿射映射参数 `(y_offset, y_scale, c_offset, c_scale)`。
///
/// 正向映射为 `Y' = y_offset + y_scale * Y`、`C' = c_offset + c_scale * C`（其中 `Y ∈ [0, 1]`，
/// `C ∈ [-0.5, 0.5]`）：
/// - **Full range**：`(0.0, 1.0, 0.5, 1.0)`，即 `Y' ∈ [0, 1]`、`C' ∈ [0, 1]`；
/// - **Limited range**：按 `bits = bit_depth.clamp(8, 16)`、`shift = 1 << (bits - 8)`、
///   `max = (1 << bits) - 1` 计算：
///   - 8 位时 `Y' ∈ [16/255, 235/255]`（跨度 219），`C' ∈ [16/255, 240/255]`（中心 128，跨度 224）；
///   - 10 位时对应 `[64/1023, 940/1023]` 与 `[64/1023, 960/1023]`（中心 512）。
fn range_constants(options: ColorOptions) -> (f32, f32, f32, f32) {
    match options.range {
        YcbcrRange::Full => (0.0, 1.0, 0.5, 1.0),
        YcbcrRange::Limited => {
            // 位深限制在 8..=16；shift 把 ITU 8 位脚部/头部常量按位深左移对齐。
            let bits = options.bit_depth.clamp(8, 16) as u32;
            let max = ((1u32 << bits) - 1) as f32;
            let shift = 1u32 << (bits - 8);
            let y_offset = (16 * shift) as f32 / max;
            let y_scale = (219 * shift) as f32 / max;
            let c_offset = (128 * shift) as f32 / max;
            let c_scale = (224 * shift) as f32 / max;
            (y_offset, y_scale, c_offset, c_scale)
        }
    }
}

/// 归一化 RGB `[0, 1]^3` → 归一化 YCbCr `[0, 1]^3`（ITU-R NCL 矩阵）。
fn rgb_to_ycbcr(r: f32, g: f32, b: f32, options: ColorOptions) -> (f32, f32, f32) {
    let (kr, kg, kb) = matrix(options);
    let (y_offset, y_scale, c_offset, c_scale) = range_constants(options);
    // 亮度 Y = Kr*R + Kg*G + Kb*B ∈ [0, 1]。
    let luma = kr * r + kg * g + kb * b;
    // 色差 Cb = (B - Y) / (2*(1 - Kb))、Cr = (R - Y) / (2*(1 - Kr)) ∈ [-0.5, 0.5]。
    let cb = (b - luma) / (2.0 * (1.0 - kb));
    let cr = (r - luma) / (2.0 * (1.0 - kr));
    // 应用 Full/Limited 范围偏移与缩放，并钳制到归一化合法区间 [0, 1]。
    (
        (y_offset + y_scale * luma).clamp(0.0, 1.0),
        (c_offset + c_scale * cb).clamp(0.0, 1.0),
        (c_offset + c_scale * cr).clamp(0.0, 1.0),
    )
}

/// 归一化 YCbCr `[0, 1]^3` → 线性/非线性 RGB（ITU-R NCL 逆矩阵；调用方负责最终钳制）。
fn ycbcr_to_rgb(y: f32, cb: f32, cr: f32, options: ColorOptions) -> (f32, f32, f32) {
    let (kr, kg, kb) = matrix(options);
    let (y_offset, y_scale, c_offset, c_scale) = range_constants(options);
    // 先撤销 Full/Limited range 仿射映射，恢复 Y ∈ [0, 1] 与 Cb/Cr ∈ [-0.5, 0.5]。
    let luma = (y - y_offset) / y_scale;
    let cb = (cb - c_offset) / c_scale;
    let cr = (cr - c_offset) / c_scale;

    // NCL 逆矩阵：先由 Cr/Cb 还原 R/B，再由 Y = Kr*R + Kg*G + Kb*B 反解 G。
    let r = luma + 2.0 * (1.0 - kr) * cr;
    let b = luma + 2.0 * (1.0 - kb) * cb;
    let g = (luma - kr * r - kb * b) / kg;
    (r, g, b)
}

/// HDR10 常用组合：BT.2020 NCL + limited range + 10 位。
pub fn hdr_color_options() -> ColorOptions {
    ColorOptions {
        transform: YcbcrTransform::Bt2020,
        range: YcbcrRange::Limited,
        bit_depth: 10,
    }
}

/// 判断传递函数是否为 HDR（目前只有 PQ）。
pub fn is_hdr(transfer: TransferFunction) -> bool {
    matches!(transfer, TransferFunction::Pq)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4:4:4 RGB→YCbCr→RGB 往返误差应在 8 位舍入范围内。
    #[test]
    fn rgb444_roundtrip_bt709() {
        let width = 16;
        let height = 8;
        let mut rgb = Vec::new();
        for y in 0..height {
            for x in 0..width {
                rgb.push((x * 17) as u8);
                rgb.push((y * 31) as u8);
                rgb.push(((x + y) * 11) as u8);
            }
        }
        let frame = RgbFrameRef::new(width, height, width * 3, 3, RgbOrder::Rgb, &rgb).unwrap();
        let options = ColorOptions::default();
        let ycbcr = frame
            .to_ycbcr(ChromaSubsampling::Chroma444, options)
            .unwrap();
        let back = ycbcr.to_rgb8(options).unwrap();
        let mut max_error = 0i32;
        for (a, b) in rgb.iter().zip(&back.data) {
            max_error = max_error.max((*a as i32 - *b as i32).abs());
        }
        assert!(max_error <= 2, "max RGB error {max_error}");
    }

    /// limited range 的黑色/中点应还原为 RGB 0/0.5 附近。
    #[test]
    fn limited_range_constants() {
        let options = ColorOptions {
            range: YcbcrRange::Limited,
            ..Default::default()
        };
        let (r, g, b) = ycbcr_to_rgb(16.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, options);
        assert!(r.abs() < 1e-3 && g.abs() < 1e-3 && b.abs() < 1e-3);
    }
}
