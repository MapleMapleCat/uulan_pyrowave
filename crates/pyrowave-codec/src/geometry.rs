//! 码流几何：对齐、子带、32x32 块索引与 RDO 分区的统一来源。
//!
//! PyroWave v1 的 `block_index` 不是简单的“按频带分页”，而是按
//! **层级从粗到细、分量 Y/Cb/Cr、频带 LL/HL/LH/HH、块行优先** 的固定顺序
//! 排列。编码器、RDO 和解码器都必须使用完全相同的映射，否则码流无法互通。

use crate::error::{Error, Result};
use crate::format::{ChromaSubsampling, VideoInfo};

/// 小波分解级数（亮度/4:4:4）。
pub const DECOMPOSITION_LEVELS: usize = 5;
/// 最小内部图像尺寸：`4 << 5 = 128`。
pub const MIN_IMAGE_SIZE: u32 = 4 << DECOMPOSITION_LEVELS;
/// 尺寸对齐粒度：`1 << 5 = 32`。
pub const ALIGNMENT: u32 = 1 << DECOMPOSITION_LEVELS;
/// 分量数：Y、Cb、Cr。
pub const NUM_COMPONENTS: usize = 3;
/// 每个层级最多 4 个频带：LL、HL、LH、HH。
pub const BANDS_PER_LEVEL: usize = 4;

/// 向上对齐到 `alignment` 的整数倍。
///
/// `alignment` 必须是 2 的幂（本编解码器固定使用 32）。
#[inline]
pub fn align_up(value: u32, alignment: u32) -> u32 {
    // 典型的 (value + a - 1) & !(a - 1) 对齐公式。
    (value + alignment - 1) & !(alignment - 1)
}

/// 单个分量的几何信息。
#[derive(Clone, Debug)]
pub struct ComponentGeometry {
    /// 分量索引：0=Y，1=Cb，2=Cr。
    pub component: usize,
    /// 该分量第一个携带频带的分解层级；4:2:0 色度从 1 开始。
    pub first_level: usize,
    /// 该分量的分解级数（亮度 5，4:2:0 色度 4）。
    pub levels: usize,
    /// 源平面宽度（4:2:0 色度为亮度的一半）。
    pub width: usize,
    /// 源平面高度。
    pub height: usize,
    /// 补边后的宽度；DWT 在这个尺寸上运行。
    pub aligned_width: usize,
    /// 补边后的高度。
    pub aligned_height: usize,
}

/// 一个 32x32 系数块在全局码流中的位置。
#[derive(Clone, Debug)]
pub struct Block32Layout {
    /// 全局 32x32 块索引，也是码流头里的 `block_index`。
    pub index: u32,
    /// 所属频带在 `Geometry::bands` 中的下标。
    pub band: u32,
    /// 在所属频带 32x32 网格中的列号。
    pub x: u32,
    /// 在所属频带 32x32 网格中的行号。
    pub y: u32,
    /// 该块内有效的 8x8 组列数（1..=4，频带边缘可能不足 4）。
    pub width_8: u32,
    /// 该块内有效的 8x8 组行数（1..=4）。
    pub height_8: u32,
}

/// 一个子带（某层级某频带）的几何信息。
#[derive(Clone, Debug)]
pub struct BandLayout {
    /// 分量索引。
    pub component: usize,
    /// 绝对分解层级（0..=4）。
    pub level: usize,
    /// 频带索引（0=LL，1=HL，2=LH，3=HH）。
    pub band: usize,
    /// 子带宽度（系数个数）。
    pub width: usize,
    /// 子带高度。
    pub height: usize,
    /// 子带内的 8x8 组列数。
    pub blocks_x_8: usize,
    /// 子带内的 8x8 组行数。
    pub blocks_y_8: usize,
    /// 该子带第一个 32x32 块的全局索引。
    pub block32_start: u32,
    /// 该子带包含的 32x32 块数量。
    pub block32_count: u32,
}

impl BandLayout {
    /// 把子带内的 (x, y) 32x32 网格坐标转换为全局块索引。
    #[inline]
    pub fn block32(&self, x: u32, y: u32) -> u32 {
        self.block32_start + y * self.width.div_ceil(32) as u32 + x
    }
}

/// 从 [`VideoInfo`] 推导出的不可变几何。
///
/// 所有码流块索引、RDO 分区和 DWT 尺寸都从这里取，避免编码器和解码器
/// 各自计算导致不一致。
#[derive(Clone, Debug)]
pub struct Geometry {
    /// 原始视频描述。
    pub info: VideoInfo,
    /// 补边后的亮度宽度（32 的倍数，至少 128）。
    pub aligned_width: u32,
    /// 补边后的亮度高度。
    pub aligned_height: u32,
    /// 三个分量的几何信息。
    pub components: [ComponentGeometry; NUM_COMPONENTS],
    /// 所有子带，按码流块索引顺序排列。
    pub bands: Vec<BandLayout>,
    /// 所有 32x32 块，按全局 `block_index` 顺序排列。
    pub blocks32: Vec<Block32Layout>,
    /// 最粗层级（level 4）结束后的块数量，用于 partial decode 判定。
    pub level4_end: u32,
    /// L1–L4 层级结束后的块数量（`0..level1_end` 为 L1–L4，`level1_end..block_count` 为 L0），
    /// 用于 RDO 时域滞回精确筛选中低频与次高频块。
    pub level1_end: u32,
    /// 32x32 块总数。
    pub block_count: u32,
    /// RDO 每个子区的块槽位数（2 的幂）。
    pub block_count_per_subdivision: u32,
    /// `block_index >> block_index_shamt` 得到 RDO 子区号。
    pub block_index_shamt: u32,
    /// 16 个子区总槽位数（`block_count_per_subdivision * 16`）。
    pub blocks_aligned: u32,
}

impl Geometry {
    /// 根据视频描述构造完整几何。
    ///
    /// 关键步骤：
    /// 1. 亮度宽高向上对齐到 32，并保证至少 128；
    /// 2. 为三个分量分别确定实际平面尺寸与补边尺寸；
    /// 3. 按 v1 规定顺序遍历所有 (层级, 分量, 频带, 32x32 块)；
    /// 4. 计算 RDO 的 16 个 block-space 子区参数。
    pub fn new(info: VideoInfo) -> Result<Self> {
        // 先做基础校验，避免后续除零或尺寸溢出。
        info.validate()?;
        // 补边到 32 的倍数；最小 128 保证第 4 级仍能正常镜像滤波。
        let aligned_width = align_up(info.width, ALIGNMENT).max(MIN_IMAGE_SIZE);
        let aligned_height = align_up(info.height, ALIGNMENT).max(MIN_IMAGE_SIZE);

        let is_420 = info.chroma.is_420();
        // 亮度默认按全分辨率；色度先按 4:2:0 的一半计算。
        let mut components = [
            ComponentGeometry {
                component: 0,
                first_level: 0,
                levels: DECOMPOSITION_LEVELS,
                width: info.width as usize,
                height: info.height as usize,
                aligned_width: aligned_width as usize,
                aligned_height: aligned_height as usize,
            },
            ComponentGeometry {
                component: 1,
                first_level: if is_420 { 1 } else { 0 },
                levels: if is_420 {
                    DECOMPOSITION_LEVELS - 1
                } else {
                    DECOMPOSITION_LEVELS
                },
                width: (info.width / 2) as usize,
                height: (info.height / 2) as usize,
                aligned_width: (aligned_width / 2) as usize,
                aligned_height: (aligned_height / 2) as usize,
            },
            ComponentGeometry {
                component: 2,
                first_level: if is_420 { 1 } else { 0 },
                levels: if is_420 {
                    DECOMPOSITION_LEVELS - 1
                } else {
                    DECOMPOSITION_LEVELS
                },
                width: (info.width / 2) as usize,
                height: (info.height / 2) as usize,
                aligned_width: (aligned_width / 2) as usize,
                aligned_height: (aligned_height / 2) as usize,
            },
        ];
        // 4:4:4 色度与亮度同分辨率，覆盖上面的半尺寸默认值。
        if !is_420 {
            components[1].width = info.width as usize;
            components[1].height = info.height as usize;
            components[1].aligned_width = aligned_width as usize;
            components[1].aligned_height = aligned_height as usize;
            components[2].width = info.width as usize;
            components[2].height = info.height as usize;
            components[2].aligned_width = aligned_width as usize;
            components[2].aligned_height = aligned_height as usize;
        }

        let mut bands = Vec::new();
        let mut blocks32 = Vec::new();
        let mut level4_end = 0u32;
        let mut level1_end = 0u32;

        // 严格按 v1 规范顺序：层级从 4 到 0，分量 0..2，频带 0/1..3。
        for level in (0..DECOMPOSITION_LEVELS).rev() {
            for component in 0..NUM_COMPONENTS {
                // 4:2:0 色度没有 level 0（最高频那一层）。
                if level == 0 && component != 0 && is_420 {
                    continue;
                }
                // 只有最粗层级传输 LL；其余层级从 HL 开始。
                let first_band = if level == DECOMPOSITION_LEVELS - 1 {
                    0
                } else {
                    1
                };
                for band in first_band..BANDS_PER_LEVEL {
                    // 第 level 级子带尺寸是补边后尺寸 >> (level + 1)。
                    let width = (aligned_width >> (level + 1)) as usize;
                    let height = (aligned_height >> (level + 1)) as usize;
                    // 8x8 组和 32x32 块都向上取整，允许边缘部分块。
                    let blocks_x_8 = width.div_ceil(8);
                    let blocks_y_8 = height.div_ceil(8);
                    let blocks_x_32 = width.div_ceil(32);
                    let blocks_y_32 = height.div_ceil(32);
                    let block32_start = blocks32.len() as u32;
                    let block32_count = (blocks_x_32 * blocks_y_32) as u32;

                    // 32x32 块按行优先生成，块内 8x8 组也按行优先。
                    for y in 0..blocks_y_32 {
                        for x in 0..blocks_x_32 {
                            let remaining_x = blocks_x_8.saturating_sub(4 * x);
                            let remaining_y = blocks_y_8.saturating_sub(4 * y);
                            blocks32.push(Block32Layout {
                                index: blocks32.len() as u32,
                                band: bands.len() as u32,
                                x: x as u32,
                                y: y as u32,
                                width_8: remaining_x.min(4) as u32,
                                height_8: remaining_y.min(4) as u32,
                            });
                        }
                    }

                    bands.push(BandLayout {
                        component,
                        level,
                        band,
                        width,
                        height,
                        blocks_x_8,
                        blocks_y_8,
                        block32_start,
                        block32_count,
                    });
                }
                // 最粗层级遍历完所有分量后，记录 level 4 的结束位置。
                if level == DECOMPOSITION_LEVELS - 1 {
                    level4_end = blocks32.len() as u32;
                }
                // L1 遍历完所有分量后，记录 L1–L4 的统一结束位置。
                if level == 1 {
                    level1_end = blocks32.len() as u32;
                }
            }
        }

        let block_count = blocks32.len() as u32;
        if block_count == 0 {
            return Err(Error::InvalidConfig(
                "frame produces no coefficient blocks".into(),
            ));
        }
        // RDO 把块空间切成 16 个槽位数相同的子区；槽位数取 2 的幂，
        // 这样 block_index >> shamt 可以直接得到子区号。
        let per_subdivision_unrounded = block_count.div_ceil(16);
        let per_subdivision = per_subdivision_unrounded.next_power_of_two();
        let block_index_shamt = per_subdivision.trailing_zeros();
        let blocks_aligned = per_subdivision * 16;

        Ok(Self {
            info,
            aligned_width,
            aligned_height,
            components,
            bands,
            blocks32,
            level4_end,
            level1_end,
            block_count,
            block_count_per_subdivision: per_subdivision,
            block_index_shamt,
            blocks_aligned,
        })
    }

    /// 按 `Geometry::bands` 下标取子带。
    #[inline]
    pub fn band(&self, index: u32) -> &BandLayout {
        &self.bands[index as usize]
    }

    /// 按 (分量, 层级, 频带) 查找子带；不存在时返回 `None`。
    pub fn band_of(&self, component: usize, level: usize, band: usize) -> Option<&BandLayout> {
        // 子带数量很少（最多 31 个），线性查找足够。
        self.bands
            .iter()
            .find(|b| b.component == component && b.level == level && b.band == band)
    }

    /// 取分量几何。
    #[inline]
    pub fn component(&self, index: usize) -> &ComponentGeometry {
        &self.components[index]
    }

    /// 最粗层级（level 4）的 32x32 块数量。
    ///
    /// partial decode 要求这一层完整到达；这些块在全局索引里排在最前面。
    #[inline]
    pub fn critical_block_count(&self) -> usize {
        self.level4_end as usize
    }

    /// 返回色度采样方式。
    pub fn chroma_subsampling(&self) -> ChromaSubsampling {
        self.info.chroma
    }
}
