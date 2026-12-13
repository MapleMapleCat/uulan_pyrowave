//! 5 级 CDF 9/7 不可逆离散小波变换（DWT）与逆变换。
//!
//! 实现要点：
//! - 使用 JPEG2000 同款 CDF 9/7 提升（lifting）滤波器；
//! - 边界采用整样本对称延拓，等价于 `x[-1]=x[1]`、`x[n]=x[n-2]`；
//! - 水平变换按偶/奇解交错到连续切片并剥离首尾边界点，消除内循环分支与逐行分配，
//!   便于 LLVM 自动生成 AVX2/NEON FMA 向量指令；
//! - 垂直变换按 `TILE_W` 列块直接在行主序平面上原地列提升，彻底消除每级 6 次全图转置；
//! - 浮点运算严格保持与 GPU `Precision::Fp32` 一致的 `mul_add` 顺序。

use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::geometry::{ComponentGeometry, DECOMPOSITION_LEVELS};

/// CDF 9/7 第一个提升系数（作用在奇数样本上）。
pub const ALPHA: f32 = -1.586_134_3;
/// 第二个提升系数（作用在偶数样本上）。
pub const BETA: f32 = -0.052_980_117;
/// 第三个提升系数（奇数样本）。
pub const GAMMA: f32 = 0.882_911_1;
/// 第四个提升系数（偶数样本）。
pub const DELTA: f32 = 0.443_506_87;
/// 高通/低通能量缩放系数。
pub const K: f32 = 1.230_174_1;
/// `K` 的倒数。
pub const INV_K: f32 = 1.0 / K;

/// 垂直列块提升的列宽（64 个 f32 = 256 B/行，540 行双子带约 270 KB，稳驻每核 L2 缓存）。
const VERTICAL_TILE_W: usize = 64;
/// 低于此元素数的小层级直接单线程执行，避免 Rayon 调度开销超过计算本身。
const PARALLEL_ELEM_THRESHOLD: usize = 8192;

/// `u8` → `v as f32 / 255.0 - 0.5` 查表，与 `pad_strided_plane` / GPU `R8_UNORM - 0.5` 逐位一致。
static U8_TO_DC: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = (i as f32) / 255.0 - 0.5;
        i += 1;
    }
    table
};

/// 运行时检测当前 x86_64 CPU 是否同时支持 AVX2 与 FMA 指令集。
///
/// 必须同时具备 FMA，才能保证 `_mm256_fmadd_ps` 与标量 `f32::mul_add` 的单次舍入行为逐位一致。
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// 非 x86_64 架构恒返回 `false`，走标量提升路径。
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn has_avx2_fma() -> bool {
    false
}

/// 跨线程传递互不重叠列区间的只读裸指针包装（仅内部用于按列块并行访问 2D 平面）。
#[derive(Clone, Copy)]
struct SendPtr(*const f32);
// SAFETY: 仅由 `vertical_inverse_into` 在并行作用域内共享只读子带缓冲，
// 且生命周期严格受限于当前调用栈帧，不存在并发写入冲突。
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline(always)]
    fn ptr(self) -> *const f32 {
        self.0
    }
}

/// 跨线程传递互不重叠列区间的可写裸指针包装（仅内部用于按列块并行原地垂直提升）。
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
// SAFETY: 调用方保证每个 Rayon 任务仅访问严格互不相交的列区间 `[x0, x1)`，
// 且所有并行任务在函数返回前完成 join，不产生数据竞争或悬垂指针。
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}
impl SendMutPtr {
    #[inline(always)]
    fn ptr(self) -> *mut f32 {
        self.0
    }
}

/// 带跨距与像素步长的 8-bit 源平面视图（用于首级 DWT 零拷贝融合补边与 DC 平移）。
#[derive(Clone, Copy)]
pub(crate) struct StridedPlane<'a> {
    /// 源像素缓冲切片（至少覆盖 `(height - 1) * row_stride + width * elem_stride` 字节）。
    pub data: &'a [u8],
    /// 有效图像宽度（像素数，可小于对齐宽度，右侧按 clamp-to-edge 延拓）。
    pub width: usize,
    /// 有效图像高度（行数，可小于对齐高度，底边按 clamp-to-edge 延拓）。
    pub height: usize,
    /// 相邻两行首地址之间的字节跨距（>= `width * elem_stride`）。
    pub row_stride: usize,
    /// 同行相邻两像素之间的字节步长（平面 Y/Cb/Cr 为 1，NV12 交错 UV 为 2）。
    pub elem_stride: usize,
    /// 像素内当前分量的起始字节偏移（平面或 NV12 Cb 为 0，NV12 Cr 为 1）。
    pub elem_offset: usize,
}

/// 单分量 DWT / iDWT 跨帧复用工作区，消除每帧数十 MB 的临时堆分配与缺页中断。
#[derive(Default)]
pub(crate) struct DwtScratch {
    /// 前向 DWT 中间级 LL 的乒乓缓冲（最大尺寸为首级输出 `(aligned_w/2) * (aligned_h/2)`）。
    ll_ping: Vec<f32>,
    ll_pong: Vec<f32>,
    /// 逆 DWT 垂直合成输出的 4 个半分辨率平面（`lo_e`, `lo_o`, `hi_e`, `hi_o`）。
    inv_lo_e: Vec<f32>,
    inv_lo_o: Vec<f32>,
    inv_hi_e: Vec<f32>,
    inv_hi_o: Vec<f32>,
    /// 逆 DWT 中间级重建出的 LL 乒乓缓冲。
    inv_ll_a: Vec<f32>,
    inv_ll_b: Vec<f32>,
}

impl DwtScratch {
    /// 确保复用的工作缓冲长度至少为 `len`（只增不缩，跨帧复用避免重复分配与缺页）。
    #[inline]
    fn ensure_len(buf: &mut Vec<f32>, len: usize) {
        if buf.len() < len {
            buf.resize(len, 0.0);
        }
    }
}

/// 一个矩形的小波系数平面。
#[derive(Clone, Debug, Default)]
pub struct Band {
    /// 宽度（系数个数）。
    pub width: usize,
    /// 高度（行数）。
    pub height: usize,
    /// 行优先的 `f32` 系数。
    pub data: Vec<f32>,
}

impl Band {
    /// 创建全零带。
    pub fn zero(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height],
        }
    }

    /// 用已有数据创建带，并校验长度。
    pub fn from_data(width: usize, height: usize, data: Vec<f32>) -> Result<Self> {
        // 长度不匹配通常意味着转置或尺寸计算有误。
        if data.len() != width * height {
            return Err(Error::InvalidFrame("wavelet band size mismatch".into()));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// 读取系数；越界返回 0。
    ///
    /// 量化部分对频带边缘的 8x8 块会读到带外坐标，补 0 与参考 GPU
    /// 的 border sampler 行为一致。
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        if x < self.width && y < self.height {
            self.data[y * self.width + x]
        } else {
            0.0
        }
    }
}

/// 一个分解层级的四个子带。
///
/// 只有最粗层级保留 `ll`；更低层级的 LL 会在下一级变换中继续被分解，
/// 不再单独传输或保存。
#[derive(Clone, Debug, Default)]
pub struct LevelBands {
    /// 低频轮廓；仅最粗层级为 `Some`。
    pub ll: Option<Band>,
    /// 水平高频、垂直低频。
    pub hl: Band,
    /// 水平低频、垂直高频。
    pub lh: Band,
    /// 水平/垂直都高频。
    pub hh: Band,
}

/// 一个分量的完整小波金字塔。
///
/// `levels` 按绝对分解层级索引（0..=4），因此 4:2:0 色度的
/// `levels[0]` 为 `None`，实际从 1 开始。
#[derive(Clone, Debug)]
pub struct WaveletComponent {
    /// 分量索引。
    pub component: usize,
    /// 每个层级的子带；不存在的层级为 `None`。
    pub levels: Vec<Option<LevelBands>>,
}

impl WaveletComponent {
    /// 按分量几何创建全零金字塔。
    ///
    /// 编码器会覆盖这些带；解码器先分配零带，再把收到的块写进去。
    #[allow(clippy::needless_range_loop)]
    pub fn zero(geo: &ComponentGeometry) -> Self {
        let mut levels = vec![None; DECOMPOSITION_LEVELS];
        for level in geo.first_level..DECOMPOSITION_LEVELS {
            // 第 level 级变换的输入尺寸是 aligned >> (level - first_level)，
            // 输出子带再减半。
            let width = geo.aligned_width >> (level - geo.first_level);
            let height = geo.aligned_height >> (level - geo.first_level);
            let band_width = width / 2;
            let band_height = height / 2;
            levels[level] = Some(LevelBands {
                // 只有最后一级保留 LL。
                ll: if level == DECOMPOSITION_LEVELS - 1 {
                    Some(Band::zero(band_width, band_height))
                } else {
                    None
                },
                hl: Band::zero(band_width, band_height),
                lh: Band::zero(band_width, band_height),
                hh: Band::zero(band_width, band_height),
            });
        }
        Self {
            component: geo.component,
            levels,
        }
    }

    /// 取某个层级的子带；层级不存在时会 panic（内部不变量）。
    #[inline]
    pub fn level(&self, level: usize) -> &LevelBands {
        self.levels[level]
            .as_ref()
            .expect("requested a decomposition level that does not exist")
    }

    /// 取某个层级的可变子带；层级不存在时会 panic（内部不变量）。
    #[inline]
    pub fn level_mut(&mut self, level: usize) -> &mut LevelBands {
        self.levels[level]
            .as_mut()
            .expect("requested a decomposition level that does not exist")
    }
}

/// 对已解交错的连续 `low` / `high` 行做 CDF 9/7 前向提升并缩放（原地）。
///
/// 边界点剥离在循环外，主体循环零分支、无越界检查，与交错版整样本对称延拓逐位一致：
/// - 设原行长为偶数 `N = 2 * half`，偶数样本 `low[k] = x[2k]`、奇数样本 `high[k] = x[2k+1]`；
/// - 右边界 `x[N] = x[N-2] = low[half-1]`，因此预测步（ALPHA/GAMMA）在末尾项两侧同为 `low[half-1]`；
/// - 左边界 `x[-1] = x[1] = high[0]`，因此更新步（BETA/DELTA）在首项两侧同为 `high[0]`。
#[inline]
fn forward_row_lifting_and_scale(low: &mut [f32], high: &mut [f32]) {
    let half = low.len();
    debug_assert_eq!(half, high.len());
    debug_assert!(half >= 1);

    // 第 1 步（ALPHA）：high[x] += ALPHA * (low[x] + low[min(x+1, half-1)])
    for (hi, (&l0, &l1)) in high[..half - 1]
        .iter_mut()
        .zip(low[..half - 1].iter().zip(&low[1..]))
    {
        *hi = ALPHA.mul_add(l0 + l1, *hi);
    }
    high[half - 1] = ALPHA.mul_add(low[half - 1] + low[half - 1], high[half - 1]);

    // 第 2 步（BETA）：low[x] += BETA * (high[x.saturating_sub(1)] + high[x])
    low[0] = BETA.mul_add(high[0] + high[0], low[0]);
    for (lo, (&h0, &h1)) in low[1..]
        .iter_mut()
        .zip(high[..half - 1].iter().zip(&high[1..]))
    {
        *lo = BETA.mul_add(h0 + h1, *lo);
    }

    // 第 3 步（GAMMA）：high[x] += GAMMA * (low[x] + low[min(x+1, half-1)])
    for (hi, (&l0, &l1)) in high[..half - 1]
        .iter_mut()
        .zip(low[..half - 1].iter().zip(&low[1..]))
    {
        *hi = GAMMA.mul_add(l0 + l1, *hi);
    }
    high[half - 1] = GAMMA.mul_add(low[half - 1] + low[half - 1], high[half - 1]);

    // 第 4 步（DELTA）+ 融合低通能量缩放 * INV_K。
    low[0] = DELTA.mul_add(high[0] + high[0], low[0]) * INV_K;
    for (lo, (&h0, &h1)) in low[1..]
        .iter_mut()
        .zip(high[..half - 1].iter().zip(&high[1..]))
    {
        *lo = DELTA.mul_add(h0 + h1, *lo) * INV_K;
    }

    // 高通能量缩放 * K。
    for hi in high.iter_mut() {
        *hi *= K;
    }
}

/// 从 `f32` 输入行直接解交错并完成前向提升，写入 `low` / `high`（零中间缓冲）。
#[inline]
fn forward_row_f32(src: &[f32], low: &mut [f32], high: &mut [f32]) {
    let half = low.len();
    debug_assert_eq!(src.len(), half * 2);
    for (pair, (lo, hi)) in src.chunks_exact(2).zip(low.iter_mut().zip(high.iter_mut())) {
        *lo = pair[0];
        *hi = pair[1];
    }
    forward_row_lifting_and_scale(low, high);
}

/// 从 8-bit 源行直接查表（融合 clamp-to-edge 补边与 `-0.5` DC 平移）并完成前向提升。
#[inline]
fn forward_row_u8(
    src_row: &[u8],
    src_width: usize,
    elem_stride: usize,
    elem_offset: usize,
    low: &mut [f32],
    high: &mut [f32],
) {
    let half = low.len();
    let max_x = src_width.saturating_sub(1);
    let inner_pairs = src_width / 2;

    if elem_stride == 1 && elem_offset == 0 {
        // 平面快速路径（Y 及 4:4:4 Cb/Cr）：主体无越界判断，直接双字节查表。
        let body = inner_pairs.min(half);
        for x in 0..body {
            low[x] = U8_TO_DC[src_row[2 * x] as usize];
            high[x] = U8_TO_DC[src_row[2 * x + 1] as usize];
        }
        if body < half {
            // 仅在源宽度为奇数或存在右侧补边时触发。
            let edge_val = U8_TO_DC[src_row[max_x] as usize];
            for x in body..half {
                let x0 = (2 * x).min(max_x);
                low[x] = if x0 == max_x {
                    edge_val
                } else {
                    U8_TO_DC[src_row[x0] as usize]
                };
                high[x] = edge_val;
            }
        }
    } else {
        // 交错快速路径（NV12 Cb/Cr，elem_stride == 2）。
        let body = inner_pairs.min(half);
        for x in 0..body {
            low[x] = U8_TO_DC[src_row[(2 * x) * elem_stride + elem_offset] as usize];
            high[x] = U8_TO_DC[src_row[(2 * x + 1) * elem_stride + elem_offset] as usize];
        }
        if body < half {
            let edge_val = U8_TO_DC[src_row[max_x * elem_stride + elem_offset] as usize];
            for x in body..half {
                let x0 = (2 * x).min(max_x);
                low[x] = U8_TO_DC[src_row[x0 * elem_stride + elem_offset] as usize];
                high[x] = edge_val;
            }
        }
    }

    forward_row_lifting_and_scale(low, high);
}

/// 对已缩放并放入 `lo` / `hi` 缓冲的一行做 CDF 9/7 逆提升（原地）。
///
/// 按前向提升的严格逆序（`-DELTA` → `-GAMMA` → `-BETA` → `-ALPHA`）撤销 4 步提升，
/// 边界同样遵循整样本对称延拓（左边界 `hi[-1] = hi[0]`、右边界 `lo[half] = lo[half-1]`）。
#[inline]
fn inverse_row_lifting(lo: &mut [f32], hi: &mut [f32]) {
    let half = lo.len();
    debug_assert_eq!(half, hi.len());
    debug_assert!(half >= 1);

    // 撤销第 4 步（-DELTA）：lo[x] -= DELTA * (hi[x-1] + hi[x])
    lo[0] = (-DELTA).mul_add(hi[0] + hi[0], lo[0]);
    for (l, (&h0, &h1)) in lo[1..]
        .iter_mut()
        .zip(hi[..half - 1].iter().zip(&hi[1..]))
    {
        *l = (-DELTA).mul_add(h0 + h1, *l);
    }

    // 撤销第 3 步（-GAMMA）：hi[x] -= GAMMA * (lo[x] + lo[x+1])
    for (h, (&l0, &l1)) in hi[..half - 1]
        .iter_mut()
        .zip(lo[..half - 1].iter().zip(&lo[1..]))
    {
        *h = (-GAMMA).mul_add(l0 + l1, *h);
    }
    hi[half - 1] = (-GAMMA).mul_add(lo[half - 1] + lo[half - 1], hi[half - 1]);

    // 撤销第 2 步（-BETA）：lo[x] -= BETA * (hi[x-1] + hi[x])
    lo[0] = (-BETA).mul_add(hi[0] + hi[0], lo[0]);
    for (l, (&h0, &h1)) in lo[1..]
        .iter_mut()
        .zip(hi[..half - 1].iter().zip(&hi[1..]))
    {
        *l = (-BETA).mul_add(h0 + h1, *l);
    }

    // 撤销第 1 步（-ALPHA）：hi[x] -= ALPHA * (lo[x] + lo[x+1])
    for (h, (&l0, &l1)) in hi[..half - 1]
        .iter_mut()
        .zip(lo[..half - 1].iter().zip(&lo[1..]))
    {
        *h = (-ALPHA).mul_add(l0 + l1, *h);
    }
    hi[half - 1] = (-ALPHA).mul_add(lo[half - 1] + lo[half - 1], hi[half - 1]);
}

/// 从 `low` / `high` 逆变换一行写入 `out`（`f32` 交错输出，复用 `lo_buf`/`hi_buf`）。
#[inline]
fn inverse_row_to_f32(
    low: &[f32],
    high: &[f32],
    out: &mut [f32],
    lo_buf: &mut [f32],
    hi_buf: &mut [f32],
) {
    for ((dst, &src), (hdst, &hsrc)) in lo_buf
        .iter_mut()
        .zip(low)
        .zip(hi_buf.iter_mut().zip(high))
    {
        *dst = src * K;
        *hdst = hsrc * INV_K;
    }
    inverse_row_lifting(lo_buf, hi_buf);
    for (pair, (&l, &h)) in out.chunks_exact_mut(2).zip(lo_buf.iter().zip(hi_buf.iter())) {
        pair[0] = l;
        pair[1] = h;
    }
}

/// 末级逆变换融合：`f32` 逆提升后直接加 `+0.5`、裁剪到 `[0, 1]` 并量化为 `u8`，
/// 只写有效显示宽度 `dst_width`，省去整帧 8 MB `f32` 写出与回读。
#[inline]
fn inverse_row_to_u8(
    low: &[f32],
    high: &[f32],
    out: &mut [u8],
    lo_buf: &mut [f32],
    hi_buf: &mut [f32],
) {
    for ((dst, &src), (hdst, &hsrc)) in lo_buf
        .iter_mut()
        .zip(low)
        .zip(hi_buf.iter_mut().zip(high))
    {
        *dst = src * K;
        *hdst = hsrc * INV_K;
    }
    inverse_row_lifting(lo_buf, hi_buf);

    #[inline(always)]
    fn quantize_u8(v: f32) -> u8 {
        let clamped = (v + 0.5).clamp(0.0, 1.0);
        (clamped * 255.0 + 0.5).floor() as u8
    }

    let pairs = out.len() / 2;
    for (pair, (&l, &h)) in out[..pairs * 2]
        .chunks_exact_mut(2)
        .zip(lo_buf[..pairs].iter().zip(&hi_buf[..pairs]))
    {
        pair[0] = quantize_u8(l);
        pair[1] = quantize_u8(h);
    }
    if out.len() & 1 != 0 {
        out[pairs * 2] = quantize_u8(lo_buf[pairs]);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_kernels {
    use std::arch::x86_64::*;

    use super::{
        vertical_forward_strip, vertical_inverse_strip, ALPHA, BETA, DELTA, GAMMA, INV_K, K,
        U8_TO_DC,
    };

    /// AVX2+FMA 原地水平前向提升 + 能量缩放，与标量 `forward_row_lifting_and_scale` 逐位一致。
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn forward_row_lifting_and_scale(low: &mut [f32], high: &mut [f32]) {
        let half = low.len();
        debug_assert_eq!(half, high.len());
        debug_assert!(half >= 1);
        let lp = low.as_mut_ptr();
        let hp = high.as_mut_ptr();
        let limit = half - 1;

        // 第 1 步（ALPHA）：high[x] = fma(ALPHA, low[x] + low[x+1], high[x])
        let va = _mm256_set1_ps(ALPHA);
        let mut x = 0usize;
        while x + 8 <= limit {
            let l0 = _mm256_loadu_ps(lp.add(x));
            let l1 = _mm256_loadu_ps(lp.add(x + 1));
            let h = _mm256_loadu_ps(hp.add(x));
            _mm256_storeu_ps(hp.add(x), _mm256_fmadd_ps(va, _mm256_add_ps(l0, l1), h));
            x += 8;
        }
        while x < limit {
            let l0 = *lp.add(x);
            let l1 = *lp.add(x + 1);
            *hp.add(x) = ALPHA.mul_add(l0 + l1, *hp.add(x));
            x += 1;
        }
        let l_last = *lp.add(limit);
        *hp.add(limit) = ALPHA.mul_add(l_last + l_last, *hp.add(limit));

        // 第 2 步（BETA）：low[x] = fma(BETA, high[x-1] + high[x], low[x])
        let vb = _mm256_set1_ps(BETA);
        let h_first = *hp;
        *lp = BETA.mul_add(h_first + h_first, *lp);
        x = 1;
        while x + 8 <= half {
            let h0 = _mm256_loadu_ps(hp.add(x - 1));
            let h1 = _mm256_loadu_ps(hp.add(x));
            let l = _mm256_loadu_ps(lp.add(x));
            _mm256_storeu_ps(lp.add(x), _mm256_fmadd_ps(vb, _mm256_add_ps(h0, h1), l));
            x += 8;
        }
        while x < half {
            let h0 = *hp.add(x - 1);
            let h1 = *hp.add(x);
            *lp.add(x) = BETA.mul_add(h0 + h1, *lp.add(x));
            x += 1;
        }

        // 第 3 步（GAMMA）：high[x] = fma(GAMMA, low[x] + low[x+1], high[x])
        let vg = _mm256_set1_ps(GAMMA);
        x = 0;
        while x + 8 <= limit {
            let l0 = _mm256_loadu_ps(lp.add(x));
            let l1 = _mm256_loadu_ps(lp.add(x + 1));
            let h = _mm256_loadu_ps(hp.add(x));
            _mm256_storeu_ps(hp.add(x), _mm256_fmadd_ps(vg, _mm256_add_ps(l0, l1), h));
            x += 8;
        }
        while x < limit {
            let l0 = *lp.add(x);
            let l1 = *lp.add(x + 1);
            *hp.add(x) = GAMMA.mul_add(l0 + l1, *hp.add(x));
            x += 1;
        }
        let l_last = *lp.add(limit);
        *hp.add(limit) = GAMMA.mul_add(l_last + l_last, *hp.add(limit));

        // 第 4 步（DELTA）+ 低通缩放 * INV_K。
        let vd = _mm256_set1_ps(DELTA);
        let vinv_k = _mm256_set1_ps(INV_K);
        let h_first = *hp;
        *lp = DELTA.mul_add(h_first + h_first, *lp) * INV_K;
        x = 1;
        while x + 8 <= half {
            let h0 = _mm256_loadu_ps(hp.add(x - 1));
            let h1 = _mm256_loadu_ps(hp.add(x));
            let l = _mm256_loadu_ps(lp.add(x));
            let res = _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h0, h1), l), vinv_k);
            _mm256_storeu_ps(lp.add(x), res);
            x += 8;
        }
        while x < half {
            let h0 = *hp.add(x - 1);
            let h1 = *hp.add(x);
            *lp.add(x) = DELTA.mul_add(h0 + h1, *lp.add(x)) * INV_K;
            x += 1;
        }

        // 高通能量缩放 * K。
        let vk = _mm256_set1_ps(K);
        x = 0;
        while x + 8 <= half {
            let h = _mm256_loadu_ps(hp.add(x));
            _mm256_storeu_ps(hp.add(x), _mm256_mul_ps(h, vk));
            x += 8;
        }
        while x < half {
            *hp.add(x) *= K;
            x += 1;
        }
    }

    /// AVX2+FMA 水平前向变换（`f32` 输入，寄存器内 16 宽解交错）。
    ///
    /// 每次读取 16 个连续 `f32`（`v0`, `v1`），先用 `shuffle_ps(0x88 / 0xDD)` 在 128-bit lane 内
    /// 抽出偶/奇下标，再用 `permute4x64(0xD8)` 重排 64-bit 块以恢复线性顺序 `[0..7]`。
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn forward_row_f32(src: &[f32], low: &mut [f32], high: &mut [f32]) {
        let half = low.len();
        debug_assert_eq!(src.len(), half * 2);
        let sp = src.as_ptr();
        let lp = low.as_mut_ptr();
        let hp = high.as_mut_ptr();
        let mut x = 0usize;
        while x + 8 <= half {
            let v0 = _mm256_loadu_ps(sp.add(2 * x));
            let v1 = _mm256_loadu_ps(sp.add(2 * x + 8));
            let even_mix = _mm256_shuffle_ps(v0, v1, 0x88);
            let odd_mix = _mm256_shuffle_ps(v0, v1, 0xDD);
            let even = _mm256_castsi256_ps(_mm256_permute4x64_epi64(
                _mm256_castps_si256(even_mix),
                0xD8,
            ));
            let odd = _mm256_castsi256_ps(_mm256_permute4x64_epi64(
                _mm256_castps_si256(odd_mix),
                0xD8,
            ));
            _mm256_storeu_ps(lp.add(x), even);
            _mm256_storeu_ps(hp.add(x), odd);
            x += 8;
        }
        while x < half {
            *lp.add(x) = *sp.add(2 * x);
            *hp.add(x) = *sp.add(2 * x + 1);
            x += 1;
        }
        forward_row_lifting_and_scale(low, high);
    }

    /// AVX2+FMA 首级 8-bit 源行解交错 + DC 平移 + 前向提升。
    ///
    /// 向量主体使用精确 `f32 / 255.0 - 0.5`（而非乘倒数），确保与 `U8_TO_DC` 查表及 GPU
    /// `R8_UNORM - 0.5` 逐位一致；针对平面（`elem_stride == 1`）和 NV12 交错色度
    /// （`elem_stride == 2`）分别提供 `pshufb` 快速解交错路径。
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn forward_row_u8(
        src_row: &[u8],
        src_width: usize,
        elem_stride: usize,
        elem_offset: usize,
        low: &mut [f32],
        high: &mut [f32],
    ) {
        let half = low.len();
        let max_x = src_width.saturating_sub(1);
        let inner_pairs = src_width / 2;
        let body = inner_pairs.min(half);
        let lp = low.as_mut_ptr();
        let hp = high.as_mut_ptr();
        let sp = src_row.as_ptr();

        let v255 = _mm256_set1_ps(255.0);
        let vhalf = _mm256_set1_ps(0.5);
        // 把 16 字节 [e0,o0,e1,o1,...,e7,o7] 重排为 [e0..e7, o0..o7]
        let deinterleave_16 = _mm_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        );

        if elem_stride == 1 && elem_offset == 0 {
            let mut x = 0usize;
            while x + 8 <= body {
                let bytes = _mm_loadu_si128(sp.add(2 * x) as *const __m128i);
                let shuf = _mm_shuffle_epi8(bytes, deinterleave_16);
                let even_i32 = _mm256_cvtepu8_epi32(shuf);
                let odd_i32 = _mm256_cvtepu8_epi32(_mm_srli_si128(shuf, 8));
                let even_f =
                    _mm256_sub_ps(_mm256_div_ps(_mm256_cvtepi32_ps(even_i32), v255), vhalf);
                let odd_f =
                    _mm256_sub_ps(_mm256_div_ps(_mm256_cvtepi32_ps(odd_i32), v255), vhalf);
                _mm256_storeu_ps(lp.add(x), even_f);
                _mm256_storeu_ps(hp.add(x), odd_f);
                x += 8;
            }
            while x < body {
                *lp.add(x) = U8_TO_DC[*sp.add(2 * x) as usize];
                *hp.add(x) = U8_TO_DC[*sp.add(2 * x + 1) as usize];
                x += 1;
            }
            if body < half {
                let edge_val = U8_TO_DC[*sp.add(max_x) as usize];
                for x in body..half {
                    let x0 = (2 * x).min(max_x);
                    *lp.add(x) = if x0 == max_x {
                        edge_val
                    } else {
                        U8_TO_DC[*sp.add(x0) as usize]
                    };
                    *hp.add(x) = edge_val;
                }
            }
        } else if elem_stride == 2 && elem_offset <= 1 {
            // NV12 交错 Cb/Cr 快速路径：一次处理 16 个像素（32 字节），提取出 8 偶 + 8 奇。
            let shuf_lane = if elem_offset == 0 {
                // 每 16 字节取 [0,4,8,12 | 2,6,10,14]
                _mm_setr_epi8(0, 4, 8, 12, 2, 6, 10, 14, -1, -1, -1, -1, -1, -1, -1, -1)
            } else {
                // 每 16 字节取 [1,5,9,13 | 3,7,11,15]
                _mm_setr_epi8(1, 5, 9, 13, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1)
            };
            let mut x = 0usize;
            while x + 8 <= body {
                let b0 = _mm_loadu_si128(sp.add(4 * x) as *const __m128i);
                let b1 = _mm_loadu_si128(sp.add(4 * x + 16) as *const __m128i);
                let s0 = _mm_shuffle_epi8(b0, shuf_lane); // [e0..e3, o0..o3, ...]
                let s1 = _mm_shuffle_epi8(b1, shuf_lane); // [e4..e7, o4..o7, ...]
                let eo = _mm_unpacklo_epi32(s0, s1); // [e0..e3, e4..e7, o0..o3, o4..o7]
                let even_i32 = _mm256_cvtepu8_epi32(eo);
                let odd_i32 = _mm256_cvtepu8_epi32(_mm_srli_si128(eo, 8));
                let even_f =
                    _mm256_sub_ps(_mm256_div_ps(_mm256_cvtepi32_ps(even_i32), v255), vhalf);
                let odd_f =
                    _mm256_sub_ps(_mm256_div_ps(_mm256_cvtepi32_ps(odd_i32), v255), vhalf);
                _mm256_storeu_ps(lp.add(x), even_f);
                _mm256_storeu_ps(hp.add(x), odd_f);
                x += 8;
            }
            while x < body {
                *lp.add(x) = U8_TO_DC[*sp.add(4 * x + elem_offset) as usize];
                *hp.add(x) = U8_TO_DC[*sp.add(4 * x + 2 + elem_offset) as usize];
                x += 1;
            }
            if body < half {
                let edge_val = U8_TO_DC[*sp.add(max_x * 2 + elem_offset) as usize];
                for x in body..half {
                    let x0 = (2 * x).min(max_x);
                    *lp.add(x) = U8_TO_DC[*sp.add(x0 * 2 + elem_offset) as usize];
                    *hp.add(x) = edge_val;
                }
            }
        } else {
            for x in 0..body {
                *lp.add(x) = U8_TO_DC[*sp.add((2 * x) * elem_stride + elem_offset) as usize];
                *hp.add(x) = U8_TO_DC[*sp.add((2 * x + 1) * elem_stride + elem_offset) as usize];
            }
            if body < half {
                let edge_val = U8_TO_DC[*sp.add(max_x * elem_stride + elem_offset) as usize];
                for x in body..half {
                    let x0 = (2 * x).min(max_x);
                    *lp.add(x) = U8_TO_DC[*sp.add(x0 * elem_stride + elem_offset) as usize];
                    *hp.add(x) = edge_val;
                }
            }
        }

        forward_row_lifting_and_scale(low, high);
    }

    /// AVX2+FMA 原地水平逆提升，与标量 `inverse_row_lifting` 逐位一致。
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn inverse_row_lifting(lo: &mut [f32], hi: &mut [f32]) {
        let half = lo.len();
        debug_assert_eq!(half, hi.len());
        debug_assert!(half >= 1);
        let lp = lo.as_mut_ptr();
        let hp = hi.as_mut_ptr();
        let limit = half - 1;

        // 撤销第 4 步（-DELTA）：lo[x] = fma(-DELTA, hi[x-1] + hi[x], lo[x])
        let vnd = _mm256_set1_ps(-DELTA);
        let h_first = *hp;
        *lp = (-DELTA).mul_add(h_first + h_first, *lp);
        let mut x = 1usize;
        while x + 8 <= half {
            let h0 = _mm256_loadu_ps(hp.add(x - 1));
            let h1 = _mm256_loadu_ps(hp.add(x));
            let l = _mm256_loadu_ps(lp.add(x));
            _mm256_storeu_ps(lp.add(x), _mm256_fmadd_ps(vnd, _mm256_add_ps(h0, h1), l));
            x += 8;
        }
        while x < half {
            let h0 = *hp.add(x - 1);
            let h1 = *hp.add(x);
            *lp.add(x) = (-DELTA).mul_add(h0 + h1, *lp.add(x));
            x += 1;
        }

        // 撤销第 3 步（-GAMMA）：hi[x] = fma(-GAMMA, lo[x] + lo[x+1], hi[x])
        let vng = _mm256_set1_ps(-GAMMA);
        x = 0;
        while x + 8 <= limit {
            let l0 = _mm256_loadu_ps(lp.add(x));
            let l1 = _mm256_loadu_ps(lp.add(x + 1));
            let h = _mm256_loadu_ps(hp.add(x));
            _mm256_storeu_ps(hp.add(x), _mm256_fmadd_ps(vng, _mm256_add_ps(l0, l1), h));
            x += 8;
        }
        while x < limit {
            let l0 = *lp.add(x);
            let l1 = *lp.add(x + 1);
            *hp.add(x) = (-GAMMA).mul_add(l0 + l1, *hp.add(x));
            x += 1;
        }
        let l_last = *lp.add(limit);
        *hp.add(limit) = (-GAMMA).mul_add(l_last + l_last, *hp.add(limit));

        // 撤销第 2 步（-BETA）：lo[x] = fma(-BETA, hi[x-1] + hi[x], lo[x])
        let vnb = _mm256_set1_ps(-BETA);
        let h_first = *hp;
        *lp = (-BETA).mul_add(h_first + h_first, *lp);
        x = 1;
        while x + 8 <= half {
            let h0 = _mm256_loadu_ps(hp.add(x - 1));
            let h1 = _mm256_loadu_ps(hp.add(x));
            let l = _mm256_loadu_ps(lp.add(x));
            _mm256_storeu_ps(lp.add(x), _mm256_fmadd_ps(vnb, _mm256_add_ps(h0, h1), l));
            x += 8;
        }
        while x < half {
            let h0 = *hp.add(x - 1);
            let h1 = *hp.add(x);
            *lp.add(x) = (-BETA).mul_add(h0 + h1, *lp.add(x));
            x += 1;
        }

        // 撤销第 1 步（-ALPHA）：hi[x] = fma(-ALPHA, lo[x] + lo[x+1], hi[x])
        let vna = _mm256_set1_ps(-ALPHA);
        x = 0;
        while x + 8 <= limit {
            let l0 = _mm256_loadu_ps(lp.add(x));
            let l1 = _mm256_loadu_ps(lp.add(x + 1));
            let h = _mm256_loadu_ps(hp.add(x));
            _mm256_storeu_ps(hp.add(x), _mm256_fmadd_ps(vna, _mm256_add_ps(l0, l1), h));
            x += 8;
        }
        while x < limit {
            let l0 = *lp.add(x);
            let l1 = *lp.add(x + 1);
            *hp.add(x) = (-ALPHA).mul_add(l0 + l1, *hp.add(x));
            x += 1;
        }
        let l_last = *lp.add(limit);
        *hp.add(limit) = (-ALPHA).mul_add(l_last + l_last, *hp.add(limit));
    }

    /// AVX2+FMA 水平逆变换并交错写入 `f32` 行。
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn inverse_row_to_f32(
        low: &[f32],
        high: &[f32],
        out: &mut [f32],
        lo_buf: &mut [f32],
        hi_buf: &mut [f32],
    ) {
        let half = low.len();
        let vk = _mm256_set1_ps(K);
        let vinv_k = _mm256_set1_ps(INV_K);
        let sl = low.as_ptr();
        let sh = high.as_ptr();
        let lp = lo_buf.as_mut_ptr();
        let hp = hi_buf.as_mut_ptr();
        let mut x = 0usize;
        while x + 8 <= half {
            _mm256_storeu_ps(lp.add(x), _mm256_mul_ps(_mm256_loadu_ps(sl.add(x)), vk));
            _mm256_storeu_ps(hp.add(x), _mm256_mul_ps(_mm256_loadu_ps(sh.add(x)), vinv_k));
            x += 8;
        }
        while x < half {
            *lp.add(x) = *sl.add(x) * K;
            *hp.add(x) = *sh.add(x) * INV_K;
            x += 1;
        }
        inverse_row_lifting(lo_buf, hi_buf);

        // 将 8 个偶样本与 8 个奇样本重新交错为 16 个连续 f32：
        // 先经 `permute4x64(0xD8)` 把 [0,1,2,3 | 4,5,6,7] 变为 [0,1,4,5 | 2,3,6,7]，
        // 再经 `unpacklo/hi` 即可直接得到 [l0,h0..l3,h3] 与 [l4,h4..l7,h7]。
        let op = out.as_mut_ptr();
        x = 0;
        while x + 8 <= half {
            let l = _mm256_loadu_ps(lp.add(x));
            let h = _mm256_loadu_ps(hp.add(x));
            let l_p = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(l), 0xD8));
            let h_p = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(h), 0xD8));
            _mm256_storeu_ps(op.add(2 * x), _mm256_unpacklo_ps(l_p, h_p));
            _mm256_storeu_ps(op.add(2 * x + 8), _mm256_unpackhi_ps(l_p, h_p));
            x += 8;
        }
        while x < half {
            *op.add(2 * x) = *lp.add(x);
            *op.add(2 * x + 1) = *hp.add(x);
            x += 1;
        }
    }

    /// AVX2+FMA 末级水平逆变换并向量化 `+0.5`/clamp/量化交错写出 `u8` 行。
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn inverse_row_to_u8(
        low: &[f32],
        high: &[f32],
        out: &mut [u8],
        lo_buf: &mut [f32],
        hi_buf: &mut [f32],
    ) {
        let half = low.len();
        let vk = _mm256_set1_ps(K);
        let vinv_k = _mm256_set1_ps(INV_K);
        let sl = low.as_ptr();
        let sh = high.as_ptr();
        let lp = lo_buf.as_mut_ptr();
        let hp = hi_buf.as_mut_ptr();
        let mut x = 0usize;
        while x + 8 <= half {
            _mm256_storeu_ps(lp.add(x), _mm256_mul_ps(_mm256_loadu_ps(sl.add(x)), vk));
            _mm256_storeu_ps(hp.add(x), _mm256_mul_ps(_mm256_loadu_ps(sh.add(x)), vinv_k));
            x += 8;
        }
        while x < half {
            *lp.add(x) = *sl.add(x) * K;
            *hp.add(x) = *sh.add(x) * INV_K;
            x += 1;
        }
        inverse_row_lifting(lo_buf, hi_buf);

        let vhalf = _mm256_set1_ps(0.5);
        let vzero = _mm256_setzero_ps();
        let vone = _mm256_set1_ps(1.0);
        let v255 = _mm256_set1_ps(255.0);
        let pairs = out.len() / 2;
        // 将 8 个偶样本与 8 个奇样本重新交错为 16 个连续 f32：
        // 先经 `permute4x64(0xD8)` 把 [0,1,2,3 | 4,5,6,7] 变为 [0,1,4,5 | 2,3,6,7]，
        // 再经 `unpacklo/hi` 即可直接得到 [l0,h0..l3,h3] 与 [l4,h4..l7,h7]。
        let op = out.as_mut_ptr();
        x = 0;
        while x + 8 <= pairs {
            let l = _mm256_loadu_ps(lp.add(x));
            let h = _mm256_loadu_ps(hp.add(x));
            let lc = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(l, vhalf), vzero), vone);
            let hc = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(h, vhalf), vzero), vone);
            // 故意不用 FMA，与标量 `(clamped * 255.0 + 0.5).floor() as u8` 保持逐位一致；
            // 结果落在 [0.5, 255.5]，cvttps 等价于 floor。
            let li = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(lc, v255), vhalf));
            let hi = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(hc, v255), vhalf));
            // 交错 8 偶 + 8 奇 i32 像素并分两步饱和窄化：i32×16 → u16×16 → u8×16（一次 16B 写回）。
            let li_p = _mm256_permute4x64_epi64(li, 0xD8);
            let hi_p = _mm256_permute4x64_epi64(hi, 0xD8);
            let i0 = _mm256_unpacklo_epi32(li_p, hi_p);
            let i1 = _mm256_unpackhi_epi32(li_p, hi_p);
            let p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(i0, i1), 0xD8);
            let lo128 = _mm256_castsi256_si128(p16);
            let hi128 = _mm256_extracti128_si256(p16, 1);
            let p8 = _mm_packus_epi16(lo128, hi128);
            _mm_storeu_si128(op.add(2 * x) as *mut __m128i, p8);
            x += 8;
        }
        #[inline(always)]
        fn quantize_u8(v: f32) -> u8 {
            let clamped = (v + 0.5).clamp(0.0, 1.0);
            (clamped * 255.0 + 0.5).floor() as u8
        }
        while x < pairs {
            *op.add(2 * x) = quantize_u8(*lp.add(x));
            *op.add(2 * x + 1) = quantize_u8(*hp.add(x));
            x += 1;
        }
        if out.len() & 1 != 0 {
            *op.add(pairs * 2) = quantize_u8(*lp.add(pairs));
        }
    }

    /// 对连续 16 列（恰好一条 64B cache line，2 个 YMM 并发推进）执行 1-pass 滚动窗垂直前向提升。
    ///
    /// 要求 `half_h >= 4`（不足 4 行由入口回退到多趟标量实现）。
    ///
    /// 滚动窗流水线原理：
    /// - 每一拍 `k` 只需预读 `low[k+1]` 与 `high[k]`，顺序推进 4 级依赖状态：
    ///   `h1[k]`（ALPHA）→ `l1[k]`（BETA）→ `h2[k-1]`（GAMMA）→ 写出最终 `low[k-1]`（DELTA * INV_K）与 `high[k-1]`（* K）；
    /// - 全部中间态（`l0_cur`、`h1_prev`、`l1_prev`、`h2_prev`）常驻 YMM 寄存器，整列仅读写主内存各 1 遍，
    ///   将内存带宽降至朴素 4 趟实现的 1/4。
    #[target_feature(enable = "avx2,fma")]
    unsafe fn vertical_forward_col16(
        low_ptr: *mut f32,
        high_ptr: *mut f32,
        width: usize,
        half_h: usize,
        x: usize,
    ) {
        let va = _mm256_set1_ps(ALPHA);
        let vb = _mm256_set1_ps(BETA);
        let vg = _mm256_set1_ps(GAMMA);
        let vd = _mm256_set1_ps(DELTA);
        let vinv_k = _mm256_set1_ps(INV_K);
        let vk = _mm256_set1_ps(K);

        let lp0 = low_ptr.add(x);
        let hp0 = high_ptr.add(x);

        // y = 0
        let l0_0a = _mm256_loadu_ps(lp0);
        let l0_0b = _mm256_loadu_ps(lp0.add(8));
        let mut l0_cur_a = _mm256_loadu_ps(lp0.add(width));
        let mut l0_cur_b = _mm256_loadu_ps(lp0.add(width + 8));
        let h0_0a = _mm256_loadu_ps(hp0);
        let h0_0b = _mm256_loadu_ps(hp0.add(8));

        let mut h1_prev_a = _mm256_fmadd_ps(va, _mm256_add_ps(l0_0a, l0_cur_a), h0_0a);
        let mut h1_prev_b = _mm256_fmadd_ps(va, _mm256_add_ps(l0_0b, l0_cur_b), h0_0b);
        let mut l1_prev_a = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev_a, h1_prev_a), l0_0a);
        let mut l1_prev_b = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev_b, h1_prev_b), l0_0b);

        // y = 1 → 产出 low[0], high[0]
        let l0_2a = _mm256_loadu_ps(lp0.add(2 * width));
        let l0_2b = _mm256_loadu_ps(lp0.add(2 * width + 8));
        let h0_1a = _mm256_loadu_ps(hp0.add(width));
        let h0_1b = _mm256_loadu_ps(hp0.add(width + 8));

        let h1_1a = _mm256_fmadd_ps(va, _mm256_add_ps(l0_cur_a, l0_2a), h0_1a);
        let h1_1b = _mm256_fmadd_ps(va, _mm256_add_ps(l0_cur_b, l0_2b), h0_1b);
        let l1_1a = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev_a, h1_1a), l0_cur_a);
        let l1_1b = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev_b, h1_1b), l0_cur_b);
        let mut h2_prev_a = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_prev_a, l1_1a), h1_prev_a);
        let mut h2_prev_b = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_prev_b, l1_1b), h1_prev_b);
        _mm256_storeu_ps(
            lp0,
            _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_prev_a, h2_prev_a), l1_prev_a), vinv_k),
        );
        _mm256_storeu_ps(
            lp0.add(8),
            _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_prev_b, h2_prev_b), l1_prev_b), vinv_k),
        );
        _mm256_storeu_ps(hp0, _mm256_mul_ps(h2_prev_a, vk));
        _mm256_storeu_ps(hp0.add(8), _mm256_mul_ps(h2_prev_b, vk));

        h1_prev_a = h1_1a;
        h1_prev_b = h1_1b;
        l1_prev_a = l1_1a;
        l1_prev_b = l1_1b;
        l0_cur_a = l0_2a;
        l0_cur_b = l0_2b;

        // 主循环：k = 2..half_h - 1，零分支，每拍产出 low[k-1], high[k-1]
        for k in 2..(half_h - 1) {
            let l0_next_a = _mm256_loadu_ps(lp0.add((k + 1) * width));
            let l0_next_b = _mm256_loadu_ps(lp0.add((k + 1) * width + 8));
            let h0_ka = _mm256_loadu_ps(hp0.add(k * width));
            let h0_kb = _mm256_loadu_ps(hp0.add(k * width + 8));

            let h1_ka = _mm256_fmadd_ps(va, _mm256_add_ps(l0_cur_a, l0_next_a), h0_ka);
            let h1_kb = _mm256_fmadd_ps(va, _mm256_add_ps(l0_cur_b, l0_next_b), h0_kb);
            let l1_ka = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev_a, h1_ka), l0_cur_a);
            let l1_kb = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev_b, h1_kb), l0_cur_b);
            let h2_a = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_prev_a, l1_ka), h1_prev_a);
            let h2_b = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_prev_b, l1_kb), h1_prev_b);

            let out_off = (k - 1) * width;
            _mm256_storeu_ps(
                lp0.add(out_off),
                _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_prev_a, h2_a), l1_prev_a), vinv_k),
            );
            _mm256_storeu_ps(
                lp0.add(out_off + 8),
                _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_prev_b, h2_b), l1_prev_b), vinv_k),
            );
            _mm256_storeu_ps(hp0.add(out_off), _mm256_mul_ps(h2_a, vk));
            _mm256_storeu_ps(hp0.add(out_off + 8), _mm256_mul_ps(h2_b, vk));

            h2_prev_a = h2_a;
            h2_prev_b = h2_b;
            h1_prev_a = h1_ka;
            h1_prev_b = h1_kb;
            l1_prev_a = l1_ka;
            l1_prev_b = l1_kb;
            l0_cur_a = l0_next_a;
            l0_cur_b = l0_next_b;
        }

        // 尾部：k = half_h - 1 → 产出最后两行 (half_h - 2) 与 (half_h - 1)
        let last_off = (half_h - 1) * width;
        let prev_off = (half_h - 2) * width;
        let h0_la = _mm256_loadu_ps(hp0.add(last_off));
        let h0_lb = _mm256_loadu_ps(hp0.add(last_off + 8));

        let h1_la = _mm256_fmadd_ps(va, _mm256_add_ps(l0_cur_a, l0_cur_a), h0_la);
        let h1_lb = _mm256_fmadd_ps(va, _mm256_add_ps(l0_cur_b, l0_cur_b), h0_lb);
        let l1_la = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev_a, h1_la), l0_cur_a);
        let l1_lb = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev_b, h1_lb), l0_cur_b);
        let h2_pa = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_prev_a, l1_la), h1_prev_a);
        let h2_pb = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_prev_b, l1_lb), h1_prev_b);

        _mm256_storeu_ps(
            lp0.add(prev_off),
            _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_prev_a, h2_pa), l1_prev_a), vinv_k),
        );
        _mm256_storeu_ps(
            lp0.add(prev_off + 8),
            _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_prev_b, h2_pb), l1_prev_b), vinv_k),
        );
        _mm256_storeu_ps(hp0.add(prev_off), _mm256_mul_ps(h2_pa, vk));
        _mm256_storeu_ps(hp0.add(prev_off + 8), _mm256_mul_ps(h2_pb, vk));

        let h2_la = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_la, l1_la), h1_la);
        let h2_lb = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_lb, l1_lb), h1_lb);
        _mm256_storeu_ps(
            lp0.add(last_off),
            _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_pa, h2_la), l1_la), vinv_k),
        );
        _mm256_storeu_ps(
            lp0.add(last_off + 8),
            _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_pb, h2_lb), l1_lb), vinv_k),
        );
        _mm256_storeu_ps(hp0.add(last_off), _mm256_mul_ps(h2_la, vk));
        _mm256_storeu_ps(hp0.add(last_off + 8), _mm256_mul_ps(h2_lb, vk));
    }

    /// 对连续 8 列执行 1-pass 滚动窗垂直前向提升（处理宽度非 16 倍数的尾部 8 列）。
    #[target_feature(enable = "avx2,fma")]
    unsafe fn vertical_forward_col8(
        low_ptr: *mut f32,
        high_ptr: *mut f32,
        width: usize,
        half_h: usize,
        x: usize,
    ) {
        let va = _mm256_set1_ps(ALPHA);
        let vb = _mm256_set1_ps(BETA);
        let vg = _mm256_set1_ps(GAMMA);
        let vd = _mm256_set1_ps(DELTA);
        let vinv_k = _mm256_set1_ps(INV_K);
        let vk = _mm256_set1_ps(K);

        let lp0 = low_ptr.add(x);
        let hp0 = high_ptr.add(x);

        let l0_0 = _mm256_loadu_ps(lp0);
        let mut l0_cur = _mm256_loadu_ps(lp0.add(width));
        let h0_0 = _mm256_loadu_ps(hp0);

        let mut h1_prev = _mm256_fmadd_ps(va, _mm256_add_ps(l0_0, l0_cur), h0_0);
        let mut l1_prev = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev, h1_prev), l0_0);

        let l0_2 = _mm256_loadu_ps(lp0.add(2 * width));
        let h0_1 = _mm256_loadu_ps(hp0.add(width));
        let h1_1 = _mm256_fmadd_ps(va, _mm256_add_ps(l0_cur, l0_2), h0_1);
        let l1_1 = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev, h1_1), l0_cur);
        let mut h2_prev = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_prev, l1_1), h1_prev);
        _mm256_storeu_ps(
            lp0,
            _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_prev, h2_prev), l1_prev), vinv_k),
        );
        _mm256_storeu_ps(hp0, _mm256_mul_ps(h2_prev, vk));

        h1_prev = h1_1;
        l1_prev = l1_1;
        l0_cur = l0_2;

        for k in 2..(half_h - 1) {
            let l0_next = _mm256_loadu_ps(lp0.add((k + 1) * width));
            let h0_k = _mm256_loadu_ps(hp0.add(k * width));
            let h1_k = _mm256_fmadd_ps(va, _mm256_add_ps(l0_cur, l0_next), h0_k);
            let l1_k = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev, h1_k), l0_cur);
            let h2 = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_prev, l1_k), h1_prev);

            let out_off = (k - 1) * width;
            _mm256_storeu_ps(
                lp0.add(out_off),
                _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_prev, h2), l1_prev), vinv_k),
            );
            _mm256_storeu_ps(hp0.add(out_off), _mm256_mul_ps(h2, vk));

            h2_prev = h2;
            h1_prev = h1_k;
            l1_prev = l1_k;
            l0_cur = l0_next;
        }

        let last_off = (half_h - 1) * width;
        let prev_off = (half_h - 2) * width;
        let h0_l = _mm256_loadu_ps(hp0.add(last_off));
        let h1_l = _mm256_fmadd_ps(va, _mm256_add_ps(l0_cur, l0_cur), h0_l);
        let l1_l = _mm256_fmadd_ps(vb, _mm256_add_ps(h1_prev, h1_l), l0_cur);
        let h2_p = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_prev, l1_l), h1_prev);
        _mm256_storeu_ps(
            lp0.add(prev_off),
            _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_prev, h2_p), l1_prev), vinv_k),
        );
        _mm256_storeu_ps(hp0.add(prev_off), _mm256_mul_ps(h2_p, vk));

        let h2_l = _mm256_fmadd_ps(vg, _mm256_add_ps(l1_l, l1_l), h1_l);
        _mm256_storeu_ps(
            lp0.add(last_off),
            _mm256_mul_ps(_mm256_fmadd_ps(vd, _mm256_add_ps(h2_p, h2_l), l1_l), vinv_k),
        );
        _mm256_storeu_ps(hp0.add(last_off), _mm256_mul_ps(h2_l, vk));
    }

    /// AVX2+FMA 垂直前向列块提升入口。
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn vertical_forward_strip_avx2(
        low_ptr: *mut f32,
        high_ptr: *mut f32,
        width: usize,
        half_h: usize,
        x0: usize,
        x1: usize,
    ) {
        if half_h < 4 {
            vertical_forward_strip(low_ptr, high_ptr, width, half_h, x0, x1);
            return;
        }
        let mut x = x0;
        while x + 16 <= x1 {
            vertical_forward_col16(low_ptr, high_ptr, width, half_h, x);
            x += 16;
        }
        if x + 8 <= x1 {
            vertical_forward_col8(low_ptr, high_ptr, width, half_h, x);
            x += 8;
        }
        if x < x1 {
            vertical_forward_strip(low_ptr, high_ptr, width, half_h, x, x1);
        }
    }

    /// 对连续 16 列执行 1-pass 滚动窗垂直逆提升（`half_h >= 4`）。
    ///
    /// 与 [`vertical_forward_col16`] 对偶：每拍 `k` 读取 `src_lo[k] * K` 与 `src_hi[k] * INV_K`，
    /// 在寄存器内沿 `-DELTA → -GAMMA → -BETA → -ALPHA` 串联推进，同时产出 `dst_e[k-1]` 与 `dst_o[k-2]`，
    /// 仅单遍顺序读写主内存，且每个 16 列块正好对齐一条 64 B 缓存行。
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn vertical_inverse_col16(
        src_lo_ptr: *const f32,
        src_hi_ptr: *const f32,
        dst_e_ptr: *mut f32,
        dst_o_ptr: *mut f32,
        width: usize,
        half_h: usize,
        x: usize,
    ) {
        let vinv_k = _mm256_set1_ps(INV_K);
        let vk = _mm256_set1_ps(K);
        let vnd = _mm256_set1_ps(-DELTA);
        let vng = _mm256_set1_ps(-GAMMA);
        let vnb = _mm256_set1_ps(-BETA);
        let vna = _mm256_set1_ps(-ALPHA);

        let sl = src_lo_ptr.add(x);
        let sh = src_hi_ptr.add(x);
        let de = dst_e_ptr.add(x);
        let do_ = dst_o_ptr.add(x);

        // y = 0
        let mut o0_prev_a = _mm256_mul_ps(_mm256_loadu_ps(sh), vinv_k);
        let mut o0_prev_b = _mm256_mul_ps(_mm256_loadu_ps(sh.add(8)), vinv_k);
        let sl0_a = _mm256_mul_ps(_mm256_loadu_ps(sl), vk);
        let sl0_b = _mm256_mul_ps(_mm256_loadu_ps(sl.add(8)), vk);
        let mut e1_prev_a = _mm256_fmadd_ps(vnd, _mm256_add_ps(o0_prev_a, o0_prev_a), sl0_a);
        let mut e1_prev_b = _mm256_fmadd_ps(vnd, _mm256_add_ps(o0_prev_b, o0_prev_b), sl0_b);

        // y = 1 → 产出 dst_e[0]
        let o0_1a = _mm256_mul_ps(_mm256_loadu_ps(sh.add(width)), vinv_k);
        let o0_1b = _mm256_mul_ps(_mm256_loadu_ps(sh.add(width + 8)), vinv_k);
        let sl1_a = _mm256_mul_ps(_mm256_loadu_ps(sl.add(width)), vk);
        let sl1_b = _mm256_mul_ps(_mm256_loadu_ps(sl.add(width + 8)), vk);
        let e1_1a = _mm256_fmadd_ps(vnd, _mm256_add_ps(o0_prev_a, o0_1a), sl1_a);
        let e1_1b = _mm256_fmadd_ps(vnd, _mm256_add_ps(o0_prev_b, o0_1b), sl1_b);
        let mut o1_prev_a = _mm256_fmadd_ps(vng, _mm256_add_ps(e1_prev_a, e1_1a), o0_prev_a);
        let mut o1_prev_b = _mm256_fmadd_ps(vng, _mm256_add_ps(e1_prev_b, e1_1b), o0_prev_b);
        let mut e2_prev_a = _mm256_fmadd_ps(vnb, _mm256_add_ps(o1_prev_a, o1_prev_a), e1_prev_a);
        let mut e2_prev_b = _mm256_fmadd_ps(vnb, _mm256_add_ps(o1_prev_b, o1_prev_b), e1_prev_b);
        _mm256_storeu_ps(de, e2_prev_a);
        _mm256_storeu_ps(de.add(8), e2_prev_b);

        o0_prev_a = o0_1a;
        o0_prev_b = o0_1b;
        e1_prev_a = e1_1a;
        e1_prev_b = e1_1b;

        // 主循环：k = 2..half_h，每拍产出 dst_e[k-1], dst_o[k-2]
        for k in 2..half_h {
            let off_k = k * width;
            let o0_ka = _mm256_mul_ps(_mm256_loadu_ps(sh.add(off_k)), vinv_k);
            let o0_kb = _mm256_mul_ps(_mm256_loadu_ps(sh.add(off_k + 8)), vinv_k);
            let slk_a = _mm256_mul_ps(_mm256_loadu_ps(sl.add(off_k)), vk);
            let slk_b = _mm256_mul_ps(_mm256_loadu_ps(sl.add(off_k + 8)), vk);

            let e1_ka = _mm256_fmadd_ps(vnd, _mm256_add_ps(o0_prev_a, o0_ka), slk_a);
            let e1_kb = _mm256_fmadd_ps(vnd, _mm256_add_ps(o0_prev_b, o0_kb), slk_b);
            let o1_a = _mm256_fmadd_ps(vng, _mm256_add_ps(e1_prev_a, e1_ka), o0_prev_a);
            let o1_b = _mm256_fmadd_ps(vng, _mm256_add_ps(e1_prev_b, e1_kb), o0_prev_b);
            let e2_a = _mm256_fmadd_ps(vnb, _mm256_add_ps(o1_prev_a, o1_a), e1_prev_a);
            let e2_b = _mm256_fmadd_ps(vnb, _mm256_add_ps(o1_prev_b, o1_b), e1_prev_b);
            let o2_a = _mm256_fmadd_ps(vna, _mm256_add_ps(e2_prev_a, e2_a), o1_prev_a);
            let o2_b = _mm256_fmadd_ps(vna, _mm256_add_ps(e2_prev_b, e2_b), o1_prev_b);

            let off_e = (k - 1) * width;
            let off_o = (k - 2) * width;
            _mm256_storeu_ps(de.add(off_e), e2_a);
            _mm256_storeu_ps(de.add(off_e + 8), e2_b);
            _mm256_storeu_ps(do_.add(off_o), o2_a);
            _mm256_storeu_ps(do_.add(off_o + 8), o2_b);

            o0_prev_a = o0_ka;
            o0_prev_b = o0_kb;
            e1_prev_a = e1_ka;
            e1_prev_b = e1_kb;
            o1_prev_a = o1_a;
            o1_prev_b = o1_b;
            e2_prev_a = e2_a;
            e2_prev_b = e2_b;
        }

        // 尾部：产出 dst_e[half_h - 1], dst_o[half_h - 2], dst_o[half_h - 1]
        let o1_la = _mm256_fmadd_ps(vng, _mm256_add_ps(e1_prev_a, e1_prev_a), o0_prev_a);
        let o1_lb = _mm256_fmadd_ps(vng, _mm256_add_ps(e1_prev_b, e1_prev_b), o0_prev_b);
        let e2_la = _mm256_fmadd_ps(vnb, _mm256_add_ps(o1_prev_a, o1_la), e1_prev_a);
        let e2_lb = _mm256_fmadd_ps(vnb, _mm256_add_ps(o1_prev_b, o1_lb), e1_prev_b);
        let o2_pa = _mm256_fmadd_ps(vna, _mm256_add_ps(e2_prev_a, e2_la), o1_prev_a);
        let o2_pb = _mm256_fmadd_ps(vna, _mm256_add_ps(e2_prev_b, e2_lb), o1_prev_b);
        let o2_la = _mm256_fmadd_ps(vna, _mm256_add_ps(e2_la, e2_la), o1_la);
        let o2_lb = _mm256_fmadd_ps(vna, _mm256_add_ps(e2_lb, e2_lb), o1_lb);

        let last_off = (half_h - 1) * width;
        let prev_off = (half_h - 2) * width;
        _mm256_storeu_ps(de.add(last_off), e2_la);
        _mm256_storeu_ps(de.add(last_off + 8), e2_lb);
        _mm256_storeu_ps(do_.add(prev_off), o2_pa);
        _mm256_storeu_ps(do_.add(prev_off + 8), o2_pb);
        _mm256_storeu_ps(do_.add(last_off), o2_la);
        _mm256_storeu_ps(do_.add(last_off + 8), o2_lb);
    }

    /// 对连续 8 列执行 1-pass 滚动窗垂直逆提升（`half_h >= 4`）。
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn vertical_inverse_col8(
        src_lo_ptr: *const f32,
        src_hi_ptr: *const f32,
        dst_e_ptr: *mut f32,
        dst_o_ptr: *mut f32,
        width: usize,
        half_h: usize,
        x: usize,
    ) {
        let vinv_k = _mm256_set1_ps(INV_K);
        let vk = _mm256_set1_ps(K);
        let vnd = _mm256_set1_ps(-DELTA);
        let vng = _mm256_set1_ps(-GAMMA);
        let vnb = _mm256_set1_ps(-BETA);
        let vna = _mm256_set1_ps(-ALPHA);

        let sl = src_lo_ptr.add(x);
        let sh = src_hi_ptr.add(x);
        let de = dst_e_ptr.add(x);
        let do_ = dst_o_ptr.add(x);

        let mut o0_prev = _mm256_mul_ps(_mm256_loadu_ps(sh), vinv_k);
        let sl0 = _mm256_mul_ps(_mm256_loadu_ps(sl), vk);
        let mut e1_prev = _mm256_fmadd_ps(vnd, _mm256_add_ps(o0_prev, o0_prev), sl0);

        let o0_1 = _mm256_mul_ps(_mm256_loadu_ps(sh.add(width)), vinv_k);
        let sl1 = _mm256_mul_ps(_mm256_loadu_ps(sl.add(width)), vk);
        let e1_1 = _mm256_fmadd_ps(vnd, _mm256_add_ps(o0_prev, o0_1), sl1);
        let mut o1_prev = _mm256_fmadd_ps(vng, _mm256_add_ps(e1_prev, e1_1), o0_prev);
        let mut e2_prev = _mm256_fmadd_ps(vnb, _mm256_add_ps(o1_prev, o1_prev), e1_prev);
        _mm256_storeu_ps(de, e2_prev);

        o0_prev = o0_1;
        e1_prev = e1_1;

        for k in 2..half_h {
            let off_k = k * width;
            let o0_k = _mm256_mul_ps(_mm256_loadu_ps(sh.add(off_k)), vinv_k);
            let slk = _mm256_mul_ps(_mm256_loadu_ps(sl.add(off_k)), vk);
            let e1_k = _mm256_fmadd_ps(vnd, _mm256_add_ps(o0_prev, o0_k), slk);
            let o1 = _mm256_fmadd_ps(vng, _mm256_add_ps(e1_prev, e1_k), o0_prev);
            let e2 = _mm256_fmadd_ps(vnb, _mm256_add_ps(o1_prev, o1), e1_prev);
            let o2 = _mm256_fmadd_ps(vna, _mm256_add_ps(e2_prev, e2), o1_prev);

            _mm256_storeu_ps(de.add((k - 1) * width), e2);
            _mm256_storeu_ps(do_.add((k - 2) * width), o2);

            o0_prev = o0_k;
            e1_prev = e1_k;
            o1_prev = o1;
            e2_prev = e2;
        }

        let o1_l = _mm256_fmadd_ps(vng, _mm256_add_ps(e1_prev, e1_prev), o0_prev);
        let e2_l = _mm256_fmadd_ps(vnb, _mm256_add_ps(o1_prev, o1_l), e1_prev);
        let o2_p = _mm256_fmadd_ps(vna, _mm256_add_ps(e2_prev, e2_l), o1_prev);
        let o2_l = _mm256_fmadd_ps(vna, _mm256_add_ps(e2_l, e2_l), o1_l);

        let last_off = (half_h - 1) * width;
        let prev_off = (half_h - 2) * width;
        _mm256_storeu_ps(de.add(last_off), e2_l);
        _mm256_storeu_ps(do_.add(prev_off), o2_p);
        _mm256_storeu_ps(do_.add(last_off), o2_l);
    }

    /// AVX2+FMA 垂直逆列块提升入口。
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn vertical_inverse_strip_avx2(
        src_lo_ptr: *const f32,
        src_hi_ptr: *const f32,
        dst_e_ptr: *mut f32,
        dst_o_ptr: *mut f32,
        width: usize,
        half_h: usize,
        x0: usize,
        x1: usize,
    ) {
        if half_h < 4 {
            vertical_inverse_strip(src_lo_ptr, src_hi_ptr, dst_e_ptr, dst_o_ptr, width, half_h, x0, x1);
            return;
        }
        let mut x = x0;
        while x + 16 <= x1 {
            vertical_inverse_col16(src_lo_ptr, src_hi_ptr, dst_e_ptr, dst_o_ptr, width, half_h, x);
            x += 16;
        }
        if x + 8 <= x1 {
            vertical_inverse_col8(src_lo_ptr, src_hi_ptr, dst_e_ptr, dst_o_ptr, width, half_h, x);
            x += 8;
        }
        if x < x1 {
            vertical_inverse_strip(src_lo_ptr, src_hi_ptr, dst_e_ptr, dst_o_ptr, width, half_h, x, x1);
        }
    }
}

/// 对单个列区间 `[x0, x1)` 原地执行完整 4 步垂直前向提升 + 缩放。
///
/// 指针由调用方保证各列块严格不重叠且在 `width * height` 范围内。
#[inline]
unsafe fn vertical_forward_strip(
    low_ptr: *mut f32,
    high_ptr: *mut f32,
    width: usize,
    half_h: usize,
    x0: usize,
    x1: usize,
) {
    let len = x1 - x0;
    // 第 1 步（ALPHA）：high[y] += ALPHA * (low[y] + low[min(y+1, half_h-1)])
    for y in 0..half_h {
        let y1 = (y + 1).min(half_h - 1);
        let lo0 = std::slice::from_raw_parts(low_ptr.add(y * width + x0), len);
        let lo1 = std::slice::from_raw_parts(low_ptr.add(y1 * width + x0), len);
        let hi = std::slice::from_raw_parts_mut(high_ptr.add(y * width + x0), len);
        for ((h, &a), &b) in hi.iter_mut().zip(lo0).zip(lo1) {
            *h = ALPHA.mul_add(a + b, *h);
        }
    }
    // 第 2 步（BETA）：low[y] += BETA * (high[y.saturating_sub(1)] + high[y])
    for y in 0..half_h {
        let y0 = y.saturating_sub(1);
        let hi0 = std::slice::from_raw_parts(high_ptr.add(y0 * width + x0), len);
        let hi1 = std::slice::from_raw_parts(high_ptr.add(y * width + x0), len);
        let lo = std::slice::from_raw_parts_mut(low_ptr.add(y * width + x0), len);
        for ((l, &a), &b) in lo.iter_mut().zip(hi0).zip(hi1) {
            *l = BETA.mul_add(a + b, *l);
        }
    }
    // 第 3 步（GAMMA）：high[y] += GAMMA * (low[y] + low[min(y+1, half_h-1)])
    for y in 0..half_h {
        let y1 = (y + 1).min(half_h - 1);
        let lo0 = std::slice::from_raw_parts(low_ptr.add(y * width + x0), len);
        let lo1 = std::slice::from_raw_parts(low_ptr.add(y1 * width + x0), len);
        let hi = std::slice::from_raw_parts_mut(high_ptr.add(y * width + x0), len);
        for ((h, &a), &b) in hi.iter_mut().zip(lo0).zip(lo1) {
            *h = GAMMA.mul_add(a + b, *h);
        }
    }
    // 第 4 步（DELTA）+ 低通缩放 * INV_K。
    for y in 0..half_h {
        let y0 = y.saturating_sub(1);
        let hi0 = std::slice::from_raw_parts(high_ptr.add(y0 * width + x0), len);
        let hi1 = std::slice::from_raw_parts(high_ptr.add(y * width + x0), len);
        let lo = std::slice::from_raw_parts_mut(low_ptr.add(y * width + x0), len);
        for ((l, &a), &b) in lo.iter_mut().zip(hi0).zip(hi1) {
            *l = DELTA.mul_add(a + b, *l) * INV_K;
        }
    }
    // 高通缩放 * K。
    for y in 0..half_h {
        let hi = std::slice::from_raw_parts_mut(high_ptr.add(y * width + x0), len);
        for h in hi.iter_mut() {
            *h *= K;
        }
    }
}

/// 对 `(low, high)` 两个 `width × half_h` 平面做原地垂直前向提升（零转置，按列块并发）。
fn vertical_forward_inplace(low: &mut [f32], high: &mut [f32], width: usize, half_h: usize) {
    debug_assert_eq!(low.len(), width * half_h);
    debug_assert_eq!(high.len(), width * half_h);
    let strips = width.div_ceil(VERTICAL_TILE_W);
    let lp = SendMutPtr(low.as_mut_ptr());
    let hp = SendMutPtr(high.as_mut_ptr());
    let use_avx2 = has_avx2_fma();
    let run_strip = |x0: usize, x1: usize| {
        // SAFETY: 不同 s 对应的 [x0, x1) 列区间两两不相交，且均在 width * half_h 范围内。
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                avx2_kernels::vertical_forward_strip_avx2(lp.ptr(), hp.ptr(), width, half_h, x0, x1);
                return;
            }
            let _ = use_avx2;
            vertical_forward_strip(lp.ptr(), hp.ptr(), width, half_h, x0, x1);
        }
    };
    if width * half_h >= PARALLEL_ELEM_THRESHOLD && strips > 1 {
        (0..strips).into_par_iter().for_each(|s| {
            let x0 = s * VERTICAL_TILE_W;
            let x1 = (x0 + VERTICAL_TILE_W).min(width);
            run_strip(x0, x1);
        });
    } else {
        for s in 0..strips {
            let x0 = s * VERTICAL_TILE_W;
            let x1 = (x0 + VERTICAL_TILE_W).min(width);
            run_strip(x0, x1);
        }
    }
}

/// 对单个列区间 `[x0, x1)` 执行完整 4 步垂直逆提升，将 `(src_lo, src_hi)` 合成到 `(dst_e, dst_o)`。
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn vertical_inverse_strip(
    src_lo_ptr: *const f32,
    src_hi_ptr: *const f32,
    dst_e_ptr: *mut f32,
    dst_o_ptr: *mut f32,
    width: usize,
    half_h: usize,
    x0: usize,
    x1: usize,
) {
    let len = x1 - x0;
    // 先把高通乘 INV_K 写入 dst_o。
    for y in 0..half_h {
        let sh = std::slice::from_raw_parts(src_hi_ptr.add(y * width + x0), len);
        let do_row = std::slice::from_raw_parts_mut(dst_o_ptr.add(y * width + x0), len);
        for (d, &s) in do_row.iter_mut().zip(sh) {
            *d = s * INV_K;
        }
    }
    // 融合低通 * K 与撤销第 4 步（-DELTA）写入 dst_e。
    for y in 0..half_h {
        let y0 = y.saturating_sub(1);
        let sl = std::slice::from_raw_parts(src_lo_ptr.add(y * width + x0), len);
        let o0 = std::slice::from_raw_parts(dst_o_ptr.add(y0 * width + x0), len);
        let o1 = std::slice::from_raw_parts(dst_o_ptr.add(y * width + x0), len);
        let de_row = std::slice::from_raw_parts_mut(dst_e_ptr.add(y * width + x0), len);
        for (((d, &l), &a), &b) in de_row.iter_mut().zip(sl).zip(o0).zip(o1) {
            *d = (-DELTA).mul_add(a + b, l * K);
        }
    }
    // 撤销第 3 步（-GAMMA）：dst_o[y] -= GAMMA * (dst_e[y] + dst_e[min(y+1, half_h-1)])
    for y in 0..half_h {
        let y1 = (y + 1).min(half_h - 1);
        let e0 = std::slice::from_raw_parts(dst_e_ptr.add(y * width + x0), len);
        let e1 = std::slice::from_raw_parts(dst_e_ptr.add(y1 * width + x0), len);
        let do_row = std::slice::from_raw_parts_mut(dst_o_ptr.add(y * width + x0), len);
        for ((o, &a), &b) in do_row.iter_mut().zip(e0).zip(e1) {
            *o = (-GAMMA).mul_add(a + b, *o);
        }
    }
    // 撤销第 2 步（-BETA）：dst_e[y] -= BETA * (dst_o[y-1] + dst_o[y])
    for y in 0..half_h {
        let y0 = y.saturating_sub(1);
        let o0 = std::slice::from_raw_parts(dst_o_ptr.add(y0 * width + x0), len);
        let o1 = std::slice::from_raw_parts(dst_o_ptr.add(y * width + x0), len);
        let de_row = std::slice::from_raw_parts_mut(dst_e_ptr.add(y * width + x0), len);
        for ((e, &a), &b) in de_row.iter_mut().zip(o0).zip(o1) {
            *e = (-BETA).mul_add(a + b, *e);
        }
    }
    // 撤销第 1 步（-ALPHA）：dst_o[y] -= ALPHA * (dst_e[y] + dst_e[min(y+1, half_h-1)])
    for y in 0..half_h {
        let y1 = (y + 1).min(half_h - 1);
        let e0 = std::slice::from_raw_parts(dst_e_ptr.add(y * width + x0), len);
        let e1 = std::slice::from_raw_parts(dst_e_ptr.add(y1 * width + x0), len);
        let do_row = std::slice::from_raw_parts_mut(dst_o_ptr.add(y * width + x0), len);
        for ((o, &a), &b) in do_row.iter_mut().zip(e0).zip(e1) {
            *o = (-ALPHA).mul_add(a + b, *o);
        }
    }
}

/// 对 `(src_lo, src_hi)` 执行垂直逆提升写入 `(dst_e, dst_o)`（零转置，按列块并发）。
fn vertical_inverse_into(
    src_lo: &[f32],
    src_hi: &[f32],
    dst_e: &mut [f32],
    dst_o: &mut [f32],
    width: usize,
    half_h: usize,
) {
    debug_assert_eq!(src_lo.len(), width * half_h);
    debug_assert_eq!(src_hi.len(), width * half_h);
    debug_assert_eq!(dst_e.len(), width * half_h);
    debug_assert_eq!(dst_o.len(), width * half_h);
    let strips = width.div_ceil(VERTICAL_TILE_W);
    let sl = SendPtr(src_lo.as_ptr());
    let sh = SendPtr(src_hi.as_ptr());
    let de = SendMutPtr(dst_e.as_mut_ptr());
    let do_ = SendMutPtr(dst_o.as_mut_ptr());
    let use_avx2 = has_avx2_fma();
    let run_strip = |x0: usize, x1: usize| {
        // SAFETY: 不同 s 的 [x0, x1) 列区间严格不相交。
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                avx2_kernels::vertical_inverse_strip_avx2(
                    sl.ptr(),
                    sh.ptr(),
                    de.ptr(),
                    do_.ptr(),
                    width,
                    half_h,
                    x0,
                    x1,
                );
                return;
            }
            let _ = use_avx2;
            vertical_inverse_strip(sl.ptr(), sh.ptr(), de.ptr(), do_.ptr(), width, half_h, x0, x1);
        }
    };
    if width * half_h >= PARALLEL_ELEM_THRESHOLD && strips > 1 {
        (0..strips).into_par_iter().for_each(|s| {
            let x0 = s * VERTICAL_TILE_W;
            let x1 = (x0 + VERTICAL_TILE_W).min(width);
            run_strip(x0, x1);
        });
    } else {
        for s in 0..strips {
            let x0 = s * VERTICAL_TILE_W;
            let x1 = (x0 + VERTICAL_TILE_W).min(width);
            run_strip(x0, x1);
        }
    }
}

/// 一级前向 2D-DWT：从 `f32` 输入直接写入四个输出切片 `(ll, hl, lh, hh)`（零转置、零中间分配）。
#[allow(clippy::too_many_arguments)]
fn forward_stage_f32_into(
    src: &[f32],
    width: usize,
    height: usize,
    ll: &mut [f32],
    hl: &mut [f32],
    lh: &mut [f32],
    hh: &mut [f32],
) -> Result<()> {
    if width < 2 || height < 2 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(Error::InvalidFrame(
            "DWT stage geometry must be even".into(),
        ));
    }
    let half_w = width / 2;
    let half_h = height / 2;

    // 1) 水平变换并直接按偶/奇行写入 (ll, hl) 和 (lh, hh)，零中间平面。
    let use_avx2 = has_avx2_fma();
    let do_row = |src_row: &[f32], lo: &mut [f32], hi: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: 已在阶段入口通过 is_x86_feature_detected! 验证 AVX2+FMA。
            unsafe { avx2_kernels::forward_row_f32(src_row, lo, hi) };
            return;
        }
        let _ = use_avx2;
        forward_row_f32(src_row, lo, hi);
    };
    if width * height >= PARALLEL_ELEM_THRESHOLD {
        ll.par_chunks_exact_mut(half_w)
            .zip(hl.par_chunks_exact_mut(half_w))
            .zip(lh.par_chunks_exact_mut(half_w))
            .zip(hh.par_chunks_exact_mut(half_w))
            .enumerate()
            .for_each(|(y, (((ll_r, hl_r), lh_r), hh_r))| {
                let row0 = &src[(2 * y) * width..(2 * y + 1) * width];
                let row1 = &src[(2 * y + 1) * width..(2 * y + 2) * width];
                do_row(row0, ll_r, hl_r);
                do_row(row1, lh_r, hh_r);
            });
    } else {
        for y in 0..half_h {
            let row0 = &src[(2 * y) * width..(2 * y + 1) * width];
            let row1 = &src[(2 * y + 1) * width..(2 * y + 2) * width];
            let off = y * half_w;
            do_row(row0, &mut ll[off..off + half_w], &mut hl[off..off + half_w]);
            do_row(row1, &mut lh[off..off + half_w], &mut hh[off..off + half_w]);
        }
    }

    // 2) 垂直列块原地提升：(ll, lh) 与 (hl, hh) 彼此独立，大尺寸并行 join。
    if half_w * half_h >= PARALLEL_ELEM_THRESHOLD {
        rayon::join(
            || vertical_forward_inplace(ll, lh, half_w, half_h),
            || vertical_forward_inplace(hl, hh, half_w, half_h),
        );
    } else {
        vertical_forward_inplace(ll, lh, half_w, half_h);
        vertical_forward_inplace(hl, hh, half_w, half_h);
    }
    Ok(())
}

/// 首级前向 2D-DWT：直接从 8-bit 源平面融合补边与 DC 平移写入 `(ll, hl, lh, hh)`。
#[allow(clippy::too_many_arguments)]
fn forward_stage_u8_into(
    src: StridedPlane<'_>,
    width: usize,
    height: usize,
    ll: &mut [f32],
    hl: &mut [f32],
    lh: &mut [f32],
    hh: &mut [f32],
) -> Result<()> {
    if width < 2 || height < 2 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(Error::InvalidFrame(
            "DWT stage geometry must be even".into(),
        ));
    }
    let half_w = width / 2;
    let half_h = height / 2;
    let max_y = src.height.saturating_sub(1);

    let use_avx2 = has_avx2_fma();
    let do_pair = |y: usize, ll_r: &mut [f32], hl_r: &mut [f32], lh_r: &mut [f32], hh_r: &mut [f32]| {
        let sy0 = (2 * y).min(max_y);
        let sy1 = (2 * y + 1).min(max_y);
        let row0 = &src.data[sy0 * src.row_stride..];
        let row1 = &src.data[sy1 * src.row_stride..];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: 已在阶段入口检测 AVX2+FMA。
            unsafe {
                avx2_kernels::forward_row_u8(
                    row0,
                    src.width,
                    src.elem_stride,
                    src.elem_offset,
                    ll_r,
                    hl_r,
                );
                avx2_kernels::forward_row_u8(
                    row1,
                    src.width,
                    src.elem_stride,
                    src.elem_offset,
                    lh_r,
                    hh_r,
                );
            }
            return;
        }
        let _ = use_avx2;
        forward_row_u8(row0, src.width, src.elem_stride, src.elem_offset, ll_r, hl_r);
        forward_row_u8(row1, src.width, src.elem_stride, src.elem_offset, lh_r, hh_r);
    };

    if width * height >= PARALLEL_ELEM_THRESHOLD {
        ll.par_chunks_exact_mut(half_w)
            .zip(hl.par_chunks_exact_mut(half_w))
            .zip(lh.par_chunks_exact_mut(half_w))
            .zip(hh.par_chunks_exact_mut(half_w))
            .enumerate()
            .for_each(|(y, (((ll_r, hl_r), lh_r), hh_r))| {
                do_pair(y, ll_r, hl_r, lh_r, hh_r);
            });
    } else {
        for y in 0..half_h {
            let off = y * half_w;
            do_pair(
                y,
                &mut ll[off..off + half_w],
                &mut hl[off..off + half_w],
                &mut lh[off..off + half_w],
                &mut hh[off..off + half_w],
            );
        }
    }

    if half_w * half_h >= PARALLEL_ELEM_THRESHOLD {
        rayon::join(
            || vertical_forward_inplace(ll, lh, half_w, half_h),
            || vertical_forward_inplace(hl, hh, half_w, half_h),
        );
    } else {
        vertical_forward_inplace(ll, lh, half_w, half_h);
        vertical_forward_inplace(hl, hh, half_w, half_h);
    }
    Ok(())
}

/// 一级逆 2D-DWT：把 `(ll, hl, lh, hh)` 合成到 `out`（`f32` 输出，复用 `scratch`）。
#[allow(clippy::too_many_arguments)]
fn inverse_stage_to_f32_into(
    ll: &[f32],
    hl: &[f32],
    lh: &[f32],
    hh: &[f32],
    half_w: usize,
    half_h: usize,
    out: &mut [f32],
    scratch: &mut DwtScratch,
) -> Result<()> {
    let band_area = half_w * half_h;
    if half_w == 0
        || half_h == 0
        || ll.len() != band_area
        || hl.len() != band_area
        || lh.len() != band_area
        || hh.len() != band_area
    {
        return Err(Error::InvalidFrame(
            "inverse DWT sub-band size mismatch".into(),
        ));
    }

    DwtScratch::ensure_len(&mut scratch.inv_lo_e, band_area);
    DwtScratch::ensure_len(&mut scratch.inv_lo_o, band_area);
    DwtScratch::ensure_len(&mut scratch.inv_hi_e, band_area);
    DwtScratch::ensure_len(&mut scratch.inv_hi_o, band_area);
    let lo_e = &mut scratch.inv_lo_e[..band_area];
    let lo_o = &mut scratch.inv_lo_o[..band_area];
    let hi_e = &mut scratch.inv_hi_e[..band_area];
    let hi_o = &mut scratch.inv_hi_o[..band_area];

    // 1) 垂直逆提升：LL/LH → 水平低通偶/奇行，HL/HH → 水平高通偶/奇行。
    if band_area >= PARALLEL_ELEM_THRESHOLD {
        rayon::join(
            || vertical_inverse_into(ll, lh, lo_e, lo_o, half_w, half_h),
            || vertical_inverse_into(hl, hh, hi_e, hi_o, half_w, half_h),
        );
    } else {
        vertical_inverse_into(ll, lh, lo_e, lo_o, half_w, half_h);
        vertical_inverse_into(hl, hh, hi_e, hi_o, half_w, half_h);
    }

    // 2) 水平逆提升：每对行复用线程本地小缓冲，零每行堆分配。
    let out_w = half_w * 2;
    let out_rows = &mut out[..out_w * half_h * 2];
    let use_avx2 = has_avx2_fma();
    let do_inv_f32 = |lo: &[f32], hi: &[f32], dst: &mut [f32], lb: &mut [f32], hb: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: 已在阶段入口检测 AVX2+FMA。
            unsafe { avx2_kernels::inverse_row_to_f32(lo, hi, dst, lb, hb) };
            return;
        }
        let _ = use_avx2;
        inverse_row_to_f32(lo, hi, dst, lb, hb);
    };
    if out_w * half_h * 2 >= PARALLEL_ELEM_THRESHOLD {
        out_rows
            .par_chunks_exact_mut(out_w * 2)
            .enumerate()
            .for_each_init(
                || (vec![0.0f32; half_w], vec![0.0f32; half_w]),
                |(lb, hb), (y, pair_rows)| {
                    let (row0, row1) = pair_rows.split_at_mut(out_w);
                    let off = y * half_w;
                    do_inv_f32(
                        &lo_e[off..off + half_w],
                        &hi_e[off..off + half_w],
                        row0,
                        lb,
                        hb,
                    );
                    do_inv_f32(
                        &lo_o[off..off + half_w],
                        &hi_o[off..off + half_w],
                        row1,
                        lb,
                        hb,
                    );
                },
            );
    } else {
        let mut lb = vec![0.0f32; half_w];
        let mut hb = vec![0.0f32; half_w];
        for y in 0..half_h {
            let off = y * half_w;
            let r0 = (2 * y) * out_w;
            do_inv_f32(
                &lo_e[off..off + half_w],
                &hi_e[off..off + half_w],
                &mut out_rows[r0..r0 + out_w],
                &mut lb,
                &mut hb,
            );
            do_inv_f32(
                &lo_o[off..off + half_w],
                &hi_o[off..off + half_w],
                &mut out_rows[r0 + out_w..r0 + 2 * out_w],
                &mut lb,
                &mut hb,
            );
        }
    }
    Ok(())
}

/// 末级逆 2D-DWT：把 `(ll, hl, lh, hh)` 直接合成并融合 `+0.5`/裁剪/量化写入 `dst_w × dst_h` 8-bit 平面。
#[allow(clippy::too_many_arguments)]
fn inverse_stage_to_u8_into(
    ll: &[f32],
    hl: &[f32],
    lh: &[f32],
    hh: &[f32],
    half_w: usize,
    half_h: usize,
    dst_w: usize,
    dst_h: usize,
    out: &mut [u8],
    scratch: &mut DwtScratch,
) -> Result<()> {
    let band_area = half_w * half_h;
    if half_w == 0
        || half_h == 0
        || ll.len() != band_area
        || hl.len() != band_area
        || lh.len() != band_area
        || hh.len() != band_area
    {
        return Err(Error::InvalidFrame(
            "inverse DWT sub-band size mismatch".into(),
        ));
    }

    DwtScratch::ensure_len(&mut scratch.inv_lo_e, band_area);
    DwtScratch::ensure_len(&mut scratch.inv_lo_o, band_area);
    DwtScratch::ensure_len(&mut scratch.inv_hi_e, band_area);
    DwtScratch::ensure_len(&mut scratch.inv_hi_o, band_area);
    let lo_e = &mut scratch.inv_lo_e[..band_area];
    let lo_o = &mut scratch.inv_lo_o[..band_area];
    let hi_e = &mut scratch.inv_hi_e[..band_area];
    let hi_o = &mut scratch.inv_hi_o[..band_area];

    if band_area >= PARALLEL_ELEM_THRESHOLD {
        rayon::join(
            || vertical_inverse_into(ll, lh, lo_e, lo_o, half_w, half_h),
            || vertical_inverse_into(hl, hh, hi_e, hi_o, half_w, half_h),
        );
    } else {
        vertical_inverse_into(ll, lh, lo_e, lo_o, half_w, half_h);
        vertical_inverse_into(hl, hh, hi_e, hi_o, half_w, half_h);
    }

    let copy_h = dst_h.min(half_h * 2);
    let out_rows = &mut out[..dst_w * copy_h];
    let use_avx2 = has_avx2_fma();
    let do_inv_u8 = |lo: &[f32], hi: &[f32], dst: &mut [u8], lb: &mut [f32], hb: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: 已在阶段入口检测 AVX2+FMA。
            unsafe { avx2_kernels::inverse_row_to_u8(lo, hi, dst, lb, hb) };
            return;
        }
        let _ = use_avx2;
        inverse_row_to_u8(lo, hi, dst, lb, hb);
    };
    if dst_w * copy_h >= PARALLEL_ELEM_THRESHOLD {
        out_rows
            .par_chunks_mut(dst_w)
            .enumerate()
            .for_each_init(
                || (vec![0.0f32; half_w], vec![0.0f32; half_w]),
                |(lb, hb), (y, row)| {
                    let hy = y >> 1;
                    let off = hy * half_w;
                    let (lo_src, hi_src) = if (y & 1) == 0 {
                        (&lo_e[off..off + half_w], &hi_e[off..off + half_w])
                    } else {
                        (&lo_o[off..off + half_w], &hi_o[off..off + half_w])
                    };
                    do_inv_u8(lo_src, hi_src, row, lb, hb);
                },
            );
    } else {
        let mut lb = vec![0.0f32; half_w];
        let mut hb = vec![0.0f32; half_w];
        for y in 0..copy_h {
            let hy = y >> 1;
            let off = hy * half_w;
            let (lo_src, hi_src) = if (y & 1) == 0 {
                (&lo_e[off..off + half_w], &hi_e[off..off + half_w])
            } else {
                (&lo_o[off..off + half_w], &hi_o[off..off + half_w])
            };
            do_inv_u8(
                lo_src,
                hi_src,
                &mut out_rows[y * dst_w..(y + 1) * dst_w],
                &mut lb,
                &mut hb,
            );
        }
    }
    Ok(())
}

/// 复用金字塔与 scratch，从 8-bit 源平面直接执行完整前向 DWT（零补边缓冲、零转置）。
///
/// 首级调用 [`forward_stage_u8_into`] 边读 8-bit 像素边完成补边与 `-0.5` 平移；
/// 后续各级在 `scratch.ll_ping` / `scratch.ll_pong` 之间交替读写中间 LL，仅末级写入 `bands.ll`。
pub(crate) fn forward_component_from_u8_into(
    src: StridedPlane<'_>,
    geo: &ComponentGeometry,
    out: &mut WaveletComponent,
    scratch: &mut DwtScratch,
) -> Result<()> {
    let first_area = (geo.aligned_width / 2) * (geo.aligned_height / 2);
    DwtScratch::ensure_len(&mut scratch.ll_ping, first_area);
    DwtScratch::ensure_len(&mut scratch.ll_pong, first_area);

    let mut cur_in_ping = true;
    for level in geo.first_level..DECOMPOSITION_LEVELS {
        let width = geo.aligned_width >> (level - geo.first_level);
        let height = geo.aligned_height >> (level - geo.first_level);
        let half_w = width / 2;
        let half_h = height / 2;
        let band_area = half_w * half_h;
        let bands = out.level_mut(level);
        let is_final = level == DECOMPOSITION_LEVELS - 1;

        if level == geo.first_level {
            if is_final {
                let ll = bands.ll.as_mut().expect("final LL band");
                forward_stage_u8_into(
                    src,
                    width,
                    height,
                    &mut ll.data,
                    &mut bands.hl.data,
                    &mut bands.lh.data,
                    &mut bands.hh.data,
                )?;
            } else {
                forward_stage_u8_into(
                    src,
                    width,
                    height,
                    &mut scratch.ll_ping[..band_area],
                    &mut bands.hl.data,
                    &mut bands.lh.data,
                    &mut bands.hh.data,
                )?;
                cur_in_ping = true;
            }
        } else if is_final {
            let ll_in = if cur_in_ping {
                &scratch.ll_ping[..width * height]
            } else {
                &scratch.ll_pong[..width * height]
            };
            let ll = bands.ll.as_mut().expect("final LL band");
            forward_stage_f32_into(
                ll_in,
                width,
                height,
                &mut ll.data,
                &mut bands.hl.data,
                &mut bands.lh.data,
                &mut bands.hh.data,
            )?;
        } else {
            let (ll_in, ll_out) = if cur_in_ping {
                (
                    &scratch.ll_ping[..width * height],
                    &mut scratch.ll_pong[..band_area],
                )
            } else {
                (
                    &scratch.ll_pong[..width * height],
                    &mut scratch.ll_ping[..band_area],
                )
            };
            forward_stage_f32_into(
                ll_in,
                width,
                height,
                ll_out,
                &mut bands.hl.data,
                &mut bands.lh.data,
                &mut bands.hh.data,
            )?;
            cur_in_ping = !cur_in_ping;
        }
    }
    Ok(())
}

/// 复用 scratch，把小波金字塔直接逆变换并裁剪量化写入目标 8-bit 平面缓冲（零中间整图分配）。
///
/// 从最粗层级 `DECOMPOSITION_LEVELS - 1` 逐级向上合成：
/// - 中间级在 `scratch.inv_ll_a` / `scratch.inv_ll_b` 之间乒乓传递（通过 `std::mem::take` 临时移出
///   `Vec` 避免与 `scratch` 中 `inv_lo/hi` 临时缓冲的可变借用冲突，结束后原样归还保留容量）；
/// - 回到 `geo.first_level` 时走 [`inverse_stage_to_u8_into`]，直接融合 `+0.5`、裁剪与 `u8` 量化写入目标平面。
pub(crate) fn inverse_component_to_plane_into(
    wave: &WaveletComponent,
    geo: &ComponentGeometry,
    out: &mut [u8],
    scratch: &mut DwtScratch,
) -> Result<()> {
    let final_level = DECOMPOSITION_LEVELS - 1;
    let final_bands = wave.levels[final_level]
        .as_ref()
        .ok_or(Error::InvalidBitstream(
            "missing coarsest decomposition level",
        ))?;
    let ll_w = geo.aligned_width >> (final_level - geo.first_level) >> 1;
    let ll_h = geo.aligned_height >> (final_level - geo.first_level) >> 1;
    let max_mid_area = (geo.aligned_width / 2) * (geo.aligned_height / 2);
    DwtScratch::ensure_len(&mut scratch.inv_ll_a, max_mid_area);
    DwtScratch::ensure_len(&mut scratch.inv_ll_b, max_mid_area);

    let init_area = ll_w * ll_h;
    if let Some(ll) = &final_bands.ll {
        scratch.inv_ll_a[..init_area].copy_from_slice(&ll.data);
    } else {
        scratch.inv_ll_a[..init_area].fill(0.0);
    }

    let mut cur_w = ll_w;
    let mut cur_h = ll_h;
    let mut cur_in_a = true;

    for level in (geo.first_level..=final_level).rev() {
        let bands = wave.levels[level]
            .as_ref()
            .ok_or(Error::InvalidBitstream("missing decomposition level"))?;
        let area = cur_w * cur_h;
        if level == geo.first_level {
            let ll_in = if cur_in_a {
                std::mem::take(&mut scratch.inv_ll_a)
            } else {
                std::mem::take(&mut scratch.inv_ll_b)
            };
            let res = inverse_stage_to_u8_into(
                &ll_in[..area],
                &bands.hl.data,
                &bands.lh.data,
                &bands.hh.data,
                cur_w,
                cur_h,
                geo.width,
                geo.height,
                out,
                scratch,
            );
            if cur_in_a {
                scratch.inv_ll_a = ll_in;
            } else {
                scratch.inv_ll_b = ll_in;
            }
            res?;
        } else {
            let (ll_in, mut ll_out) = if cur_in_a {
                (
                    std::mem::take(&mut scratch.inv_ll_a),
                    std::mem::take(&mut scratch.inv_ll_b),
                )
            } else {
                (
                    std::mem::take(&mut scratch.inv_ll_b),
                    std::mem::take(&mut scratch.inv_ll_a),
                )
            };
            let out_area = area * 4;
            DwtScratch::ensure_len(&mut ll_out, out_area);
            let res = inverse_stage_to_f32_into(
                &ll_in[..area],
                &bands.hl.data,
                &bands.lh.data,
                &bands.hh.data,
                cur_w,
                cur_h,
                &mut ll_out[..out_area],
                scratch,
            );
            if cur_in_a {
                scratch.inv_ll_a = ll_in;
                scratch.inv_ll_b = ll_out;
            } else {
                scratch.inv_ll_b = ll_in;
                scratch.inv_ll_a = ll_out;
            }
            res?;
            cur_in_a = !cur_in_a;
            cur_w *= 2;
            cur_h *= 2;
        }
    }
    Ok(())
}

/// 对一个补边后的分量平面做完整前向 DWT。
///
/// `input` 必须正好是 `geo.aligned_width x geo.aligned_height`。
/// 返回按绝对层级索引的金字塔；4:2:0 色度从 level 1 开始。
#[allow(clippy::needless_range_loop)]
pub fn forward_component(input: &Band, geo: &ComponentGeometry) -> Result<WaveletComponent> {
    if input.width != geo.aligned_width || input.height != geo.aligned_height {
        return Err(Error::InvalidFrame(format!(
            "component {} input is {}x{}, expected {}x{}",
            geo.component, input.width, input.height, geo.aligned_width, geo.aligned_height
        )));
    }

    let mut out = WaveletComponent::zero(geo);
    let mut scratch = DwtScratch::default();
    let first_area = (geo.aligned_width / 2) * (geo.aligned_height / 2);
    DwtScratch::ensure_len(&mut scratch.ll_ping, first_area);
    DwtScratch::ensure_len(&mut scratch.ll_pong, first_area);

    let mut cur_in_ping = true;
    for level in geo.first_level..DECOMPOSITION_LEVELS {
        let width = geo.aligned_width >> (level - geo.first_level);
        let height = geo.aligned_height >> (level - geo.first_level);
        let band_area = (width / 2) * (height / 2);
        let bands = out.level_mut(level);
        let is_final = level == DECOMPOSITION_LEVELS - 1;

        if level == geo.first_level {
            if is_final {
                let ll = bands.ll.as_mut().expect("final LL band");
                forward_stage_f32_into(
                    &input.data,
                    width,
                    height,
                    &mut ll.data,
                    &mut bands.hl.data,
                    &mut bands.lh.data,
                    &mut bands.hh.data,
                )?;
            } else {
                forward_stage_f32_into(
                    &input.data,
                    width,
                    height,
                    &mut scratch.ll_ping[..band_area],
                    &mut bands.hl.data,
                    &mut bands.lh.data,
                    &mut bands.hh.data,
                )?;
                cur_in_ping = true;
            }
        } else if is_final {
            let ll_in = if cur_in_ping {
                &scratch.ll_ping[..width * height]
            } else {
                &scratch.ll_pong[..width * height]
            };
            let ll = bands.ll.as_mut().expect("final LL band");
            forward_stage_f32_into(
                ll_in,
                width,
                height,
                &mut ll.data,
                &mut bands.hl.data,
                &mut bands.lh.data,
                &mut bands.hh.data,
            )?;
        } else {
            let (ll_in, ll_out) = if cur_in_ping {
                (
                    &scratch.ll_ping[..width * height],
                    &mut scratch.ll_pong[..band_area],
                )
            } else {
                (
                    &scratch.ll_pong[..width * height],
                    &mut scratch.ll_ping[..band_area],
                )
            };
            forward_stage_f32_into(
                ll_in,
                width,
                height,
                ll_out,
                &mut bands.hl.data,
                &mut bands.lh.data,
                &mut bands.hh.data,
            )?;
            cur_in_ping = !cur_in_ping;
        }
    }

    Ok(out)
}

/// 从金字塔重建补边后的分量平面。
///
/// 从最粗 LL 开始，逐级加上对应层级的 HL/LH/HH，直到回到
/// `geo.aligned_width x geo.aligned_height`。
pub fn inverse_component(wave: &WaveletComponent, geo: &ComponentGeometry) -> Result<Band> {
    let final_level = DECOMPOSITION_LEVELS - 1;
    let final_bands = wave.levels[final_level]
        .as_ref()
        .ok_or(Error::InvalidBitstream(
            "missing coarsest decomposition level",
        ))?;
    let ll_w = geo.aligned_width >> (final_level - geo.first_level) >> 1;
    let ll_h = geo.aligned_height >> (final_level - geo.first_level) >> 1;
    let mut scratch = DwtScratch::default();
    let max_area = geo.aligned_width * geo.aligned_height;
    DwtScratch::ensure_len(&mut scratch.inv_ll_a, max_area);
    DwtScratch::ensure_len(&mut scratch.inv_ll_b, max_area);

    let init_area = ll_w * ll_h;
    if let Some(ll) = &final_bands.ll {
        scratch.inv_ll_a[..init_area].copy_from_slice(&ll.data);
    } else {
        scratch.inv_ll_a[..init_area].fill(0.0);
    }

    let mut cur_w = ll_w;
    let mut cur_h = ll_h;
    let mut cur_in_a = true;

    for level in (geo.first_level..=final_level).rev() {
        let bands = wave.levels[level]
            .as_ref()
            .ok_or(Error::InvalidBitstream("missing decomposition level"))?;
        let area = cur_w * cur_h;
        let out_area = area * 4;
        let (ll_in, mut ll_out) = if cur_in_a {
            (
                std::mem::take(&mut scratch.inv_ll_a),
                std::mem::take(&mut scratch.inv_ll_b),
            )
        } else {
            (
                std::mem::take(&mut scratch.inv_ll_b),
                std::mem::take(&mut scratch.inv_ll_a),
            )
        };
        DwtScratch::ensure_len(&mut ll_out, out_area);
        let res = inverse_stage_to_f32_into(
            &ll_in[..area],
            &bands.hl.data,
            &bands.lh.data,
            &bands.hh.data,
            cur_w,
            cur_h,
            &mut ll_out[..out_area],
            &mut scratch,
        );
        if cur_in_a {
            scratch.inv_ll_a = ll_in;
            scratch.inv_ll_b = ll_out;
        } else {
            scratch.inv_ll_b = ll_in;
            scratch.inv_ll_a = ll_out;
        }
        res?;
        cur_in_a = !cur_in_a;
        cur_w *= 2;
        cur_h *= 2;
    }

    if cur_w != geo.aligned_width || cur_h != geo.aligned_height {
        return Err(Error::InvalidFrame(
            "inverse DWT produced unexpected dimensions".into(),
        ));
    }
    let mut data = if cur_in_a {
        scratch.inv_ll_a
    } else {
        scratch.inv_ll_b
    };
    data.truncate(cur_w * cur_h);
    Band::from_data(cur_w, cur_h, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{ChromaSubsampling, VideoInfo};
    use crate::geometry::Geometry;

    /// 一维提升正/逆变换应能在浮点误差内恢复原信号。
    #[test]
    fn lifting_roundtrip_is_accurate() {
        let original: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin() + 0.1).collect();
        let mut low = vec![0.0f32; 32];
        let mut high = vec![0.0f32; 32];
        forward_row_f32(&original, &mut low, &mut high);
        let mut reconstructed = vec![0.0f32; 64];
        let mut lb = vec![0.0f32; 32];
        let mut hb = vec![0.0f32; 32];
        inverse_row_to_f32(&low, &high, &mut reconstructed, &mut lb, &mut hb);
        for (a, b) in original.iter().zip(&reconstructed) {
            assert!((a - b).abs() < 1e-4, "{a} != {b}");
        }
    }

    /// 分量级正/逆 DWT 的误差应远小于量化误差。
    #[test]
    fn component_roundtrip_is_accurate() {
        let info = VideoInfo::new(320, 192, ChromaSubsampling::Chroma420);
        let geo = Geometry::new(info).unwrap();
        let cg = geo.component(0);
        let mut input = Band::zero(cg.aligned_width, cg.aligned_height);
        for y in 0..input.height {
            for x in 0..input.width {
                input.data[y * input.width + x] =
                    ((x as f32 * 0.071).sin() + (y as f32 * 0.053).cos()) * 0.25;
            }
        }
        let wave = forward_component(&input, cg).unwrap();
        let output = inverse_component(&wave, cg).unwrap();
        let mut max_error = 0.0f32;
        for (a, b) in input.data.iter().zip(&output.data) {
            max_error = max_error.max((a - b).abs());
        }
        assert!(max_error < 2e-3, "max error {max_error}");
    }

    /// 验证 AVX2+FMA 水平与 1-pass 垂直滚动窗内核与标量实现逐位完全一致（含非对齐尺寸）。
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_kernels_are_bit_exact_with_scalar() {
        if !has_avx2_fma() {
            return;
        }
        // 覆盖 16 倍数、8+尾部、奇数源宽等边界
        for &(half_w, half_h, src_w) in &[(29usize, 13usize, 55usize), (64, 16, 128), (19, 4, 37)] {
            let width = half_w * 2;
            let src_f32: Vec<f32> = (0..width).map(|i| ((i as f32 * 0.19).sin()) * 0.45).collect();
            let (mut lo_s, mut hi_s) = (vec![0.0f32; half_w], vec![0.0f32; half_w]);
            let (mut lo_v, mut hi_v) = (vec![0.0f32; half_w], vec![0.0f32; half_w]);
            forward_row_f32(&src_f32, &mut lo_s, &mut hi_s);
            unsafe { avx2_kernels::forward_row_f32(&src_f32, &mut lo_v, &mut hi_v) };
            for i in 0..half_w {
                assert_eq!(lo_s[i].to_bits(), lo_v[i].to_bits(), "f32 fwd lo[{i}]");
                assert_eq!(hi_s[i].to_bits(), hi_v[i].to_bits(), "f32 fwd hi[{i}]");
            }

            // 8-bit 平面 + NV12 交错
            let src_u8: Vec<u8> = (0..src_w * 2).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            for &(stride, offset) in &[(1usize, 0usize), (2, 0), (2, 1)] {
                forward_row_u8(&src_u8, src_w, stride, offset, &mut lo_s, &mut hi_s);
                unsafe {
                    avx2_kernels::forward_row_u8(&src_u8, src_w, stride, offset, &mut lo_v, &mut hi_v);
                }
                for i in 0..half_w {
                    assert_eq!(lo_s[i].to_bits(), lo_v[i].to_bits(), "u8 fwd lo[{i}]");
                    assert_eq!(hi_s[i].to_bits(), hi_v[i].to_bits(), "u8 fwd hi[{i}]");
                }
            }

            // 逆水平 f32 & u8
            let (mut out_f_s, mut out_f_v) = (vec![0.0f32; width], vec![0.0f32; width]);
            let (mut lb, mut hb) = (vec![0.0f32; half_w], vec![0.0f32; half_w]);
            inverse_row_to_f32(&lo_s, &hi_s, &mut out_f_s, &mut lb, &mut hb);
            unsafe { avx2_kernels::inverse_row_to_f32(&lo_s, &hi_s, &mut out_f_v, &mut lb, &mut hb) };
            for i in 0..width {
                assert_eq!(out_f_s[i].to_bits(), out_f_v[i].to_bits(), "inv f32[{i}]");
            }

            let (mut out_u_s, mut out_u_v) = (vec![0u8; src_w], vec![0u8; src_w]);
            inverse_row_to_u8(&lo_s, &hi_s, &mut out_u_s, &mut lb, &mut hb);
            unsafe { avx2_kernels::inverse_row_to_u8(&lo_s, &hi_s, &mut out_u_v, &mut lb, &mut hb) };
            assert_eq!(out_u_s, out_u_v, "inv u8 mismatch");

            // 垂直前向 & 垂直逆向 1-pass 滚动窗
            let area = half_w * half_h;
            let mut v_lo_s: Vec<f32> = (0..area).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
            let mut v_hi_s: Vec<f32> = (0..area).map(|i| ((i as f32) * 0.29).cos() * 0.4).collect();
            let mut v_lo_v = v_lo_s.clone();
            let mut v_hi_v = v_hi_s.clone();
            unsafe {
                vertical_forward_strip(v_lo_s.as_mut_ptr(), v_hi_s.as_mut_ptr(), half_w, half_h, 0, half_w);
                avx2_kernels::vertical_forward_strip_avx2(
                    v_lo_v.as_mut_ptr(),
                    v_hi_v.as_mut_ptr(),
                    half_w,
                    half_h,
                    0,
                    half_w,
                );
            }
            for i in 0..area {
                assert_eq!(v_lo_s[i].to_bits(), v_lo_v[i].to_bits(), "vert fwd lo[{i}]");
                assert_eq!(v_hi_s[i].to_bits(), v_hi_v[i].to_bits(), "vert fwd hi[{i}]");
            }

            let (mut de_s, mut do_s) = (vec![0.0f32; area], vec![0.0f32; area]);
            let (mut de_v, mut do_v) = (vec![0.0f32; area], vec![0.0f32; area]);
            unsafe {
                vertical_inverse_strip(
                    v_lo_s.as_ptr(),
                    v_hi_s.as_ptr(),
                    de_s.as_mut_ptr(),
                    do_s.as_mut_ptr(),
                    half_w,
                    half_h,
                    0,
                    half_w,
                );
                avx2_kernels::vertical_inverse_strip_avx2(
                    v_lo_s.as_ptr(),
                    v_hi_s.as_ptr(),
                    de_v.as_mut_ptr(),
                    do_v.as_mut_ptr(),
                    half_w,
                    half_h,
                    0,
                    half_w,
                );
            }
            for i in 0..area {
                assert_eq!(de_s[i].to_bits(), de_v[i].to_bits(), "vert inv e[{i}]");
                assert_eq!(do_s[i].to_bits(), do_v[i].to_bits(), "vert inv o[{i}]");
            }
        }
    }
}
