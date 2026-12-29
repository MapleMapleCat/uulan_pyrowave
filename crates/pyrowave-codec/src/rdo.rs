//! 整帧率失真优化（RDO）。
//!
//! 本模块实现参考 GPU 路径中 `analyze` / `finalize` / `resolve` 三个 compute pass
//! 的 CPU 等价算法，用于在单帧硬字节预算下全局分配每个 32x32 块的位平面截断档位 `q`。
//!
//! # 算法概览（128 量化桶 × 16 块空间子区）
//!
//! 1. **率点聚合（`Block32Rate`）**：每个 32x32 块聚合最多 16 个 8x8 量化块，产出
//!    `q = 0..=15` 共 16 档截断（丢弃低 `q` 个位平面）后的打包字数 `words[q]`
//!    （32 位字）与 CSF 加权失真 `distortion[q]`。
//! 2. **失真-码率边际目标函数与对数分桶（`distortion_to_bucket`）**：
//!    以满质量 `q = 0` 为基准，计算截断到 `q` 时每省 1 个 32 位字引入的加权失真增量：
//!    `ratio = (distortion[q] - distortion[0]) / (words[0] - words[q])`，
//!    并通过 `60 + 2 * log2(ratio)` 映射到 128 个对数桶（每桶约 `sqrt(2)` ≈ 1.5 dB）。
//!    桶号越小说明“省字节的视觉代价越低”，越应优先裁切。
//! 3. **桶号严格单调化与边界裁剪（`make_monotonic`）**：
//!    先将第 `q` 档桶号预裁剪至 `112 + q`，再运行与 GPU shader 一致的 4 步
//!    Hillis-Steele 前缀最大值（步长 1/2/4/8），保证 `buckets[q] >= buckets[q-1] + 1`
//!    且最终夹紧在 `[0, 127]`。这样同一块越深截断的桶号越靠后，按桶顺序扫描即可
//!    保持“先轻后重”的截断次序。
//! 4. **16 子区细分与 2048 格前缀和（`resolve_with_scratch`）**：
//!    按 `subdivision = (block_index >> block_index_shamt).min(15)` 把块空间划分为
//!    16 个子区，形成 `bin = bucket * 16 + subdivision` 共 `128 * 16 = 2048` 格。
//!    对所有格子的字数节省量做 `u64` inclusive 前缀和，找到首次满足
//!    `saved >= consumed_words - target_words` 的截断红线 `cut_bin`：
//!    - `bin < cut_bin` 的操作全部应用；
//!    - `bin == cut_bin` 的操作按 `(block_index 升序, q 升序)` 依次应用直至达标；
//!    - 若所有操作用尽仍超预算（`cut_bin == None`），则全部应用以尽量逼近目标。
//!
//! # 防溢出与边界保护
//!
//! - 整帧累计字数、2048 格前缀和与节省量均使用 `u64`，避免高分辨率帧下 `u32` 累加溢出；
//! - 所有码率差值与预算差值使用 `saturating_sub`，防止非单调噪声或零预算导致的无符号下溢；
//! - 浮点比值在分母为 0 或分子/分母非正时直接归入 0 号桶，下界经 `.max(0.0)` 保护后再转 `u32`。

use crate::quant::block::{f16_bits_to_f32, CompactQuantBlock, QuantizedBlock};

/// RDO 桶数量；每桶约 1.5 dB 的边际代价分辨率（`2 * log2(ratio)` 步进）。
pub const NUM_BUCKETS: usize = 128;
/// 把块空间切成 16 个子区，降低单桶内的截断粒度，避免整桶同时截断造成码率过冲。
pub const BLOCK_SPACE_SUBDIVISIONS: usize = 16;
/// 全局直方图总格数：`128 * 16 = 2048`，恰好可在栈上以 `[u64; 2048]`（16 KiB）直接累加。
const NUM_BINS: usize = NUM_BUCKETS * BLOCK_SPACE_SUBDIVISIONS;

/// RDO 跨帧复用工作区，消除每帧 2048 个小 `Vec` 分配与重分配。
#[derive(Default)]
pub(crate) struct RdoScratch {
    /// 扁平收集的所有非零节省操作 `(bin, op)`，天然保持 `(block_index 升序, q 升序)`。
    raw_ops: Vec<(u16, RdOperation)>,
    /// 输出缓冲：每个 32x32 块最终选中的截断档位 `q`（长度等于 `block_count`）。
    quant: Vec<u8>,
}

/// 一个 32x32 块在 q=0..15 下的率点。
#[derive(Clone, Copy, Debug, Default)]
pub struct Block32Rate {
    /// 每个 q 档位打包后的 32 位字数。
    pub words: [u32; 16],
    /// 每个 q 档位的加权失真。
    pub distortion: [f32; 16],
}

impl Block32Rate {
    /// 把最多 16 个 8x8 块聚合成一个 32x32 块的率点。
    ///
    /// 频带边缘不足 16 个块时，调用方用默认空块补齐；空块不会增加成本。
    /// 码率模型与 v1 包格式严格对齐：
    /// - 每个非空 8x8 块额外计入 `24 bit`（16 位控制字 + 8 位 `qscale`）；
    /// - 只要 32x32 块内存在至少一个非空 8x8 块，再叠加 `64 bit` 的 32x32 块头，
    ///   并按 `div_ceil(32)` 向上对齐到 32 位字。
    pub fn analyze(blocks: &[QuantizedBlock]) -> Self {
        debug_assert!(blocks.len() <= 16);
        let mut rate = Self::default();
        // 对每个 q 档位分别累加 8x8 块成本和失真。
        for q in 0..16usize {
            let mut bits = 0u32;
            let mut distortion = 0.0f32;
            for block in blocks {
                // 超过块自身平面数的 q 夹紧到 `num_planes`（“整块丢弃”的哨兵率点）。
                let index = (q as u32).min(block.num_planes) as usize;
                let point = block.rd(index);
                // 非空 8x8 块额外带 24 bit 的 control word (16b) + qscale (8b)。
                if point.cost_bits != 0 {
                    bits += point.cost_bits as u32 + 24;
                }
                distortion += point.distortion;
            }
            if bits != 0 {
                // 32x32 块头固定 64 bit；整包向上对齐到 32 位字边界。
                bits += 64; // 32x32 block header
                rate.words[q] = bits.div_ceil(32);
            }
            rate.distortion[q] = distortion;
        }
        rate
    }

    /// 从 CPU 紧凑量化块聚合 32x32 块率点（空块零成本跳过，保持与 [`Self::analyze`] 严格一致的浮点累加顺序）。
    ///
    /// 与 [`Self::analyze`] 的区别在于将循环内外翻转并在 `q >= num_planes` 段复用“整块丢弃”率点，
    /// 既减少重复 `f16 -> f32` 解码，又保证非空块按 0..16 原顺序累加、逐 ULP 等价。
    /// `clear_if_empty` 仅用于 TDC 帧中须覆盖旧参考的 Intra 块。非空档位已包含块头。
    pub(crate) fn analyze_compact(blocks: &[CompactQuantBlock], clear_if_empty: bool) -> Self {
        debug_assert!(blocks.len() <= 16);
        let mut bits = [0u32; 16];
        let mut dist = [0.0f32; 16];
        let mut any_nonempty = false;

        // 外层按块 0..16 顺序累加：空块恒贡献 0 位与 +0.0 失真，直接跳过仅触碰首条缓存行；
        // 非空块按原顺序依次累加到各 q 档，保证与 `analyze` 逐 ULP 一致。
        for block in blocks {
            if block.code_word == 0 {
                continue;
            }
            any_nonempty = true;
            let np = block.num_planes as usize;
            // `cost_bits` / `distortion_f16` 长度为 16（下标 0..=15），先截断至 15 防止越界。
            let limit = np.min(15);
            for q in 0..limit {
                let c = block.cost_bits[q] as u32;
                if c != 0 {
                    bits[q] += c + 24;
                }
                dist[q] += f16_bits_to_f32(block.distortion_f16[q]);
            }
            // q >= limit 的所有档位均落在同一个“最大截断/整块丢弃”率点，只需解码一次 f16。
            let discard_c = block.cost_bits[limit] as u32;
            let discard_d = f16_bits_to_f32(block.distortion_f16[limit]);
            if discard_c != 0 {
                for q in limit..16 {
                    bits[q] += discard_c + 24;
                    dist[q] += discard_d;
                }
            } else {
                for q in limit..16 {
                    dist[q] += discard_d;
                }
            }
        }

        let mut rate = Self::default();
        if clear_if_empty {
            rate.words.fill((crate::bitstream::BLOCK_HEADER_SIZE / 4) as u32);
        }
        if !any_nonempty {
            return rate;
        }
        for q in 0..16usize {
            if bits[q] != 0 {
                // 叠加 64-bit 32x32 块头后按 32 位字向上对齐。
                rate.words[q] = (bits[q] + 64).div_ceil(32);
            }
            rate.distortion[q] = dist[q];
        }
        rate
    }
}

/// 一个已经分桶的降质操作：把某个 32x32 块从 `q - 1` 截断到 `q`。
#[derive(Clone, Copy, Debug)]
struct RdOperation {
    /// 全局 32x32 块索引。
    block: u32,
    /// 目标截断档位 `q`（1..=15）。
    quant: u8,
    /// 从 `q - 1` 切到 `q` 带来的边际字数节省（32 位字，恒 > 0）。
    saving: u32,
}

/// 一次全局 RDO 的结果。
#[derive(Clone, Debug)]
pub struct RdoResult {
    /// 每个 32x32 块最终选中的 q（0..15）。
    pub quant: Vec<u8>,
    /// 满质量（q=0）时整帧 payload 的 32 位字数。
    pub consumed_words: u64,
    /// 去掉 8 字节 sequence 头后、按 32 位字对齐的预算。
    pub target_words: u64,
    /// 实际选中操作节省的字数。
    pub saved_words: u64,
    /// 累计节省首次达到目标时的桶号；不需要截断时为 None。
    pub cut_bucket: Option<usize>,
}

/// 把失真-码率边际代价映射到 128 个对数桶（未做上界裁剪，交由 [`make_monotonic`] 统一夹紧）。
///
/// 目标函数定义为相对满质量基准点 `(base_distortion, base_cost)` 的平均边际失真斜率：
/// `ratio = (distortion - base_distortion) / (base_cost - cost)`，其中：
/// - 分子是截断到 `q` 后增加的 CSF 加权主观失真；
/// - 分母是节省的 32 位字数；
/// - 比值越小代表单位码率节省付出的失真越低，越值得优先截断。
///
/// 边界与防溢出保护：
/// - 成本未下降或出现非正分子/分母时直接归入 0 号桶，避免除零与 `log2(<= 0)` 产生 `NaN`/`-inf`；
/// - `60.0 + 2.0 * log2(ratio)` 在极小比值下可能为负，经 `(index + 0.5).max(0.0)` 截断到非负后再转 `u32`。
fn distortion_to_bucket(distortion: f32, cost: f32, base_distortion: f32, base_cost: f32) -> u32 {
    // 成本没有下降，说明这一档不省任何字节，直接放 0 号桶。
    if cost == base_cost {
        return 0;
    }
    let numerator = (distortion - base_distortion).max(0.0);
    let denominator = base_cost - cost;
    // 零失真增长或非法负收益均放 0 号桶，防止 log2 输入非正。
    if numerator <= 0.0 || denominator <= 0.0 {
        return 0;
    }
    // 60 + 2*log2(ratio)：将 ratio ∈ [2^-30, 2^33.5] 线性映射到约 0..127，
    // 相邻桶斜率相差 sqrt(2) ≈ 1.414 倍（约 1.5 dB）；+0.5 实现四舍五入。
    let index = 60.0 + 2.0 * (numerator / denominator).log2();
    (index + 0.5).max(0.0) as u32
}

/// 强制 `q = 0..=15` 的桶号严格递增（相邻档至少 +1）并夹紧到 `[0, NUM_BUCKETS - 1]`。
///
/// 这样同一个块越往深处截断，桶号一定越靠后；RDO 只需按桶顺序扫描即可保证
/// “先轻后重”的截断顺序不会因局部斜率非凸而打乱。
#[allow(clippy::needless_range_loop)]
fn make_monotonic(buckets: &mut [u32; 16]) {
    // 预裁剪上限为 (128 - 16 + i) = 112 + i：
    // 为后续 15 - i 个更高档位预留严格递增空间，使单调化后不会在尾部撞顶并产生相等桶号。
    for i in 0..16 {
        buckets[i] = buckets[i].min((NUM_BUCKETS - BLOCK_SPACE_SUBDIVISIONS + i) as u32);
    }
    // 与 GPU shader 等价的 4 步 Hillis-Steele 前缀最大值：
    // 经过步长 1/2/4/8 后，满足 buckets[i] >= max_{j < i}(old[j] + (i - j))，即严格递增。
    for step in [1usize, 2, 4, 8] {
        let old = *buckets;
        for i in step..16 {
            buckets[i] = buckets[i].max(old[i - step] + step as u32);
        }
    }
    // 防御性终极夹紧，确保作为 bin 下标时绝不越过 0..=127。
    for bucket in buckets {
        *bucket = (*bucket).min((NUM_BUCKETS - 1) as u32);
    }
}

/// 单步边际斜率相对原点割线桶号的最大上浮档位（每桶约 1.5 dB，+3 桶约 4.5 dB）。
///
/// 防止低幅密集纹理块在最后一步整块清零（免除 64-bit 块头 + 24-bit×N 槽头）时被原点平均斜率掩盖真实代价，
/// 同时以 `+3` 桶封顶避免极小高频块越级抢占中低频主干预算。
const RDO_STEP_BUCKET_CAP: u32 = 3;

/// 计算单个 32x32 块的 16 个单调化桶号，并返回总可节省字数。
#[allow(clippy::needless_range_loop)]
fn bucket_table(rate: &Block32Rate) -> ([u32; 16], u32) {
    // q = 0 为满质量基准点；buckets[0] 恒为 0。
    let base_distortion = rate.distortion[0];
    let base_cost = rate.words[0] as f32;
    let mut buckets = [0u32; 16];
    for q in 1..16 {
        let b_secant = distortion_to_bucket(
            rate.distortion[q],
            rate.words[q] as f32,
            base_distortion,
            base_cost,
        );
        let b_step = distortion_to_bucket(
            rate.distortion[q],
            rate.words[q] as f32,
            rate.distortion[q - 1],
            rate.words[q - 1] as f32,
        );
        buckets[q] = b_secant.max(b_step.min(b_secant + RDO_STEP_BUCKET_CAP));
    }
    // 强制严格单调并夹紧至 [0, 127]，保证 q 越大桶号越靠后。
    make_monotonic(&mut buckets);
    // 总节省 = 从 q = 0 一路截断到 q = 15 的逐档边际节省之和（saturating_sub 防下溢）。
    let total_saving: u32 = (1..16)
        .map(|q| rate.words[q - 1].saturating_sub(rate.words[q]))
        .sum();
    (buckets, total_saving)
}

/// 执行全局 RDO（复用 `scratch` 内的扁平操作缓冲，零小 `Vec` 分配）。
///
/// 返回 `(quant, consumed_words, saved_words, cut_bucket)`：
/// - `quant`：借自 `scratch.quant` 的每块最终截断档位切片；
/// - `consumed_words`：满质量（`q = 0`）下的整帧 payload 字数（`u64` 防溢出）；
/// - `saved_words`：实际应用截断操作后节省的总字数；
/// - `cut_bucket`：截断红线所在的量化桶号（0..=127），预算充足无需截断或全部用尽仍超支时为 `None`。
#[allow(clippy::needless_range_loop)]
pub(crate) fn resolve_with_scratch<'a>(
    rates: &[Block32Rate],
    block_index_shamt: u32,
    target_words: u64,
    scratch: &'a mut RdoScratch,
) -> (&'a [u8], u64, u64, Option<usize>) {
    let block_count = rates.len();
    let mut consumed_words = 0u64;
    // 2048 格字数节省直方图（128 桶 × 16 子区），u64 防止大分辨率高码率帧累加溢出。
    let mut bin_savings = [0u64; NUM_BINS];
    scratch.raw_ops.clear();
    scratch.quant.clear();
    scratch.quant.resize(block_count, 0);

    // 阶段 1：逐块按 (block_index 升序, q 升序) 收集非零边际节省操作到单个扁平缓冲，
    // 同时在栈上累加 2048 格直方图。
    for (block_index, rate) in rates.iter().enumerate() {
        let w0 = rate.words[0];
        if w0 == 0 {
            // 满质量即为空块，不占字节也没有可截断空间。
            continue;
        }
        consumed_words += w0 as u64;
        let (buckets, _) = bucket_table(rate);
        // 用 Geometry 预计算的移位量将 block_index 映射到 16 个子区，并夹紧到 0..=15 防越界。
        let subdivision = (((block_index as u32) >> block_index_shamt) as usize)
            .min(BLOCK_SPACE_SUBDIVISIONS - 1);

        for q in 1..16 {
            // 仅记录真正带来字数下降的档位跃迁；saturating_sub 防止舍入抖动下溢。
            let saving = rate.words[q - 1].saturating_sub(rate.words[q]);
            if saving == 0 {
                continue;
            }
            // bin ∈ [0, 2047]：外层按代价桶升序，同桶内按块空间子区升序。
            let bin = buckets[q] as usize * BLOCK_SPACE_SUBDIVISIONS + subdivision;
            scratch.raw_ops.push((
                bin as u16,
                RdOperation {
                    block: block_index as u32,
                    quant: q as u8,
                    saving,
                },
            ));
            bin_savings[bin] += saving as u64;
        }
    }

    // 阶段 2：栈上原地做 2048 格 inclusive 前缀和，得到“截断至含该格时”的累计节省字数。
    for i in 1..NUM_BINS {
        bin_savings[i] += bin_savings[i - 1];
    }

    // 计算需要削减的最小字数；预算充裕（consumed <= target）时所有块保持 q = 0 早退。
    let required = consumed_words.saturating_sub(target_words);
    if required == 0 {
        return (&scratch.quant, consumed_words, 0, None);
    }

    // 阶段 3：定位首个使累计节省 >= required 的截断格 `cut_bin` 及其所属桶号。
    let cut_bin = bin_savings.iter().position(|&saved| saved >= required);
    let cut_bucket = cut_bin.map(|index| index / BLOCK_SPACE_SUBDIVISIONS);

    let saved_words = match cut_bin {
        None => {
            // 极端低预算兜底：把所有可截断操作全部应用（仍可能超出 target_words，由上层标记超预算）。
            for &(_, op) in &scratch.raw_ops {
                let idx = op.block as usize;
                scratch.quant[idx] = scratch.quant[idx].max(op.quant);
            }
            bin_savings[NUM_BINS - 1]
        }
        Some(cb) => {
            // 截断格之前的全部操作（bin < cb）必然全部应用：由于 `max` 满足交换结合律，
            // 直接单遍扫描 `raw_ops` 即可，无需按 bin 桶排序；
            // 截断格内的操作（bin == cb）在 `raw_ops` 中天然保持 (block_index 升序, q 升序)，
            // 累加至 `saved >= required` 即停，避免在临界格内过度截断。
            let cb_u16 = cb as u16;
            let mut saved = if cb > 0 { bin_savings[cb - 1] } else { 0 };
            for &(bin, op) in &scratch.raw_ops {
                if bin < cb_u16 {
                    let idx = op.block as usize;
                    scratch.quant[idx] = scratch.quant[idx].max(op.quant);
                } else if bin == cb_u16 && saved < required {
                    let idx = op.block as usize;
                    scratch.quant[idx] = scratch.quant[idx].max(op.quant);
                    saved += op.saving as u64;
                }
            }
            saved
        }
    };

    (&scratch.quant, consumed_words, saved_words, cut_bucket)
}

/// 执行全局 RDO（独立便捷入口，内部创建临时 `RdoScratch`）。
///
/// - `rates`：所有 32x32 块的率失真曲线，按全局 `block_index` 顺序排列；
/// - `block_index_shamt`：由 `Geometry` 计算的右移位数，用于把块索引映射到 16 个子区；
/// - `_blocks_aligned`：保留以对齐 GPU 路径接口参数签名，CPU 实现不使用；
/// - `target_words`：去掉 8 字节 sequence 头、按 32 位字对齐后的 payload 预算。
///
/// 返回包含每块最终截断档位 `q` 与码率统计的 [`RdoResult`]。
#[allow(clippy::needless_range_loop)]
pub fn resolve(
    rates: &[Block32Rate],
    block_index_shamt: u32,
    _blocks_aligned: u32,
    target_words: u64,
) -> RdoResult {
    let mut scratch = RdoScratch::default();
    let (quant, consumed_words, saved_words, cut_bucket) =
        resolve_with_scratch(rates, block_index_shamt, target_words, &mut scratch);
    RdoResult {
        quant: quant.to_vec(),
        consumed_words,
        target_words,
        saved_words,
        cut_bucket,
    }
}

/// 返回 2048 个格子的 inclusive 累计节省字数（128 桶 × 16 子区），供诊断与与 GPU 前缀和对拍测试使用。
#[allow(clippy::needless_range_loop)]
pub fn bucket_prefix(rates: &[Block32Rate], block_index_shamt: u32) -> Vec<u64> {
    let mut bin_savings = vec![0u64; NUM_BUCKETS * BLOCK_SPACE_SUBDIVISIONS];
    // 与 resolve_with_scratch 相同地投桶，但不应用截断操作。
    for (block_index, rate) in rates.iter().enumerate() {
        let (buckets, _) = bucket_table(rate);
        let subdivision = ((block_index as u32) >> block_index_shamt) as usize;
        for q in 1..16 {
            let saving = rate.words[q - 1].saturating_sub(rate.words[q]);
            if saving != 0 {
                let bin = buckets[q] as usize * BLOCK_SPACE_SUBDIVISIONS + subdivision;
                bin_savings[bin] += saving as u64;
            }
        }
    }
    // 原地做 inclusive 前缀和。
    for i in 1..bin_savings.len() {
        bin_savings[i] += bin_savings[i - 1];
    }
    bin_savings
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 单调化后每个 q 的桶号必须严格大于前一个。
    #[test]
    fn monotonic_buckets_are_strictly_increasing() {
        let mut buckets = [3u32; 16];
        make_monotonic(&mut buckets);
        for i in 1..16 {
            assert!(buckets[i] > buckets[i - 1], "{buckets:?}");
        }
    }

    /// 单个块的简单预算：目标 40 字，必须至少削掉 60 字。
    #[test]
    fn trivial_rate_control() {
        let mut rate = Block32Rate::default();
        for q in 0..16 {
            rate.words[q] = 100 - q as u32 * 6;
            rate.distortion[q] = q as f32 * 10.0;
        }
        let result = resolve(&[rate], 0, 16, 40);
        assert_eq!(result.consumed_words, 100);
        assert_eq!(result.target_words, 40);
        assert!(result.quant[0] > 0);
        assert!(result.saved_words >= 60);
    }
}
