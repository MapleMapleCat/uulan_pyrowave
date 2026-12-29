//! PyroWave 编解码基准：面向局域网高带宽（60 fps、100–800 Mbps、1080p–4K 4:2:0/4:4:4）的
//! CPU 与 Vulkan 后端吞吐、码率和画质测试。
//!
//! 运行方式（必须用 release，debug 数字没有参考价值）：
//!
//! ```text
//! cargo run --release -p uulan-pyrowave --example bench
//! cargo run --release -p uulan-pyrowave --example bench -- --frames 20
//! PYROWAVE_ACCEL=cpu    cargo run --release -p uulan-pyrowave --example bench
//! PYROWAVE_ACCEL=vulkan cargo run --release -p uulan-pyrowave --example bench
//! ```
//!
//! 默认 `auto`：有 Vulkan 就用 GPU。输出包含 4K 高码率扫描、线程扩展、分辨率扩展、
//! 4K 4:4:4 内容敏感度和 800 Mbps 质量上限五组数据。

use std::sync::Arc;
use std::sync::Once;
use std::time::{Duration, Instant};

use rayon::ThreadPoolBuilder;
use uulan_pyrowave::{
    Acceleration, ChromaSubsampling, Decoder, DecoderOptions, Encoder, EncoderOptions, Plane,
    Precision, VideoInfo, YcbcrFrame,
};

/// 只打印一次实际后端，避免每组表格都重复。
static PRINT_BACKEND: Once = Once::new();

/// 从 `PYROWAVE_ACCEL` 读取后端选择：`cpu`、`vulkan` 或默认 `auto`。
fn selected_acceleration() -> Acceleration {
    match std::env::var("PYROWAVE_ACCEL").as_deref() {
        Ok("cpu") => Acceleration::Cpu,
        Ok("vulkan") | Ok("gpu") => Acceleration::Vulkan,
        _ => Acceleration::Auto,
    }
}

/// 单类计时样本，统一用毫秒表示。
#[derive(Default)]
struct Timing {
    samples: Vec<f64>,
}

impl Timing {
    /// 记录一次耗时。
    fn record(&mut self, elapsed: Duration) {
        self.samples.push(elapsed.as_secs_f64() * 1000.0);
    }

    /// 逐帧耗时中位数（毫秒），比平均值更抗后台负载尖峰。
    fn median(&self) -> f64 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let mut sorted = self.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len();
        if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        }
    }

    /// 由中位耗时换算成每秒帧数。
    fn fps(&self) -> f64 {
        let median = self.median();
        if median <= 0.0 {
            0.0
        } else {
            1000.0 / median
        }
    }
}

/// 一组基准的汇总结果。
struct CaseResult {
    label: String,
    target_mbps: f64,
    actual_mbps: f64,
    psnr_y: f64,
    enc: Timing,
    dec: Timing,
    blocks: f64,
}

/// 确定性伪随机噪声，返回 `[-0.5, 0.5]`。
fn hash_noise(x: usize, y: usize, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1)
        ^ (y as u32).wrapping_mul(0x85EB_CA77)
        ^ seed.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    h as f32 / u32::MAX as f32 - 0.5
}

/// 基准使用的内容类型。
#[derive(Clone, Copy)]
enum Content {
    /// 平滑渐变 + 移动亮斑的自然画面。
    Natural,
    /// 类桌面画面：窗口、标题栏、文本行和色块，含大量锐利边缘。
    Screen,
    /// 自然画面叠加指定幅度白噪声，代表高细节最坏情况。
    Noise(f32),
}

/// 生成一帧带运动、渐变和细节纹理的合成 4:2:0 画面。
///
/// `content` 决定亮度平面的构造方式；色度始终是缓慢变化的平滑场。
fn make_frame(info: VideoInfo, t: u32, content: Content) -> YcbcrFrame {
    let width = info.width as usize;
    let height = info.height as usize;
    let (cw, ch) = info.chroma_dimensions();
    let (cw, ch) = (cw as usize, ch as usize);
    let time = t as f32 * 0.15;

    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    let mut y = vec![0u8; width * height];
    match content {
        Content::Screen => {
            for yy in 0..height {
                for xx in 0..width {
                    let u = xx as f32 / width as f32;
                    let v = yy as f32 / height as f32;
                    // 桌面底色。
                    let mut l = 0.80f32;
                    // 一个缓慢漂移的窗口。
                    let wx0 = 0.10 + 0.02 * (time * 0.25).sin();
                    let wy0 = 0.12 + 0.02 * (time * 0.31).cos();
                    let wx1 = wx0 + 0.55 + 0.01 * (time * 0.17).sin();
                    let wy1 = wy0 + 0.62;
                    if u > wx0 && u < wx1 && v > wy0 && v < wy1 {
                        l = 0.95;
                        // 标题栏。
                        if v < wy0 + 0.05 {
                            l = 0.22;
                        }
                        // 文本行：每 0.045 高度一行，按字符格伪随机点亮深色单元。
                        let rel = v - wy0;
                        let row = (rel / 0.045) as usize;
                        if row > 1 && rel % 0.045 < 0.018 {
                            let cell = (u * 90.0) as usize;
                            // 固定种子保证文本图案跨帧稳定，接近真实桌面；
                            // 阈值让约 20% 的字符格成为深色笔画。
                            if hash_noise(cell, row, 0) > 0.3 {
                                l = 0.25;
                            }
                        }
                        // 右侧按钮/色块，制造小型高对比矩形。
                        if v < wy0 + 0.04 && u > wx1 - 0.12 && u < wx1 - 0.02 {
                            let cell = ((u - (wx1 - 0.12)) / 0.025) as usize;
                            if cell.is_multiple_of(3) {
                                l = 0.65;
                            }
                        }
                    }
                    y[yy * width + xx] = to_u8(l);
                }
            }
        }
        Content::Natural | Content::Noise(_) => {
            let noise = match content {
                Content::Noise(amount) => amount,
                _ => 0.0,
            };
            for yy in 0..height {
                for xx in 0..width {
                    let u = xx as f32 / width as f32;
                    let v = yy as f32 / height as f32;
                    // 慢速渐变与斜向条纹。
                    let mut l = 0.18 + 0.55 * u + 0.12 * v + 0.06 * (u * 18.0 + time).sin();
                    // 一个移动的软边亮斑，制造局部高对比。
                    let dx = u - (0.5 + 0.28 * (time * 0.9).sin());
                    let dy = v - (0.5 + 0.28 * (time * 1.3).cos());
                    l += 0.18 * (-(dx * dx + dy * dy) * 60.0).exp();
                    // 细纹理，接近真实画面的中高频能量。
                    l += 0.035 * ((xx as f32 * 0.11).sin() * (yy as f32 * 0.13).cos());
                    if noise > 0.0 {
                        l += noise * hash_noise(xx, yy, t);
                    }
                    y[yy * width + xx] = to_u8(l);
                }
            }
        }
    }

    let mut cb = vec![0u8; cw * ch];
    let mut cr = vec![0u8; cw * ch];
    for yy in 0..ch {
        for xx in 0..cw {
            let u = xx as f32 / cw as f32;
            let v = yy as f32 / ch as f32;
            cb[yy * cw + xx] = to_u8(0.5 + 0.12 * (u * 6.0 + time * 0.6).sin());
            cr[yy * cw + xx] = to_u8(0.5 + 0.12 * (v * 6.0 - time * 0.4).cos());
        }
    }

    YcbcrFrame::new(
        info,
        [
            Plane::with_data(width, height, y).expect("luma plane"),
            Plane::with_data(cw, ch, cb).expect("cb plane"),
            Plane::with_data(cw, ch, cr).expect("cr plane"),
        ],
    )
    .expect("ycbcr frame")
}

/// 计算 8-bit 亮度 PSNR（以 255 为峰值）。
fn luma_psnr(original: &Plane, decoded: &Plane) -> f64 {
    debug_assert_eq!(original.width, decoded.width);
    debug_assert_eq!(original.height, decoded.height);
    let mut mse = 0.0f64;
    for (a, b) in original.data.iter().zip(&decoded.data) {
        let d = (*a as f64) - (*b as f64);
        mse += d * d;
    }
    mse /= original.data.len() as f64;
    if mse <= 1e-12 {
        return 99.0;
    }
    10.0 * (255.0 * 255.0 / mse).log10()
}

/// 跑一组基准：先用少量帧热身，再逐帧记录编码、解码耗时。
fn run_case(
    label: &str,
    info: VideoInfo,
    target_mbps: f64,
    fps: f64,
    frames: usize,
    threads: usize,
    content: Content,
) -> CaseResult {
    // 目标字节数按输出帧率折算；编码器把 sequence 头也算进预算。
    let target_bytes = (target_mbps * 1_000_000.0 / 8.0 / fps).round() as usize;
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool"),
    );
    let acceleration = selected_acceleration();
    let precision = Precision::from_env();
    let mut encoder = Encoder::with_options(
        info,
        EncoderOptions {
            thread_pool: Some(pool.clone()),
            acceleration,
            precision,
            ..Default::default()
        },
    )
    .expect("encoder");
    PRINT_BACKEND.call_once(|| {
        println!(
            "backend: {} ({}), precision: {}",
            encoder.backend_name(),
            encoder.gpu_name().unwrap_or_else(|| "CPU".to_string()),
            encoder.precision().name(),
        );
        if let Some(error) = encoder.gpu_error() {
            println!("Vulkan unavailable, using CPU: {error}");
        }
    });
    let mut decoder = Decoder::with_options(
        info,
        DecoderOptions {
            thread_pool: Some(pool),
            strict: false,
            acceleration,
            precision,
            ..Default::default()
        },
    )
    .expect("decoder");

    // 热身：分配器、Rayon 线程池和分支预测都需要预热。
    for t in 0..3u32 {
        let frame = make_frame(info, t, content);
        let encoded = encoder.encode(&frame, target_bytes).expect("warmup encode");
        let bitstream = encoded.to_bitstream();
        decoder.push_packet(&bitstream).expect("warmup push");
        let decoded = decoder
            .take_frame(false)
            .expect("warmup decode")
            .expect("warmup frame");
        std::hint::black_box(decoded);
    }

    let mut enc = Timing::default();
    let mut dec = Timing::default();
    let mut total_bytes = 0usize;
    let mut total_blocks = 0usize;
    let mut psnr_sum = 0.0f64;

    for t in 0..frames as u32 {
        let frame = make_frame(info, t, content);

        // 编码计时只覆盖 encode；to_bitstream 只是顺序拷贝。
        let start = Instant::now();
        let encoded = encoder.encode(&frame, target_bytes).expect("encode");
        enc.record(start.elapsed());

        total_bytes += encoded.size_bytes();
        total_blocks += encoded.blocks.len();
        let bitstream = encoded.to_bitstream();

        // 解码计时覆盖收包（含块解析/反量化）与出帧（IDWT）。
        let start = Instant::now();
        decoder.push_packet(&bitstream).expect("push");
        let decoded = decoder
            .take_frame(false)
            .expect("decode")
            .expect("frame ready");
        dec.record(start.elapsed());

        psnr_sum += luma_psnr(&frame.planes[0], &decoded.planes[0]);
    }

    let mean_frame_bytes = total_bytes as f64 / frames as f64;
    CaseResult {
        label: label.to_string(),
        target_mbps,
        actual_mbps: mean_frame_bytes * 8.0 * fps / 1_000_000.0,
        psnr_y: psnr_sum / frames as f64,
        enc,
        dec,
        blocks: total_blocks as f64 / frames as f64,
    }
}

/// 打印一组结果的表头。
fn print_header(title: &str) {
    println!("\n{title}");
    println!(
        "{:<14} {:>9} {:>9} {:>8} {:>9} {:>9} {:>9} {:>9} {:>7}",
        "case", "target", "actual", "Y-PSNR", "enc p50", "enc fps", "dec p50", "dec fps", "blocks"
    );
    println!(
        "{:<14} {:>9} {:>9} {:>8} {:>9} {:>9} {:>9} {:>9} {:>7}",
        "", "Mbps", "Mbps", "dB", "ms", "", "ms", "", ""
    );
}

/// 打印一行结果。
fn print_row(result: &CaseResult) {
    println!(
        "{:<14} {:>9.1} {:>9.1} {:>8.2} {:>9.2} {:>9.1} {:>9.2} {:>9.1} {:>7.1}",
        result.label,
        result.target_mbps,
        result.actual_mbps,
        result.psnr_y,
        result.enc.median(),
        result.enc.fps(),
        result.dec.median(),
        result.dec.fps(),
        result.blocks,
    );
}

/// 读取 `--frames N`，默认 20 帧。
fn parse_frames() -> usize {
    let args: Vec<String> = std::env::args().collect();
    let mut frames = 20usize;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--frames" && i + 1 < args.len() {
            frames = args[i + 1].parse().unwrap_or(frames).max(1);
            i += 1;
        }
        i += 1;
    }
    frames
}

/// 基准入口：按内容类型、分辨率与目标码率逐组跑 `run_case` 并打印表格。
///
/// `--frames N` 控制每组统计帧数；后端由 `PYROWAVE_ACCEL` 选择。
fn main() {
    let frames = parse_frames();
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let release = !cfg!(debug_assertions);

    println!("== PyroWave benchmark ==");
    println!(
        "CPU: {} | logical threads: {logical} | release build: {release}",
        std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".into())
    );
    println!("frames per case: {frames} (+3 warmup)");
    if !release {
        println!("警告：当前是 debug 构建，耗时数字没有参考价值。");
    }

    // 1. 4K60 4:2:0 内网高码率扫描（200–800 Mbps ≈ 0.4–1.6 bpp）。
    print_header("[1] 3840x2160 @60fps (4:2:0), LAN bitrate sweep, all threads");
    for mbps in [200.0, 400.0, 600.0, 800.0] {
        let info = VideoInfo::new(3840, 2160, ChromaSubsampling::Chroma420);
        let result = run_case(
            &format!("4K {mbps:.0}M"),
            info,
            mbps,
            60.0,
            frames.min(12),
            logical,
            Content::Natural,
        );
        print_row(&result);
    }

    // 2. 1080p60 200 Mbps（约 1.6 bpp），观察 Rayon 线程扩展。
    print_header("[2] 1920x1080 @60fps (4:2:0), 200 Mbps, thread scaling");
    let mut thread_counts = vec![1usize, 2, 4, 8];
    if logical > 8 {
        thread_counts.push(logical);
    }
    for threads in thread_counts {
        let info = VideoInfo::new(1920, 1080, ChromaSubsampling::Chroma420);
        let result = run_case(
            &format!("{threads} thread{}", if threads == 1 { "" } else { "s" }),
            info,
            200.0,
            60.0,
            frames.min(12),
            threads,
            Content::Natural,
        );
        print_row(&result);
    }

    // 3. 400 Mbps @60fps，观察主流桌面分辨率（1080p / 1440p / 4K）吞吐扩展。
    print_header("[3] 400 Mbps @60fps (4:2:0), resolution scaling, all threads");
    for (w, h) in [(1920, 1080), (2560, 1440), (3840, 2160)] {
        let info = VideoInfo::new(w, h, ChromaSubsampling::Chroma420);
        let result = run_case(
            &format!("{w}x{h}"),
            info,
            400.0,
            60.0,
            frames.min(12),
            logical,
            Content::Natural,
        );
        print_row(&result);
    }

    // 4. 4K60 4:4:4 @ 400 Mbps，不同桌面/视频内容在典型内网高码率下的画质与速度。
    print_header("[4] 3840x2160 @60fps (4:4:4), 400 Mbps, content sensitivity");
    let info444 = VideoInfo::new(3840, 2160, ChromaSubsampling::Chroma444);
    for (label, content) in [
        ("natural", Content::Natural),
        ("screen", Content::Screen),
        ("noise 0.10", Content::Noise(0.10)),
    ] {
        let result = run_case(
            label,
            info444,
            400.0,
            60.0,
            frames.min(12),
            logical,
            content,
        );
        print_row(&result);
    }

    // 5. 4K60 4:4:4 @ 800 Mbps：观察高带宽上限下的画质天花板与吞吐。
    print_header("[5] 3840x2160 @60fps (4:4:4), 800 Mbps target, quality ceiling");
    for (label, content) in [
        ("natural", Content::Natural),
        ("screen", Content::Screen),
        ("noise 0.10", Content::Noise(0.10)),
    ] {
        let result = run_case(
            label,
            info444,
            800.0,
            60.0,
            frames.min(12),
            logical,
            content,
        );
        print_row(&result);
    }
}
