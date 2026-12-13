//! Vulkan 全链路分段计时：GPU workspaces 与完整 Encoder/Decoder。
//!
//! 运行：`cargo run --release -p uulan-pyrowave --example gpu_perf`

use std::time::Instant;

use uulan_pyrowave::format::{ChromaSubsampling, Plane, VideoInfo, YcbcrFrame};
use uulan_pyrowave::geometry::Geometry;
use uulan_pyrowave::gpu::GpuEncoder;
use uulan_pyrowave::{
    Acceleration, Decoder, DecoderOptions, Encoder, EncoderOptions, Precision,
};

/// 取中位数；样本已排序，偶数个时取中间偏后的值，避免插值影响计时。
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

/// 生成带时间相位的 8-bit 测试帧：正弦纹理缓慢移动，模拟连续视频输入。
fn frame(info: VideoInfo, time: f32) -> YcbcrFrame {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    let width = info.width as usize;
    let height = info.height as usize;
    let mut y = Plane::new(width, height);
    for row in 0..height {
        for col in 0..width {
            y.data[row * width + col] = to_u8(
                0.5 + 0.22 * (col as f32 * 0.031 + time).sin() + 0.18 * (row as f32 * 0.027).cos(),
            );
        }
    }
    let (cw, ch) = info.chroma_dimensions();
    let (cw, ch) = (cw as usize, ch as usize);
    let mut cb = Plane::new(cw, ch);
    let mut cr = Plane::new(cw, ch);
    for row in 0..ch {
        for col in 0..cw {
            cb.data[row * cw + col] = to_u8(0.5 + 0.1 * (col as f32 * 0.02).sin());
            cr.data[row * cw + col] = to_u8(0.5 + 0.1 * (row as f32 * 0.02).cos());
        }
    }
    YcbcrFrame::new(info, [y, cb, cr]).unwrap()
}

/// 对比 GPU workspace、完整 Encoder、CPU Encoder 与两种解码后端的分段耗时。
///
/// 前置 3 帧用于预热/上传，统计 8 帧的中位墙钟时间；GPU 时间来自
/// 时间戳查询，二者分别反映端到端延迟与设备执行时间。
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 可用 PYROWAVE_PERF_W/H 覆盖分辨率，便于对比不同尺寸下的分段耗时。
    let width = std::env::var("PYROWAVE_PERF_W")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1920);
    let height = std::env::var("PYROWAVE_PERF_H")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1080);
    let info = VideoInfo::new(width, height, ChromaSubsampling::Chroma420);
    let geometry = Geometry::new(info)?;
    let frames: Vec<YcbcrFrame> = (0..16).map(|i| frame(info, i as f32 * 0.3)).collect();
    let target_bytes: usize = 8_000_000 / 8 / 30;
    let target_words = ((target_bytes & !3).saturating_sub(8) / 4) as u32;

    let precision = Precision::from_env();
    // ---- GPU workspace only (DWT + quant + RDO + pack) ----
    let mut gpu = GpuEncoder::with_precision(&geometry, precision)?;
    for frame in frames.iter().take(3) {
        std::hint::black_box(gpu.encode(frame, target_words, 0)?);
    }
    let mut wall = Vec::new();
    for frame in frames.iter().skip(3).take(8) {
        let started = Instant::now();
        let encoded = gpu.encode(frame, target_words, 0)?;
        wall.push(started.elapsed().as_secs_f64() * 1000.0);
        std::hint::black_box(encoded);
    }
    println!(
        "GpuEncoder workspace ({}): wall p50 {:.1} ms, GPU timestamp {:.1} us, dispatches {}",
        gpu.precision().name(),
        median(wall),
        gpu.gpu_time_us(),
        gpu.dispatch_count()
    );
    let stages = gpu.stage_timings_us();
    println!(
        "  stages: DWT {:.1} us, quant {:.1} us, RDO {:.1} us, pack {:.1} us, tail {:.1} us",
        stages[0], stages[1], stages[2], stages[3], stages[4]
    );

    // ---- full Encoder (adds EncodedFrame construction) ----
    let mut encoder = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision,
            ..Default::default()
        },
    )?;
    for frame in frames.iter().take(3) {
        std::hint::black_box(encoder.encode(frame, target_bytes)?);
    }
    let mut full = Vec::new();
    for frame in frames.iter().skip(3).take(8) {
        let started = Instant::now();
        let encoded = encoder.encode(frame, target_bytes)?;
        full.push(started.elapsed().as_secs_f64() * 1000.0);
        std::hint::black_box(encoded.to_bitstream());
    }
    println!(
        "Encoder full (Vulkan): p50 {:.1} ms, GPU timestamp {:?} us",
        median(full),
        encoder.gpu_time_us()
    );

    // ---- CPU encoder for comparison ----
    let mut cpu_encoder = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )?;
    for frame in frames.iter().take(3) {
        std::hint::black_box(cpu_encoder.encode(frame, target_bytes)?);
    }
    let mut cpu_full = Vec::new();
    for frame in frames.iter().skip(3).take(8) {
        let started = Instant::now();
        let encoded = cpu_encoder.encode(frame, target_bytes)?;
        cpu_full.push(started.elapsed().as_secs_f64() * 1000.0);
        std::hint::black_box(encoded.to_bitstream());
    }
    println!("Encoder full (CPU): p50 {:.1} ms", median(cpu_full));

    // ---- decoder: CPU vs Vulkan ----
    let stream = cpu_encoder.encode(&frames[0], target_bytes)?.to_bitstream();
    for acceleration in [Acceleration::Cpu, Acceleration::Vulkan] {
        let mut decoder = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration,
                precision,
                ..Default::default()
            },
        )?;
        let mut times = Vec::new();
        for _ in 0..8 {
            decoder.reset();
            decoder.push_packet(&stream)?;
            let started = Instant::now();
            let decoded = decoder.take_frame(false)?;
            times.push(started.elapsed().as_secs_f64() * 1000.0);
            if decoded.is_none() {
                return Err("decoder produced no frame".into());
            }
            std::hint::black_box(decoded);
        }
        println!(
            "Decoder {:?}: p50 {:.1} ms, GPU timestamp {:?} us, backend {}",
            acceleration,
            median(times),
            decoder.gpu_time_us(),
            decoder.backend_name()
        );
    }

    Ok(())
}
