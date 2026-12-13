//! 与原版 PyroWave `orig_bench.cpp` 同条件对比：同一合成 NV12 画面、同一每帧字节预算、
//! 同一双帧上下文轮转与预分配输出缓冲、同一分辨率与帧数，输出墙钟时间与 GPU 分段耗时。
//!
//! 运行：`cargo run --release -p uulan-pyrowave --example gpu_orig_compare -- 1920 1080 120 400000`

use std::time::Instant;

use uulan_pyrowave::format::{ChromaSubsampling, VideoInfo};
use uulan_pyrowave::{
    Acceleration, Decoder, DecoderOptions, Encoder, EncoderOptions, Precision,
};

/// 原版稳定性测试使用的镜像锯齿图案。
fn mirror(v: i32) -> u8 {
    let mut v = v & 511;
    if v > 255 {
        v = 511 - v;
    }
    v as u8
}

/// 生成与原版 `orig_bench.cpp` 完全相同的 8-bit NV12 画面（Y + 交错 CbCr）。
fn original_nv12(width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
    let mut luma = vec![0u8; width * height];
    for row in 0..height {
        for col in 0..width {
            luma[row * width + col] = mirror(3 * col as i32 + 5 * row as i32);
        }
    }
    let cw = width / 2;
    let ch = height / 2;
    let mut cbcr = vec![0u8; cw * ch * 2];
    for row in 0..ch {
        for col in 0..cw {
            let idx = (row * cw + col) * 2;
            cbcr[idx] = mirror(row as i32 * 5 + col as i32 * 7);
            cbcr[idx + 1] = mirror(7 * col as i32 + row as i32 * 3);
        }
    }
    (luma, cbcr)
}

/// 返回采样中位数（偶数长度取中间偏后项，避免插值掩盖离散尖峰）。
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

/// 返回采样算术平均值（空切片返回 0.0）。
fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

/// 命令行参数：`[width=1920] [height=1080] [frames=120] [budget=400000] [warmup=20]`。
///
/// 轮转两个 GPU 帧上下文（`ctx_idx = iteration % 2`）执行零分配 NV12 编码与异步解码，
/// 跳过预热帧后统计墙钟 P50 与各阶段 GPU 时间戳均值。
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let width = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(1920);
    let height = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(1080);
    let frames: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(120);
    let budget: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(400_000);
    let warmup = args
        .get(5)
        .and_then(|value| value.parse().ok())
        .or_else(|| {
            std::env::var("UULAN_BENCH_WARMUP")
                .ok()
                .and_then(|value| value.parse().ok())
        })
        .unwrap_or(20usize);

    let info = VideoInfo::new(width, height, ChromaSubsampling::Chroma420);
    let w = width as usize;
    let h = height as usize;
    let (luma, cbcr) = original_nv12(w, h);
    let mut out_y = vec![0u8; w * h];
    let mut out_cb = vec![0u8; (w / 2) * (h / 2)];
    let mut out_cr = vec![0u8; (w / 2) * (h / 2)];
    let mut bitstream = Vec::with_capacity(budget);

    let precision = Precision::from_env();
    let mut encoder = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision,
            ..Default::default()
        },
    )?;
    let mut decoder = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            precision,
            ..Default::default()
        },
    )?;

    let mut enc_wall = Vec::with_capacity(frames);
    let mut dec_wall = Vec::with_capacity(frames);
    let mut enc_stage: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(frames));
    let mut dec_stage: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(frames));
    let mut enc_gpu = Vec::with_capacity(frames);
    let mut dec_gpu = Vec::with_capacity(frames);
    let mut total_bytes = 0usize;

    for iteration in 0..warmup + frames {
        let ctx_idx = iteration % 2;
        let started = Instant::now();
        encoder.set_frame_context(ctx_idx)?;
        encoder.encode_nv12_into(&luma, w, &cbcr, w, budget, &mut bitstream)?;
        let encode_ms = started.elapsed().as_secs_f64() * 1000.0;

        decoder.reset();
        let started = Instant::now();
        decoder.push_packet(&bitstream)?;
        decoder
            .take_frame_async(false, ctx_idx)?
            .ok_or("decoder produced no frame")?;
        decoder.complete_frame_into(ctx_idx, [&mut out_y, &mut out_cb, &mut out_cr])?;
        let decode_ms = started.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box((&out_y, &out_cb, &out_cr));

        if iteration >= warmup {
            total_bytes += bitstream.len();
            enc_wall.push(encode_ms);
            dec_wall.push(decode_ms);
            if let Some(stages) = encoder.stage_timings_us() {
                for (slot, value) in enc_stage.iter_mut().zip(stages) {
                    slot.push(value);
                }
            }
            if let Some(stages) = decoder.stage_timings_us() {
                for (slot, value) in dec_stage.iter_mut().zip(stages) {
                    slot.push(value);
                }
            }
            if let Some(value) = encoder.gpu_time_us() {
                enc_gpu.push(value);
            }
            if let Some(value) = decoder.gpu_time_us() {
                dec_gpu.push(value);
            }
        }
    }

    let avg_bytes = total_bytes as f64 / frames as f64;
    println!(
        "UULAN PyroWave: {width}x{height}, {frames} frames, budget {budget} B, avg {avg_bytes:.0} B ({:.1} Mbps @ 60 fps)",
        avg_bytes * 8.0 * 60.0 / 1e6
    );
    println!(
        "  backend {} / {}, encode wall p50 {:.3} ms, decode wall p50 {:.3} ms",
        encoder.backend_name(),
        decoder.backend_name(),
        median(enc_wall),
        median(dec_wall)
    );
    println!(
        "  encode GPU mean {:.1} us: DWT {:.1}, quant {:.1}, RDO {:.1}, pack {:.1}, tail {:.1}",
        mean(&enc_gpu),
        mean(&enc_stage[0]),
        mean(&enc_stage[1]),
        mean(&enc_stage[2]),
        mean(&enc_stage[3]),
        mean(&enc_stage[4]),
    );
    println!(
        "  decode GPU mean {:.1} us: dequant {:.1}, iDWT {:.1}, finish {:.1}, other {:.1}",
        mean(&dec_gpu),
        mean(&dec_stage[0]),
        mean(&dec_stage[1]),
        mean(&dec_stage[2]),
        mean(&dec_stage[3]),
    );

    Ok(())
}
