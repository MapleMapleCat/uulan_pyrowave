//! GPU 全链路校验：DWT、量化、RDO/打包、GPU 解码 vs CPU 参考。
//!
//! 运行：`cargo run -p uulan-pyrowave --example gpu_check --release`

use uulan_pyrowave::dwt::{forward_component, Band, WaveletComponent};
use uulan_pyrowave::format::{ChromaSubsampling, Plane, VideoInfo, YcbcrFrame};
use uulan_pyrowave::geometry::{BandLayout, ComponentGeometry, Geometry};
use uulan_pyrowave::gpu::{GpuContext, GpuEncoder};
use uulan_pyrowave::quant::block::quantize_block_for_band;
use uulan_pyrowave::quant::csf;
use uulan_pyrowave::quant::scale::{effective_quant_resolution_with_profile, QuantProfile};
use uulan_pyrowave::{
    Acceleration, Decoder, DecoderOptions, Encoder, EncoderOptions, Precision,
};

/// 生成一帧平滑的测试图：Y 用两维正弦叠加，Cb/Cr 各用一维周期纹理。
///
/// 梯度型内容让 DWT 各子带都有稳定能量，便于比较 CPU/GPU 系数。
fn gradient_frame(info: VideoInfo) -> YcbcrFrame {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    let width = info.width as usize;
    let height = info.height as usize;
    let mut y = Plane::new(width, height);
    for row in 0..height {
        for col in 0..width {
            y.data[row * width + col] =
                to_u8(0.5 + 0.25 * (col as f32 * 0.037).sin() + 0.2 * (row as f32 * 0.023).cos());
        }
    }
    let (cw, ch) = info.chroma_dimensions();
    let (cw, ch) = (cw as usize, ch as usize);
    let mut cb = Plane::new(cw, ch);
    let mut cr = Plane::new(cw, ch);
    for row in 0..ch {
        for col in 0..cw {
            cb.data[row * cw + col] = to_u8(0.5 + 0.15 * (col as f32 * 0.05).sin());
            cr.data[row * cw + col] = to_u8(0.5 + 0.15 * (row as f32 * 0.04).cos());
        }
    }
    YcbcrFrame::new(info, [y, cb, cr]).unwrap()
}

/// 按补边尺寸扩展 8-bit 平面：越界坐标 clamp 到边缘像素，归一化再减 0.5 做 DC 平移。
fn pad_plane(plane: &Plane, width: usize, height: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; width * height];
    for row in 0..height {
        let sy = row.min(plane.height.saturating_sub(1));
        for col in 0..width {
            let sx = col.min(plane.width.saturating_sub(1));
            out[row * width + col] = plane.data[sy * plane.width + sx] as f32 / 255.0 - 0.5;
        }
    }
    out
}

/// 按 `BandLayout` 从 CPU 金字塔中取对应子带（0=LL, 1=HL, 2=LH, 3=HH）。
fn cpu_band<'a>(wave: &'a WaveletComponent, layout: &BandLayout) -> &'a Band {
    let level = wave.levels[layout.level].as_ref().unwrap();
    match layout.band {
        0 => level.ll.as_ref().unwrap(),
        1 => &level.hl,
        2 => &level.lh,
        _ => &level.hh,
    }
}

/// 计算某个层级在分量金字塔中的浮点样本偏移（与 GPU 端布局一致）。
fn level_offset(comp: &ComponentGeometry, level: usize) -> usize {
    let mut offset = 0;
    for k in comp.first_level..level {
        let width = comp.aligned_width >> (k - comp.first_level);
        let height = comp.aligned_height >> (k - comp.first_level);
        offset += width * height;
    }
    offset
}

/// 依次校验 DWT 系数、量化块、RDO/打包码流、GPU 解码结果四组一致性。
///
/// 任何一组超出容差或码流不一致都会返回错误；全通过时打印 OK 摘要。
#[allow(clippy::needless_range_loop)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let info = VideoInfo::new(320, 192, ChromaSubsampling::Chroma420);
    let geometry = Geometry::new(info)?;
    let context = GpuContext::shared()?;
    println!("GPU: {:?}", context.info());
    let frame = gradient_frame(info);

    let precision = std::env::var("PYROWAVE_PRECISION")
        .ok()
        .and_then(|v| Precision::parse_str(&v))
        .unwrap_or(Precision::Fp32);
    let mut encoder = GpuEncoder::with_precision(&geometry, precision)?;
    println!("precision: {}", encoder.precision().name());
    let target_bytes = 1usize << 20;
    let target_words = ((target_bytes & !3).saturating_sub(8) / 4) as u32;
    let encoded = encoder.encode(&frame, target_words, 0)?;
    println!(
        "GPU bitstream: {} bytes, dispatches {}, GPU {:.1} us",
        encoded.used_bytes,
        encoder.dispatch_count(),
        encoder.gpu_time_us()
    );
    let gpu_pyramid = encoder.debug_read_pyramid(0)?;
    let gpu_blocks = encoder.debug_read_blocks()?;

    // ---- 1. DWT 系数对比 ----
    let comp = geometry.component(0);
    let padded = pad_plane(&frame.planes[0], comp.aligned_width, comp.aligned_height);
    let band = Band::from_data(comp.aligned_width, comp.aligned_height, padded)?;
    let cpu_wave = forward_component(&band, comp)?;
    let cpu_waves: Vec<WaveletComponent> = (0..3)
        .map(|component| {
            let comp = geometry.component(component);
            let padded = pad_plane(
                &frame.planes[component],
                comp.aligned_width,
                comp.aligned_height,
            );
            let band = Band::from_data(comp.aligned_width, comp.aligned_height, padded).unwrap();
            forward_component(&band, comp).unwrap()
        })
        .collect();

    let mut max_dwt_error = 0.0f32;
    for level in comp.first_level..5 {
        let width = comp.aligned_width >> (level - comp.first_level);
        let height = comp.aligned_height >> (level - comp.first_level);
        let area = (width / 2) * (height / 2);
        let offset = level_offset(comp, level);
        let cpu_level = cpu_wave.levels[level].as_ref().unwrap();
        let comparisons: Vec<(&Band, usize)> =
            vec![(&cpu_level.hl, 1), (&cpu_level.lh, 2), (&cpu_level.hh, 3)];
        for (cpu, band_index) in comparisons {
            for row in 0..cpu.height {
                for col in 0..cpu.width {
                    let expected = cpu.data[row * cpu.width + col];
                    let actual = gpu_pyramid[offset + band_index * area + row * cpu.width + col];
                    max_dwt_error = max_dwt_error.max((expected - actual).abs());
                }
            }
        }
        if let Some(ll) = &cpu_level.ll {
            for row in 0..ll.height {
                for col in 0..ll.width {
                    let expected = ll.data[row * ll.width + col];
                    let actual = gpu_pyramid[offset + row * ll.width + col];
                    max_dwt_error = max_dwt_error.max((expected - actual).abs());
                }
            }
        }
    }
    println!("max DWT coefficient error: {max_dwt_error:.3e}");

    // ---- 2. 量化块对比 ----
    let quant_profile = QuantProfile::for_pyrowave_v1(&info, target_bytes);
    let mut mismatches = 0usize;
    let mut checked = 0usize;
    for global in 0..geometry.block_count as usize {
        let layout = &geometry.blocks32[global];
        let band_layout = &geometry.bands[layout.band as usize];
        let cpu_band = cpu_band(&cpu_waves[band_layout.component], band_layout);
        let quant_resolution = effective_quant_resolution_with_profile(
            band_layout.level,
            band_layout.component,
            band_layout.band,
            encoder.precision(),
            quant_profile,
        );
        let rdo_scale = csf::rdo_distortion_scale_with_profile(
            band_layout.level,
            band_layout.component,
            band_layout.band,
            geometry.info.chroma,
            encoder.precision(),
            quant_profile,
        ) * (1.0 / 256.0);
        let perceptual = csf::PerceptualBandParams::for_band(
            band_layout.level,
            band_layout.component,
            band_layout.band,
            geometry.info.chroma,
        );
        let spatial_mults = csf::compute_block32_spatial_multipliers(
            &cpu_band.data,
            cpu_band.width,
            cpu_band.height,
            layout.x,
            layout.y,
            layout.width_8,
            layout.height_8,
            perceptual,
        );
        for sy in 0..4u32 {
            for sx in 0..4u32 {
                if sx >= layout.width_8 || sy >= layout.height_8 {
                    continue;
                }
                let x8 = 4 * layout.x + sx;
                let y8 = 4 * layout.y + sy;
                let mut coeffs = [0.0f32; 64];
                for ly in 0..8usize {
                    for lx in 0..8usize {
                        coeffs[ly * 8 + lx] =
                            cpu_band.get(x8 as usize * 8 + lx, y8 as usize * 8 + ly);
                    }
                }
                let slot = (sy * 4 + sx) as usize;
                let reference = quantize_block_for_band(
                    &coeffs,
                    quant_resolution,
                    rdo_scale * spatial_mults[slot],
                    band_layout.band,
                );
                let gpu = &gpu_blocks[global * 16 + slot];
                checked += 1;
                // GPU 不再保留幅值数组（位平面已前移到 payload 暂存区），
                // 这里比较控制字与平面数。符号位不逐位比较：DWT 有 ~5e-7 的
                // 浮点差异，幅值为 0 的系数符号翻转不会进入码流。
                if reference.code_word != gpu.code_word
                    || reference.num_planes != gpu.num_planes
                    || reference.cost_bits != gpu.cost
                {
                    mismatches += 1;
                }
            }
        }
    }
    println!("quant blocks checked: {checked}, mismatches: {mismatches}");

    // ---- 3. CPU/GPU 码流逐字节对比（紧预算触发 RDO）----
    let mut stream_mismatches = 0usize;
    for &budget in &[1usize << 20, 64 << 10, 32 << 10, 16 << 10] {
        let mut cpu = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Cpu,
                ..Default::default()
            },
        )?;
        let cpu_stream = cpu.encode(&frame, budget)?.to_bitstream();
        let mut gpu = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Vulkan,
                precision,
                ..Default::default()
            },
        )?;
        let gpu_stream = gpu.encode(&frame, budget)?.to_bitstream();
        if cpu_stream != gpu_stream {
            stream_mismatches += 1;
            println!(
                "budget {budget}: stream differs (cpu {}, gpu {})",
                cpu_stream.len(),
                gpu_stream.len()
            );
        }
    }
    println!("bitstream comparisons: 4, mismatches: {stream_mismatches}");

    // ---- 4. GPU 解码 vs CPU 解码 ----
    let mut cpu = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )?;
    let stream = cpu.encode(&frame, 1 << 20)?.to_bitstream();
    let mut cpu_decoder = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )?;
    cpu_decoder.push_packet(&stream)?;
    let cpu_frame = cpu_decoder.take_frame(false)?.unwrap();
    let cpu_bands = cpu_decoder.debug_decode_bands()?;
    let mut gpu_decoder = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            precision,
            ..Default::default()
        },
    )?;
    gpu_decoder.push_packet(&stream)?;
    let gpu_frame = gpu_decoder.take_frame(false)?.unwrap();
    let gpu_pyramid = gpu_decoder
        .debug_gpu_pyramid(0)?
        .expect("GPU decoder not active");

    let comp0 = geometry.component(0);
    let cpu_levels = &cpu_bands[0];
    let mut max_coeff_error = 0.0f32;
    let mut worst_coeff = String::new();
    for level in comp0.first_level..5 {
        let width = comp0.aligned_width >> (level - comp0.first_level);
        let height = comp0.aligned_height >> (level - comp0.first_level);
        let area = (width / 2) * (height / 2);
        let offset = level_offset(comp0, level);
        let cpu_level = cpu_levels.levels[level].as_ref().unwrap();
        for (band, index) in [(&cpu_level.hl, 1), (&cpu_level.lh, 2), (&cpu_level.hh, 3)] {
            for row in 0..band.height {
                for col in 0..band.width {
                    let expected = band.data[row * band.width + col];
                    let actual = gpu_pyramid[offset + index * area + row * band.width + col];
                    let error = (expected - actual).abs();
                    if error > max_coeff_error {
                        max_coeff_error = error;
                        worst_coeff = format!(
                            "level {level} band {index} ({col},{row}): cpu {expected}, gpu {actual}"
                        );
                    }
                }
            }
        }
        if let Some(ll) = &cpu_level.ll {
            for row in 0..ll.height {
                for col in 0..ll.width {
                    let expected = ll.data[row * ll.width + col];
                    let actual = gpu_pyramid[offset + row * ll.width + col];
                    let error = (expected - actual).abs();
                    if error > max_coeff_error {
                        max_coeff_error = error;
                        worst_coeff =
                            format!("level {level} LL ({col},{row}): cpu {expected}, gpu {actual}");
                    }
                }
            }
        }
    }
    println!("max dequant coefficient error CPU vs GPU: {max_coeff_error:.3e} {worst_coeff}");

    let mut max_decode_error = 0u8;
    for component in 0..3 {
        for (&a, &b) in cpu_frame.planes[component]
            .data
            .iter()
            .zip(&gpu_frame.planes[component].data)
        {
            max_decode_error = max_decode_error.max(a.abs_diff(b));
        }
    }
    println!("max decode error CPU vs GPU: {max_decode_error} LSB");

    if max_dwt_error > 2e-3 || mismatches != 0 || stream_mismatches != 0 || max_decode_error > 1 {
        return Err("GPU validation failed".into());
    }
    println!("OK: GPU DWT, quant, RDO/pack and decode match CPU.");
    Ok(())
}
