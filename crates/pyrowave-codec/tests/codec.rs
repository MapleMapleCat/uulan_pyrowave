//! PyroWave codec 的端到端集成测试。
//!
//! 覆盖 4:2:0/4:4:4 回环、奇数尺寸、码率预算、乱序/重复/丢块、
//! partial decode、连续 sequence、PWV1 容器、插件注册表和 NV12 路径。

use uulan_pyrowave::{
    decode_bitstream, encode_frame, ChromaSubsampling, Decoder, Encoder, Plane, VideoInfo,
    YcbcrFrame,
};

/// 生成带 checker、渐变和竖线的 8-bit 测试帧，便于观察块边界和频带误差。
fn make_frame(info: VideoInfo) -> YcbcrFrame {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    let width = info.width as usize;
    let height = info.height as usize;
    let mut y = Plane::new(width, height);
    for yy in 0..height {
        for xx in 0..width {
            let checker = if ((xx / 7) + (yy / 5)) % 2 == 0 {
                0.18
            } else {
                -0.12
            };
            let value = 0.5
                + 0.20 * (xx as f32 * 0.043).sin()
                + 0.16 * (yy as f32 * 0.037).cos()
                + checker
                + if xx % 31 < 2 { 0.12 } else { 0.0 };
            y.data[yy * width + xx] = to_u8(value);
        }
    }
    let (cw, ch) = info.chroma_dimensions();
    let cw = cw as usize;
    let ch = ch as usize;
    let mut cb = Plane::new(cw, ch);
    let mut cr = Plane::new(cw, ch);
    for yy in 0..ch {
        for xx in 0..cw {
            cb.data[yy * cw + xx] =
                to_u8(0.5 + 0.18 * (xx as f32 * 0.031 + yy as f32 * 0.017).sin());
            cr.data[yy * cw + xx] =
                to_u8(0.5 + 0.18 * (xx as f32 * 0.023 - yy as f32 * 0.029).cos());
        }
    }
    YcbcrFrame::new(info, [y, cb, cr]).unwrap()
}

/// 计算三个平面合并后的 PSNR（以 255 为 8-bit 峰值）。
fn psnr(a: &YcbcrFrame, b: &YcbcrFrame) -> f32 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (pa, pb) in a.planes.iter().zip(&b.planes) {
        for (x, y) in pa.data.iter().zip(&pb.data) {
            let e = (*x as f64) - (*y as f64);
            sum += e * e;
            count += 1;
        }
    }
    let mse = sum / count as f64;
    10.0 * (255.0 * 255.0 / mse).log10() as f32
}

/// 验证标准 4:2:0 高预算编码→解码回环的画质（PSNR > 34 dB）与半分辨率色度尺寸。
#[test]
fn high_quality_420_roundtrip() {
    let info = VideoInfo::new(320, 240, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let encoded = encode_frame(info, &frame, 8 << 20).unwrap();
    let decoded = decode_bitstream(info, &encoded.to_bitstream(), false)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let decoded_frame = decoded.to_ycbcr_frame();
    let quality = psnr(&frame, &decoded_frame);
    assert!(quality > 34.0, "PSNR too low: {quality} dB");
    assert_eq!(decoded.planes[1].width, 160);
    assert_eq!(decoded.planes[1].height, 120);
}

/// 验证 4:4:4 非 32 倍数尺寸（318x242）回环的画质与输出裁剪精度。
#[test]
fn high_quality_444_roundtrip() {
    let info = VideoInfo::new(318, 242, ChromaSubsampling::Chroma444);
    let frame = make_frame(info);
    let encoded = encode_frame(info, &frame, 8 << 20).unwrap();
    let decoded = decode_bitstream(info, &encoded.to_bitstream(), false)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let quality = psnr(&frame, &decoded.to_ycbcr_frame());
    assert!(quality > 34.0, "PSNR too low: {quality} dB");
    assert_eq!(decoded.planes[0].width, 318);
    assert_eq!(decoded.planes[0].height, 242);
    assert_eq!(decoded.planes[1].width, 318);
}

/// 验证 4:4:4 奇数宽高（333x241）在补边、DWT 与末级裁剪回环中的正确性。
#[test]
fn odd_dimensions_444_roundtrip() {
    let info = VideoInfo::new(333, 241, ChromaSubsampling::Chroma444);
    let frame = make_frame(info);
    let encoded = encode_frame(info, &frame, 8 << 20).unwrap();
    let decoded = decode_bitstream(info, &encoded.to_bitstream(), false)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    assert_eq!(decoded.planes[0].width, 333);
    assert_eq!(decoded.planes[0].height, 241);
    let quality = psnr(&frame, &decoded.to_ycbcr_frame());
    assert!(quality > 32.0, "PSNR too low: {quality} dB");
}

/// 验证最小允许图像尺寸（128x128 4:2:0）的完整编码解码回环。
#[test]
fn small_minimum_image() {
    let info = VideoInfo::new(128, 128, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let encoded = encode_frame(info, &frame, 4 << 20).unwrap();
    let decoded = decode_bitstream(info, &encoded.to_bitstream(), false)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    assert_eq!(decoded.planes[0].width, 128);
    assert_eq!(decoded.planes[0].height, 128);
}

/// 验证单帧硬码率预算（约满码流的 55%）能被 RDO 严格遵守。
#[test]
fn bitrate_budget_is_honored() {
    let info = VideoInfo::new(320, 240, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let mut encoder = Encoder::new(info).unwrap();
    let full = encoder.encode(&frame, 8 << 20).unwrap();
    let target = (full.size_bytes() * 55 / 100).max(16 * 1024);
    let encoded = encoder.encode(&frame, target).unwrap();
    assert!(
        encoded.size_bytes() <= target,
        "encoded {} > target {} (full {})",
        encoded.size_bytes(),
        target,
        full.size_bytes()
    );
    assert!(encoded.is_within_budget());
}

/// 在满码流到极限截断之间扫描多个预算档位，验证全部不超支且均可正常解码。
#[test]
fn multiple_budgets_are_all_honored() {
    let info = VideoInfo::new(320, 240, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let mut encoder = Encoder::new(info).unwrap();
    let full = encoder.encode(&frame, 16 << 20).unwrap();
    let minimum = encoder.encode(&frame, 8).unwrap().size_bytes();
    assert!(
        minimum < full.size_bytes(),
        "maximum truncation saved nothing"
    );

    for numerator in [9u32, 7, 5, 3] {
        let target = minimum + (full.size_bytes() - minimum) * numerator as usize / 10;
        let encoded = encoder.encode(&frame, target).unwrap();
        assert!(
            encoded.size_bytes() <= target,
            "encoded {} > target {} (full {}, min {})",
            encoded.size_bytes(),
            target,
            full.size_bytes(),
            minimum
        );
        let decoded = decode_bitstream(info, &encoded.to_bitstream(), false)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        assert_eq!(decoded.planes[0].width, 320);
    }
}

/// 验证 MTU 1200 分包后完全倒序投递给解码器仍能无损还原帧画质。
#[test]
fn packetization_and_out_of_order_delivery() {
    let info = VideoInfo::new(320, 240, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let mut encoder = Encoder::new(info).unwrap();
    let encoded = encoder.encode(&frame, 8 << 20).unwrap();
    let mut packets = encoded.packetize(1200);
    assert!(packets.len() > 1);
    packets.reverse();

    let mut decoder = Decoder::new(info).unwrap();
    for packet in &packets {
        decoder.push_packet(packet).unwrap();
    }
    let decoded = decoder.take_frame(false).unwrap().unwrap();
    let quality = psnr(&frame, &decoded.to_ycbcr_frame());
    assert!(quality > 34.0, "PSNR too low: {quality} dB");
}

/// 验证重复投递同一帧码流时解码器正确去重、不重复计数且保持可出帧。
#[test]
fn duplicate_blocks_are_ignored() {
    let info = VideoInfo::new(192, 160, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let encoded = encode_frame(info, &frame, 8 << 20).unwrap();
    let bytes = encoded.to_bitstream();

    let mut decoder = Decoder::new(info).unwrap();
    decoder.push_packet(&bytes).unwrap();
    let first = decoder.received_blocks();
    let status = decoder.push_packet(&bytes).unwrap();
    assert_eq!(decoder.received_blocks(), first);
    assert_eq!(status.new_blocks, 0);
    assert!(status.duplicate_blocks > 0 || status.stale);
    assert!(decoder.take_frame(false).unwrap().is_some());
}

/// 验证丢失单个非关键高频块时：严格模式拒出帧，partial decode 模式可清零缺块并正常出帧。
#[test]
fn missing_blocks_are_masked_with_partial_decode() {
    let info = VideoInfo::new(320, 240, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let encoded = encode_frame(info, &frame, 8 << 20).unwrap();
    let critical = Encoder::new(info)
        .unwrap()
        .geometry()
        .critical_block_count();
    assert!(encoded.blocks.len() > critical + 2);

    // Drop a non-critical high-frequency packet.
    let drop_block = encoded
        .blocks
        .iter()
        .rev()
        .find(|block| block.block_index as usize >= critical)
        .expect("no non-critical block to drop");
    let mut stream = Vec::new();
    stream.extend_from_slice(&encoded.sequence_header.to_bytes());
    for block in &encoded.blocks {
        if block.block_index != drop_block.block_index {
            stream.extend_from_slice(&block.bytes);
        }
    }

    let mut decoder = Decoder::new(info).unwrap();
    decoder.push_packet(&stream).unwrap();
    assert!(!decoder.frame_ready(false));
    assert!(decoder.frame_ready(true));
    let decoded = decoder.take_frame(true).unwrap().unwrap();
    assert_eq!(decoded.planes[0].width, 320);

    // The same missing packet must prevent a strict decode.
    let mut strict = Decoder::new(info).unwrap();
    strict.push_packet(&stream).unwrap();
    assert!(strict.take_frame(false).unwrap().is_none());
}

/// 验证丢失最粗层级（level 4 关键块）时即使开启 partial decode 也不应出帧。
#[test]
fn missing_critical_band_prevents_partial_decode() {
    let info = VideoInfo::new(320, 240, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let encoded = encode_frame(info, &frame, 8 << 20).unwrap();
    let critical = Encoder::new(info)
        .unwrap()
        .geometry()
        .critical_block_count();
    assert!(critical > 0);
    let drop_block = encoded
        .blocks
        .iter()
        .find(|block| (block.block_index as usize) < critical)
        .expect("no critical block to drop");

    let mut stream = Vec::new();
    stream.extend_from_slice(&encoded.sequence_header.to_bytes());
    for block in &encoded.blocks {
        if block.block_index != drop_block.block_index {
            stream.extend_from_slice(&block.bytes);
        }
    }

    let mut decoder = Decoder::new(info).unwrap();
    decoder.push_packet(&stream).unwrap();
    assert!(!decoder.frame_ready(true));
}

/// 验证连续多帧编码自动递增 sequence 号，且解码器能顺序切帧并正确报告 sequence。
#[test]
fn consecutive_sequences_decode() {
    let info = VideoInfo::new(192, 160, ChromaSubsampling::Chroma420);
    let mut frame = make_frame(info);
    let mut encoder = Encoder::new(info).unwrap();
    let first = encoder.encode(&frame, 8 << 20).unwrap();

    for pixel in &mut frame.planes[0].data {
        *pixel = 255 - *pixel;
    }
    let second = encoder.encode(&frame, 8 << 20).unwrap();
    assert_ne!(
        first.sequence_header.sequence,
        second.sequence_header.sequence
    );

    let mut decoder = Decoder::new(info).unwrap();
    decoder.push_packet(&first.to_bitstream()).unwrap();
    let decoded_first = decoder.take_frame(false).unwrap().unwrap();
    decoder.push_packet(&second.to_bitstream()).unwrap();
    let decoded_second = decoder.take_frame(false).unwrap().unwrap();
    assert_eq!(decoded_first.sequence, first.sequence_header.sequence);
    assert_eq!(decoded_second.sequence, second.sequence_header.sequence);
}

/// 验证不足一个包头的截断畸形数据会被拒绝且不污染解码器状态。
#[test]
fn malformed_truncated_packet_is_rejected() {
    let info = VideoInfo::new(128, 128, ChromaSubsampling::Chroma420);
    let mut decoder = Decoder::new(info).unwrap();
    let err = decoder.push_packet(&[0u8; 4]).unwrap_err();
    let _ = err;
    assert!(decoder.sequence().is_none());
}

/// 验证通过可插拔 [`uulan_pyrowave::CodecRegistry`] 按名称创建编解码器对并完成回环。
#[test]
fn pluggable_registry_roundtrip() {
    use std::sync::Arc;
    use uulan_pyrowave::{CodecRegistry, PyroWaveFactory};

    let info = VideoInfo::new(192, 160, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let mut registry = CodecRegistry::new();
    registry.register(Arc::new(PyroWaveFactory));
    assert!(registry.names().any(|name| name == "pyrowave"));

    let mut pair = registry.create("pyrowave", &info).unwrap();
    let encoded = pair.encoder.encode(&frame, 4 << 20).unwrap();
    pair.decoder.push_packet(&encoded.to_bitstream()).unwrap();
    let decoded = pair.decoder.take_frame(false).unwrap().unwrap();
    assert_eq!(decoded.planes[0].width, 192);
}

/// 验证 PWV1 磁盘容器（`Pwv1Writer` / `Pwv1Reader`）写入、读回并解码一帧的完整流程。
#[test]
fn pwv1_file_roundtrip() {
    use std::io::Cursor;
    use uulan_pyrowave::{Pwv1Header, Pwv1Reader, Pwv1Writer};

    let info = VideoInfo::new(192, 160, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let encoded = encode_frame(info, &frame, 4 << 20).unwrap();
    let header = Pwv1Header::new(&info, 60, 1, 8);

    let mut file = Vec::new();
    {
        let mut writer = Pwv1Writer::new(&mut file, header).unwrap();
        writer.write_frame(&encoded).unwrap();
    }
    let mut reader = Pwv1Reader::new(Cursor::new(file)).unwrap();
    let frame_bytes = reader.read_frame().unwrap().unwrap();
    let mut decoder = Decoder::new(info).unwrap();
    decoder.push_packet(&frame_bytes).unwrap();
    let decoded = decoder.take_frame(false).unwrap().unwrap();
    assert_eq!(decoded.planes[0].height, 160);
}

/// 验证编码器与解码器共享自定义 Rayon 线程池（2 线程）且开启严格模式时正常工作。
#[test]
fn custom_thread_pool() {
    use rayon::ThreadPoolBuilder;
    use std::sync::Arc;
    use uulan_pyrowave::EncoderOptions;

    let info = VideoInfo::new(160, 128, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let pool = Arc::new(ThreadPoolBuilder::new().num_threads(2).build().unwrap());
    let mut encoder = Encoder::with_options(
        info,
        EncoderOptions {
            thread_pool: Some(pool.clone()),
            acceleration: uulan_pyrowave::Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let encoded = encoder.encode(&frame, 4 << 20).unwrap();
    let mut decoder = Decoder::with_options(
        info,
        uulan_pyrowave::DecoderOptions {
            thread_pool: Some(pool),
            strict: true,
            acceleration: uulan_pyrowave::Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    decoder.push_packet(&encoded.to_bitstream()).unwrap();
    assert!(decoder.take_frame(false).unwrap().is_some());
}

/// 验证宿主机 NV12 → `YcbcrFrame` → 编码 → 解码 → NV12 端到端链路尺寸与画质。
#[test]
fn nv12_host_to_viewer_roundtrip() {
    let info = VideoInfo::new(160, 128, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let (y, uv) = frame.to_nv12().unwrap();
    let received = YcbcrFrame::from_nv12(info, &y, 160, &uv, 160).unwrap();
    let encoded = encode_frame(info, &received, 2 << 20).unwrap();
    let mut decoder = Decoder::new(info).unwrap();
    decoder.push_packet(&encoded.to_bitstream()).unwrap();
    let decoded = decoder.take_frame(false).unwrap().unwrap();
    let (y2, uv2) = decoded.to_ycbcr_frame().to_nv12().unwrap();
    assert_eq!((y.len(), uv.len()), (y2.len(), uv2.len()));
    let quality = psnr(&received, &decoded.to_ycbcr_frame());
    assert!(quality > 30.0, "PSNR too low: {quality} dB");
}

/// Vulkan 后端可用时跑一次完整回环；没有设备时静默跳过。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_backend_roundtrip_if_available() {
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions};

    let info = VideoInfo::new(256, 192, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let mut encoder = match Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            ..Default::default()
        },
    ) {
        Ok(encoder) => encoder,
        Err(_) => return,
    };
    assert_eq!(encoder.backend_name(), "vulkan");
    let encoded = encoder.encode(&frame, 1 << 20).unwrap();
    let mut decoder = match Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            ..Default::default()
        },
    ) {
        Ok(decoder) => decoder,
        Err(_) => return,
    };
    assert_eq!(decoder.backend_name(), "vulkan");
    decoder.push_packet(&encoded.to_bitstream()).unwrap();
    let decoded = decoder.take_frame(false).unwrap().unwrap();
    assert_eq!(decoded.planes[0].width, 256);
    let quality = psnr(&frame, &decoded.to_ycbcr_frame());
    assert!(quality > 30.0, "Vulkan PSNR too low: {quality} dB");
}
// GPU RDO/打包的逐字节校验：同一帧 CPU 与 GPU 编码应产生完全相同的 v1 码流。
//
// 该测试只在 Vulkan 可用时运行；没有设备时静默跳过。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_bitstream_matches_cpu() {
    use uulan_pyrowave::{Acceleration, EncoderOptions, Precision};

    let info = VideoInfo::new(256, 192, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    for &budget in &[1usize << 20, 32 << 10, 16 << 10, 8 << 10] {
        let mut cpu = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        let cpu_frame = cpu.encode(&frame, budget).unwrap();
        let cpu_stream = cpu_frame.to_bitstream();

        let mut gpu = match Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Vulkan,
                precision: Precision::Fp32,
                ..Default::default()
            },
        ) {
            Ok(encoder) => encoder,
            Err(_) => return,
        };
        let gpu_frame = gpu.encode(&frame, budget).unwrap();
        let gpu_stream = gpu_frame.to_bitstream();

        if cpu_stream != gpu_stream {
            let first = cpu_stream
                .iter()
                .zip(&gpu_stream)
                .position(|(a, b)| a != b)
                .unwrap_or(cpu_stream.len().min(gpu_stream.len()));
            panic!(
                "budget {budget}: GPU bitstream differs at byte {first}: cpu_len={}, gpu_len={}\n\
                 cpu: {:02x?}\ngpu: {:02x?}",
                cpu_stream.len(),
                gpu_stream.len(),
                &cpu_stream[first.saturating_sub(8)..(first + 24).min(cpu_stream.len())],
                &gpu_stream[first.saturating_sub(8)..(first + 24).min(gpu_stream.len())],
            );
        }
    }
}

/// GPU 解码反量化结果应与 CPU 解码在浮点误差内一致。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_decode_matches_cpu() {
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions};

    let info = VideoInfo::new(256, 192, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let mut encoder = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let stream = encoder.encode(&frame, 1 << 20).unwrap().to_bitstream();

    let mut cpu = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    cpu.push_packet(&stream).unwrap();
    let cpu_frame = cpu.take_frame(false).unwrap().unwrap();

    let mut gpu = match Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            ..Default::default()
        },
    ) {
        Ok(decoder) => decoder,
        Err(_) => return,
    };
    gpu.push_packet(&stream).unwrap();
    let gpu_frame = gpu.take_frame(false).unwrap().unwrap();

    let mut max_error = 0u8;
    for component in 0..3 {
        for (&a, &b) in cpu_frame.planes[component]
            .data
            .iter()
            .zip(&gpu_frame.planes[component].data)
        {
            max_error = max_error.max(a.abs_diff(b));
        }
    }
    assert!(
        max_error <= 1,
        "GPU decode differs from CPU by {max_error} LSB"
    );
}

/// 覆盖非 32 对齐高度（320x180 4:2:0）、奇数宽高（333x241 4:4:4）与最小尺寸
/// （128x128 4:2:0），验证 2D Tiled Image 的硬件镜像边界与 CPU 完全一致。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_edge_geometries_match_cpu() {
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions, Precision};

    let cases = [
        VideoInfo::new(320, 180, ChromaSubsampling::Chroma420),
        VideoInfo::new(333, 241, ChromaSubsampling::Chroma444),
        VideoInfo::new(128, 128, ChromaSubsampling::Chroma420),
    ];
    for info in cases {
        let frame = make_frame(info);
        let mut cpu_enc = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        let cpu_stream = cpu_enc.encode(&frame, 64 << 10).unwrap().to_bitstream();

        let mut gpu_enc = match Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Vulkan,
                precision: Precision::Fp32,
                ..Default::default()
            },
        ) {
            Ok(encoder) => encoder,
            Err(_) => return,
        };
        let gpu_stream = gpu_enc.encode(&frame, 64 << 10).unwrap().to_bitstream();
        assert_eq!(
            cpu_stream, gpu_stream,
            "GPU encode mismatch for {}x{} {:?}",
            info.width, info.height, info.chroma
        );

        let mut cpu_dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        cpu_dec.push_packet(&cpu_stream).unwrap();
        let cpu_frame = cpu_dec.take_frame(false).unwrap().unwrap();

        let mut gpu_dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Vulkan,
                ..Default::default()
            },
        )
        .unwrap();
        gpu_dec.push_packet(&cpu_stream).unwrap();
        let gpu_frame = gpu_dec.take_frame(false).unwrap().unwrap();

        let mut max_err = 0u8;
        for c in 0..3 {
            for (&a, &b) in cpu_frame.planes[c]
                .data
                .iter()
                .zip(&gpu_frame.planes[c].data)
            {
                max_err = max_err.max(a.abs_diff(b));
            }
        }
        assert!(
            max_err <= 1,
            "GPU decode error {max_err} LSB for {}x{} {:?}",
            info.width,
            info.height,
            info.chroma
        );
    }
}

/// 4:2:0 NV12 (`R8_UNORM` + `R8G8_UNORM` swizzle) 直通编码应与 3-plane GPU 及 CPU 编码逐字节一致，
/// 同时验证带行填充跨距（padded stride）与零分配 `encode_nv12_into`。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_nv12_matches_planar_and_cpu() {
    use uulan_pyrowave::{Acceleration, EncoderOptions, Precision};

    let info = VideoInfo::new(320, 180, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let (y, uv) = frame.to_nv12().unwrap();
    let w = info.width as usize;
    let h = info.height as usize;
    let cw = w / 2;
    let ch = h / 2;

    // 构造带额外 16 字节行填充的 NV12，验证 stride 路径。
    let y_stride = w + 16;
    let uv_stride = w + 32;
    let mut y_padded = vec![0xAAu8; y_stride * h];
    for row in 0..h {
        y_padded[row * y_stride..row * y_stride + w].copy_from_slice(&y[row * w..(row + 1) * w]);
    }
    let mut uv_padded = vec![0x55u8; uv_stride * ch];
    for row in 0..ch {
        uv_padded[row * uv_stride..row * uv_stride + cw * 2]
            .copy_from_slice(&uv[row * cw * 2..(row + 1) * cw * 2]);
    }

    let budget = 32 << 10;
    let mut cpu = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let cpu_planar = cpu.encode(&frame, budget).unwrap().to_bitstream();
    cpu.reset_sequence();
    let cpu_nv12 = cpu
        .encode_nv12(&y_padded, y_stride, &uv_padded, uv_stride, budget)
        .unwrap()
        .to_bitstream();
    assert_eq!(cpu_planar, cpu_nv12, "CPU NV12 must match CPU planar");

    let mut gpu = match Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Fp32,
            ..Default::default()
        },
    ) {
        Ok(e) => e,
        Err(_) => return,
    };
    let gpu_planar = gpu.encode(&frame, budget).unwrap().to_bitstream();
    gpu.reset_sequence();
    let gpu_nv12 = gpu.encode_nv12(&y, w, &uv, w, budget).unwrap().to_bitstream();
    gpu.reset_sequence();
    let mut gpu_nv12_into = Vec::new();
    gpu.encode_nv12_into(&y_padded, y_stride, &uv_padded, uv_stride, budget, &mut gpu_nv12_into)
        .unwrap();

    assert_eq!(cpu_planar, gpu_planar);
    assert_eq!(cpu_planar, gpu_nv12, "GPU NV12 must match CPU/planar byte-for-byte");
    assert_eq!(
        cpu_planar, gpu_nv12_into,
        "GPU padded-stride NV12 encode_nv12_into must match byte-for-byte"
    );
}

/// 双帧上下文（ctx 0 / ctx 1）交错异步编码与交错异步解码验证：
/// 两帧不同画面同时在途，结果互不串扰且与同步编码逐字节一致。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_dual_context_pipelined_encode_and_decode() {
    use uulan_pyrowave::gpu::GpuEncoder;
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions, Geometry, Precision};

    let info = VideoInfo::new(256, 192, ChromaSubsampling::Chroma420);
    let geometry = Geometry::new(info).unwrap();
    let f0 = make_frame(info);
    // 第二帧构造完全不同的内容。
    let mut f1 = make_frame(info);
    for p in &mut f1.planes {
        for v in &mut p.data {
            *v = 255u8.wrapping_sub(*v);
        }
    }
    let (y0, uv0) = f0.to_nv12().unwrap();
    let (y1, uv1) = f1.to_nv12().unwrap();
    let w = info.width as usize;
    let h = info.height as usize;

    let budget = 64 << 10;
    let target_words = ((budget - 8) / 4) as u32;

    let mut gpu_enc = match GpuEncoder::with_precision(&geometry, Precision::Fp32) {
        Ok(e) => e,
        Err(_) => return,
    };

    // 连续提交两帧到 ctx 0 和 ctx 1（不先 wait ctx 0），验证并发安全。
    gpu_enc
        .submit_encode_nv12(0, &y0, w, &uv0, w, target_words, 0)
        .unwrap();
    gpu_enc
        .submit_encode_nv12(1, &y1, w, &uv1, w, target_words, 1)
        .unwrap();

    let mut ref_enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let ref0 = ref_enc.encode(&f0, budget).unwrap().to_bitstream();
    let ref1 = ref_enc.encode(&f1, budget).unwrap().to_bitstream();

    let enc0 = gpu_enc.complete_encode(0).unwrap();
    let mut s0 = Vec::new();
    let mut n0 = 0u32;
    s0.extend_from_slice(&[0u8; 8]);
    for m in enc0.meta {
        if m.payload_words > 0 {
            let st = m.offset_words as usize * 4;
            let ed = st + m.payload_words as usize * 4;
            s0.extend_from_slice(&enc0.bitstream[st..ed]);
            n0 += 1;
        }
    }
    s0[..8].copy_from_slice(&uulan_pyrowave::SequenceHeader::new(&info, 0, n0).to_bytes());
    assert_eq!(s0, ref0, "pipelined ctx 0 bitstream mismatch");

    let enc1 = gpu_enc.complete_encode(1).unwrap();
    let mut s1 = Vec::new();
    let mut n1 = 0u32;
    s1.extend_from_slice(&[0u8; 8]);
    for m in enc1.meta {
        if m.payload_words > 0 {
            let st = m.offset_words as usize * 4;
            let ed = st + m.payload_words as usize * 4;
            s1.extend_from_slice(&enc1.bitstream[st..ed]);
            n1 += 1;
        }
    }
    s1[..8].copy_from_slice(&uulan_pyrowave::SequenceHeader::new(&info, 1, n1).to_bytes());
    assert_eq!(s1, ref1, "pipelined ctx 1 bitstream mismatch");

    // 双上下文交错异步解码：先提 ctx 0 与 ctx 1，再依次 complete_frame_into。
    let mut dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            ..Default::default()
        },
    )
    .unwrap();
    dec.push_packet(&s0).unwrap();
    assert_eq!(dec.take_frame_async(false, 0).unwrap(), Some(0));
    dec.push_packet(&s1).unwrap();
    assert_eq!(dec.take_frame_async(false, 1).unwrap(), Some(1));

    let mut oy0 = vec![0u8; w * h];
    let mut ocb0 = vec![0u8; (w / 2) * (h / 2)];
    let mut ocr0 = vec![0u8; (w / 2) * (h / 2)];
    dec.complete_frame_into(0, [&mut oy0, &mut ocb0, &mut ocr0])
        .unwrap();

    let mut oy1 = vec![0u8; w * h];
    let mut ocb1 = vec![0u8; (w / 2) * (h / 2)];
    let mut ocr1 = vec![0u8; (w / 2) * (h / 2)];
    dec.complete_frame_into(1, [&mut oy1, &mut ocb1, &mut ocr1])
        .unwrap();

    let d0 = YcbcrFrame::new(
        info,
        [
            Plane::with_data(w, h, oy0).unwrap(),
            Plane::with_data(w / 2, h / 2, ocb0).unwrap(),
            Plane::with_data(w / 2, h / 2, ocr0).unwrap(),
        ],
    )
    .unwrap();
    let d1 = YcbcrFrame::new(
        info,
        [
            Plane::with_data(w, h, oy1).unwrap(),
            Plane::with_data(w / 2, h / 2, ocb1).unwrap(),
            Plane::with_data(w / 2, h / 2, ocr1).unwrap(),
        ],
    )
    .unwrap();
    assert!(psnr(&f0, &d0) > 35.0, "pipelined decode ctx 0 PSNR too low");
    assert!(psnr(&f1, &d1) > 35.0, "pipelined decode ctx 1 PSNR too low");
}

/// 跨设备外部显存 + Timeline Semaphore 零拷贝 GPU 编解码测试（对齐原版 `test_opaque_interop`）。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_external_interop_zero_copy() {
    use ash::vk;
    use uulan_pyrowave::gpu::{
        DeviceFilter, ExternalImage, ExternalImageDesc, ExternalQueueRef, ExternalSync,
        GpuContext, GpuDecoder, GpuEncoder, GpuSyncOp, GpuSyncPoint,
    };
    use uulan_pyrowave::Geometry;

    let ctx_a = match GpuContext::shared() {
        Ok(c) => c,
        Err(_) => return,
    };
    if !ctx_a.confirm_interop_support() {
        return;
    }
    // 用同一张 GPU 的 UUID/LUID 创建第二个独立 Vulkan 上下文，模拟跨上下文/跨 API 零拷贝。
    let ctx_b = GpuContext::for_compat(DeviceFilter {
        vendor_id: ctx_a.info().vendor_id,
        device_id: ctx_a.info().device_id,
        device_uuid: Some(ctx_a.info().device_uuid),
        driver_uuid: Some(ctx_a.info().driver_uuid),
        device_luid: ctx_a.info().device_luid,
    })
    .unwrap();

    let info = VideoInfo::new(256, 192, ChromaSubsampling::Chroma420);
    let geometry = Geometry::new(info).unwrap();
    let frame = make_frame(info);

    #[cfg(windows)]
    let (mem_type, sem_type) = (
        vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32,
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32,
    );
    #[cfg(unix)]
    let (mem_type, sem_type) = (
        vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
    );

    let img_usage = vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::TRANSFER_SRC;

    // 在 ctx_a 上创建 3 张可导出源图像，在 ctx_b 上导入并做零拷贝编码。
    let mut src_a = Vec::new();
    let mut src_b = Vec::new();
    let mut views_b = Vec::new();
    for c in 0..3 {
        let comp = &geometry.components[c];
        let desc = ExternalImageDesc::r8(comp.width as u32, comp.height as u32, img_usage);
        let a = ExternalImage::create_exportable(ctx_a.clone(), &desc, mem_type).unwrap();
        let h = a.export_handle().unwrap();
        let b = unsafe { ExternalImage::import(ctx_b.clone(), &desc, h) }.unwrap();
        let vb = b
            .create_plane_view(vk::ImageAspectFlags::PLANE_0, vk::ImageUsageFlags::SAMPLED)
            .unwrap();
        src_a.push(a);
        src_b.push(b);
        views_b.push(vb);
    }

    // 创建跨上下文 Timeline Semaphore，模拟 D3D11/D3D12 Fence 同步。
    let sync_a = ExternalSync::create_exportable(
        ctx_a.clone(),
        vk::SemaphoreType::TIMELINE,
        sem_type,
        0,
    )
    .unwrap();
    let sync_h = sync_a.export_handle().unwrap();
    let sync_b =
        unsafe { ExternalSync::import(ctx_b.clone(), vk::SemaphoreType::TIMELINE, sync_h, false) }
            .unwrap();

    // 在 ctx_a 上用 staging 拷贝填满三张源图像，转换到 GENERAL 布局，然后触发 timeline=1。
    upload_to_external_images_on_ctx(&ctx_a, &src_a, &frame, &sync_a, 1);

    // 在 ctx_b 上零拷贝编码（等待 timeline=1，完成后触发 timeline=2）。
    let mut enc_b =
        GpuEncoder::with_context_and_precision(ctx_b.clone(), &geometry, uulan_pyrowave::Precision::Fp32)
            .unwrap();
    let acquire = GpuSyncOp {
        images: src_b
            .iter()
            .map(|img| ExternalQueueRef {
                image: img.image,
                queue_family_index: vk::QUEUE_FAMILY_EXTERNAL,
                layout: vk::ImageLayout::GENERAL,
            })
            .collect(),
        sync: Some(GpuSyncPoint {
            semaphore: sync_b.semaphore(),
            value: 1,
        }),
    };
    let release = GpuSyncOp {
        images: src_b
            .iter()
            .map(|img| ExternalQueueRef {
                image: img.image,
                queue_family_index: vk::QUEUE_FAMILY_EXTERNAL,
                layout: vk::ImageLayout::GENERAL,
            })
            .collect(),
        sync: Some(GpuSyncPoint {
            semaphore: sync_b.semaphore(),
            value: 2,
        }),
    };
    let budget = 256 << 10;
    let target_words = ((budget - 8) / 4) as u32;
    let encoded = enc_b
        .encode_gpu(
            &[&views_b[0], &views_b[1], &views_b[2]],
            Some(&acquire),
            Some(&release),
            target_words,
            0,
        )
        .unwrap();
    assert!(sync_a.cpu_wait(2, 5_000_000_000).unwrap());

    // 对比 CPU 编码结果：外部零拷贝编码应与 CPU 逐字节完全一致！
    let mut gpu_stream = Vec::new();
    gpu_stream.extend_from_slice(&[0u8; 8]);
    let mut total_blocks = 0u32;
    for m in encoded.meta {
        if m.payload_words > 0 {
            let st = m.offset_words as usize * 4;
            let ed = st + m.payload_words as usize * 4;
            gpu_stream.extend_from_slice(&encoded.bitstream[st..ed]);
            total_blocks += 1;
        }
    }
    gpu_stream[..8]
        .copy_from_slice(&uulan_pyrowave::SequenceHeader::new(&info, 0, total_blocks).to_bytes());

    let mut cpu_enc = Encoder::with_options(
        info,
        uulan_pyrowave::EncoderOptions {
            acceleration: uulan_pyrowave::Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let cpu_stream = cpu_enc.encode(&frame, budget).unwrap().to_bitstream();
    assert_eq!(
        gpu_stream, cpu_stream,
        "zero-copy external GPU encode must match CPU bitstream byte-for-byte"
    );

    // 再测零拷贝解码：用 ctx_b 解码直接写回同一批外部图像，完成后触发 timeline=3。
    // `dst_views` 先于 `dec_b` 声明，确保作用域结束时 `dec_b` 先析构并等待本地 fence，
    // 避免在 `ctx_b` 命令完成确认前销毁 `ImageView`（VUID-vkDestroyImageView-imageView-01026）。
    let mut dst_views = Vec::new();
    for b in &src_b {
        dst_views.push(
            b.create_plane_view(vk::ImageAspectFlags::PLANE_0, vk::ImageUsageFlags::STORAGE)
                .unwrap(),
        );
    }
    let mut dec_b = GpuDecoder::with_context(ctx_b.clone(), &geometry).unwrap();
    let mut blocks: Vec<Option<Vec<u8>>> = vec![None; geometry.block_count as usize];
    for (idx, m) in encoded.meta.iter().enumerate() {
        if m.payload_words > 0 {
            let st = m.offset_words as usize * 4;
            let ed = st + m.payload_words as usize * 4;
            blocks[idx] = Some(encoded.bitstream[st..ed].to_vec());
        }
    }
    let dec_acq = GpuSyncOp {
        images: src_b
            .iter()
            .map(|img| ExternalQueueRef {
                image: img.image,
                queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                layout: vk::ImageLayout::UNDEFINED,
            })
            .collect(),
        sync: Some(GpuSyncPoint {
            semaphore: sync_b.semaphore(),
            value: 2,
        }),
    };
    let dec_rel = GpuSyncOp {
        images: src_b
            .iter()
            .map(|img| ExternalQueueRef {
                image: img.image,
                queue_family_index: vk::QUEUE_FAMILY_EXTERNAL,
                layout: vk::ImageLayout::GENERAL,
            })
            .collect(),
        sync: Some(GpuSyncPoint {
            semaphore: sync_b.semaphore(),
            value: 3,
        }),
    };
    dec_b
        .decode_gpu(
            &blocks,
            &[&dst_views[0], &dst_views[1], &dst_views[2]],
            Some(&dec_acq),
            Some(&dec_rel),
        )
        .unwrap();
    assert!(sync_a.cpu_wait(3, 5_000_000_000).unwrap());

    // 在 ctx_a 上把解码结果回读出来，校验 PSNR。
    let decoded = readback_external_images_on_ctx(&ctx_a, &src_a, &info);
    let q = psnr(&frame, &decoded);
    assert!(q > 35.0, "zero-copy external decode PSNR too low: {q} dB");
}

/// 前置 GPU Scaler（BGRA8 → 缩放 + sRGB→BT.709 YCbCr 4:2:0 → 零拷贝编码 → 解码）端到端测试。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_gpu_scaler_bgra_downscale_and_color_convert() {
    use ash::vk;
    use uulan_pyrowave::gpu::{
        ColorSpace, ExternalImage, ExternalImageDesc, GpuContext, ScaledEncodeInfo,
    };
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions, YcbcrRange};

    let ctx = match GpuContext::shared() {
        Ok(c) => c,
        Err(_) => return,
    };
    if !ctx.info().external_memory {
        return;
    }
    #[cfg(windows)]
    let mem_type = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
    #[cfg(unix)]
    let mem_type = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;

    // 512x384 BGRA8 源图 → 256x192 4:2:0 编码（2x Hann-Sinc 降采样 + RGB→BT.709 Full YCbCr）。
    let src_w = 512u32;
    let src_h = 384u32;
    let dst_info = VideoInfo::new(256, 192, ChromaSubsampling::Chroma420);

    // 纯色 BGRA 块：(B=64, G=180, R=200, A=255)，便于精确校验 BT.709 色彩与缩放结果。
    let (r_u8, g_u8, b_u8) = (200u8, 180u8, 64u8);
    let mut bgra = vec![0u8; (src_w * src_h * 4) as usize];
    for px in bgra.chunks_exact_mut(4) {
        px[0] = b_u8;
        px[1] = g_u8;
        px[2] = r_u8;
        px[3] = 255;
    }

    let desc = ExternalImageDesc::bgra8(
        src_w,
        src_h,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    );
    let bgra_img = ExternalImage::create_exportable(ctx.clone(), &desc, mem_type).unwrap();
    upload_single_image_on_ctx(&ctx, &bgra_img, &bgra, 4);
    let bgra_view = bgra_img
        .create_plane_view(vk::ImageAspectFlags::COLOR, vk::ImageUsageFlags::SAMPLED)
        .unwrap();

    let mut enc = Encoder::with_options(
        dst_info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            ..Default::default()
        },
    )
    .unwrap();
    // 先测 force_linear_filtering=true (跳过 rescale_image) 再测 Hann-Sinc。
    for &force_linear in &[true, false] {
        let scale_info = ScaledEncodeInfo {
            input_color_space: ColorSpace::SrgbNonlinear,
            output_color_space: ColorSpace::SrgbNonlinear,
            ycbcr_range: YcbcrRange::Full,
            ycbcr_range_bit_depth: 8,
            ycbcr_chroma_midpoint: 0.5,
            force_linear_filtering: force_linear,
            skip_dither: true,
            crop_rect: None,
        };
        let mut bitstream = Vec::new();
        enc.encode_gpu_scaled_into(&bgra_view, &scale_info, None, None, 256 << 10, &mut bitstream)
            .unwrap();
        assert!(bitstream.len() > 8);

        let mut dec = Decoder::with_options(
            dst_info,
            DecoderOptions {
                acceleration: Acceleration::Vulkan,
                ..Default::default()
            },
        )
        .unwrap();
        dec.push_packet(&bitstream).unwrap();
        let decoded = dec.take_frame(false).unwrap().unwrap();

        let (rf, gf, bf) = (r_u8 as f32 / 255.0, g_u8 as f32 / 255.0, b_u8 as f32 / 255.0);
        let exp_y = ((0.2126 * rf + 0.7152 * gf + 0.0722 * bf) * 255.0).round() as i32;
        let exp_cb = ((-0.114_572 * rf - 0.385_428 * gf + 0.5 * bf + 0.5) * 255.0).round() as i32;
        let exp_cr = ((0.5 * rf - 0.454_153 * gf - 0.045_847_1 * bf + 0.5) * 255.0).round() as i32;

        let cy = decoded.planes[0].get(128, 96) as i32;
        let ccb = decoded.planes[1].get(64, 48) as i32;
        let ccr = decoded.planes[2].get(64, 48) as i32;
        assert!(
            (cy - exp_y).abs() <= 2 && (ccb - exp_cb).abs() <= 2 && (ccr - exp_cr).abs() <= 2,
            "GPU scaler(linear={force_linear}) BT.709 mismatch: got ({cy}, {ccb}, {ccr}), expected ({exp_y}, {exp_cb}, {exp_cr})"
        );
    }
}

/// 测试辅助：在独立的外部 Vulkan 设备上下文上把 `YcbcrFrame` 三平面通过 staging buffer
/// 拷贝到可导出的 `ExternalImage`（布局转为 `SHADER_READ_ONLY_OPTIMAL`），并在提交完成后
/// 发信号 `sync = signal_value` 通知编码端消费。
#[cfg(feature = "vulkan")]
fn upload_to_external_images_on_ctx(
    ctx: &uulan_pyrowave::gpu::GpuContext,
    images: &[uulan_pyrowave::gpu::ExternalImage],
    frame: &YcbcrFrame,
    sync: &uulan_pyrowave::gpu::ExternalSync,
    signal_value: u64,
) {
    use ash::vk;
    let device = ctx.device();
    let queue_family = ctx.queue_family();
    let pool = unsafe {
        device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family),
                None,
            )
            .unwrap()
    };
    let cmd = unsafe {
        device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0]
    };
    let mem_props = unsafe {
        ctx.instance()
            .get_physical_device_memory_properties(ctx.physical_device())
    };
    let mut stagings = Vec::new();
    for c in 0..3 {
        let data = &frame.planes[c].data;
        let buf = unsafe {
            device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(data.len() as u64)
                        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap()
        };
        let req = unsafe { device.get_buffer_memory_requirements(buf) };
        let mem_idx = (0..mem_props.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && mem_props.memory_types[i as usize].property_flags.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
            })
            .unwrap();
        let mem = unsafe {
            device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mem_idx),
                    None,
                )
                .unwrap()
        };
        unsafe {
            device.bind_buffer_memory(buf, mem, 0).unwrap();
            let ptr = device
                .map_memory(mem, 0, data.len() as u64, vk::MemoryMapFlags::empty())
                .unwrap() as *mut u8;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
            device.unmap_memory(mem);
        }
        stagings.push((buf, mem));
    }

    unsafe {
        device
            .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        let to_dst: Vec<vk::ImageMemoryBarrier> = images
            .iter()
            .map(|img| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(img.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            })
            .collect();
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_dst,
        );
        for c in 0..3 {
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: images[c].width,
                    height: images[c].height,
                    depth: 1,
                })];
            device.cmd_copy_buffer_to_image(
                cmd,
                stagings[c].0,
                images[c].image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
        }
        let release: Vec<vk::ImageMemoryBarrier> = images
            .iter()
            .map(|img| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(queue_family)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .image(img.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            })
            .collect();
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &release,
        );
        device.end_command_buffer(cmd).unwrap();

        let sig_sems = [sync.semaphore()];
        let sig_vals = [signal_value];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sig_vals);
        let cbs = [cmd];
        let submit = vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .signal_semaphores(&sig_sems)
            .push_next(&mut tl);
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        ctx.queue_submit_compute(&[submit], fence).unwrap();
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        for (b, m) in stagings {
            device.destroy_buffer(b, None);
            device.free_memory(m, None);
        }
    }
}

/// 测试辅助：在外部 Vulkan 上下文中将单个打包像素缓冲（如 BGRA8）经 staging buffer
/// 上传至 `ExternalImage` 并转换布局为 `SHADER_READ_ONLY_OPTIMAL`，同步等待上传完成。
#[cfg(feature = "vulkan")]
fn upload_single_image_on_ctx(
    ctx: &uulan_pyrowave::gpu::GpuContext,
    img: &uulan_pyrowave::gpu::ExternalImage,
    bytes: &[u8],
    _bpp: usize,
) {
    use ash::vk;
    let device = ctx.device();
    let queue_family = ctx.queue_family();
    let pool = unsafe {
        device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family),
                None,
            )
            .unwrap()
    };
    let cmd = unsafe {
        device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0]
    };
    let mem_props = unsafe {
        ctx.instance()
            .get_physical_device_memory_properties(ctx.physical_device())
    };
    let buf = unsafe {
        device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(bytes.len() as u64)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .unwrap()
    };
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    let mem_idx = (0..mem_props.memory_type_count)
        .find(|&i| {
            req.memory_type_bits & (1 << i) != 0
                && mem_props.memory_types[i as usize].property_flags.contains(
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
        })
        .unwrap();
    let mem = unsafe {
        device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_idx),
                None,
            )
            .unwrap()
    };
    unsafe {
        device.bind_buffer_memory(buf, mem, 0).unwrap();
        let ptr = device
            .map_memory(mem, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())
            .unwrap() as *mut u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        device.unmap_memory(mem);

        device
            .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_dst = [vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.image)
            .subresource_range(range)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_dst,
        );
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: img.width,
                height: img.height,
                depth: 1,
            })];
        device.cmd_copy_buffer_to_image(
            cmd,
            buf,
            img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        );
        let to_gen = [vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.image)
            .subresource_range(range)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)];
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_gen,
        );
        device.end_command_buffer(cmd).unwrap();
        let cbs = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cbs);
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        ctx.queue_submit_compute(&[submit], fence).unwrap();
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(buf, None);
        device.free_memory(mem, None);
    }
}

/// 测试辅助：在外部 Vulkan 上下文中将解码端写出的三平面 `ExternalImage`（处于 `GENERAL` 布局）
/// 经 staging buffer 回读到宿主内存，组装为 `YcbcrFrame` 供画质校验。
#[cfg(feature = "vulkan")]
fn readback_external_images_on_ctx(
    ctx: &uulan_pyrowave::gpu::GpuContext,
    images: &[uulan_pyrowave::gpu::ExternalImage],
    info: &VideoInfo,
) -> YcbcrFrame {
    use ash::vk;
    let device = ctx.device();
    let queue_family = ctx.queue_family();
    let pool = unsafe {
        device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family),
                None,
            )
            .unwrap()
    };
    let cmd = unsafe {
        device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0]
    };
    let mem_props = unsafe {
        ctx.instance()
            .get_physical_device_memory_properties(ctx.physical_device())
    };
    let mut stagings = Vec::new();
    for img in images {
        let len = (img.width * img.height) as u64;
        let buf = unsafe {
            device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(len)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap()
        };
        let req = unsafe { device.get_buffer_memory_requirements(buf) };
        let mem_idx = (0..mem_props.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && mem_props.memory_types[i as usize].property_flags.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
            })
            .unwrap();
        let mem = unsafe {
            device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mem_idx),
                    None,
                )
                .unwrap()
        };
        unsafe { device.bind_buffer_memory(buf, mem, 0).unwrap() };
        stagings.push((buf, mem, len as usize));
    }

    unsafe {
        device
            .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        let acq: Vec<vk::ImageMemoryBarrier> = images
            .iter()
            .map(|img| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(queue_family)
                    .image(img.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            })
            .collect();
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &acq,
        );
        for c in 0..3 {
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: images[c].width,
                    height: images[c].height,
                    depth: 1,
                })];
            device.cmd_copy_image_to_buffer(
                cmd,
                images[c].image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                stagings[c].0,
                &region,
            );
        }
        let to_host = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[to_host],
            &[],
            &[],
        );
        device.end_command_buffer(cmd).unwrap();
        let cbs = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cbs);
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        ctx.queue_submit_compute(&[submit], fence).unwrap();
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
    }

    let mut planes = Vec::with_capacity(3);
    for (c, (b, m, len)) in stagings.into_iter().enumerate() {
        let mut data = vec![0u8; len];
        unsafe {
            let ptr = device
                .map_memory(m, 0, len as u64, vk::MemoryMapFlags::empty())
                .unwrap() as *const u8;
            std::ptr::copy_nonoverlapping(ptr, data.as_mut_ptr(), len);
            device.unmap_memory(m);
            device.destroy_buffer(b, None);
            device.free_memory(m, None);
        }
        planes.push(
            Plane::with_data(images[c].width as usize, images[c].height as usize, data).unwrap(),
        );
    }
    YcbcrFrame::new(*info, planes.try_into().unwrap()).unwrap()
}

/// 回归验证：多 subdivision、多档紧预算下 GPU RDO（含全切桶与跨 subdivision 切刀桶）
/// 与 CPU 参考实现产生的码流逐字节一致。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_rdo_tight_budgets_across_subdivisions_match_cpu() {
    use uulan_pyrowave::{Acceleration, EncoderOptions, Precision};

    let info = VideoInfo::new(640, 480, ChromaSubsampling::Chroma420);
    let mut gpu_enc = match Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Fp32,
            ..Default::default()
        },
    ) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut cpu_enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();

    // 构造高频复杂纹理，让 16 个 subdivision 在不同 bucket 上均产生非零 saving。
    let frame = make_frame(info);
    for budget in [200_000usize, 60_000, 20_000, 8_000, 4_000] {
        let gpu_stream = gpu_enc.encode(&frame, budget).unwrap().to_bitstream();
        let cpu_stream = cpu_enc.encode(&frame, budget).unwrap().to_bitstream();
        assert_eq!(
            gpu_stream, cpu_stream,
            "GPU/CPU bitstream mismatch at 640x480 budget={budget}"
        );
        assert!(gpu_stream.len() <= budget);
    }
}

/// 覆盖三档小波精度（Fp16=0 / Mixed=1 / Fp32=2）在 4:2:0 与 4:4:4 下的编码/解码、
/// 跨精度解码（GPU 编码 → CPU 解码 / GPU 解码）及金字塔调试回读。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_all_precision_tiers_roundtrip_and_cross_decode() {
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions, Precision};

    assert_eq!(Precision::default(), Precision::Mixed);
    assert_eq!(Precision::from_level(0), Some(Precision::Fp16));
    assert_eq!(Precision::from_level(1), Some(Precision::Mixed));
    assert_eq!(Precision::from_level(2), Some(Precision::Fp32));
    assert_eq!(Precision::parse_str("fp16"), Some(Precision::Fp16));
    assert_eq!(Precision::parse_str("MIXED"), Some(Precision::Mixed));
    assert_eq!(Precision::parse_str("2"), Some(Precision::Fp32));
    assert_eq!(Precision::parse_str("bad"), None);

    let cases = [
        VideoInfo::new(320, 180, ChromaSubsampling::Chroma420),
        VideoInfo::new(256, 192, ChromaSubsampling::Chroma444),
    ];

    for info in cases {
        let frame = make_frame(info);
        for precision in [Precision::Fp16, Precision::Mixed, Precision::Fp32] {
            let mut gpu_enc = match Encoder::with_options(
                info,
                EncoderOptions {
                    acceleration: Acceleration::Vulkan,
                    precision,
                    ..Default::default()
                },
            ) {
                Ok(enc) => enc,
                Err(_) => return,
            };
            let effective = gpu_enc.precision();
            if precision != Precision::Fp16 {
                assert_eq!(effective, precision);
            } else {
                assert!(matches!(effective, Precision::Fp16 | Precision::Mixed));
            }

            let budget = 256 << 10;
            let encoded = gpu_enc.encode(&frame, budget).unwrap();
            assert!(encoded.is_within_budget());
            let stream = encoded.to_bitstream();

            // 同精度 GPU 解码。
            let mut gpu_dec = Decoder::with_options(
                info,
                DecoderOptions {
                    acceleration: Acceleration::Vulkan,
                    precision,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(gpu_dec.precision(), effective);
            gpu_dec.push_packet(&stream).unwrap();
            let gpu_decoded = gpu_dec.take_frame(false).unwrap().unwrap();

            // 调试金字塔回读必须全部有限且尺寸正确（覆盖 FP16、Mixed 双纹理、FP32 三种布局）。
            let pyr = gpu_dec.debug_gpu_pyramid(0).unwrap().expect("gpu pyramid");
            assert!(!pyr.is_empty());
            assert!(
                pyr.iter().all(|v| v.is_finite()),
                "non-finite pyramid coefficient in {precision:?}"
            );

            // CPU 跨解码（v1 码流自带 quant_code，任意精度编码都应被 CPU 正确解码）。
            let mut cpu_dec = Decoder::with_options(
                info,
                DecoderOptions {
                    acceleration: Acceleration::Cpu,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(cpu_dec.precision(), Precision::Fp32);
            cpu_dec.push_packet(&stream).unwrap();
            let cpu_decoded = cpu_dec.take_frame(false).unwrap().unwrap();

            let gpu_psnr = psnr(&frame, &gpu_decoded.to_ycbcr_frame());
            let cpu_psnr = psnr(&frame, &cpu_decoded.to_ycbcr_frame());
            let min_psnr = match effective {
                Precision::Fp16 => 30.0,
                Precision::Mixed | Precision::Fp32 => 36.0,
            };
            assert!(
                gpu_psnr > min_psnr,
                "{precision:?} ({:?} {}x{}) GPU PSNR too low: {gpu_psnr:.2} dB",
                info.chroma,
                info.width,
                info.height
            );
            assert!(
                cpu_psnr > min_psnr,
                "{precision:?} ({:?} {}x{}) CPU cross-decode PSNR too low: {cpu_psnr:.2} dB",
                info.chroma,
                info.width,
                info.height
            );

            // GPU 解码与 CPU 解码结果应接近（FP32/Mixed <= 1 LSB，FP16 <= 3 LSB）。
            let max_allowed = match effective {
                Precision::Fp16 => 3u8,
                Precision::Mixed | Precision::Fp32 => 1u8,
            };
            let mut max_diff = 0u8;
            for c in 0..3 {
                for (&a, &b) in gpu_decoded.planes[c]
                    .data
                    .iter()
                    .zip(&cpu_decoded.planes[c].data)
                {
                    max_diff = max_diff.max(a.abs_diff(b));
                }
            }
            assert!(
                max_diff <= max_allowed,
                "{precision:?} ({:?}) GPU vs CPU decode max_diff={max_diff} > {max_allowed}",
                info.chroma
            );
        }
    }
}
