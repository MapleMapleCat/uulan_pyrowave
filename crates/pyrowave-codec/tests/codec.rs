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

/// 强制每帧刷新全部块。同一源帧的非零 Intra 块只有在 RDO 截空后才会发 CLEAR。
#[test]
fn tdc_truncation_accounts_for_clear_headers() {
    use uulan_pyrowave::{Acceleration, EncoderOptions, TdcConfig};

    let info = VideoInfo::new(640, 360, ChromaSubsampling::Chroma444);
    let frame = make_frame(info);
    let budget = 12_003;
    for acceleration in [Acceleration::Cpu, Acceleration::Auto] {
        let mut enc = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration,
                tdc: TdcConfig {
                    refresh_period: 1,
                    ..TdcConfig::enabled()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let key = enc.encode(&frame, budget).unwrap();
        enc.force_keyframe();
        let full = enc.encode(&frame, 4 << 20).unwrap();
        let delta = enc.encode(&frame, budget).unwrap();
        assert!(delta.sequence_header.tdc);
        assert_eq!(delta.blocks.len(), full.blocks.len());
        assert!(delta.blocks.iter().any(|b| b.bytes.len() == 8));
        assert!(delta.blocks.iter().any(|b| b.bytes.len() > 8));
        assert!(
            delta.is_within_budget(),
            "{acceleration:?} {} > {budget}",
            delta.size_bytes()
        );

        // 关键帧不继承旧参考，不能再预留任何 CLEAR。
        enc.force_keyframe();
        let reset = enc.encode(&frame, budget).unwrap();
        assert!(!reset.sequence_header.tdc);
        assert_eq!(reset.size_bytes(), key.size_bytes());
        assert!(reset.blocks.iter().all(|b| b.bytes.len() > 8));
    }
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

/// 测试辅助：将单个 `ExternalImage`（处于 `GENERAL` 布局）经 staging buffer 回读到主机内存。
#[cfg(feature = "vulkan")]
fn download_single_image_on_ctx(
    ctx: &uulan_pyrowave::gpu::GpuContext,
    img: &uulan_pyrowave::gpu::ExternalImage,
    bpp: usize,
) -> Vec<u8> {
    use ash::vk;
    let device = ctx.device();
    let queue_family = ctx.queue_family();
    let total = img.width as usize * img.height as usize * bpp;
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
                    .size(total as u64)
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
    let mut out = vec![0u8; total];
    unsafe {
        device.bind_buffer_memory(buf, mem, 0).unwrap();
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
        let to_src = [vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.image)
            .subresource_range(range)
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_src,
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
        device.cmd_copy_image_to_buffer(
            cmd,
            img.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            buf,
            &region,
        );
        device.end_command_buffer(cmd).unwrap();
        let cbs = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cbs);
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        ctx.queue_submit_compute(&[submit], fence).unwrap();
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        let ptr = device
            .map_memory(mem, 0, total as u64, vk::MemoryMapFlags::empty())
            .unwrap() as *const u8;
        std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), total);
        device.unmap_memory(mem);
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(buf, None);
        device.free_memory(mem, None);
    }
    out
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

/// Vulkan TDC 全闭环测试：验证 Mixed 与 Fp32 精度下的
/// - GPU 编 → GPU 解 静态高频渐进精化；
/// - GPU 编 → CPU 解 / CPU 编 → GPU 解 三路交叉互解零漂移；
/// - 切到纯灰帧 CLEAR 无残影；
/// - `force_keyframe()` 强制关键帧重置。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_tdc_cross_decode_and_progressive_refinement() {
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions, Precision, TdcConfig};

    let info = VideoInfo::new(640, 360, ChromaSubsampling::Chroma420);
    // 含高对比 2px 文本笔画风格的高频帧，低预算下首帧必然截断。
    let mut y_sharp = vec![28u8; 640 * 360];
    for y in 0..360usize {
        for x in 0..640usize {
            if (x / 2 + y / 4) % 2 == 0 && (y % 10 < 5) && x >= 40 && x < 600 {
                y_sharp[y * 640 + x] = 232;
            }
        }
    }
    let sharp = YcbcrFrame::new(
        info,
        [
            Plane::with_data(640, 360, y_sharp.clone()).unwrap(),
            Plane::with_data(320, 180, vec![128u8; 320 * 180]).unwrap(),
            Plane::with_data(320, 180, vec![128u8; 320 * 180]).unwrap(),
        ],
    )
    .unwrap();
    // 局部运动帧（在静态高频背景上移动一个高亮块）。
    let mut y_move = y_sharp;
    for y in 120..200 {
        for x in 200..300 {
            y_move[y * 640 + x] = 240;
        }
    }
    let moved = YcbcrFrame::new(
        info,
        [
            Plane::with_data(640, 360, y_move).unwrap(),
            Plane::with_data(320, 180, vec![128u8; 320 * 180]).unwrap(),
            Plane::with_data(320, 180, vec![128u8; 320 * 180]).unwrap(),
        ],
    )
    .unwrap();
    let flat = YcbcrFrame::new(
        info,
        [
            Plane::with_data(640, 360, vec![128u8; 640 * 360]).unwrap(),
            Plane::with_data(320, 180, vec![128u8; 320 * 180]).unwrap(),
            Plane::with_data(320, 180, vec![128u8; 320 * 180]).unwrap(),
        ],
    )
    .unwrap();

    for &precision in &[Precision::Mixed, Precision::Fp32] {
        let mut gpu_enc = match Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Vulkan,
                precision,
                tdc: TdcConfig {
                    enabled: true,
                    refresh_period: 30,
                    energy_hysteresis: 0.95,
                },
                ..Default::default()
            },
        ) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut gpu_dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Vulkan,
                precision,
                ..Default::default()
            },
        )
        .unwrap();
        let mut cpu_dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Cpu,
                ..Default::default()
            },
        )
        .unwrap();

        let budget = 8 * 1024;
        let mut bs = Vec::new();
        let h0 = gpu_enc.encode_into(&sharp, budget, &mut bs).unwrap();
        assert!(!h0.tdc, "{precision:?}: frame 0 must be keyframe");
        gpu_dec.push_packet(&bs).unwrap();
        let g0 = gpu_dec.take_frame(false).unwrap().unwrap();
        cpu_dec.push_packet(&bs).unwrap();
        let c0 = cpu_dec.take_frame(false).unwrap().unwrap();
        let psnr0 = psnr(&sharp, &g0.to_ycbcr_frame());
        assert!(
            (psnr0 - psnr(&sharp, &c0.to_ycbcr_frame())).abs() < 0.08,
            "{precision:?} frame 0 GPU vs CPU decode diverged"
        );

        // 连续 6 帧静止高频帧：验证渐进精化 + GPU/CPU 交叉互解零漂移。
        let mut psnr_refined = psnr0;
        for step in 1..=6 {
            let h = gpu_enc.encode_into(&sharp, budget, &mut bs).unwrap();
            assert!(h.tdc, "{precision:?}: frame {step} must be TDC");
            gpu_dec.push_packet(&bs).unwrap();
            let g = gpu_dec.take_frame(false).unwrap().unwrap();
            cpu_dec.push_packet(&bs).unwrap();
            let c = cpu_dec.take_frame(false).unwrap().unwrap();
            let gp = psnr(&sharp, &g.to_ycbcr_frame());
            let cp = psnr(&sharp, &c.to_ycbcr_frame());
            assert!(
                (gp - cp).abs() < 0.15,
                "{precision:?} step {step}: GPU({gp:.2}) vs CPU({cp:.2}) cross-decode drifted"
            );
            psnr_refined = gp;
        }
        assert!(
            psnr_refined > psnr0 + 4.0,
            "{precision:?}: GPU TDC did not refine static content: f0={psnr0:.2}, f6={psnr_refined:.2}"
        );

        // 局部运动帧。
        let hm = gpu_enc.encode_into(&moved, 24 * 1024, &mut bs).unwrap();
        assert!(hm.tdc);
        gpu_dec.push_packet(&bs).unwrap();
        let gm = gpu_dec.take_frame(false).unwrap().unwrap();
        cpu_dec.push_packet(&bs).unwrap();
        let cm = cpu_dec.take_frame(false).unwrap().unwrap();
        assert!(
            (psnr(&moved, &gm.to_ycbcr_frame()) - psnr(&moved, &cm.to_ycbcr_frame())).abs() < 0.15
        );

        // 切到纯灰帧：验证 GPU CLEAR 块彻底清零旧高频纹理。
        let hf = gpu_enc.encode_into(&flat, 24 * 1024, &mut bs).unwrap();
        assert!(hf.tdc);
        gpu_dec.push_packet(&bs).unwrap();
        let gf = gpu_dec.take_frame(false).unwrap().unwrap();
        let flat_psnr = psnr(&flat, &gf.to_ycbcr_frame());
        assert!(
            flat_psnr > 42.0,
            "{precision:?}: CLEAR to flat frame left ghosting (PSNR={flat_psnr:.2} dB)"
        );

        // force_keyframe 必须发出关键帧且可被全新 GPU 解码器独立解码。
        gpu_enc.force_keyframe();
        let hkf = gpu_enc.encode_into(&sharp, 32 * 1024, &mut bs).unwrap();
        assert!(!hkf.tdc);
        let mut fresh_gpu_dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Vulkan,
                precision,
                ..Default::default()
            },
        )
        .unwrap();
        fresh_gpu_dec.push_packet(&bs).unwrap();
        let _ = fresh_gpu_dec.take_frame(false).unwrap().unwrap();
        assert!(fresh_gpu_dec.has_valid_reference());
    }

    // 反向交叉验证：CPU TDC 编码 → GPU 解码。
    let mut cpu_enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            tdc: TdcConfig::enabled(),
            ..Default::default()
        },
    )
    .unwrap();
    let mut gpu_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            ..Default::default()
        },
    )
    .unwrap();
    let mut cpu_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut bs = Vec::new();
    for src in [&sharp, &sharp, &sharp, &moved, &flat] {
        cpu_enc.encode_into(src, 16 * 1024, &mut bs).unwrap();
        gpu_dec.push_packet(&bs).unwrap();
        let g = gpu_dec.take_frame(false).unwrap().unwrap();
        cpu_dec.push_packet(&bs).unwrap();
        let c = cpu_dec.take_frame(false).unwrap().unwrap();
        let gp = psnr(src, &g.to_ycbcr_frame());
        let cp = psnr(src, &c.to_ycbcr_frame());
        let close = (gp.is_infinite() && cp.is_infinite()) || (gp - cp).abs() < 0.15;
        assert!(
            close,
            "CPU->GPU TDC cross-decode diverged: GPU={gp:.2} vs CPU={cp:.2}"
        );
    }
}

/// Vulkan TDC 双帧上下文交错流水线测试（ctx 0 / ctx 1 交替编码与异步解码）。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_tdc_dual_context_pipelined() {
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions, Precision, TdcConfig};

    let info = VideoInfo::new(640, 360, ChromaSubsampling::Chroma420);
    let frame = make_frame(info);
    let mut enc = match Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            tdc: TdcConfig::enabled(),
            ..Default::default()
        },
    ) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            ..Default::default()
        },
    )
    .unwrap();

    let mut y = vec![0u8; 640 * 360];
    let mut cb = vec![0u8; 320 * 180];
    let mut cr = vec![0u8; 320 * 180];
    let mut bs = Vec::new();

    let mut psnr0 = 0.0f32;
    let mut psnr_last = 0.0f32;
    for i in 0..8usize {
        let ctx = i & 1;
        enc.set_frame_context(ctx).unwrap();
        let hdr = enc.encode_into(&frame, 24 * 1024, &mut bs).unwrap();
        assert_eq!(hdr.tdc, i > 0);
        dec.push_packet(&bs).unwrap();
        assert!(dec.take_frame_async(false, ctx).unwrap().is_some());
        dec.complete_frame_into(ctx, [&mut y, &mut cb, &mut cr])
            .unwrap();
        let recon = YcbcrFrame::new(
            info,
            [
                Plane::with_data(640, 360, y.clone()).unwrap(),
                Plane::with_data(320, 180, cb.clone()).unwrap(),
                Plane::with_data(320, 180, cr.clone()).unwrap(),
            ],
        )
        .unwrap();
        let p = psnr(&frame, &recon);
        if i == 0 {
            psnr0 = p;
        }
        psnr_last = p;
        assert!(p > 22.0, "dual-context TDC frame {i} PSNR too low: {p:.2} dB");
    }
    assert!(
        psnr_last > psnr0 + 4.0,
        "dual-context TDC did not refine: f0={psnr0:.2} dB, f7={psnr_last:.2} dB"
    );
}

/// 借用 3-plane 切片（含行步距）`encode_planes_into` 在 CPU 与 Vulkan 4:4:4 下的往返与互通测试。
#[test]
fn encode_planes_into_444_cpu_and_vulkan() {
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions};

    let info = VideoInfo::new(256, 192, ChromaSubsampling::Chroma444);
    let frame = make_frame(info);
    let (w, h) = (info.width as usize, info.height as usize);
    let stride = w + 16;
    let mut padded = [
        vec![0xAAu8; stride * h],
        vec![0x55u8; stride * h],
        vec![0x33u8; stride * h],
    ];
    for c in 0..3 {
        for y in 0..h {
            padded[c][y * stride..y * stride + w]
                .copy_from_slice(&frame.planes[c].data[y * w..(y + 1) * w]);
        }
    }

    let mut cpu_enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut cpu_bs = Vec::new();
    let hdr = cpu_enc
        .encode_planes_into(
            [&padded[0], &padded[1], &padded[2]],
            [stride, stride, stride],
            64 * 1024,
            &mut cpu_bs,
        )
        .unwrap();
    assert_eq!(hdr.chroma, ChromaSubsampling::Chroma444);

    let mut cpu_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    cpu_dec.push_packet(&cpu_bs).unwrap();
    let decoded_cpu = cpu_dec.take_frame(false).unwrap().unwrap().to_ycbcr_frame();
    let p_cpu = psnr(&frame, &decoded_cpu);
    assert!(p_cpu > 35.0, "CPU 4:4:4 encode_planes_into PSNR too low: {p_cpu:.2} dB");

    #[cfg(feature = "vulkan")]
    {
        if let Ok(mut gpu_enc) = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Vulkan,
                ..Default::default()
            },
        ) {
            let mut gpu_bs = Vec::new();
            let ghdr = gpu_enc
                .encode_planes_into(
                    [&padded[0], &padded[1], &padded[2]],
                    [stride, stride, stride],
                    64 * 1024,
                    &mut gpu_bs,
                )
                .unwrap();
            assert_eq!(ghdr.chroma, ChromaSubsampling::Chroma444);

            let mut gpu_dec = Decoder::with_options(
                info,
                DecoderOptions {
                    acceleration: Acceleration::Vulkan,
                    ..Default::default()
                },
            )
            .unwrap();
            gpu_dec.push_packet(&gpu_bs).unwrap();
            let decoded_gpu = gpu_dec.take_frame(false).unwrap().unwrap().to_ycbcr_frame();
            let p_gpu = psnr(&frame, &decoded_gpu);
            assert!(p_gpu > 35.0, "Vulkan 4:4:4 encode_planes_into PSNR too low: {p_gpu:.2} dB");

            // Cross-decode GPU 4:4:4 bitstream on CPU decoder.
            cpu_dec.reset();
            cpu_dec.push_packet(&gpu_bs).unwrap();
            let cross = cpu_dec.take_frame(false).unwrap().unwrap().to_ycbcr_frame();
            let p_cross = psnr(&frame, &cross);
            let max_diff = (0..3)
                .flat_map(|c| {
                    decoded_gpu.planes[c]
                        .data
                        .iter()
                        .zip(&cross.planes[c].data)
                        .map(|(&a, &b)| a.abs_diff(b))
                })
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 1 && (p_gpu - p_cross).abs() < 0.5,
                "GPU->CPU 4:4:4 cross-decode diverged: GPU={p_gpu:.2} vs CPU={p_cross:.2}, max_diff={max_diff}"
            );
        }
    }
}

/// Vulkan 4:4:4 零拷贝全链路（BGRA8 → GpuScaler 4:4:4 → DWT/Quant/RDO/Pack → iDWT → ycbcr_to_rgba RGBA8）：
/// 使用 1 像素红/蓝竖条纹验证 4:4:4 完整保留每像素色度锐度（4:2:0 会将其平均混成灰紫）。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_444_gpu_scaler_bgra_to_rgba_preserves_full_chroma() {
    use uulan_pyrowave::gpu::{
        vk, ColorSpace, ExternalImage, ExternalImageDesc, ExternalQueueRef, GpuContext, GpuSyncOp,
        ScaledEncodeInfo,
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

    let (w, h) = (256u32, 192u32);
    let mut info = VideoInfo::new(w, h, ChromaSubsampling::Chroma444);
    info.ycbcr_range = YcbcrRange::Limited;

    // 1px 红/蓝交替竖条纹：偶数 x 为纯红 (R=230,G=30,B=30)，奇数 x 为纯蓝 (R=30,G=30,B=230)。
    let mut bgra = vec![0u8; (w * h * 4) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let i = (y * w as usize + x) * 4;
            if x % 2 == 0 {
                bgra[i] = 30;
                bgra[i + 1] = 30;
                bgra[i + 2] = 230;
                bgra[i + 3] = 255;
            } else {
                bgra[i] = 230;
                bgra[i + 1] = 30;
                bgra[i + 2] = 30;
                bgra[i + 3] = 255;
            }
        }
    }

    let in_desc = ExternalImageDesc::bgra8(
        w,
        h,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    );
    let in_img = ExternalImage::create_exportable(ctx.clone(), &in_desc, mem_type).unwrap();
    upload_single_image_on_ctx(&ctx, &in_img, &bgra, 4);
    let in_view = in_img
        .create_plane_view(vk::ImageAspectFlags::COLOR, vk::ImageUsageFlags::SAMPLED)
        .unwrap();

    let out_desc = ExternalImageDesc::rgba8(
        w,
        h,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let out_img = ExternalImage::create_exportable(ctx.clone(), &out_desc, mem_type).unwrap();
    let out_view = out_img
        .create_plane_view(vk::ImageAspectFlags::COLOR, vk::ImageUsageFlags::STORAGE)
        .unwrap();

    let mut enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            ..Default::default()
        },
    )
    .unwrap();
    let mut dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            ..Default::default()
        },
    )
    .unwrap();

    let scale_info = ScaledEncodeInfo {
        input_color_space: ColorSpace::SrgbNonlinear,
        output_color_space: ColorSpace::SrgbNonlinear,
        ycbcr_range: YcbcrRange::Limited,
        ycbcr_range_bit_depth: 8,
        ycbcr_chroma_midpoint: 128.0 / 255.0,
        skip_dither: true,
        ..Default::default()
    };
    let mut bs = Vec::new();
    let hdr = enc
        .encode_gpu_scaled_into(&in_view, &scale_info, None, None, 256 << 10, &mut bs)
        .unwrap();
    assert_eq!(hdr.chroma, ChromaSubsampling::Chroma444);

    dec.push_packet(&bs).unwrap();
    let acquire = GpuSyncOp {
        images: vec![ExternalQueueRef {
            image: out_img.image,
            queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            layout: vk::ImageLayout::GENERAL,
        }],
        sync: None,
    };
    assert!(dec
        .take_frame_gpu_rgba(false, &out_view, Some(&acquire), None)
        .unwrap()
        .is_some());

    // 将外部 RGBA8 图像回读到主机内存校验中心区域红/蓝 1px 条纹分离度。
    let rgba = download_single_image_on_ctx(&ctx, &out_img, 4);
    let y = (h / 2) as usize;
    let x_red = (w / 2) as usize & !1;
    let x_blue = x_red + 1;
    let r_px = &rgba[(y * w as usize + x_red) * 4..][..4];
    let b_px = &rgba[(y * w as usize + x_blue) * 4..][..4];
    assert!(
        r_px[0] > 200 && r_px[2] < 60,
        "4:4:4 red stripe corrupted: rgba={r_px:?}"
    );
    assert!(
        b_px[2] > 200 && b_px[0] < 60,
        "4:4:4 blue stripe corrupted: rgba={b_px:?}"
    );
}

/// Vulkan 4:4:4 TDC 渐进细化与 CPU/GPU 互解测试。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_tdc_444_cross_decode_and_progressive_refinement() {
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions, Precision, TdcConfig};

    let info = VideoInfo::new(320, 180, ChromaSubsampling::Chroma444);
    let frame = make_frame(info);
    let mut enc = match Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            tdc: TdcConfig::enabled(),
            ..Default::default()
        },
    ) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut gpu_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            ..Default::default()
        },
    )
    .unwrap();
    let mut cpu_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();

    let mut bs = Vec::new();
    let mut p0 = 0.0f32;
    let mut p_last = 0.0f32;
    for i in 0..6usize {
        let hdr = enc.encode_into(&frame, 18 * 1024, &mut bs).unwrap();
        assert_eq!(hdr.chroma, ChromaSubsampling::Chroma444);
        assert_eq!(hdr.tdc, i > 0);
        gpu_dec.push_packet(&bs).unwrap();
        let g = gpu_dec.take_frame(false).unwrap().unwrap().to_ycbcr_frame();
        cpu_dec.push_packet(&bs).unwrap();
        let c = cpu_dec.take_frame(false).unwrap().unwrap().to_ycbcr_frame();
        let pg = psnr(&frame, &g);
        let pc = psnr(&frame, &c);
        let max_diff = (0..3)
            .flat_map(|comp| {
                g.planes[comp]
                    .data
                    .iter()
                    .zip(&c.planes[comp].data)
                    .map(|(&a, &b)| a.abs_diff(b))
            })
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 1 && (pg - pc).abs() < 0.5,
            "4:4:4 TDC frame {i} GPU/CPU cross-decode diverged: GPU={pg:.2} vs CPU={pc:.2}, max_diff={max_diff}"
        );
        if i == 0 {
            p0 = pg;
        }
        p_last = pg;
    }
    assert!(
        p_last > p0 + 3.0,
        "4:4:4 TDC did not refine: f0={p0:.2} dB, f5={p_last:.2} dB"
    );
}

/// 验证 `Precision::Mixed` 消除共享内存 FP16 隐式截断后的低频精度与平移稳定性：
/// 1. 各级 DWT 系数（特别是 level 2..4 `R32_SFLOAT` 低频层）相对 CPU `f32` 的最大误差；
/// 2. 暗部/亮部平缓渐变图在 0..=3 像素平移下的编解码误差与逐像素最大偏差。
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_mixed_precision_low_freq_and_shift_stability() {
    use uulan_pyrowave::dwt::{forward_component, Band};
    use uulan_pyrowave::geometry::Geometry;
    use uulan_pyrowave::gpu::GpuEncoder;
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions, Precision};

    let info = VideoInfo::new(640, 360, ChromaSubsampling::Chroma420);
    let geometry = Geometry::new(info).unwrap();

    // 构造大面积暗部 + 亮部平滑渐变图（模拟天空/暗部 UI 背景，覆盖 ±0.5 边界附近），支持 0..=3 像素平移。
    let make_gradient = |shift_x: usize, shift_y: usize| -> YcbcrFrame {
        let w = info.width as usize;
        let h = info.height as usize;
        let mut y = Plane::new(w, h);
        for row in 0..h {
            for col in 0..w {
                let gx = (col + shift_x) as f32 / (w + 4) as f32;
                let gy = (row + shift_y) as f32 / (h + 4) as f32;
                // 上半幅暗部渐变 [8, 48]，下半幅亮部天空渐变 [200, 248]，平滑过渡。
                let v = if row + shift_y < h / 2 {
                    8.0 + 40.0 * (0.65 * gx + 0.35 * gy * 2.0)
                } else {
                    200.0 + 48.0 * (0.65 * gx + 0.35 * ((gy - 0.5) * 2.0))
                };
                y.data[row * w + col] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
        let (cw, ch) = info.chroma_dimensions();
        let cb = Plane::with_data(cw as usize, ch as usize, vec![128u8; (cw * ch) as usize]).unwrap();
        let cr = Plane::with_data(cw as usize, ch as usize, vec![128u8; (cw * ch) as usize]).unwrap();
        YcbcrFrame::new(info, [y, cb, cr]).unwrap()
    };

    let mut gpu_ws = match GpuEncoder::with_precision(&geometry, Precision::Mixed) {
        Ok(enc) => enc,
        Err(_) => return,
    };

    let frame0 = make_gradient(0, 0);
    let target_bytes = 512usize << 10;
    let target_words = ((target_bytes & !3).saturating_sub(8) / 4) as u32;
    gpu_ws.encode(&frame0, target_words, 0).unwrap();
    let gpu_pyr = gpu_ws.debug_read_pyramid(0).unwrap();

    // CPU f32 参考金字塔
    let comp = geometry.component(0);
    let mut padded = vec![0.0f32; comp.aligned_width * comp.aligned_height];
    for row in 0..comp.aligned_height {
        let sy = row.min(frame0.planes[0].height - 1);
        for col in 0..comp.aligned_width {
            let sx = col.min(frame0.planes[0].width - 1);
            padded[row * comp.aligned_width + col] =
                frame0.planes[0].data[sy * frame0.planes[0].width + sx] as f32 / 255.0 - 0.5;
        }
    }
    let cpu_wave = forward_component(
        &Band::from_data(comp.aligned_width, comp.aligned_height, padded).unwrap(),
        comp,
    )
    .unwrap();

    let mut level_max_err = [0.0f32; 5];
    let mut offset = 0usize;
    for level in comp.first_level..5 {
        let w = comp.aligned_width >> (level - comp.first_level);
        let h = comp.aligned_height >> (level - comp.first_level);
        let area = (w / 2) * (h / 2);
        let cpu_lvl = cpu_wave.levels[level].as_ref().unwrap();
        let mut bands: Vec<(&Band, usize)> = vec![(&cpu_lvl.hl, 1), (&cpu_lvl.lh, 2), (&cpu_lvl.hh, 3)];
        if let Some(ll) = &cpu_lvl.ll {
            bands.push((ll, 0));
        }
        for (cpu_b, b_idx) in bands {
            for r in 0..cpu_b.height {
                for c in 0..cpu_b.width {
                    let expected = cpu_b.data[r * cpu_b.width + c];
                    let actual = gpu_pyr[offset + b_idx * area + r * cpu_b.width + c];
                    level_max_err[level] = level_max_err[level].max((expected - actual).abs());
                }
            }
        }
        offset += w * h;
    }
    eprintln!(
        "[mixed DWT max err vs CPU f32] L0={:.3e} L1={:.3e} L2={:.3e} L3={:.3e} L4={:.3e}",
        level_max_err[0], level_max_err[1], level_max_err[2], level_max_err[3], level_max_err[4]
    );

    // 0..=3 像素平移：比较 GPU Mixed、GPU Fp32 与 CPU FP32 在平滑区域内：
    // 1) 相对原图的 MAE / RMSE；
    // 2) 同一物理像素在 0..=3 像素平移间的最大亮度波动（直接量化 WHP 238 平移混叠微闪）。
    let measure_shift = |accel: Acceleration, prec: Precision| -> (u8, f64, f64, usize, usize) {
        let mut enc = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: accel,
                precision: prec,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: accel,
                precision: prec,
                ..Default::default()
            },
        )
        .unwrap();

        let w = info.width as usize;
        let h = info.height as usize;
        let mut outs = Vec::with_capacity(4);
        let mut origs = Vec::with_capacity(4);
        for shift in 0..4usize {
            let f = make_gradient(shift, shift);
            let bs = enc.encode(&f, target_bytes).unwrap().to_bitstream();
            dec.reset();
            dec.push_packet(&bs).unwrap();
            let out = dec.take_frame(false).unwrap().unwrap();
            outs.push(out);
            origs.push(f);
        }

        let mut max_orig_err = 0u8;
        let mut sum_abs_err = 0u64;
        let mut smooth_n = 0usize;
        for s in 0..4 {
            for row in 16..h - 16 {
                if row >= h / 2 - 20 && row < h / 2 + 20 {
                    continue;
                }
                for col in 16..w - 16 {
                    let e = outs[s].planes[0].data[row * w + col]
                        .abs_diff(origs[s].planes[0].data[row * w + col]);
                    max_orig_err = max_orig_err.max(e);
                    sum_abs_err += e as u64;
                    smooth_n += 1;
                }
            }
        }

        // 跟踪同一物理像素 (col_phys, row_phys) 在 4 个平移相位下的重构值变化：
        // 在 shift=s 帧中，物理点 (px, py) 位于 (px - s, py - s)。
        let mut flicker_pixels = 0usize;
        let mut tracked_pixels = 0usize;
        let mut max_flicker = 0u8;
        for py in 20..h - 20 {
            if py >= h / 2 - 20 && py < h / 2 + 24 {
                continue;
            }
            for px in 20..w - 20 {
                let mut vmin = 255u8;
                let mut vmax = 0u8;
                for s in 0..4 {
                    let v = outs[s].planes[0].data[(py - s) * w + (px - s)];
                    vmin = vmin.min(v);
                    vmax = vmax.max(v);
                }
                let span = vmax - vmin;
                max_flicker = max_flicker.max(span);
                if span > 0 {
                    flicker_pixels += 1;
                }
                tracked_pixels += 1;
            }
        }
        let mae = sum_abs_err as f64 / smooth_n as f64;
        (
            max_orig_err,
            mae,
            100.0 * flicker_pixels as f64 / tracked_pixels as f64,
            flicker_pixels,
            max_flicker as usize,
        )
    };

    let (m_max, m_mae, m_flk_pct, m_flk_n, m_flk_max) =
        measure_shift(Acceleration::Vulkan, Precision::Mixed);
    let (f_max, f_mae, f_flk_pct, f_flk_n, f_flk_max) =
        measure_shift(Acceleration::Vulkan, Precision::Fp32);
    let (c_max, c_mae, c_flk_pct, c_flk_n, c_flk_max) =
        measure_shift(Acceleration::Cpu, Precision::Fp32);

    // 拆分排查：GPU Mixed 编 → CPU 解 vs CPU 编 → GPU Mixed 解，并打印暗部/亮部有符号误差均值。
    let mut g_enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            ..Default::default()
        },
    )
    .unwrap();
    let mut g_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            ..Default::default()
        },
    )
    .unwrap();
    let mut c_enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut c_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let f0 = make_gradient(0, 0);
    let g_bs = g_enc.encode(&f0, target_bytes).unwrap().to_bitstream();
    let c_bs = c_enc.encode(&f0, target_bytes).unwrap().to_bitstream();
    c_dec.push_packet(&g_bs).unwrap();
    let g_enc_c_dec = c_dec.take_frame(false).unwrap().unwrap();
    g_dec.push_packet(&c_bs).unwrap();
    let c_enc_g_dec = g_dec.take_frame(false).unwrap().unwrap();
    g_dec.reset();
    g_dec.push_packet(&g_bs).unwrap();
    let g_enc_g_dec = g_dec.take_frame(false).unwrap().unwrap();

    let stat = |label: &str, out: &[u8]| {
        let w = info.width as usize;
        let h = info.height as usize;
        let mut dark_sum = 0i64;
        let mut dark_abs = 0u64;
        let mut dark_n = 0usize;
        let mut bright_sum = 0i64;
        let mut bright_abs = 0u64;
        let mut bright_n = 0usize;
        for row in 16..h - 16 {
            for col in 16..w - 16 {
                let d = out[row * w + col] as i64 - f0.planes[0].data[row * w + col] as i64;
                if row < h / 2 - 20 {
                    dark_sum += d;
                    dark_abs += d.unsigned_abs();
                    dark_n += 1;
                } else if row >= h / 2 + 20 {
                    bright_sum += d;
                    bright_abs += d.unsigned_abs();
                    bright_n += 1;
                }
            }
        }
        eprintln!(
            "  [{label}] dark: mean={:+.4} MAE={:.4} | bright: mean={:+.4} MAE={:.4}",
            dark_sum as f64 / dark_n as f64,
            dark_abs as f64 / dark_n as f64,
            bright_sum as f64 / bright_n as f64,
            bright_abs as f64 / bright_n as f64,
        );
    };
    eprintln!("[split enc/dec diagnostics on frame0]");
    stat("GPU_Mixed_enc -> CPU_dec      ", &g_enc_c_dec.planes[0].data);
    stat("CPU_enc       -> GPU_Mixed_dec", &c_enc_g_dec.planes[0].data);
    stat("GPU_Mixed_enc -> GPU_Mixed_dec", &g_enc_g_dec.planes[0].data);
    eprintln!(
        "[smooth gradient 0..3px shift]\n  Mixed: max_err={m_max} LSB, MAE={m_mae:.4}, flicker_px={m_flk_n} ({m_flk_pct:.2}%), max_flicker={m_flk_max} LSB\n  Fp32 : max_err={f_max} LSB, MAE={f_mae:.4}, flicker_px={f_flk_n} ({f_flk_pct:.2}%), max_flicker={f_flk_max} LSB\n  CPU  : max_err={c_max} LSB, MAE={c_mae:.4}, flicker_px={c_flk_n} ({c_flk_pct:.2}%), max_flicker={c_flk_max} LSB"
    );

    // 4) 核心回归断言：
    //    - L0 误差控制在半个 FP16 ULP 附近（修复前为 2.63e-4）；
    //    - L4 低频 R32_SFLOAT 系数彻底摆脱多级 FP16 截断累积（修复前为 6.21e-4）；
    //    - 暗部/亮部平滑渐变无 RTZ 系统性对比度偏置（|mean| < 0.005）；
    //    - 0..3px 平移下 MAE < 0.015 且逐像素误差与闪烁均 <= 1 LSB。
    let mut dark_sum = 0i64;
    let mut dark_n = 0usize;
    let mut bright_sum = 0i64;
    let mut bright_n = 0usize;
    {
        let w = info.width as usize;
        let h = info.height as usize;
        for row in 16..h - 16 {
            for col in 16..w - 16 {
                let d = g_enc_g_dec.planes[0].data[row * w + col] as i64
                    - f0.planes[0].data[row * w + col] as i64;
                if row < h / 2 - 20 {
                    dark_sum += d;
                    dark_n += 1;
                } else if row >= h / 2 + 20 {
                    bright_sum += d;
                    bright_n += 1;
                }
            }
        }
    }
    let dark_mean = dark_sum as f64 / dark_n as f64;
    let bright_mean = bright_sum as f64 / bright_n as f64;
    assert!(
        level_max_err[0] < 2.0e-4,
        "Mixed L0 DWT error regressed: {:.3e}",
        level_max_err[0]
    );
    assert!(
        level_max_err[4] < 2.0e-4,
        "Mixed L4 low-freq DWT error regressed: {:.3e}",
        level_max_err[4]
    );
    assert!(
        dark_mean.abs() < 0.005 && bright_mean.abs() < 0.005,
        "Mixed R16_SFLOAT output bias detected: dark_mean={dark_mean:+.4}, bright_mean={bright_mean:+.4}"
    );
    assert!(
        m_mae < 0.015 && m_max <= 1 && m_flk_max <= 1,
        "Mixed shift stability regressed: MAE={m_mae:.4}, max_err={m_max}, max_flicker={m_flk_max}"
    );
}

#[test]
fn adaptive_quant_profile_dynamic_switching_cpu_and_gpu() {
    use uulan_pyrowave::bitstream::BlockHeader;
    use uulan_pyrowave::quant::scale::decode_quant;
    use uulan_pyrowave::{Acceleration, DecoderOptions, EncoderOptions, Precision};

    for chroma in [ChromaSubsampling::Chroma420, ChromaSubsampling::Chroma444] {
        let info = VideoInfo::new(256, 256, chroma);
        let frame = make_frame(info);
        // 256x256 = 65536 px -> 1.0 bpp = 8192 B
        let budgets = [
            (4096usize, false),       // 0.5 bpp: 基准 base_bits = 8 (max quant_code <= 144)
            (10240usize, false),      // 1.25 bpp: 色度平权但 base_bits = 8
            (256 * 1024usize, true),  // 宽松带宽 (q=0): 解锁 base_bits = 10 (LL4 quant_code = 160 -> 1/65536)
            (4096usize, false),       // 回落 0.5 bpp: 验证 GPU 共享表与命令缓冲正确切回基准档
        ];

        for accel in [Acceleration::Cpu, Acceleration::Auto] {
            let mut enc = Encoder::with_options(
                info,
                EncoderOptions {
                    acceleration: accel,
                    precision: Precision::Fp32,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut cpu_dec = Decoder::with_options(
                info,
                DecoderOptions {
                    acceleration: Acceleration::Cpu,
                    ..Default::default()
                },
            )
            .unwrap();

            for &(budget, expect_boosted) in &budgets {
                let encoded = enc.encode(&frame, budget).unwrap();
                assert!(encoded.is_within_budget(), "{chroma:?} {accel:?} {budget}");

                let max_qcode = encoded
                    .blocks
                    .iter()
                    .map(|b| BlockHeader::from_bytes(&b.bytes).unwrap().quant_code)
                    .max()
                    .unwrap_or(0);
                if expect_boosted {
                    assert!(
                        max_qcode > 144,
                        "expected boosted quant_code > 144 at high bpp ({chroma:?} {accel:?}), got {max_qcode} (step={})",
                        decode_quant(max_qcode)
                    );
                    assert_eq!(max_qcode, 160, "expected LL4 1/65536 quant_code 160");
                } else {
                    assert!(
                        max_qcode <= 144,
                        "expected baseline quant_code <= 144 at budget {budget} ({chroma:?} {accel:?}), got {max_qcode}"
                    );
                }

                let bs = encoded.to_bitstream();
                cpu_dec.push_packet(&bs).unwrap();
                let decoded = cpu_dec.take_frame(false).unwrap().unwrap().to_ycbcr_frame();
                let q = psnr(&frame, &decoded);
                if expect_boosted {
                    assert!(
                        q > 42.0,
                        "high-bpp quality too low ({chroma:?} {accel:?}): {q:.2} dB"
                    );
                } else {
                    assert!(
                        q > 20.0,
                        "decoded quality too low ({chroma:?} {accel:?} {budget}): {q:.2} dB"
                    );
                }
            }
        }
    }
}

/// 严格验收分层跨帧 RDO 时域滞回（L1–L4 `+2/-1@8%` + L0 `+1/-1@3%`）：
/// 1) 构造 512x320 静/动混合桌面场景（左/上部 75% 静态渐变+文字锐边+细纹，右下角动态滚动噪声），
///    连续编码 12 帧（受限码率下每帧右下角运动波动引发全局 RDO 预算压力微抖）；
/// 2) 校验 CPU 与 Vulkan GPU (`Precision::Fp32`) 在全部 12 帧产出的码流**逐字节 100% 一致**；
/// 3) 对比无滞回基线（每帧 `reset_sequence()` 清除时域状态），量化验收：
///    - 静态区 L1–L4 块 `quant_code` 帧间跳变次数显著下降；
///    - 静态区重建像素的帧间闪烁（Temporal MAE / RMS）显著下降，且整体 PSNR 无回退；
///    - 全部帧严格遵守硬字节预算。
#[test]
fn a3_multiframe_temporal_hysteresis_parity_and_flicker_reduction() {
    use uulan_pyrowave::bitstream::BlockHeader;
    use uulan_pyrowave::{Acceleration, EncoderOptions, Geometry, Precision};

    let info = VideoInfo::new(512, 320, ChromaSubsampling::Chroma420);
    let geometry = Geometry::new(info).unwrap();
    let w = info.width as usize;
    let h = info.height as usize;
    let cw = w / 2;
    let ch = h / 2;

    // 构造 12 帧静/动混合序列：静态背景含平滑灰阶、锐利横竖 UI 边与细腻纹理；
    // 右下角 (x >= 288, y >= 176) 随帧序号变化复杂度（在高/低熵纹理间切换），制造真实 RDO 压力抖动。
    let frames: Vec<YcbcrFrame> = (0..12usize)
        .map(|t| {
            let mut y_plane = Plane::new(w, h);
            let mut cb_plane = Plane::new(cw, ch);
            let mut cr_plane = Plane::new(cw, ch);
            let dense_phase = (t % 2) == 1;
            for y in 0..h {
                for x in 0..w {
                    let v = if x >= 288 && y >= 176 {
                        if dense_phase {
                            let h0 = ((x as u32)
                                .wrapping_mul(73856093)
                                ^ (y as u32).wrapping_mul(19349663)
                                ^ (t as u32).wrapping_mul(83492791))
                                >> 16;
                            (32 + (h0 % 192)) as u8
                        } else {
                            (110 + ((x + y + t * 5) % 24)) as u8
                        }
                    } else {
                        // 静态区域：平滑斜坡 + 细网格 + 高对比 UI 框线
                        let grad = ((x * 160 / w) + (y * 60 / h)) as i32;
                        let ui_edge = if (x == 64 || x == 192 || y == 80 || y == 160)
                            && x >= 32
                            && x <= 256
                            && y >= 32
                            && y <= 240
                        {
                            90
                        } else {
                            0
                        };
                        let micro_tex = if x < 256 && y >= 192 {
                            (((x * 3 + y * 5) & 7) as i32 - 3) * 6
                        } else {
                            0
                        };
                        (24 + grad + ui_edge + micro_tex).clamp(16, 235) as u8
                    };
                    y_plane.data[y * w + x] = v;
                }
            }
            for y in 0..ch {
                for x in 0..cw {
                    cb_plane.data[y * cw + x] = (96 + ((x * 64) / cw)) as u8;
                    cr_plane.data[y * cw + x] = (112 + ((y * 56) / ch)) as u8;
                }
            }
            YcbcrFrame::new(info, [y_plane, cb_plane, cr_plane]).unwrap()
        })
        .collect();

    // 约 0.55 bpp 紧预算，确保 RDO 积极切到 L1–L4 临界桶附近。
    let budget = 11_200usize;
    let level1_end = geometry.level1_end as usize;

    let mut cpu_hyst = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            precision: Precision::Fp32,
            ..Default::default()
        },
    )
    .unwrap();
    let mut cpu_stateless = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            precision: Precision::Fp32,
            ..Default::default()
        },
    )
    .unwrap();

    #[cfg(feature = "vulkan")]
    let mut gpu_hyst = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Fp32,
            ..Default::default()
        },
    )
    .ok();

    let extract_l14_qcodes = |stream: &[u8]| -> Vec<u8> {
        let mut qcodes = vec![0u8; level1_end];
        let mut pos = uulan_pyrowave::bitstream::SEQUENCE_HEADER_SIZE;
        while pos + uulan_pyrowave::bitstream::BLOCK_HEADER_SIZE <= stream.len() {
            let hdr = BlockHeader::from_bytes(&stream[pos..]).unwrap();
            let bi = hdr.block_index as usize;
            if bi < level1_end {
                qcodes[bi] = hdr.quant_code;
            }
            pos += hdr.payload_words as usize * 4;
        }
        qcodes
    };

    let mut hyst_prev_q: Option<Vec<u8>> = None;
    let mut base_prev_q: Option<Vec<u8>> = None;
    let mut hyst_prev_y: Option<Vec<u8>> = None;
    let mut base_prev_y: Option<Vec<u8>> = None;

    let mut hyst_q_flips = 0usize;
    let mut base_q_flips = 0usize;
    let mut hyst_static_abs_diff = 0u64;
    let mut base_static_abs_diff = 0u64;
    let mut static_px_total = 0u64;
    let mut hyst_psnr_sum = 0.0f64;
    let mut base_psnr_sum = 0.0f64;

    for (t, frame) in frames.iter().enumerate() {
        let enc_h = cpu_hyst.encode(frame, budget).unwrap();
        assert!(enc_h.is_within_budget(), "hyst frame {t} exceeded budget");
        let stream_h = enc_h.to_bitstream();

        #[cfg(feature = "vulkan")]
        if let Some(gpu) = gpu_hyst.as_mut() {
            let enc_g = gpu.encode(frame, budget).unwrap();
            let stream_g = enc_g.to_bitstream();
            assert_eq!(
                stream_h, stream_g,
                "frame {t}: GPU multi-frame temporal hysteresis bitstream differs from CPU"
            );
        }

        // 无滞回基线：每帧前重置时域状态（模拟无跨帧记忆的纯无状态 RDO）
        cpu_stateless.reset_sequence();
        let enc_b = cpu_stateless.encode(frame, budget).unwrap();
        assert!(enc_b.is_within_budget(), "base frame {t} exceeded budget");
        let stream_b = enc_b.to_bitstream();

        let q_h = extract_l14_qcodes(&stream_h);
        let q_b = extract_l14_qcodes(&stream_b);
        if let Some(prev) = &hyst_prev_q {
            hyst_q_flips += q_h.iter().zip(prev).filter(|(a, b)| a != b).count();
        }
        if let Some(prev) = &base_prev_q {
            base_q_flips += q_b.iter().zip(prev).filter(|(a, b)| a != b).count();
        }
        hyst_prev_q = Some(q_h);
        base_prev_q = Some(q_b);

        let dec_h = decode_bitstream(info, &stream_h, false)
            .unwrap()
            .pop()
            .unwrap()
            .to_ycbcr_frame();
        let dec_b = decode_bitstream(info, &stream_b, false)
            .unwrap()
            .pop()
            .unwrap()
            .to_ycbcr_frame();
        hyst_psnr_sum += psnr(frame, &dec_h) as f64;
        base_psnr_sum += psnr(frame, &dec_b) as f64;

        // 统计静态区域 (x < 256, y < 160) 的逐像素帧间闪烁（排除边界滤波器支持区）
        if let (Some(py_h), Some(py_b)) = (&hyst_prev_y, &base_prev_y) {
            for y in 0..160usize {
                for x in 0..256usize {
                    let idx = y * w + x;
                    hyst_static_abs_diff +=
                        (dec_h.planes[0].data[idx] as i32 - py_h[idx] as i32).unsigned_abs() as u64;
                    base_static_abs_diff +=
                        (dec_b.planes[0].data[idx] as i32 - py_b[idx] as i32).unsigned_abs() as u64;
                    static_px_total += 1;
                }
            }
        }
        hyst_prev_y = Some(dec_h.planes[0].data.clone());
        base_prev_y = Some(dec_b.planes[0].data.clone());
    }

    let hyst_mae = hyst_static_abs_diff as f64 / static_px_total as f64;
    let base_mae = base_static_abs_diff as f64 / static_px_total as f64;
    let hyst_psnr = hyst_psnr_sum / frames.len() as f64;
    let base_psnr = base_psnr_sum / frames.len() as f64;
    println!(
        "[A3-Lite pyrowave 12f] L1-L4 q flips: base={base_q_flips} -> hyst={hyst_q_flips} (-{:.1}%) | static temporal MAE: base={base_mae:.4} -> hyst={hyst_mae:.4} | avg PSNR: base={base_psnr:.2} dB vs hyst={hyst_psnr:.2} dB",
        100.0 * (1.0 - hyst_q_flips as f64 / base_q_flips.max(1) as f64),
    );

    assert!(
        base_q_flips > 20,
        "test scenario should induce significant baseline L1-L4 q flips (got {base_q_flips})"
    );
    assert!(
        hyst_q_flips < base_q_flips,
        "expected A3-Lite temporal hysteresis to reduce L1-L4 q flips: base={base_q_flips}, hyst={hyst_q_flips}"
    );
    assert!(
        hyst_mae <= base_mae,
        "expected static temporal flicker MAE not to regress: base={base_mae:.4}, hyst={hyst_mae:.4}"
    );
    assert!(
        hyst_psnr >= base_psnr - 0.35,
        "unexpected PSNR regression: base={base_psnr:.2} dB, hyst={hyst_psnr:.2} dB"
    );
}
