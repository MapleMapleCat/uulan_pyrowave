//! HT-PyroPaCo v2 端到端集成测试（完整覆盖 CPU / Vulkan GPU、交叉编解码、NV12、异步双上下文、TDC 与容错）。

use uulan_pyropaco::{
    decode_bitstream, encode_frame, registry_with_pyropaco, Acceleration, ChromaSubsampling,
    Decoder, DecoderOptions, Encoder, EncoderOptions, Plane, Precision, TdcConfig, VideoInfo,
    YcbcrFrame,
};

fn hash_f32(x: usize, y: usize, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1)
        ^ (y as u32).wrapping_mul(0x85EB_CA77)
        ^ seed.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h as f32 / u32::MAX as f32 - 0.5
}

fn make_frame(info: VideoInfo, shift: usize) -> YcbcrFrame {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    let w = info.width as usize;
    let h = info.height as usize;
    let mut y = Plane::new(w, h);
    for yy in 0..h {
        for xx in 0..w {
            let sx = xx + shift;
            let checker = if ((sx / 7) + (yy / 5)) % 2 == 0 {
                0.18
            } else {
                -0.12
            };
            let v = 0.5
                + 0.20 * (sx as f32 * 0.043).sin()
                + 0.16 * (yy as f32 * 0.037).cos()
                + checker
                + if sx % 31 < 2 { 0.15 } else { 0.0 };
            y.data[yy * w + xx] = to_u8(v);
        }
    }
    let (cw, ch) = info.chroma_dimensions();
    let (cw, ch) = (cw as usize, ch as usize);
    let mut cb = Plane::new(cw, ch);
    let mut cr = Plane::new(cw, ch);
    for yy in 0..ch {
        for xx in 0..cw {
            let sx = xx + shift / 2;
            cb.data[yy * cw + xx] =
                to_u8(0.5 + 0.18 * (sx as f32 * 0.031 + yy as f32 * 0.017).sin());
            cr.data[yy * cw + xx] =
                to_u8(0.5 + 0.18 * (sx as f32 * 0.023 - yy as f32 * 0.029).cos());
        }
    }
    YcbcrFrame::new(info, [y, cb, cr]).unwrap()
}

fn make_ui_frame(info: VideoInfo, shift_y: usize) -> YcbcrFrame {
    let w = info.width as usize;
    let h = info.height as usize;
    let mut y = Plane::new(w, h);
    for yy in 0..h {
        for xx in 0..w {
            let mut l = 240u8;
            if yy < 28 {
                l = 42;
            } else if xx < 120 {
                l = 32;
            } else {
                let ry = (yy - 28 + shift_y) % 20;
                let row = (yy - 28 + shift_y) / 20;
                if ry >= 4 && ry < 14 && xx >= 140 && xx < w - 40 {
                    let ch = (xx - 140) / 8;
                    let lx = (xx - 140) % 8;
                    if lx < 5
                        && hash_f32(ch, row, 7) > -0.15
                        && hash_f32(xx, yy + shift_y, 13) > 0.05
                    {
                        l = 28;
                    }
                }
            }
            y.data[yy * w + xx] = l;
        }
    }
    let (cw, ch) = info.chroma_dimensions();
    let cb = Plane::with_data(cw as usize, ch as usize, vec![128; (cw * ch) as usize]).unwrap();
    let cr = Plane::with_data(cw as usize, ch as usize, vec![128; (cw * ch) as usize]).unwrap();
    YcbcrFrame::new(info, [y, cb, cr]).unwrap()
}

fn make_noisy_frame(info: VideoInfo) -> YcbcrFrame {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    let w = info.width as usize;
    let h = info.height as usize;
    let mut y = Plane::new(w, h);
    for yy in 0..h {
        for xx in 0..w {
            y.data[yy * w + xx] = to_u8(0.5 + 0.45 * hash_f32(xx, yy, 99));
        }
    }
    let (cw, ch) = info.chroma_dimensions();
    let mut cb = Plane::new(cw as usize, ch as usize);
    let mut cr = Plane::new(cw as usize, ch as usize);
    for yy in 0..ch as usize {
        for xx in 0..cw as usize {
            cb.data[yy * cw as usize + xx] = to_u8(0.5 + 0.45 * hash_f32(xx, yy, 101));
            cr.data[yy * cw as usize + xx] = to_u8(0.5 + 0.45 * hash_f32(xx, yy, 103));
        }
    }
    YcbcrFrame::new(info, [y, cb, cr]).unwrap()
}

fn psnr(a: &YcbcrFrame, b: &YcbcrFrame) -> f64 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (pa, pb) in a.planes.iter().zip(&b.planes) {
        for (&x, &y) in pa.data.iter().zip(&pb.data) {
            let e = x as f64 - y as f64;
            sum += e * e;
            count += 1;
        }
    }
    let mse = sum / count as f64;
    if mse <= 1e-12 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

#[test]
fn high_quality_420_and_444_roundtrip_cpu_and_auto() {
    for accel in [Acceleration::Cpu, Acceleration::Auto] {
        for chroma in [ChromaSubsampling::Chroma420, ChromaSubsampling::Chroma444] {
            let info = VideoInfo::new(320, 240, chroma);
            let frame = make_frame(info, 0);
            let mut enc = Encoder::with_options(
                info,
                EncoderOptions {
                    acceleration: accel,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut dec = Decoder::with_options(
                info,
                DecoderOptions {
                    acceleration: accel,
                    ..Default::default()
                },
            )
            .unwrap();
            let encoded = enc.encode(&frame, 4 << 20).unwrap();
            dec.push_packet(&encoded.to_bitstream()).unwrap();
            let decoded = dec.take_frame(false).unwrap().unwrap();
            let q = psnr(&frame, &decoded.to_ycbcr_frame());
            assert!(
                q > 40.0,
                "PSNR too low for {accel:?}/{chroma:?}: {q:.2} dB"
            );
        }
    }
}

#[test]
fn cpu_and_gpu_cross_decode_interoperable() {
    for chroma in [ChromaSubsampling::Chroma420, ChromaSubsampling::Chroma444] {
        let info = VideoInfo::new(512, 384, chroma);
        let frame = make_ui_frame(info, 0);

        let mut cpu_enc = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Cpu,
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
        let mut gpu_enc = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Auto,
                precision: Precision::Fp32,
                ..Default::default()
            },
        )
        .unwrap();
        let mut gpu_dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Auto,
                precision: Precision::Fp32,
                ..Default::default()
            },
        )
        .unwrap();

        // 1) CPU 编码 -> GPU 解码
        let e_cpu = cpu_enc.encode(&frame, 256 * 1024).unwrap();
        let bs_cpu = e_cpu.to_bitstream();
        cpu_dec.push_packet(&bs_cpu).unwrap();
        let d_cc = cpu_dec.take_frame(false).unwrap().unwrap();
        gpu_dec.push_packet(&bs_cpu).unwrap();
        let d_cg = gpu_dec.take_frame(false).unwrap().unwrap();
        let q_cg = psnr(&d_cc.to_ycbcr_frame(), &d_cg.to_ycbcr_frame());
        assert!(
            q_cg > 50.0,
            "CPU->GPU decode mismatch ({chroma:?}, backend={}): {q_cg:.2} dB",
            gpu_dec.backend_name()
        );

        // 2) GPU 编码 -> CPU 解码
        let e_gpu = gpu_enc.encode(&frame, 256 * 1024).unwrap();
        let bs_gpu = e_gpu.to_bitstream();
        cpu_dec.push_packet(&bs_gpu).unwrap();
        let d_gc = cpu_dec.take_frame(false).unwrap().unwrap();
        gpu_dec.push_packet(&bs_gpu).unwrap();
        let d_gg = gpu_dec.take_frame(false).unwrap().unwrap();
        let q_gc = psnr(&frame, &d_gc.to_ycbcr_frame());
        let q_gg = psnr(&d_gc.to_ycbcr_frame(), &d_gg.to_ycbcr_frame());
        assert!(
            q_gc > 40.0,
            "GPU->CPU decode PSNR too low ({chroma:?}, backend={}): {q_gc:.2} dB",
            gpu_enc.backend_name()
        );
        assert!(
            q_gg > 50.0,
            "GPU->CPU vs GPU->GPU decode mismatch ({chroma:?}): {q_gg:.2} dB"
        );
    }
}

#[test]
fn odd_and_minimum_dimensions_roundtrip() {
    for (w, h, chroma) in [
        (128, 128, ChromaSubsampling::Chroma420),
        (318, 242, ChromaSubsampling::Chroma444),
        (333, 241, ChromaSubsampling::Chroma444),
    ] {
        let info = VideoInfo::new(w, h, chroma);
        let frame = make_frame(info, 3);
        let encoded = encode_frame(info, &frame, 2 << 20).unwrap();
        let decoded = decode_bitstream(info, &encoded.to_bitstream(), false).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].planes[0].width, w as usize);
        assert_eq!(decoded[0].planes[0].height, h as usize);
        let q = psnr(&frame, &decoded[0].to_ycbcr_frame());
        assert!(q > 38.0, "PSNR too low for {w}x{h} {chroma:?}: {q:.2} dB");
    }
}

#[test]
fn encode_into_nv12_and_async_decode_apis() {
    let info = VideoInfo::new(320, 240, ChromaSubsampling::Chroma420);
    let frame = make_frame(info, 7);

    // 构造 NV12 平面
    let cw = frame.planes[1].width;
    let ch = frame.planes[1].height;
    let mut uv = vec![0u8; cw * ch * 2];
    for i in 0..(cw * ch) {
        uv[i * 2] = frame.planes[1].data[i];
        uv[i * 2 + 1] = frame.planes[2].data[i];
    }

    let mut enc = Encoder::new(info).unwrap();
    let mut dec = Decoder::new(info).unwrap();

    let mut bs = Vec::new();
    let hdr = enc
        .encode_nv12_into(&frame.planes[0].data, 320, &uv, cw * 2, 128 * 1024, &mut bs)
        .unwrap();
    assert_eq!(hdr.sequence, 0);
    assert!(!bs.is_empty());

    // 异步双上下文解码 + complete_frame_into
    dec.push_packet(&bs).unwrap();
    let seq = dec.take_frame_async(false, 0).unwrap().unwrap();
    assert_eq!(seq, 0);
    let mut y = vec![0u8; 320 * 240];
    let mut cb = vec![0u8; cw * ch];
    let mut cr = vec![0u8; cw * ch];
    dec.complete_frame_into(0, [&mut y, &mut cb, &mut cr])
        .unwrap();
    let rec = YcbcrFrame::new(
        info,
        [
            Plane::with_data(320, 240, y).unwrap(),
            Plane::with_data(cw, ch, cb).unwrap(),
            Plane::with_data(cw, ch, cr).unwrap(),
        ],
    )
    .unwrap();
    assert!(psnr(&frame, &rec) > 38.0);

    // take_frame_with 零中转回调
    let hdr2 = enc.encode_into(&frame, 128 * 1024, &mut bs).unwrap();
    assert_eq!(hdr2.sequence, 1);
    dec.push_packet(&bs).unwrap();
    let mut got_len = 0usize;
    let seq2 = dec
        .take_frame_with(false, |planes| -> uulan_pyropaco::Result<()> {
            got_len = planes[0].len();
            Ok(())
        })
        .unwrap()
        .unwrap();
    assert_eq!(seq2, 1);
    assert_eq!(got_len, 320 * 240);
}

#[test]
fn packetize_out_of_order_duplicates_and_sequence_wraparound() {
    let info = VideoInfo::new(320, 240, ChromaSubsampling::Chroma420);
    let mut enc = Encoder::new(info).unwrap();
    let mut dec = Decoder::new(info).unwrap();

    let mut prev_packets: Option<Vec<Vec<u8>>> = None;
    for t in 0..10usize {
        let frame = make_frame(info, t * 5);
        let encoded = enc.encode(&frame, 48 * 1024).unwrap();
        let packets = encoded.packetize(1200);
        assert!(packets.len() >= 2);

        for p in packets.iter().rev() {
            dec.push_packet(p).unwrap();
        }
        let dup_status = dec.push_packet(&packets[0]).unwrap();
        assert!(dup_status.duplicate_blocks > 0 || packets[0].len() == 8);
        if let Some(old) = &prev_packets {
            let stale = dec.push_packet(&old[0]).unwrap();
            assert!(stale.stale, "older sequence packet must be marked stale");
        }

        let out = dec
            .take_frame(false)
            .unwrap()
            .expect("complete frame should decode");
        assert_eq!(out.sequence, (t as u8) & 0x7);
        let q = psnr(&frame, &out.to_ycbcr_frame());
        assert!(q > 32.0, "frame {t} PSNR too low: {q:.2} dB");
        prev_packets = Some(packets);
    }
}

#[test]
fn partial_decode_tolerates_high_freq_loss_and_requires_critical_blocks() {
    let info = VideoInfo::new(384, 256, ChromaSubsampling::Chroma420);
    let frame = make_frame(info, 0);
    let encoded = encode_frame(info, &frame, 64 * 1024).unwrap();
    assert!(encoded.blocks.len() > 20);

    let mut dec = Decoder::new(info).unwrap();
    dec.push_packet(&encoded.sequence_header.to_bytes())
        .unwrap();
    for blk in &encoded.blocks[..encoded.blocks.len() - 1] {
        dec.push_packet(&blk.bytes).unwrap();
    }
    assert!(dec.take_frame(false).unwrap().is_none());
    let partial = dec.take_frame(true).unwrap().expect("partial should succeed");
    assert!(psnr(&frame, &partial.to_ycbcr_frame()) > 30.0);

    dec.reset();
    dec.push_packet(&encoded.sequence_header.to_bytes())
        .unwrap();
    for blk in &encoded.blocks[1..] {
        dec.push_packet(&blk.bytes).unwrap();
    }
    assert!(dec.take_frame(true).unwrap().is_none());
}

#[test]
fn tdc_multiframe_closed_loop_roundtrip_cpu_and_gpu() {
    for accel in [Acceleration::Cpu, Acceleration::Auto] {
        let info = VideoInfo::new(512, 384, ChromaSubsampling::Chroma444);
        let mut enc = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: accel,
                tdc: TdcConfig::enabled(),
                ..Default::default()
            },
        )
        .unwrap();
        let mut dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();

        let mut keyframe_bytes = 0usize;
        for t in 0..6usize {
            let frame = if t == 5 {
                YcbcrFrame::new(
                    info,
                    [
                        Plane::new(512, 384),
                        Plane::with_data(512, 384, vec![128; 512 * 384]).unwrap(),
                        Plane::with_data(512, 384, vec![128; 512 * 384]).unwrap(),
                    ],
                )
                .unwrap()
            } else {
                let shift = if t <= 2 { 0 } else { (t - 2) * 8 };
                make_ui_frame(info, shift)
            };

            let encoded = enc.encode(&frame, 256 * 1024).unwrap();
            if t == 0 {
                assert!(!encoded.sequence_header.tdc);
                keyframe_bytes = encoded.size_bytes();
            } else {
                assert!(encoded.sequence_header.tdc);
            }
            if t == 2 {
                assert!(
                    encoded.size_bytes() * 5 < keyframe_bytes,
                    "converged static TDC frame ({accel:?}) should be <20% of keyframe, got {}B vs {}B",
                    encoded.size_bytes(),
                    keyframe_bytes
                );
            }

            dec.push_packet(&encoded.to_bitstream()).unwrap();
            let decoded = dec.take_frame(false).unwrap().expect("tdc decode");
            let q = psnr(&frame, &decoded.to_ycbcr_frame());
            assert!(q > 40.0, "TDC ({accel:?}) frame {t} PSNR too low: {q:.2} dB");
        }
    }
}

#[test]
fn noisy_frame_triggers_block_level_v1_fallback() {
    let info = VideoInfo::new(512, 384, ChromaSubsampling::Chroma444);
    let frame = make_noisy_frame(info);
    let budget = 160 * 1024;
    let mut enc = Encoder::new(info).unwrap();
    let encoded = enc.encode(&frame, budget).unwrap();
    let stats = enc.last_stats();
    assert!(
        stats.v1_fallback_blocks > 0,
        "pure white noise should trigger v1 fallback on some blocks, stats={stats:?}"
    );
    let decoded = decode_bitstream(info, &encoded.to_bitstream(), false).unwrap();
    assert_eq!(decoded.len(), 1);
}

#[test]
fn strict_decoder_rejects_corrupted_flags() {
    let info = VideoInfo::new(256, 256, ChromaSubsampling::Chroma444);
    let frame = make_ui_frame(info, 0);
    let mut bs = encode_frame(info, &frame, 64 * 1024).unwrap().to_bitstream();
    assert!(bs.len() > 20);
    bs[16] |= 0xf0;

    for accel in [Acceleration::Cpu, Acceleration::Auto] {
        let mut strict_dec = Decoder::with_options(
            info,
            DecoderOptions {
                strict: true,
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();
        strict_dec.push_packet(&bs).unwrap();
        assert!(strict_dec.take_frame(false).is_err());

        let mut lenient_dec = Decoder::with_options(
            info,
            DecoderOptions {
                strict: false,
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();
        lenient_dec.push_packet(&bs).unwrap();
        assert!(lenient_dec.take_frame(false).unwrap().is_some());
    }
}

#[test]
fn codec_registry_pluggable_and_beats_v1_on_ui() {
    let info = VideoInfo::new(640, 480, ChromaSubsampling::Chroma444);
    let frame = make_ui_frame(info, 0);
    let registry = registry_with_pyropaco();

    let mut v1_reg = registry.create("pyrowave", &info).unwrap();
    let mut v2_reg = registry.create("pyropaco", &info).unwrap();

    let e1_reg = v1_reg.encoder.encode(&frame, 4 << 20).unwrap();
    let e2_reg = v2_reg.encoder.encode(&frame, 4 << 20).unwrap();

    v1_reg.decoder.push_packet(&e1_reg.to_bitstream()).unwrap();
    v2_reg.decoder.push_packet(&e2_reg.to_bitstream()).unwrap();
    let d1_reg = v1_reg.decoder.take_frame(false).unwrap().unwrap();
    let d2_reg = v2_reg.decoder.take_frame(false).unwrap().unwrap();
    let mse_y: f64 = d1_reg.planes[0]
        .data
        .iter()
        .zip(&d2_reg.planes[0].data)
        .map(|(&a, &b)| {
            let e = a as f64 - b as f64;
            e * e
        })
        .sum::<f64>()
        / d2_reg.planes[0].data.len() as f64;
    assert!(mse_y < 4.0, "registry v1 vs HT-v2 Y-MSE too high: {mse_y}");

    // 显式 CPU 对比：q=0 时与 PyroWave v1 逐像素完全一致，且在 UI 场景下明显更省码率！
    let mut v1_cpu_enc = uulan_pyrowave::Encoder::with_options(
        info,
        uulan_pyrowave::EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut v1_cpu_dec = uulan_pyrowave::Decoder::with_options(
        info,
        uulan_pyrowave::DecoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut v2_cpu_enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut v2_cpu_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();

    let e1_cpu = v1_cpu_enc.encode(&frame, 4 << 20).unwrap();
    let e2_cpu = v2_cpu_enc.encode(&frame, 4 << 20).unwrap();
    v1_cpu_dec.push_packet(&e1_cpu.to_bitstream()).unwrap();
    v2_cpu_dec.push_packet(&e2_cpu.to_bitstream()).unwrap();
    let d1_cpu = v1_cpu_dec.take_frame(false).unwrap().unwrap();
    let d2_cpu = v2_cpu_dec.take_frame(false).unwrap().unwrap();

    assert_eq!(d1_cpu.planes[0].data, d2_cpu.planes[0].data);
    assert_eq!(d1_cpu.planes[1].data, d2_cpu.planes[1].data);
    assert_eq!(d1_cpu.planes[2].data, d2_cpu.planes[2].data);

    let save_pct = (1.0 - e2_cpu.size_bytes() as f64 / e1_cpu.size_bytes() as f64) * 100.0;
    assert!(
        save_pct > 3.0,
        "expected >3% q=0 saving on synthetic UI frame, got {save_pct:.2}% (v1={}B, ht2={}B)",
        e1_cpu.size_bytes(),
        e2_cpu.size_bytes()
    );
}

#[test]
fn hard_budget_enforced_on_frame_zero_and_scene_cuts_cpu_and_gpu() {
    let info = VideoInfo::new(640, 480, ChromaSubsampling::Chroma444);
    let ui = make_ui_frame(info, 0);
    let noise = make_noisy_frame(info);
    let mixed = make_frame(info, 0);

    for accel in [Acceleration::Cpu, Acceleration::Auto] {
        let mut enc = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();

        // 覆盖首帧、场景突变（UI -> 噪声 -> 合成纹理）与不同目标预算，全部必须严格 <= target_bytes
        for (idx, (frame, budget, min_psnr)) in [
            (&ui, 32 * 1024usize, 22.0f64),
            (&noise, 48 * 1024usize, 14.0f64),
            (&noise, 96 * 1024usize, 15.0f64),
            (&mixed, 40 * 1024usize, 24.0f64),
            (&ui, 64 * 1024usize, 28.0f64),
        ]
        .into_iter()
        .enumerate()
        {
            let encoded = enc.encode(frame, budget).unwrap();
            assert!(
                encoded.size_bytes() <= budget,
                "hard budget exceeded ({accel:?}, step {idx}): actual={}B > target={}B",
                encoded.size_bytes(),
                budget
            );
            dec.push_packet(&encoded.to_bitstream()).unwrap();
            let decoded = dec.take_frame(false).unwrap().expect("decode frame");
            let q = psnr(frame, &decoded.to_ycbcr_frame());
            assert!(
                q > min_psnr,
                "PSNR too low ({accel:?}, step {idx}): {q:.2} dB <= {min_psnr:.1} dB"
            );
        }
    }
}

#[test]
fn all_truncation_costs_match_the_serialized_block() {
    use uulan_pyropaco::block_codec::{analyze_block32_rate, pack_block32};
    use uulan_pyrowave::quant::block::quantize_block;
    use uulan_pyrowave::Geometry;

    let geometry = Geometry::new(VideoInfo::new(320, 240, ChromaSubsampling::Chroma444)).unwrap();
    let mut formats = [0usize; 2];
    for kind in 0..4 {
        let band = geometry.bands.iter().find(|b| b.band == kind).unwrap();
        for seed in 0..24u32 {
            let slots: [_; 16] = std::array::from_fn(|slot| {
                // 混合空槽、单点、稠密纹理与超过 128 B 的 HT 槽。
                let density = [0, 1, 8, 32, 64][(seed as usize + slot) % 5];
                let scale = 1u32 << (1 + (seed as usize * 7 + slot) % 18);
                let coeffs = std::array::from_fn(|i| {
                    if (i * 17 + slot) % 64 < density {
                        hash_f32(i, slot, seed) * scale as f32
                    } else {
                        0.0
                    }
                });
                quantize_block(&coeffs, 1.0, 1.0)
            });
            let rate = analyze_block32_rate(&slots, kind);
            assert!(rate.words.windows(2).all(|w| w[0] >= w[1]));
            for (q, words) in rate.words.into_iter().enumerate() {
                let block = pack_block32(&slots, band, 0, q as u32, 0, false);
                let bytes = block.map_or(0, |(b, ht)| {
                    formats[usize::from(ht)] += 1;
                    b.bytes.len()
                });
                assert_eq!(words as usize * 4, bytes, "band={kind} seed={seed} q={q}");
            }
        }
    }
    assert!(formats.iter().all(|&n| n != 0));
}

#[test]
fn tdc_full_refresh_exact_budget_and_reference() {
    let info = VideoInfo::new(640, 360, ChromaSubsampling::Chroma444);
    let noise = make_noisy_frame(info);
    let texture = make_frame(info, 0);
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
        let mut dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Cpu,
                strict: true,
                ..Default::default()
            },
        )
        .unwrap();
        for target in [10_387, 12_003, 6_080, 12_003] {
            enc.force_keyframe();
            let key = enc.encode(&noise, 4 << 20).unwrap();
            dec.push_packet(&key.to_bitstream()).unwrap();
            assert!(dec.take_frame(false).unwrap().is_some());
            let delta = enc.encode(&texture, target).unwrap();
            assert!(delta.sequence_header.tdc);
            assert!(delta.is_within_budget(), "{acceleration:?} {target}");
            assert_eq!(delta.blocks.len(), key.blocks.len());
            assert!(delta.blocks.iter().any(|b| b.bytes.len() == 8));
            dec.push_packet(&delta.to_bitstream()).unwrap();
            let rec = dec.take_frame(false).unwrap().unwrap();
            if target == 6_080 {
                assert_eq!(delta.size_bytes(), target);
                assert!(rec.planes.iter().all(|p| p.data.iter().all(|&v| v == 128)));
            }
        }
    }
}

#[test]
fn slot_128b_high_density_blocks_interoperable_across_cpu_and_gpu() {
    // 构造高对比精细图案帧，确保出现单槽字节数 > 64 B 的高密度 HT-v2 块（验证 128 B 槽上限在 CPU/GPU 端严格互通）。
    let info = VideoInfo::new(512, 384, ChromaSubsampling::Chroma444);
    let ui = make_ui_frame(info, 0);
    let grad = make_frame(info, 0);
    let w = info.width as usize;
    let h = info.height as usize;
    let mut planes = [Plane::new(w, h), Plane::new(w, h), Plane::new(w, h)];
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                let u = ui.planes[c].data[y * w + x] as u16;
                let g = grad.planes[c].data[y * w + x] as u16;
                planes[c].data[y * w + x] = ((u + g) / 2) as u8;
            }
        }
    }
    let frame = YcbcrFrame::new(info, planes).unwrap();

    let mut cpu_enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut cpu_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Cpu,
            strict: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut gpu_enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Auto,
            precision: Precision::Fp32,
            ..Default::default()
        },
    )
    .unwrap();
    let mut gpu_dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Auto,
            precision: Precision::Fp32,
            strict: true,
            ..Default::default()
        },
    )
    .unwrap();

    let count_over_64b_ht_slots = |blocks: &[uulan_pyropaco::EncodedBlock]| -> usize {
        let mut cnt = 0usize;
        for b in blocks {
            if b.bytes.len() > 9 && b.bytes[8] == 0x01 {
                let ballot = u16::from_le_bytes([b.bytes[0], b.bytes[1]]);
                let na = ballot.count_ones() as usize;
                let lens = &b.bytes[9 + na..9 + 2 * na];
                cnt += lens.iter().filter(|&&l| l > 64).count();
            }
        }
        cnt
    };

    let e_cpu = cpu_enc.encode(&frame, 4 << 20).unwrap();
    assert!(
        count_over_64b_ht_slots(&e_cpu.blocks) > 0,
        "expected CPU HT-v2 blocks with >64B slots under 128B cap"
    );

    let bs_cpu = e_cpu.to_bitstream();
    cpu_dec.push_packet(&bs_cpu).unwrap();
    let d_cc = cpu_dec.take_frame(false).unwrap().unwrap();
    gpu_dec.push_packet(&bs_cpu).unwrap();
    let d_cg = gpu_dec.take_frame(false).unwrap().unwrap();
    let q_cg = psnr(&d_cc.to_ycbcr_frame(), &d_cg.to_ycbcr_frame());
    assert!(
        q_cg > 55.0,
        "CPU->GPU 128B-slot cross-decode mismatch: {q_cg:.2} dB"
    );

    let e_gpu = gpu_enc.encode(&frame, 4 << 20).unwrap();
    assert!(
        count_over_64b_ht_slots(&e_gpu.blocks) > 0,
        "expected GPU HT-v2 blocks with >64B slots under 128B cap"
    );

    let bs_gpu = e_gpu.to_bitstream();
    cpu_dec.push_packet(&bs_gpu).unwrap();
    let d_gc = cpu_dec.take_frame(false).unwrap().unwrap();
    gpu_dec.push_packet(&bs_gpu).unwrap();
    let d_gg = gpu_dec.take_frame(false).unwrap().unwrap();
    let q_gg = psnr(&d_gc.to_ycbcr_frame(), &d_gg.to_ycbcr_frame());
    assert!(
        q_gg > 55.0,
        "GPU->CPU vs GPU->GPU 128B-slot cross-decode mismatch: {q_gg:.2} dB"
    );
}

#[test]
fn adaptive_quant_profile_dynamic_switching_cpu_and_gpu() {
    use uulan_pyrowave::bitstream::BlockHeader;

    for chroma in [ChromaSubsampling::Chroma420, ChromaSubsampling::Chroma444] {
        let info = VideoInfo::new(256, 256, chroma);
        let frame = make_frame(info, 5);
        // 256x256 = 65536 px -> 1.0 bpp = 8192 B
        let budgets = [
            (4096usize, false),       // 0.5 bpp: 基准 base_bits = 8 (max quant_code <= 144)
            (10240usize, false),      // 1.25 bpp: 色度平权但 base_bits = 8
            (256 * 1024usize, true),  // 宽松带宽 (q=0): 解锁 base_bits = 9 (LL4 quant_code = 152 -> 1/32768)
            (4096usize, false),       // 回落 0.5 bpp: 验证热切换回基准档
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
            let mut dec = Decoder::with_options(
                info,
                DecoderOptions {
                    acceleration: Acceleration::Cpu,
                    strict: true,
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
                    assert_eq!(
                        max_qcode, 152,
                        "expected PyroPaCo boosted LL4 1/32768 quant_code 152 ({chroma:?} {accel:?}), got {max_qcode}"
                    );
                } else {
                    assert!(
                        max_qcode <= 144,
                        "expected baseline quant_code <= 144 at budget {budget} ({chroma:?} {accel:?}), got {max_qcode}"
                    );
                }

                let bs = encoded.to_bitstream();
                dec.push_packet(&bs).unwrap();
                let decoded = dec.take_frame(false).unwrap().unwrap().to_ycbcr_frame();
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

/// 严格验收 HT-PyroPaCo v2 的分层跨帧 RDO 时域滞回（L1–L4 `+2/-1@8%` + L0 `+1/-1@3%`）：
/// 1) 12 帧静/动混合序列下 CPU 与 Vulkan GPU (`Precision::Fp32`) 逐帧互通、严格遵守预算；
/// 2) 对比每帧重置的无滞回基线，L1–L4 块 `quant_code` 帧间跳变显著减少且 PSNR 无回退。
#[test]
fn a3_multiframe_temporal_hysteresis_parity_and_flicker_reduction() {
    use uulan_pyrowave::bitstream::{BlockHeader, BLOCK_HEADER_SIZE, SEQUENCE_HEADER_SIZE};
    use uulan_pyrowave::Geometry;

    let info = VideoInfo::new(512, 320, ChromaSubsampling::Chroma420);
    let geometry = Geometry::new(info).unwrap();
    let w = info.width as usize;
    let h = info.height as usize;
    let cw = w / 2;
    let ch = h / 2;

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

    let budget = 8_400usize;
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
    let mut cpu_base = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            precision: Precision::Fp32,
            ..Default::default()
        },
    )
    .unwrap();
    let mut gpu_hyst = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Auto,
            precision: Precision::Fp32,
            ..Default::default()
        },
    )
    .unwrap();
    let make_dec = || {
        Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Cpu,
                strict: true,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut dec_h = make_dec();
    let mut dec_g = make_dec();

    let extract_l14_qcodes = |stream: &[u8]| -> Vec<u8> {
        let mut qcodes = vec![0u8; level1_end];
        let mut pos = SEQUENCE_HEADER_SIZE;
        while pos + BLOCK_HEADER_SIZE <= stream.len() {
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
    let mut gpu_prev_q: Option<Vec<u8>> = None;
    let mut base_prev_q: Option<Vec<u8>> = None;
    let mut hyst_prev_y: Option<Vec<u8>> = None;
    let mut base_prev_y: Option<Vec<u8>> = None;
    let mut hyst_q_flips = 0usize;
    let mut gpu_q_flips = 0usize;
    let mut base_q_flips = 0usize;
    let mut hyst_static_abs_diff = 0u64;
    let mut base_static_abs_diff = 0u64;
    let mut static_px_total = 0u64;
    let mut hyst_psnr_sum = 0.0f64;
    let mut base_psnr_sum = 0.0f64;

    for (t, frame) in frames.iter().enumerate() {
        let enc_h = cpu_hyst.encode(frame, budget).unwrap();
        let enc_g = gpu_hyst.encode(frame, budget).unwrap();
        cpu_base.reset_sequence();
        let enc_b = cpu_base.encode(frame, budget).unwrap();

        assert!(enc_h.is_within_budget(), "cpu hyst frame {t} over budget");
        assert!(enc_g.is_within_budget(), "gpu hyst frame {t} over budget");
        assert!(enc_b.is_within_budget(), "cpu base frame {t} over budget");

        let bs_h = enc_h.to_bitstream();
        let bs_g = enc_g.to_bitstream();
        let bs_b = enc_b.to_bitstream();

        let q_h = extract_l14_qcodes(&bs_h);
        let q_g = extract_l14_qcodes(&bs_g);
        let q_b = extract_l14_qcodes(&bs_b);
        if let Some(prev) = &hyst_prev_q {
            hyst_q_flips += q_h.iter().zip(prev).filter(|(a, b)| a != b).count();
        }
        if let Some(prev) = &gpu_prev_q {
            gpu_q_flips += q_g.iter().zip(prev).filter(|(a, b)| a != b).count();
        }
        if let Some(prev) = &base_prev_q {
            base_q_flips += q_b.iter().zip(prev).filter(|(a, b)| a != b).count();
        }
        hyst_prev_q = Some(q_h);
        gpu_prev_q = Some(q_g);
        base_prev_q = Some(q_b);

        dec_h.push_packet(&bs_h).unwrap();
        let out_h = dec_h.take_frame(false).unwrap().unwrap().to_ycbcr_frame();
        dec_g.push_packet(&bs_g).unwrap();
        let out_g = dec_g.take_frame(false).unwrap().unwrap().to_ycbcr_frame();
        // `cpu_base` 每帧 reset_sequence() 均发 seq=0，重建解码器逐帧独立解码
        let mut dec_b = make_dec();
        dec_b.push_packet(&bs_b).unwrap();
        let out_b = dec_b.take_frame(false).unwrap().unwrap().to_ycbcr_frame();

        hyst_psnr_sum += psnr(frame, &out_h);
        base_psnr_sum += psnr(frame, &out_b);
        let q_cg = psnr(&out_h, &out_g);
        assert!(
            q_cg > 40.0,
            "frame {t}: PyroPaCo CPU vs GPU decoded divergence too large: {q_cg:.2} dB"
        );

        if let (Some(py_h), Some(py_b)) = (&hyst_prev_y, &base_prev_y) {
            for y in 0..160usize {
                for x in 0..256usize {
                    let idx = y * w + x;
                    hyst_static_abs_diff +=
                        (out_h.planes[0].data[idx] as i32 - py_h[idx] as i32).unsigned_abs() as u64;
                    base_static_abs_diff +=
                        (out_b.planes[0].data[idx] as i32 - py_b[idx] as i32).unsigned_abs() as u64;
                    static_px_total += 1;
                }
            }
        }
        hyst_prev_y = Some(out_h.planes[0].data.clone());
        base_prev_y = Some(out_b.planes[0].data.clone());
    }

    let hyst_mae = hyst_static_abs_diff as f64 / static_px_total as f64;
    let base_mae = base_static_abs_diff as f64 / static_px_total as f64;
    let hyst_psnr = hyst_psnr_sum / frames.len() as f64;
    let base_psnr = base_psnr_sum / frames.len() as f64;
    println!(
        "[A3-Lite pyropaco 12f] L1-L4 q flips: base={base_q_flips} -> cpu_hyst={hyst_q_flips}, gpu_hyst={gpu_q_flips} | static temporal MAE: base={base_mae:.4} -> hyst={hyst_mae:.4} | avg PSNR: base={base_psnr:.2} dB vs hyst={hyst_psnr:.2} dB"
    );

    assert!(base_q_flips > 20, "expected baseline flips > 20, got {base_q_flips}");
    assert!(
        hyst_q_flips < base_q_flips && gpu_q_flips < base_q_flips,
        "expected hysteresis to reduce flips: base={base_q_flips}, cpu={hyst_q_flips}, gpu={gpu_q_flips}"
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
