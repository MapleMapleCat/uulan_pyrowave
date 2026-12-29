//! 端到端真实 GPU 吞吐与质量基准：`uulan-pyropaco`（HT-PyroPaCo v2 全 GPU 管线）vs `uulan-pyrowave`（v1 全 GPU 管线）。
//!
//! 均通过公开的 `Encoder::encode_into` / `Decoder::take_frame_into` 零分配接口测量真实硬件 GPU 阶段耗时、
//! 总帧率、压缩率与 Y-PSNR（零 CPU 中间转换）。

use std::fs;
use std::path::{Path, PathBuf};

use uulan_pyropaco::{
    Acceleration, ChromaSubsampling, ColorOptions, Decoder as PacoDecoder,
    DecoderOptions as PacoDecoderOptions, Encoder as PacoEncoder,
    EncoderOptions as PacoEncoderOptions, Plane, Precision, RgbFrameRef, RgbOrder, VideoInfo,
    YcbcrFrame,
};
use uulan_pyrowave::{
    Decoder as V1Decoder, DecoderOptions as V1DecoderOptions, Encoder as V1Encoder,
    EncoderOptions as V1EncoderOptions,
};

fn load_ppm(path: &Path, chroma: ChromaSubsampling) -> (String, YcbcrFrame) {
    let bytes = fs::read(path).expect("read ppm");
    let mut pos = 0usize;
    let next_tok = |pos: &mut usize| -> String {
        while *pos < bytes.len() {
            if bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
            } else if bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            } else {
                break;
            }
        }
        let s = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        String::from_utf8_lossy(&bytes[s..*pos]).into_owned()
    };
    assert_eq!(next_tok(&mut pos), "P6");
    let w: usize = next_tok(&mut pos).parse().unwrap();
    let h: usize = next_tok(&mut pos).parse().unwrap();
    assert_eq!(next_tok(&mut pos), "255");
    pos += 1;
    let ew = w & !1;
    let eh = h & !1;
    let info = VideoInfo::new(ew as u32, eh as u32, chroma);
    let rgb = RgbFrameRef::new(ew, eh, w * 3, 3, RgbOrder::Rgb, &bytes[pos..]).unwrap();
    let frame = rgb
        .to_ycbcr(info.chroma, ColorOptions::from_info(&info))
        .unwrap();
    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ppm".into());
    (name, frame)
}

fn plane_psnr(a: &[u8], b: &[u8]) -> f64 {
    let mut mse = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x as f64 - y as f64;
        mse += d * d;
    }
    mse /= a.len() as f64;
    if mse <= 1e-12 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> uulan_pyropaco::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut ppms = Vec::new();
    let mut chroma = ChromaSubsampling::Chroma444;
    let mut bitrates: Vec<f64> = vec![400.0, 600.0];
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ppm" if i + 1 < args.len() => {
                ppms.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--444" => {
                chroma = ChromaSubsampling::Chroma444;
                i += 1;
            }
            "--420" => {
                chroma = ChromaSubsampling::Chroma420;
                i += 1;
            }
            "--bitrates" if i + 1 < args.len() => {
                bitrates = args[i + 1]
                    .split(',')
                    .filter_map(|s| s.trim().parse().ok())
                    .collect();
                i += 2;
            }
            _ => i += 1,
        }
    }
    if ppms.is_empty() {
        let sc = PathBuf::from(
            r"C:\Users\Jx23\.gemini\antigravity\brain\3d28056e-0210-4a0e-8b63-e6b44c635552\scratch\scenes",
        );
        for name in [
            "ide_dark_4k.ppm",
            "doc_cjk_4k.ppm",
            "spreadsheet_4k.ppm",
            "cad_4k.ppm",
            "game_hud_4k.ppm",
            "photo_foliage_4k.ppm",
            "film_grain_4k.ppm",
        ] {
            let p = sc.join(name);
            if p.is_file() {
                ppms.push(p);
            }
        }
    }

    let first_info = load_ppm(&ppms[0], chroma).1.info;
    let probe = PacoEncoder::with_options(
        first_info,
        PacoEncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            ..Default::default()
        },
    )?;
    println!("==============================================================================================================================");
    println!(
        "  端到端全 GPU 实测对比: uulan-pyropaco (HT-v2) vs uulan-pyrowave (v1) | {:?} | GPU: {}",
        chroma,
        probe.gpu_name().unwrap_or_default()
    );
    println!("==============================================================================================================================");
    println!(
        "{:<16} {:>4} | {:>13} | {:>13} | {:>15} {:>10} | {:>11} | {:>6} {:>7} {:>6}",
        "scene",
        "rate",
        "v1 E/D(ms)",
        "HT E/D(ms)",
        "HT Q/RDO/Pk(ms)",
        "HT Dq/iDWT",
        "HT E/D FPS",
        "ΔB%",
        "ΔY_dB",
        "ΔB(q=0)"
    );
    println!("{}", "-".repeat(133));

    let warmup = 2usize;
    let iters = 7usize;

    for path in &ppms {
        let (name, frame) = load_ppm(path, chroma);
        let info = frame.info;
        let mut v1_enc = V1Encoder::with_options(
            info,
            V1EncoderOptions {
                acceleration: Acceleration::Vulkan,
                precision: Precision::Mixed,
                ..Default::default()
            },
        )?;
        let mut v1_dec = V1Decoder::with_options(
            info,
            V1DecoderOptions {
                acceleration: Acceleration::Vulkan,
                precision: Precision::Mixed,
                ..Default::default()
            },
        )?;
        let mut ht_enc = PacoEncoder::with_options(
            info,
            PacoEncoderOptions {
                acceleration: Acceleration::Vulkan,
                precision: Precision::Mixed,
                ..Default::default()
            },
        )?;
        let mut ht_dec = PacoDecoder::with_options(
            info,
            PacoDecoderOptions {
                acceleration: Acceleration::Vulkan,
                precision: Precision::Mixed,
                ..Default::default()
            },
        )?;

        let mut bs1 = Vec::new();
        let mut bs2 = Vec::new();
        let (cw, ch) = info.chroma_dimensions();
        let mut y1 = vec![0u8; (info.width * info.height) as usize];
        let mut cb1 = vec![0u8; (cw * ch) as usize];
        let mut cr1 = vec![0u8; (cw * ch) as usize];
        let mut y2 = vec![0u8; (info.width * info.height) as usize];
        let mut cb2 = vec![0u8; (cw * ch) as usize];
        let mut cr2 = vec![0u8; (cw * ch) as usize];

        // 先测一次 q=0 码率节省率
        v1_enc.encode_into(&frame, 64 << 20, &mut bs1)?;
        ht_enc.encode_into(&frame, 64 << 20, &mut bs2)?;
        let q0_save = (1.0 - bs2.len() as f64 / bs1.len().max(1) as f64) * 100.0;

        for &mbps in &bitrates {
            let tb = (mbps * 1_000_000.0 / 8.0 / 60.0).round() as usize;

            let mut v1_e = Vec::new();
            let mut v1_d = Vec::new();
            let mut ht_e = Vec::new();
            let mut ht_d = Vec::new();
            let mut ht_q = Vec::new();
            let mut ht_rdo = Vec::new();
            let mut ht_pk = Vec::new();
            let mut ht_dq = Vec::new();
            let mut ht_idwt = Vec::new();

            for r in 0..(warmup + iters) {
                v1_enc.encode_into(&frame, tb, &mut bs1)?;
                v1_dec.push_packet(&bs1)?;
                v1_dec.take_frame_into(false, [&mut y1, &mut cb1, &mut cr1])?;

                ht_enc.encode_into(&frame, tb, &mut bs2)?;
                ht_dec.push_packet(&bs2)?;
                ht_dec.take_frame_into(false, [&mut y2, &mut cb2, &mut cr2])?;

                if r >= warmup {
                    v1_e.push(v1_enc.gpu_time_us().unwrap_or(0.0) / 1000.0);
                    v1_d.push(v1_dec.gpu_time_us().unwrap_or(0.0) / 1000.0);
                    ht_e.push(ht_enc.gpu_time_us().unwrap_or(0.0) / 1000.0);
                    ht_d.push(ht_dec.gpu_time_us().unwrap_or(0.0) / 1000.0);
                    let st_e = ht_enc.stage_timings_us().unwrap_or([0.0; 5]);
                    ht_q.push(st_e[1] / 1000.0);
                    ht_rdo.push(st_e[2] / 1000.0);
                    ht_pk.push(st_e[3] / 1000.0);
                    let st_d = ht_dec.stage_timings_us().unwrap_or([0.0; 4]);
                    ht_dq.push(st_d[0] / 1000.0);
                    ht_idwt.push(st_d[1] / 1000.0);
                }
            }

            let v1_em = median(v1_e);
            let v1_dm = median(v1_d);
            let ht_em = median(ht_e);
            let ht_dm = median(ht_d);
            let p1 = plane_psnr(&frame.planes[0].data, &y1);
            let p2 = plane_psnr(&frame.planes[0].data, &y2);
            let _ = Plane::new(1, 1);

            let db_pct = (bs2.len() as f64 / bs1.len().max(1) as f64 - 1.0) * 100.0;
            println!(
                "{:<16} {:>3.0}M | {:>5.2}/{:>5.2}ms | {:>5.2}/{:>5.2}ms | {:>4.2}/{:>4.2}/{:>4.2}ms | {:>4.2}/{:>4.2}ms | {:>4.0}f/{:>4.0}f | {:>+5.1}% {:>+6.2}d | {:>+5.1}%",
                name,
                mbps,
                v1_em,
                v1_dm,
                ht_em,
                ht_dm,
                median(ht_q),
                median(ht_rdo),
                median(ht_pk),
                median(ht_dq),
                median(ht_idwt),
                1000.0 / ht_em,
                1000.0 / ht_dm,
                db_pct,
                p2 - p1,
                -q0_save,
            );
        }
    }
    Ok(())
}
