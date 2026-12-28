//! 端到端实测对比：`uulan-pyropaco`（HT-PyroPaCo v2）vs `uulan-pyrowave`（v1）。
//!
//! ```text
//! cargo run --release -p uulan-pyropaco --example compare_v1_v2 -- --444 --fps 60 --bitrates 200,400 --ppm a.ppm
//! ```

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use uulan_pyropaco::{
    Acceleration, ChromaSubsampling, ColorOptions, Decoder as PacoDecoder,
    DecoderOptions as PacoDecoderOptions, Encoder as PacoEncoder,
    EncoderOptions as PacoEncoderOptions, Plane, RgbFrameRef, RgbOrder, VideoInfo, YcbcrFrame,
};
use uulan_pyrowave::{
    Decoder as V1Decoder, DecoderOptions as V1DecoderOptions, Encoder as V1Encoder,
    EncoderOptions as V1EncoderOptions,
};

fn load_ppm(path: &PathBuf, chroma: ChromaSubsampling) -> (String, YcbcrFrame) {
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

fn plane_psnr(a: &Plane, b: &Plane) -> f64 {
    let mut mse = 0.0f64;
    for (&x, &y) in a.data.iter().zip(&b.data) {
        let d = x as f64 - y as f64;
        mse += d * d;
    }
    mse /= a.data.len() as f64;
    if mse <= 1e-12 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut ppms = Vec::new();
    let mut chroma = ChromaSubsampling::Chroma444;
    let mut fps = 60.0f64;
    let mut bitrates: Vec<f64> = vec![200.0, 400.0];
    let mut accel = Acceleration::Auto;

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
            "--cpu" => {
                accel = Acceleration::Cpu;
                i += 1;
            }
            "--fps" if i + 1 < args.len() => {
                fps = args[i + 1].parse().unwrap_or(60.0);
                i += 2;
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
        eprintln!("请通过 --ppm <file.ppm> 传入至少一张图像。");
        std::process::exit(1);
    }

    println!(
        "=== uulan-pyropaco (HT-v2) vs uulan-pyrowave (v1) | {:?} | {:?} | {:.0}fps ===",
        accel, chroma, fps
    );
    println!(
        "{:<22} {:>5} | {:>8} {:>6} {:>6} {:>6} | {:>8} {:>6} {:>6} {:>6} | {:>7} {:>7} {:>7} {:>6}",
        "scene", "mode", "v1_B", "v1_Y", "e_ms", "d_ms", "ht_B", "ht_Y", "e_ms", "d_ms", "ΔB%", "ΔY_dB", "ΔUV_dB", "htblk%"
    );

    for path in &ppms {
        let (name, frame) = load_ppm(path, chroma);
        let info = frame.info;

        let mut v1_enc = V1Encoder::with_options(
            info,
            V1EncoderOptions {
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();
        let mut v1_dec = V1Decoder::with_options(
            info,
            V1DecoderOptions {
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();
        let mut p_enc = PacoEncoder::with_options(
            info,
            PacoEncoderOptions {
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();
        let mut p_dec = PacoDecoder::with_options(
            info,
            PacoDecoderOptions {
                acceleration: accel,
                ..Default::default()
            },
        )
        .unwrap();

        let mut targets: Vec<(String, usize)> = bitrates
            .iter()
            .map(|&m| {
                (
                    format!("{m:.0}M"),
                    (m * 1_000_000.0 / 8.0 / fps).round() as usize,
                )
            })
            .collect();
        targets.push(("q=0".into(), 64 << 20));

        for (lbl, tb) in targets {
            let t0 = Instant::now();
            let e1 = v1_enc.encode(&frame, tb).unwrap();
            let v1_e_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let bs1 = e1.to_bitstream();
            let t1 = Instant::now();
            v1_dec.push_packet(&bs1).unwrap();
            let d1 = v1_dec.take_frame(false).unwrap().unwrap();
            let v1_d_ms = t1.elapsed().as_secs_f64() * 1000.0;

            let t2 = Instant::now();
            let e2 = p_enc.encode(&frame, tb).unwrap();
            let p_e_ms = t2.elapsed().as_secs_f64() * 1000.0;
            let bs2 = e2.to_bitstream();
            let t3 = Instant::now();
            p_dec.push_packet(&bs2).unwrap();
            let d2 = p_dec.take_frame(false).unwrap().unwrap();
            let p_d_ms = t3.elapsed().as_secs_f64() * 1000.0;

            let y1 = plane_psnr(&frame.planes[0], &d1.planes[0]);
            let uv1 = 0.5
                * (plane_psnr(&frame.planes[1], &d1.planes[1])
                    + plane_psnr(&frame.planes[2], &d1.planes[2]));
            let y2 = plane_psnr(&frame.planes[0], &d2.planes[0]);
            let uv2 = 0.5
                * (plane_psnr(&frame.planes[1], &d2.planes[1])
                    + plane_psnr(&frame.planes[2], &d2.planes[2]));

            let st = p_enc.last_stats();
            let ht_ratio = if st.ht_blocks + st.v1_fallback_blocks > 0 {
                st.ht_blocks as f64 * 100.0 / (st.ht_blocks + st.v1_fallback_blocks) as f64
            } else {
                0.0
            };
            let db_pct = (e2.size_bytes() as f64 / e1.size_bytes() as f64 - 1.0) * 100.0;

            println!(
                "{:<22} {:>5} | {:>8} {:>6.2} {:>5.1} {:>5.1} | {:>8} {:>6.2} {:>5.1} {:>5.1} | {:>+6.1}% {:>+6.2}d {:>+6.2}d {:>5.1}%",
                name, lbl, e1.size_bytes(), y1, v1_e_ms, v1_d_ms, e2.size_bytes(), y2, p_e_ms, p_d_ms, db_pct, y2 - y1, uv2 - uv1, ht_ratio,
            );
        }
    }
}
