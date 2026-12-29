//! 1080p 4:4:4 Type-B 闪烁专项 A/B 验收工具（Vulkan GPU）：
//! 对比无滞回基线（每帧重置 RDO 时域状态，与 HEAD 694a36e 逐位等价）与当前 L1–L4 时域滞回实现，
//! 在 3 类真实 Type-B 触发场景下，分别拆解静态区 L1–L4 vs L0 块的 q 跳变率、像素级闪烁比例与 PSNR。

use uulan_pyrowave::bitstream::{BlockHeader, BLOCK_HEADER_SIZE, SEQUENCE_HEADER_SIZE};
use uulan_pyrowave::geometry::Geometry;
use uulan_pyrowave::{
    Acceleration, ChromaSubsampling, Decoder, DecoderOptions, Encoder, EncoderOptions, Plane,
    Precision, VideoInfo, YcbcrFrame,
};

fn hash_u32(x: u32, y: u32, s: u32) -> u32 {
    let mut h = x.wrapping_mul(0x9E37_79B1)
        ^ y.wrapping_mul(0x85EB_CA77)
        ^ s.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

/// 生成 1080p 4:4:4 静态桌面底层（IDE/文档 + 细纹卡片 + 渐变壁纸 + 抗锯齿文字）。
fn make_static_desktop(info: VideoInfo) -> YcbcrFrame {
    let w = info.width as usize;
    let h = info.height as usize;
    let mut y = vec![0u8; w * h];
    let mut cb = vec![128u8; w * h];
    let mut cr = vec![128u8; w * h];
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;

    for yy in 0..h {
        for xx in 0..w {
            let u = xx as f32 / w as f32;
            let v = yy as f32 / h as f32;
            // 背景壁纸 + 细微自然纹理
            let mut l = 0.16 + 0.18 * u + 0.12 * v
                + 0.035 * (xx as f32 * 0.11 + yy as f32 * 0.07).sin()
                + 0.025 * (xx as f32 * 0.31).cos() * (yy as f32 * 0.27).sin();
            let mut b = 0.50 + 0.08 * (u * 5.0).sin();
            let mut r = 0.50 + 0.08 * (v * 5.0).cos();

            // 左侧 IDE/文档主窗口（x: 40..1360, y: 40..1040）
            if xx >= 40 && xx < 1360 && yy >= 40 && yy < 1040 {
                if yy < 88 {
                    l = 0.20;
                    b = 0.56;
                    r = 0.46;
                } else if xx < 300 {
                    // 侧边栏（深色底 + 浅灰目录项）
                    l = 0.14;
                    let row = (yy - 88) % 28;
                    let line = (yy - 88) / 28;
                    if row >= 8 && row < 18 && xx >= 64 && xx < 260 {
                        let cell = (xx - 64) / 9;
                        if (hash_u32(cell as u32, line as u32, 3) & 3) != 0 && ((xx - 64) % 9) < 6 {
                            l = 0.72;
                        }
                    }
                } else {
                    // 浅色编辑/阅读区 + 细灰框 + 抗锯齿文本 + 细纹理图块
                    l = 0.94;
                    b = 0.50;
                    r = 0.50;
                    if yy >= 680 && yy < 1010 && xx >= 340 && xx < 1320 {
                        // 中等复杂度自然摄影缩略图块（容易骑在 RDO 临界桶上）
                        let fx = (xx - 340) as f32;
                        let fy = (yy - 680) as f32;
                        l = 0.35 + 0.25 * (fx / 980.0) + 0.12 * (fy / 330.0)
                            + 0.08 * (fx * 0.13 + fy * 0.09).sin()
                            + 0.05 * (fx * 0.37).sin() * (fy * 0.29).cos()
                            + 0.03 * (fx * 0.73 - fy * 0.53).sin();
                        b = 0.44 + 0.12 * (fx * 0.02).sin();
                        r = 0.55 + 0.10 * (fy * 0.03).cos();
                    } else {
                        let card_y = (yy - 104) % 26;
                        let line = (yy - 104) / 26;
                        if xx >= 340 && xx < 1320 && card_y >= 5 && card_y <= 18 {
                            let cell = (xx - 340) / 10;
                            let lx = (xx - 340) % 10;
                            let h1 = hash_u32(cell as u32, line as u32, 17);
                            if (h1 & 7) >= 2 && lx >= 1 && lx <= 7 {
                                let stroke = card_y == 5 || card_y == 11 || lx == 1 || lx == 7
                                    || ((card_y + lx) % 4 == 0 && (h1 & 16) != 0);
                                if stroke {
                                    l = match line % 3 {
                                        0 => 0.10,
                                        1 => 0.28,
                                        _ => 0.46,
                                    };
                                    if line % 4 == 0 {
                                        b = 0.68;
                                        r = 0.38;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            y[yy * w + xx] = to_u8(l);
            cb[yy * w + xx] = to_u8(b);
            cr[yy * w + xx] = to_u8(r);
        }
    }

    YcbcrFrame::new(
        info,
        [
            Plane::with_data(w, h, y).unwrap(),
            Plane::with_data(w, h, cb).unwrap(),
            Plane::with_data(w, h, cr).unwrap(),
        ],
    )
    .unwrap()
}

/// 在右侧画中画区域 (x: 1392..1888, y: 120..960) 叠加动态视频内容（复杂度随帧平滑起伏）。
fn overlay_pip_video(base: &YcbcrFrame, t: usize) -> YcbcrFrame {
    let mut f = base.clone();
    let w = f.info.width as usize;
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    // 复杂度按正弦在 0.15..1.0 间平滑起伏（模拟真实画中画视频镜头明暗/纹理变化）
    let activity = 0.55 + 0.45 * ((t as f32) * 0.55).sin();
    let shift = t as f32 * 3.5;

    for yy in 120..960usize {
        for xx in 1392..1888usize {
            let fx = (xx - 1392) as f32 + shift;
            let fy = (yy - 120) as f32 + shift * 0.6;
            let hval = (hash_u32((fx as u32) / 2, (fy as u32) / 2, t as u32) & 0xff) as f32 / 255.0 - 0.5;
            let l = 0.45
                + activity * (0.22 * (fx * 0.09).sin() * (fy * 0.07).cos()
                    + 0.14 * (fx * 0.29 + fy * 0.23).sin()
                    + 0.28 * hval);
            let b = 0.50 + activity * 0.18 * (fx * 0.04).sin();
            let r = 0.50 + activity * 0.18 * (fy * 0.04).cos();
            let idx = yy * w + xx;
            f.planes[0].data[idx] = to_u8(l);
            f.planes[1].data[idx] = to_u8(b);
            f.planes[2].data[idx] = to_u8(r);
        }
    }
    f
}

/// 给静态图加 ±1 LSB 采集微噪（模拟摄像头/采集卡微小底噪）。
fn add_sensor_jitter(base: &YcbcrFrame, t: usize) -> YcbcrFrame {
    let mut f = base.clone();
    let w = f.info.width as usize;
    let h = f.info.height as usize;
    for yy in 0..h {
        for xx in 0..w {
            let r = hash_u32(xx as u32, yy as u32, (t as u32) * 31 + 7) & 7;
            let delta: i32 = if r == 0 {
                -1
            } else if r == 1 {
                1
            } else {
                0
            };
            let idx = yy * w + xx;
            let v = (f.planes[0].data[idx] as i32 + delta).clamp(0, 255) as u8;
            f.planes[0].data[idx] = v;
        }
    }
    f
}

struct Stats {
    l14_static_flips: usize,
    l14_static_total: usize,
    l0_static_flips: usize,
    l0_static_total: usize,
    flicker_ge1_pct: f64,
    flicker_ge2_pct: f64,
    static_trmse: f64,
    static_tp99: f64,
    static_psnr: f64,
    full_psnr: f64,
}

fn eval_case(
    name: &str,
    info: VideoInfo,
    frames: &[YcbcrFrame],
    budgets: &[usize],
    static_roi: (usize, usize, usize, usize), // (x0, y0, x1, y1)
    stateless: bool,
) -> Stats {
    let geometry = Geometry::new(info).unwrap();
    let level1_end = geometry.level1_end as usize;
    let block_count = geometry.block_count as usize;
    let w = info.width as usize;
    let h = info.height as usize;

    // 标出完全落在静态 ROI 内的 32x32 块
    let mut is_static_block = vec![false; block_count];
    for b32 in &geometry.blocks32 {
        let band = &geometry.bands[b32.band as usize];
        let scale = 1usize << (band.level + 1);
        let px0 = b32.x as usize * 32 * scale;
        let py0 = b32.y as usize * 32 * scale;
        let px1 = px0 + 32 * scale;
        let py1 = py0 + 32 * scale;
        if px0 >= static_roi.0 && py0 >= static_roi.1 && px1 <= static_roi.2 && py1 <= static_roi.3
        {
            is_static_block[b32.index as usize] = true;
        }
    }

    let mut enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            ..Default::default()
        },
    )
    .unwrap();
    let mut dec = Decoder::with_options(
        info,
        DecoderOptions {
            acceleration: Acceleration::Vulkan,
            precision: Precision::Mixed,
            ..Default::default()
        },
    )
    .unwrap();

    let mut prev_q: Option<Vec<u8>> = None;
    let mut prev_rec: Option<Vec<u8>> = None;
    let mut l14_flips = 0usize;
    let mut l14_tot = 0usize;
    let mut l0_flips = 0usize;
    let mut l0_tot = 0usize;

    let mut t_sq = 0.0f64;
    let mut t_cnt = 0u64;
    let mut flk1 = 0u64;
    let mut flk2 = 0u64;
    let mut t_samples = Vec::new();
    let mut static_mse = 0.0f64;
    let mut static_mse_cnt = 0u64;
    let mut full_mse = 0.0f64;
    let mut full_mse_cnt = 0u64;

    for (t, (frame, &budget)) in frames.iter().zip(budgets).enumerate() {
        if stateless {
            enc.reset_sequence();
        }
        let encoded = enc.encode(frame, budget).unwrap();
        assert!(
            encoded.is_within_budget(),
            "{name} frame {t}: over budget {} > {}",
            encoded.size_bytes(),
            budget
        );
        let bs = encoded.to_bitstream();

        let mut cur_q = vec![0u8; block_count];
        let mut pos = SEQUENCE_HEADER_SIZE;
        while pos + BLOCK_HEADER_SIZE <= bs.len() {
            let hdr = BlockHeader::from_bytes(&bs[pos..]).unwrap();
            cur_q[hdr.block_index as usize] = hdr.quant_code;
            pos += hdr.payload_words as usize * 4;
        }
        if let Some(pq) = &prev_q {
            for bi in 0..block_count {
                if !is_static_block[bi] {
                    continue;
                }
                if bi < level1_end {
                    l14_tot += 1;
                    if cur_q[bi] != pq[bi] {
                        l14_flips += 1;
                    }
                } else {
                    l0_tot += 1;
                    if cur_q[bi] != pq[bi] {
                        l0_flips += 1;
                    }
                }
            }
        }
        prev_q = Some(cur_q);

        if stateless {
            dec.reset();
        }
        dec.push_packet(&bs).unwrap();
        let rec = dec.take_frame(false).unwrap().unwrap();
        let ry = &rec.planes[0].data;
        let oy = &frame.planes[0].data;

        for i in 0..(w * h) {
            let d = ry[i] as f64 - oy[i] as f64;
            full_mse += d * d;
            full_mse_cnt += 1;
        }
        for yy in static_roi.1..static_roi.3 {
            let row = yy * w;
            for xx in static_roi.0..static_roi.2 {
                let idx = row + xx;
                let d = ry[idx] as f64 - oy[idx] as f64;
                static_mse += d * d;
                static_mse_cnt += 1;
            }
        }
        if let Some(pr) = &prev_rec {
            for yy in static_roi.1..static_roi.3 {
                let row = yy * w;
                for xx in static_roi.0..static_roi.2 {
                    let idx = row + xx;
                    let td = (ry[idx] as i32 - pr[idx] as i32).abs() as f64;
                    t_sq += td * td;
                    t_cnt += 1;
                    if td >= 1.0 {
                        flk1 += 1;
                    }
                    if td >= 2.0 {
                        flk2 += 1;
                    }
                    if (idx & 7) == 0 {
                        t_samples.push(td);
                    }
                }
            }
        }
        prev_rec = Some(ry.clone());
    }

    t_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let static_tp99 = t_samples[(t_samples.len() * 99 / 100).min(t_samples.len() - 1)];
    let psnr_of = |mse: f64| {
        if mse <= 1e-12 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    };

    Stats {
        l14_static_flips: l14_flips,
        l14_static_total: l14_tot,
        l0_static_flips: l0_flips,
        l0_static_total: l0_tot,
        flicker_ge1_pct: 100.0 * flk1 as f64 / t_cnt as f64,
        flicker_ge2_pct: 100.0 * flk2 as f64 / t_cnt as f64,
        static_trmse: (t_sq / t_cnt as f64).sqrt(),
        static_tp99,
        static_psnr: psnr_of(static_mse / static_mse_cnt as f64),
        full_psnr: psnr_of(full_mse / full_mse_cnt as f64),
    }
}

fn run_pair(
    name: &str,
    info: VideoInfo,
    frames: &[YcbcrFrame],
    budgets: &[usize],
    static_roi: (usize, usize, usize, usize),
) {
    let b = eval_case(name, info, frames, budgets, static_roi, true);
    let h = eval_case(name, info, frames, budgets, static_roi, false);
    let pct = |a: usize, tot: usize| 100.0 * a as f64 / tot.max(1) as f64;
    let delta_pct = |old: f64, new: f64| {
        if old <= 1e-9 {
            0.0
        } else {
            100.0 * (new - old) / old
        }
    };
    println!(
        "{:<24} | L1-L4 flip: {:5.2}% -> {:5.2}% ({:+5.1}%) | L0 flip: {:5.2}% -> {:5.2}% | px>=1: {:5.2}%->{:5.2}% | px>=2: {:5.2}%->{:5.2}% | tRMSE: {:.3}->{:.3} ({:+5.1}%) | tP99: {:.0}->{:.0} | sPSNR: {:.2}->{:.2} | fPSNR: {:.2}->{:.2}",
        name,
        pct(b.l14_static_flips, b.l14_static_total),
        pct(h.l14_static_flips, h.l14_static_total),
        delta_pct(b.l14_static_flips as f64, h.l14_static_flips as f64),
        pct(b.l0_static_flips, b.l0_static_total),
        pct(h.l0_static_flips, h.l0_static_total),
        b.flicker_ge1_pct,
        h.flicker_ge1_pct,
        b.flicker_ge2_pct,
        h.flicker_ge2_pct,
        b.static_trmse,
        h.static_trmse,
        delta_pct(b.static_trmse, h.static_trmse),
        b.static_tp99,
        h.static_tp99,
        b.static_psnr,
        h.static_psnr,
        b.full_psnr,
        h.full_psnr,
    );
}

fn smooth_noise(x: f32, y: f32, scale: f32, seed: u32) -> f32 {
    let sx = x / scale;
    let sy = y / scale;
    let ix = sx.floor() as i32;
    let iy = sy.floor() as i32;
    let fx = sx - ix as f32;
    let fy = sy - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let n = |gx: i32, gy: i32| {
        (hash_u32(gx as u32, gy as u32, seed) as f32 / u32::MAX as f32) - 0.5
    };
    let a = n(ix, iy) + (n(ix + 1, iy) - n(ix, iy)) * ux;
    let b = n(ix, iy + 1) + (n(ix + 1, iy + 1) - n(ix, iy + 1)) * ux;
    a + (b - a) * uy
}

/// 普通游戏画面：全屏快速移动的自然 1/f 地形与物体 + 固定顶部/底部 HUD 血条与小地图。
fn make_game_hud_frame(info: VideoInfo, t: usize) -> YcbcrFrame {
    let w = info.width as usize;
    let h = info.height as usize;
    let mut y = vec![0u8; w * h];
    let mut cb = vec![128u8; w * h];
    let mut cr = vec![128u8; w * h];
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    let cam_x = t as f32 * 9.5;
    let cam_y = (t as f32 * 0.35).sin() * 28.0 + t as f32 * 3.0;
    let zoom = 1.0 + 0.015 * t as f32;

    for yy in 0..h {
        for xx in 0..w {
            let fx = xx as f32 * zoom + cam_x;
            let fy = yy as f32 * zoom + cam_y;
            let mut l = 0.34
                + 0.24 * smooth_noise(fx, fy, 72.0, 11)
                + 0.13 * smooth_noise(fx, fy, 18.0, 29)
                + 0.06 * smooth_noise(fx, fy, 5.0, 47)
                + 0.025 * smooth_noise(fx, fy, 2.0, 61);
            let mut b = 0.48 + 0.16 * smooth_noise(fx, fy, 48.0, 73);
            let mut r = 0.52 + 0.16 * smooth_noise(fx, fy, 48.0, 89);

            // 固定 HUD：左上小地图框 + 底部状态条 + 中心准星
            let in_minimap = xx >= 32 && xx < 288 && yy >= 32 && yy < 256;
            let in_bar = xx >= 520 && xx < 1400 && yy >= 960 && yy < 1032;
            let in_cross = ((xx as i32 - 960).abs() <= 1 && (yy as i32 - 540).abs() <= 14)
                || ((yy as i32 - 540).abs() <= 1 && (xx as i32 - 960).abs() <= 14);
            if in_minimap {
                if xx < 36 || xx >= 284 || yy < 36 || yy >= 252 {
                    l = 0.90;
                    b = 0.50;
                    r = 0.50;
                } else {
                    l = 0.18 + 0.08 * (((xx - 32) / 32 + (yy - 32) / 32) % 2) as f32;
                    b = 0.54;
                    r = 0.46;
                }
            } else if in_bar {
                l = if xx < 1100 { 0.72 } else { 0.16 };
                b = if xx < 1100 { 0.38 } else { 0.50 };
                r = if xx < 1100 { 0.70 } else { 0.50 };
                if yy < 964 || yy >= 1028 || xx < 524 || xx >= 1396 {
                    l = 0.92;
                    b = 0.50;
                    r = 0.50;
                }
            } else if in_cross {
                l = 0.96;
                b = 0.50;
                r = 0.50;
            }
            let idx = yy * w + xx;
            y[idx] = to_u8(l);
            cb[idx] = to_u8(b);
            cr[idx] = to_u8(r);
        }
    }
    YcbcrFrame::new(
        info,
        [
            Plane::with_data(w, h, y).unwrap(),
            Plane::with_data(w, h, cb).unwrap(),
            Plane::with_data(w, h, cr).unwrap(),
        ],
    )
    .unwrap()
}

/// 视频会议/人像画面：带微弱底噪的静态室内背景 + 中央移动人物轮廓与纹理变化。
fn make_talking_head_frame(info: VideoInfo, t: usize) -> YcbcrFrame {
    let w = info.width as usize;
    let h = info.height as usize;
    let mut y = vec![0u8; w * h];
    let mut cb = vec![128u8; w * h];
    let mut cr = vec![128u8; w * h];
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    let cx = 960.0 + (t as f32 * 0.45).sin() * 34.0;
    let cy = 500.0 + (t as f32 * 0.65).cos() * 16.0;

    for yy in 0..h {
        for xx in 0..w {
            let u = xx as f32 / w as f32;
            let v = yy as f32 / h as f32;
            // 静态室内背景（墙面渐变 + 书架线条 + 柔和纹理）
            let mut l = 0.28 + 0.20 * (1.0 - v) + 0.08 * u
                + 0.05 * smooth_noise(xx as f32, yy as f32, 32.0, 5)
                + 0.02 * smooth_noise(xx as f32, yy as f32, 8.0, 13);
            let mut b = 0.52 - 0.06 * u;
            let mut r = 0.48 + 0.06 * v;
            if xx >= 140 && xx < 520 && yy >= 140 && yy < 880 {
                if (yy - 140) % 120 < 8 || xx < 148 || xx >= 512 {
                    l = 0.16;
                }
            }
            // 中央人物头肩椭圆（随帧自然晃动）
            let dx = (xx as f32 - cx) / 185.0;
            let dy = (yy as f32 - cy) / 235.0;
            let sx = (xx as f32 - cx) / 360.0;
            let sy = (yy as f32 - (cy + 360.0)) / 260.0;
            if dx * dx + dy * dy < 1.0 {
                let rad = (1.0 - (dx * dx + dy * dy)).sqrt();
                l = 0.42 + 0.34 * rad + 0.04 * smooth_noise(xx as f32 - cx, yy as f32 - cy, 10.0, 31 + t as u32);
                b = 0.43;
                r = 0.58;
            } else if sx * sx + sy * sy < 1.0 {
                l = 0.24 + 0.12 * smooth_noise(xx as f32 - cx, yy as f32 - cy, 14.0, 41);
                b = 0.58;
                r = 0.44;
            }
            // 轻微 ±1 LSB 摄像头底噪（25% 像素）
            let nr = hash_u32(xx as u32, yy as u32, t as u32 * 19 + 3) & 7;
            let jitter = if nr == 0 { -1.0 / 255.0 } else if nr == 1 { 1.0 / 255.0 } else { 0.0 };
            let idx = yy * w + xx;
            y[idx] = to_u8(l + jitter);
            cb[idx] = to_u8(b);
            cr[idx] = to_u8(r);
        }
    }
    YcbcrFrame::new(
        info,
        [
            Plane::with_data(w, h, y).unwrap(),
            Plane::with_data(w, h, cb).unwrap(),
            Plane::with_data(w, h, cr).unwrap(),
        ],
    )
    .unwrap()
}

/// 网页正常浏览：静止 4 帧 → 快速滚动 5 帧 → 急停静止 6 帧 → 再滚动 5 帧。
fn make_web_browse_frame(desktop: &YcbcrFrame, t: usize) -> YcbcrFrame {
    let w = desktop.info.width as usize;
    let h = desktop.info.height as usize;
    let scroll_px = match t {
        0..=3 => 0usize,
        4..=8 => (t - 3) * 36,
        9..=14 => 5 * 36,
        _ => 5 * 36 + (t - 14) * 44,
    };
    let mut f = desktop.clone();
    // 顶部栏 (0..88) 固定，下方内容区整体滚动
    for c in 0..3 {
        let src = &desktop.planes[c].data;
        let dst = &mut f.planes[c].data;
        for yy in 88..h {
            let sy = 88 + ((yy - 88 + scroll_px) % (h - 88));
            dst[yy * w..(yy + 1) * w].copy_from_slice(&src[sy * w..(sy + 1) * w]);
        }
    }
    f
}

/// 评测普通通用场景：全帧 PSNR、全帧运动补偿前时域误差 `|(Rec[t]-Rec[t-1]) - (Orig[t]-Orig[t-1])|`、最差帧 PSNR。
fn eval_general_scene(name: &str, info: VideoInfo, frames: &[YcbcrFrame], budget: usize) {
    let w = info.width as usize;
    let h = info.height as usize;

    let run = |stateless: bool| -> (f64, f64, f64, f64) {
        let mut enc = Encoder::with_options(
            info,
            EncoderOptions {
                acceleration: Acceleration::Vulkan,
                precision: Precision::Mixed,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dec = Decoder::with_options(
            info,
            DecoderOptions {
                acceleration: Acceleration::Vulkan,
                precision: Precision::Mixed,
                ..Default::default()
            },
        )
        .unwrap();
        let mut psnr_sum = 0.0f64;
        let mut psnr_min = 999.0f64;
        let mut t_sq = 0.0f64;
        let mut t_cnt = 0u64;
        let mut prev_rec: Option<Vec<u8>> = None;
        let mut prev_orig: Option<&[u8]> = None;
        let mut t_samples = Vec::new();

        for frame in frames {
            if stateless {
                enc.reset_sequence();
                dec.reset();
            }
            let enc_f = enc.encode(frame, budget).unwrap();
            assert!(enc_f.is_within_budget());
            let bs = enc_f.to_bitstream();
            dec.push_packet(&bs).unwrap();
            let rec = dec.take_frame(false).unwrap().unwrap();
            let oy = &frame.planes[0].data;
            let ry = &rec.planes[0].data;
            let mut mse = 0.0f64;
            for i in 0..(w * h) {
                let d = ry[i] as f64 - oy[i] as f64;
                mse += d * d;
            }
            let p = if mse <= 1e-12 {
                99.0
            } else {
                10.0 * (255.0 * 255.0 / (mse / (w * h) as f64)).log10()
            };
            psnr_sum += p;
            psnr_min = psnr_min.min(p);

            if let (Some(pr), Some(po)) = (&prev_rec, prev_orig) {
                for i in 0..(w * h) {
                    let te = ((ry[i] as i32 - pr[i] as i32) - (oy[i] as i32 - po[i] as i32)).abs() as f64;
                    t_sq += te * te;
                    t_cnt += 1;
                    if (i & 7) == 0 {
                        t_samples.push(te);
                    }
                }
            }
            prev_rec = Some(ry.clone());
            prev_orig = Some(oy.as_slice());
        }
        t_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let tp99 = t_samples[(t_samples.len() * 99 / 100).min(t_samples.len() - 1)];
        (psnr_sum / frames.len() as f64, psnr_min, (t_sq / t_cnt as f64).sqrt(), tp99)
    };

    let (bp, bmin, btr, b99) = run(true);
    let (hp, hmin, htr, h99) = run(false);
    let dtr = 100.0 * (htr - btr) / btr.max(1e-9);
    println!(
        "{:<24} | avgPSNR: {:.2}->{:.2} ({:+.2} dB) | minPSNR: {:.2}->{:.2} ({:+.2} dB) | full tRMSE: {:.3}->{:.3} ({:+.1}%) | tP99: {:.0}->{:.0}",
        name,
        bp,
        hp,
        hp - bp,
        bmin,
        hmin,
        hmin - bmin,
        btr,
        htr,
        dtr,
        b99,
        h99,
    );
}

fn main() {
    let info = VideoInfo::new(1920, 1080, ChromaSubsampling::Chroma444);
    let desktop = make_static_desktop(info);
    let n = 20usize;
    let mbps_to_bytes = |m: f64| (m * 1_000_000.0 / 8.0 / 60.0).round() as usize;

    println!("== Type-B Flicker Dedicated Benchmark (1080p 4:4:4, 20 frames, Vulkan Mixed) ==");
    println!("   [Baseline (stateless) -> Hierarchical (L1-L4:+2/-1@8% + L0:+1/-1@3%)]");

    // 1) 静态桌面 + 右侧画中画视频窗口（复杂度平滑起伏），分别测 80M / 120M
    let pip_frames: Vec<YcbcrFrame> = (0..n).map(|t| overlay_pip_video(&desktop, t)).collect();
    run_pair(
        "desktop_pip_80M",
        info,
        &pip_frames,
        &vec![mbps_to_bytes(80.0); n],
        (64, 64, 1344, 1024),
    );
    run_pair(
        "desktop_pip_120M",
        info,
        &pip_frames,
        &vec![mbps_to_bytes(120.0); n],
        (64, 64, 1344, 1024),
    );

    // 2) 静态桌面 + 码控带宽抖动（±10% 与 ±18% 周期波动，模拟真实拥塞控制呼吸效应）
    let static_frames: Vec<YcbcrFrame> = vec![desktop.clone(); n];
    let jitter_10: Vec<usize> = (0..n)
        .map(|t| mbps_to_bytes(100.0 * (1.0 + 0.10 * ((t as f64) * 0.7).sin())))
        .collect();
    let jitter_18: Vec<usize> = (0..n)
        .map(|t| mbps_to_bytes(100.0 * (1.0 + 0.18 * ((t as f64) * 0.7).sin())))
        .collect();
    run_pair(
        "static_bw_jitter_10%",
        info,
        &static_frames,
        &jitter_10,
        (64, 64, 1856, 1024),
    );
    run_pair(
        "static_bw_jitter_18%",
        info,
        &static_frames,
        &jitter_18,
        (64, 64, 1856, 1024),
    );

    // 3) 静态桌面 + ±1 LSB 采集底噪（80M / 120M）
    let noise_frames: Vec<YcbcrFrame> = (0..n).map(|t| add_sensor_jitter(&desktop, t)).collect();
    run_pair(
        "static_sensor_1lsb_80M",
        info,
        &noise_frames,
        &vec![mbps_to_bytes(80.0); n],
        (64, 64, 1856, 1024),
    );
    run_pair(
        "static_sensor_1lsb_120M",
        info,
        &noise_frames,
        &vec![mbps_to_bytes(120.0); n],
        (64, 64, 1856, 1024),
    );

    println!("\n== Ordinary General Scenes Benchmark (1080p 4:4:4, 20 frames, Vulkan Mixed) ==");
    println!("   [Baseline (stateless) -> Hierarchical (L1-L4:+2/-1@8% + L0:+1/-1@3%)]");
    let game_frames: Vec<YcbcrFrame> = (0..n).map(|t| make_game_hud_frame(info, t)).collect();
    eval_general_scene("game_3d_hud_80M", info, &game_frames, mbps_to_bytes(80.0));
    eval_general_scene("game_3d_hud_120M", info, &game_frames, mbps_to_bytes(120.0));

    let cam_frames: Vec<YcbcrFrame> = (0..n).map(|t| make_talking_head_frame(info, t)).collect();
    eval_general_scene("talking_head_cam_80M", info, &cam_frames, mbps_to_bytes(80.0));
    eval_general_scene("talking_head_cam_120M", info, &cam_frames, mbps_to_bytes(120.0));

    let web_frames: Vec<YcbcrFrame> = (0..n).map(|t| make_web_browse_frame(&desktop, t)).collect();
    eval_general_scene("web_scroll_stop_80M", info, &web_frames, mbps_to_bytes(80.0));
    eval_general_scene("web_scroll_stop_120M", info, &web_frames, mbps_to_bytes(120.0));

    // 频繁硬切镜头：每 4 帧在 桌面/游戏/人像/高复杂度画中画 间硬切（专门检验切镜头首帧有无滞回拖尾/画质暴跌）
    let cut_frames: Vec<YcbcrFrame> = (0..n)
        .map(|t| match (t / 4) % 4 {
            0 => desktop.clone(),
            1 => make_game_hud_frame(info, t),
            2 => make_talking_head_frame(info, t),
            _ => overlay_pip_video(&desktop, t),
        })
        .collect();
    eval_general_scene("scene_cuts_every4f_80M", info, &cut_frames, mbps_to_bytes(80.0));
    eval_general_scene("scene_cuts_every4f_120M", info, &cut_frames, mbps_to_bytes(120.0));
}
