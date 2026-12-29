//! 量化死区与重建偏置效果专项评测工具：
//! 测量 Y-PSNR、强边缘吉布斯振铃过冲（Edge Overshoot / Edge RMSE）
//! 与慢速运动下的时域崩跳闪烁（tRMSE / tP99 / tMax），覆盖 Intra 与 TDC 模式。

use uulan_pyrowave::bitstream::BlockHeader;
use uulan_pyrowave::dwt::{forward_component, Band};
use uulan_pyrowave::geometry::Geometry;
use uulan_pyrowave::quant::scale::{base_quant_code, decode_quant, decode_quant_scale};
use uulan_pyrowave::{
    Acceleration, ChromaSubsampling, Decoder, DecoderOptions, Encoder, EncoderOptions, Plane,
    TdcConfig, VideoInfo, YcbcrFrame,
};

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

#[derive(Clone, Copy)]
enum Scene {
    /// 强边缘阶跃 + 斜线 + 类文字笔画 + 亚像素缓慢平移（同时测吉布斯振铃过冲与边缘崩跳）。
    SharpEdgePan,
    /// 类桌面 UI 慢漂移（高对比文字、标题栏、按钮、平滑底色）。
    DesktopScroll,
    /// 自然渐变 + 低幅细纹理 + 缓慢移动（测纹理系数在死区阈值上下摆动的时域闪烁）。
    FineTexturePan,
    /// 真实感连续频谱自然画面（多尺度 1/f 细节 + 柔和/锐利混合边缘 + 多对比度物体 + 亚像素平移）。
    RealisticPhotoPan,
    /// 真实感抗锯齿远程桌面（多灰阶卡片、抗锯齿文字笔画、阴影渐变、细图标 + 慢速滚动）。
    RealisticUiPan,
}

impl Scene {
    fn name(self) -> &'static str {
        match self {
            Scene::SharpEdgePan => "sharp_edge_pan",
            Scene::DesktopScroll => "desktop_scroll",
            Scene::FineTexturePan => "fine_texture_pan",
            Scene::RealisticPhotoPan => "real_photo_pan",
            Scene::RealisticUiPan => "real_ui_pan",
        }
    }
}

fn make_scene_frame(info: VideoInfo, t: u32, scene: Scene) -> YcbcrFrame {
    let w = info.width as usize;
    let h = info.height as usize;
    let (cw, ch) = info.chroma_dimensions();
    let (cw, ch) = (cw as usize, ch as usize);
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;

    let mut y = vec![0u8; w * h];
    let shift = t as f32 * 0.35; // 亚像素缓慢平移，刻意激发小波高频系数在 Δ_q 上下微幅摆动

    match scene {
        Scene::SharpEdgePan => {
            for yy in 0..h {
                for xx in 0..w {
                    let fx = xx as f32 - shift;
                    let fy = yy as f32 - shift * 0.5;
                    let mut l = 0.85f32;
                    // 大块锐利黑白阶跃矩形（平坦底色 + 强边缘，易于直接观测吉布斯振铃过冲）
                    if fx > 80.0 && fx < 420.0 && fy > 60.0 && fy < 300.0 {
                        l = 0.12;
                    }
                    // 一组高对比度斜边条纹
                    let diag = fx * 0.7 + fy * 0.714;
                    if fx > 480.0 && fx < 900.0 && fy > 60.0 && fy < 460.0 {
                        let period = diag.rem_euclid(48.0);
                        l = if period < 24.0 { 0.90 } else { 0.10 };
                    }
                    // 细笔画类文字格（高密度锐边）
                    if fx > 80.0 && fx < 900.0 && fy > 500.0 && fy < 980.0 {
                        let gy = (fy - 500.0) as usize;
                        let gx = (fx - 80.0) as usize;
                        let row_in_line = gy % 28;
                        let line = gy / 28;
                        let cell = gx / 14;
                        let col_in_cell = gx % 14;
                        if row_in_line >= 4 && row_in_line < 20 && col_in_cell >= 2 && col_in_cell < 11 {
                            let hval = hash_noise(cell, line, 42);
                            if hval > -0.15 {
                                let stroke = (row_in_line == 4 || row_in_line == 11 || col_in_cell == 2 || col_in_cell == 10)
                                    || ((row_in_line + col_in_cell) % 5 == 0 && hval > 0.1);
                                if stroke {
                                    l = 0.08;
                                }
                            }
                        }
                    }
                    // 右侧加一块中等对比细棋盘/斜纹
                    if fx > 960.0 && fx < 1840.0 && fy > 60.0 && fy < 980.0 {
                        let v1 = ((fx * 0.19).sin() * (fy * 0.23).cos()) * 0.18;
                        let edge = if ((fx as i32 / 64) + (fy as i32 / 64)) % 2 == 0 {
                            0.72
                        } else {
                            0.28
                        };
                        l = edge + v1;
                    }
                    y[yy * w + xx] = to_u8(l);
                }
            }
        }
        Scene::DesktopScroll => {
            let dy = t as f32 * 0.6;
            for yy in 0..h {
                for xx in 0..w {
                    let u = xx as f32 / w as f32;
                    let v = (yy as f32 + dy) / h as f32;
                    let mut l = 0.82f32;
                    let wx0 = 0.08 + 0.002 * (t as f32 * 0.4).sin();
                    let wy0 = 0.08;
                    let wx1 = 0.92;
                    let wy1 = 0.94;
                    let vn = yy as f32 / h as f32;
                    if u > wx0 && u < wx1 && vn > wy0 && vn < wy1 {
                        l = 0.96;
                        if vn < wy0 + 0.045 {
                            l = 0.18;
                        } else {
                            let rel = v - wy0;
                            let row = (rel / 0.032) as usize;
                            if (rel % 0.032) < 0.014 {
                                let cell = (u * 120.0) as usize;
                                if hash_noise(cell, row, 7) > 0.15 {
                                    l = 0.15;
                                }
                            }
                        }
                    }
                    y[yy * w + xx] = to_u8(l);
                }
            }
        }
        Scene::FineTexturePan => {
            for yy in 0..h {
                for xx in 0..w {
                    let fx = xx as f32 - shift * 0.8;
                    let fy = yy as f32 - shift * 0.4;
                    let u = xx as f32 / w as f32;
                    let v = yy as f32 / h as f32;
                    let mut l = 0.20 + 0.50 * u + 0.12 * v;
                    // 多尺度柔和细纹理 + 低幅高频正弦波（极易在量化死区阈值附近摆动）
                    l += 0.055 * (fx * 0.17 + fy * 0.09).sin();
                    l += 0.032 * (fx * 0.43).sin() * (fy * 0.37).cos();
                    l += 0.022 * (fx * 0.85 - fy * 0.61).sin();
                    // 若干高对比小圆斑
                    let cx = (fx.rem_euclid(160.0) - 80.0) / 22.0;
                    let cy = (fy.rem_euclid(160.0) - 80.0) / 22.0;
                    let r2 = cx * cx + cy * cy;
                    if r2 < 1.0 {
                        l = (l + 0.35 * (1.0 - r2)).min(0.95);
                    }
                    y[yy * w + xx] = to_u8(l);
                }
            }
        }
        Scene::RealisticPhotoPan => {
            // 2D 平滑值噪声，模拟连续 1/f 自然图像频谱（产生真实 GGD α∈[0.5,0.9] 小波高频分布）
            let smooth_noise = |x: f32, y: f32, scale: f32, seed: u32| -> f32 {
                let sx = x / scale;
                let sy = y / scale;
                let ix = sx.floor() as i32;
                let iy = sy.floor() as i32;
                let fx = sx - ix as f32;
                let fy = sy - iy as f32;
                let ux = fx * fx * (3.0 - 2.0 * fx);
                let uy = fy * fy * (3.0 - 2.0 * fy);
                let n00 = hash_noise(ix as usize, iy as usize, seed);
                let n10 = hash_noise((ix + 1) as usize, iy as usize, seed);
                let n01 = hash_noise(ix as usize, (iy + 1) as usize, seed);
                let n11 = hash_noise((ix + 1) as usize, (iy + 1) as usize, seed);
                let a = n00 + (n10 - n00) * ux;
                let b = n01 + (n11 - n01) * ux;
                a + (b - a) * uy
            };
            for yy in 0..h {
                for xx in 0..w {
                    let fx = xx as f32 - shift * 0.7;
                    let fy = yy as f32 - shift * 0.35;
                    let u = xx as f32 / w as f32;
                    let v = yy as f32 / h as f32;
                    // 天空/地面大尺度光照渐变
                    let mut l = 0.25 + 0.38 * (1.0 - v) + 0.12 * u;
                    // 多尺度 1/f 自然分形纹理（64 -> 16 -> 5 -> 2 像素）
                    l += 0.22 * smooth_noise(fx, fy, 64.0, 11);
                    l += 0.11 * smooth_noise(fx, fy, 16.0, 23);
                    l += 0.055 * smooth_noise(fx, fy, 5.0, 37);
                    l += 0.025 * smooth_noise(fx, fy, 2.0, 53);
                    // 不同对比度的自然物体轮廓（柔和边缘 + 锐利建筑轮廓混合）
                    let bx = (fx - 260.0).rem_euclid(520.0);
                    let by = fy - 220.0;
                    if bx > 80.0 && bx < 240.0 && by > 0.0 && by < 560.0 {
                        let edge_aa = ((bx - 80.0).min(240.0 - bx) * 0.8).clamp(0.0, 1.0);
                        let shade = 0.18 + 0.15 * ((fx / 520.0).floor().sin().abs());
                        l = l * (1.0 - edge_aa) + (shade + 0.04 * smooth_noise(fx, fy, 4.0, 71)) * edge_aa;
                    }
                    // 圆形高光物体（多方向连续法线边缘）
                    let dx = fx - 1350.0;
                    let dy = fy - 480.0;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist < 210.0 {
                        let aa = ((210.0 - dist) * 0.7).clamp(0.0, 1.0);
                        let sphere = 0.20 + 0.65 * (1.0 - (dist / 210.0).powi(2)).sqrt();
                        l = l * (1.0 - aa) + sphere * aa;
                    }
                    y[yy * w + xx] = to_u8(l);
                }
            }
        }
        Scene::RealisticUiPan => {
            // 真实感抗锯齿桌面 UI：不同对比度窗口、卡片阴影、多灰阶抗锯齿文字与细线
            let dy = t as f32 * 0.45;
            for yy in 0..h {
                for xx in 0..w {
                    let fx = xx as f32;
                    let fy = yy as f32 + dy;
                    let u = xx as f32 / w as f32;
                    let v = yy as f32 / h as f32;
                    // 柔和壁纸渐变
                    let mut l = 0.16 + 0.14 * u + 0.10 * v + 0.03 * (u * 9.0 + v * 7.0).sin();
                    // 左侧深色侧边栏 + 右侧浅色编辑器区
                    if xx >= 60 && xx < 1860 && yy >= 50 && yy < 1030 {
                        if xx < 360 {
                            l = 0.15;
                        } else {
                            l = 0.94;
                        }
                        // 顶部标题栏
                        if yy < 96 {
                            l = 0.22;
                        } else if xx >= 360 {
                            // 卡片区：不同灰度的子面板 + 1px 细边框
                            let card_y = (fy - 110.0).rem_euclid(260.0);
                            if xx >= 400 && xx < 1820 && card_y >= 12.0 && card_y < 240.0 {
                                l = 0.98;
                                // 柔和阴影/边框
                                if card_y < 14.0 || card_y >= 238.0 || xx < 402 || xx >= 1818 {
                                    l = 0.78;
                                }
                                // 抗锯齿文本行（混合深黑主文、中灰副文、浅灰注释）
                                let row_y = card_y - 24.0;
                                if row_y >= 0.0 && row_y < 192.0 {
                                    let line = (row_y / 24.0) as usize;
                                    let ly = row_y % 24.0;
                                    let cell = ((fx - 420.0) / 11.0).floor() as i32;
                                    let lx = (fx - 420.0).rem_euclid(11.0);
                                    if cell >= 0 && cell < 120 && ly >= 4.0 && ly <= 17.0 && lx >= 1.5 && lx <= 9.0 {
                                        let h1 = hash_noise(cell as usize, line + ((fy - 110.0) / 260.0) as usize * 10, 91);
                                        if h1 > -0.15 {
                                            // 根据行号变化对比度（主文/副文/注释）
                                            let ink = match line % 3 {
                                                0 => 0.12,
                                                1 => 0.35,
                                                _ => 0.52,
                                            };
                                            // 模拟亚像素抗锯齿笔画覆盖率
                                            let d_h = (ly - 5.0).abs().min((ly - 11.0).abs()).min((ly - 16.0).abs());
                                            let d_v = (lx - 2.5).abs().min((lx - 8.0).abs());
                                            let dist = d_h.min(d_v);
                                            let cov = (1.15 - dist * 0.85).clamp(0.0, 1.0);
                                            l = l * (1.0 - cov) + ink * cov;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    y[yy * w + xx] = to_u8(l);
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
            cb[yy * cw + xx] = to_u8(0.5 + 0.12 * (u * 6.0 + t as f32 * 0.08).sin());
            cr[yy * cw + xx] = to_u8(0.5 + 0.12 * (v * 6.0 - t as f32 * 0.06).cos());
        }
    }

    YcbcrFrame::new(
        info,
        [
            Plane::with_data(w, h, y).unwrap(),
            Plane::with_data(cw, ch, cb).unwrap(),
            Plane::with_data(cw, ch, cr).unwrap(),
        ],
    )
    .unwrap()
}

struct Metrics {
    psnr_y: f64,
    edge_rmse: f64,
    overshoot_p99: f64,
    overshoot_max: f64,
    ringing_flat_rmse: f64,
    temporal_rmse: f64,
    temporal_p99: f64,
    temporal_max: f64,
    actual_mbps: f64,
    detail_q_hist: [usize; 16],
}

fn eval_sequence(
    info: VideoInfo,
    scene: Scene,
    target_mbps: f64,
    frames: usize,
    tdc: bool,
    accel: Acceleration,
) -> Metrics {
    let fps = 60.0;
    let target_bytes = (target_mbps * 1_000_000.0 / 8.0 / fps).round() as usize;
    let geometry = Geometry::new(info).unwrap();

    let mut enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: accel,
            tdc: if tdc {
                TdcConfig::enabled()
            } else {
                TdcConfig::default()
            },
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

    let mut origs: Vec<Plane> = Vec::with_capacity(frames);
    let mut recs: Vec<Plane> = Vec::with_capacity(frames);
    let mut total_bytes = 0usize;
    let mut detail_q_hist = [0usize; 16];

    for t in 0..frames as u32 {
        let frame = make_scene_frame(info, t, scene);
        let encoded = enc.encode(&frame, target_bytes).unwrap();
        total_bytes += encoded.size_bytes();

        // 统计高频细节子带块实际选出的 RDO 截断档位 q
        for blk in &encoded.blocks {
            if let Ok(hdr) = BlockHeader::from_bytes(&blk.bytes) {
                if hdr.ballot == 0 {
                    continue;
                }
                let bi = hdr.block_index as usize;
                let bl = &geometry.bands[geometry.blocks32[bi].band as usize];
                if bl.band != 0 {
                    let base = base_quant_code(bl.level, bl.component, bl.band);
                    let base_e = (base >> 3) as i32;
                    let cur_e = (hdr.quant_code >> 3) as i32;
                    let q = (base_e - cur_e).clamp(0, 15) as usize;
                    detail_q_hist[q] += 1;
                }
            }
        }

        let bs = encoded.to_bitstream();
        dec.push_packet(&bs).unwrap();
        let decoded = dec.take_frame(false).unwrap().unwrap();
        origs.push(frame.planes[0].clone());
        recs.push(decoded.planes[0].clone());
    }

    let w = info.width as usize;
    let h = info.height as usize;

    let mut mse_sum = 0.0f64;
    let mut edge_sq_sum = 0.0f64;
    let mut edge_cnt = 0usize;
    let mut ring_sq_sum = 0.0f64;
    let mut ring_cnt = 0usize;
    let mut overshoots: Vec<f64> = Vec::new();
    let mut overshoot_max = 0.0f64;

    for f in 0..frames {
        let o = &origs[f].data;
        let r = &recs[f].data;
        for i in 0..o.len() {
            let d = r[i] as f64 - o[i] as f64;
            mse_sum += d * d;
        }
        // 空间边缘/过冲分析（跳过 4 像素外框）
        for yy in 4..(h - 4) {
            for xx in 4..(w - 4) {
                let idx = yy * w + xx;
                let ov = o[idx] as i32;
                let rv = r[idx] as i32;
                // 3x3 局部梯度
                let gx = (o[idx + 1] as i32 - o[idx - 1] as i32).abs();
                let gy = (o[idx + w] as i32 - o[idx - w] as i32).abs();
                let grad = gx.max(gy);

                // 9x9 窗口内的原图最大/最小值，判断是否邻近强边缘
                let mut near_edge = false;
                if grad >= 40 {
                    near_edge = true;
                } else {
                    // 检查距离 1..=4 像素是否有强跳变（振铃主要出现在强边缘外侧 1..4 像素的平坦区）
                    for d in 1..=4usize {
                        if (o[idx + d] as i32 - ov).abs() >= 60
                            || (o[idx - d] as i32 - ov).abs() >= 60
                            || (o[idx + d * w] as i32 - ov).abs() >= 60
                            || (o[idx - d * w] as i32 - ov).abs() >= 60
                        {
                            near_edge = true;
                            break;
                        }
                    }
                }

                if near_edge {
                    let err = (rv - ov) as f64;
                    edge_sq_sum += err * err;
                    edge_cnt += 1;

                    // 局部 3x3 原图极值，超出局部极值的部分就是真正的过冲/下冲（吉布斯振铃）
                    let mut lo = 255i32;
                    let mut hi = 0i32;
                    for dy in -1i32..=1 {
                        let row = (yy as i32 + dy) as usize * w;
                        for dx in -1i32..=1 {
                            let p = o[row + (xx as i32 + dx) as usize] as i32;
                            lo = lo.min(p);
                            hi = hi.max(p);
                        }
                    }
                    let over = if rv > hi {
                        (rv - hi) as f64
                    } else if rv < lo {
                        (lo - rv) as f64
                    } else {
                        0.0
                    };
                    overshoots.push(over);
                    if over > overshoot_max {
                        overshoot_max = over;
                    }
                    // 强边缘旁的平坦区（grad <= 2）：纯振铃波纹能量
                    if grad <= 2 {
                        ring_sq_sum += err * err;
                        ring_cnt += 1;
                    }
                }
            }
        }
    }

    overshoots.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let overshoot_p99 = if overshoots.is_empty() {
        0.0
    } else {
        overshoots[(overshoots.len() * 99 / 100).min(overshoots.len() - 1)]
    };

    // 时域崩跳/闪烁指标：|(Rec[t] - Rec[t-1]) - (Orig[t] - Orig[t-1])|
    let mut t_sq_sum = 0.0f64;
    let mut t_cnt = 0usize;
    let mut t_errs: Vec<f64> = Vec::new();
    let mut t_max = 0.0f64;
    for f in 1..frames {
        let o0 = &origs[f - 1].data;
        let o1 = &origs[f].data;
        let r0 = &recs[f - 1].data;
        let r1 = &recs[f].data;
        for i in 0..o0.len() {
            let d_orig = o1[i] as f64 - o0[i] as f64;
            let d_rec = r1[i] as f64 - r0[i] as f64;
            let te = (d_rec - d_orig).abs();
            t_sq_sum += te * te;
            t_cnt += 1;
            if te > t_max {
                t_max = te;
            }
            // 下采样 1/4 加速排序算 p99
            if (i & 3) == 0 {
                t_errs.push(te);
            }
        }
    }
    t_errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let temporal_p99 = if t_errs.is_empty() {
        0.0
    } else {
        t_errs[(t_errs.len() * 99 / 100).min(t_errs.len() - 1)]
    };

    let mse = mse_sum / (frames * w * h) as f64;
    let psnr_y = if mse <= 1e-12 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    };

    Metrics {
        psnr_y,
        edge_rmse: if edge_cnt > 0 {
            (edge_sq_sum / edge_cnt as f64).sqrt()
        } else {
            0.0
        },
        overshoot_p99,
        overshoot_max,
        ringing_flat_rmse: if ring_cnt > 0 {
            (ring_sq_sum / ring_cnt as f64).sqrt()
        } else {
            0.0
        },
        temporal_rmse: if t_cnt > 0 {
            (t_sq_sum / t_cnt as f64).sqrt()
        } else {
            0.0
        },
        temporal_p99,
        temporal_max: t_max,
        actual_mbps: (total_bytes as f64 / frames as f64) * 8.0 * fps / 1_000_000.0,
        detail_q_hist,
    }
}

fn measure_empirical_centroids(info: VideoInfo, scene: Scene, target_mbps: f64) {
    let fps = 60.0;
    let target_bytes = (target_mbps * 1_000_000.0 / 8.0 / fps).round() as usize;
    let geometry = Geometry::new(info).unwrap();
    let frame = make_scene_frame(info, 2, scene);

    let mut enc = Encoder::with_options(
        info,
        EncoderOptions {
            acceleration: Acceleration::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let encoded = enc.encode(&frame, target_bytes).unwrap();

    // 对原图 Y 分量做前向 DWT
    let comp = geometry.component(0);
    let mut padded = vec![0.0f32; comp.aligned_width * comp.aligned_height];
    let yp = &frame.planes[0];
    for row in 0..comp.aligned_height {
        let sy = row.min(yp.height - 1);
        for col in 0..comp.aligned_width {
            let sx = col.min(yp.width - 1);
            padded[row * comp.aligned_width + col] = yp.data[sy * yp.width + sx] as f32 / 255.0 - 0.5;
        }
    }
    let band0 = Band::from_data(comp.aligned_width, comp.aligned_height, padded).unwrap();
    let wave = forward_component(&band0, comp).unwrap();

    // 统计 [level][m_bucket]: (sum_frac, count), m_bucket: 0=>m==1, 1=>m==2, 2=>m in 3..7, 3=>m>=8
    let mut detail_sum = [[0.0f64; 4]; 5];
    let mut detail_cnt = [[0u64; 4]; 5];
    let mut ll_sum = [0.0f64; 4];
    let mut ll_cnt = [0u64; 4];

    for blk in &encoded.blocks {
        let Ok(hdr) = BlockHeader::from_bytes(&blk.bytes) else { continue };
        if hdr.ballot == 0 {
            continue;
        }
        let bi = hdr.block_index as usize;
        let layout = &geometry.blocks32[bi];
        let bl = &geometry.bands[layout.band as usize];
        if bl.component != 0 {
            continue;
        }
        let level_w = wave.level(bl.level);
        let plane = match bl.band {
            0 => level_w.ll.as_ref().unwrap(),
            1 => &level_w.hl,
            2 => &level_w.lh,
            _ => &level_w.hh,
        };
        let block_scale = decode_quant(hdr.quant_code);
        let num_active = hdr.ballot.count_ones() as usize;
        let qscale_start = 8 + 2 * num_active;
        let mut rank = 0usize;
        for slot in 0..16usize {
            if ((hdr.ballot >> slot) & 1) == 0 {
                continue;
            }
            let qs_byte = blk.bytes[qscale_start + rank];
            rank += 1;
            let scale = block_scale * decode_quant_scale(qs_byte >> 4);
            let inv_scale = 1.0 / scale;
            let sx0 = (4 * layout.x + (slot as u32 & 3)) as usize * 8;
            let sy0 = (4 * layout.y + (slot as u32 >> 2)) as usize * 8;
            for ly in 0..8usize {
                let py = sy0 + ly;
                if py >= plane.height { continue; }
                for lx in 0..8usize {
                    let px = sx0 + lx;
                    if px >= plane.width { continue; }
                    let abs_v = plane.data[py * plane.width + px].abs() * inv_scale;
                    let m = abs_v.trunc() as u32;
                    if m == 0 { continue; }
                    let frac = (abs_v - m as f32) as f64;
                    let mb = if m == 1 { 0 } else if m == 2 { 1 } else if m <= 7 { 2 } else { 3 };
                    if bl.band == 0 {
                        ll_sum[mb] += frac;
                        ll_cnt[mb] += 1;
                    } else {
                        detail_sum[bl.level][mb] += frac;
                        detail_cnt[bl.level][mb] += 1;
                    }
                }
            }
        }
    }

    println!("\n--- Empirical Centroids E[|v|/Δ - m] for {} @ {}M ---", scene.name(), target_mbps);
    println!("  LL4 : m=1:{:.3}({}), m=2:{:.3}({}), m=3..7:{:.3}({}), m>=8:{:.3}({})",
        ll_sum[0]/ll_cnt[0].max(1) as f64, ll_cnt[0],
        ll_sum[1]/ll_cnt[1].max(1) as f64, ll_cnt[1],
        ll_sum[2]/ll_cnt[2].max(1) as f64, ll_cnt[2],
        ll_sum[3]/ll_cnt[3].max(1) as f64, ll_cnt[3],
    );
    for l in 0..5 {
        println!("  Det L{l}: m=1:{:.3}({}), m=2:{:.3}({}), m=3..7:{:.3}({}), m>=8:{:.3}({})",
            detail_sum[l][0]/detail_cnt[l][0].max(1) as f64, detail_cnt[l][0],
            detail_sum[l][1]/detail_cnt[l][1].max(1) as f64, detail_cnt[l][1],
            detail_sum[l][2]/detail_cnt[l][2].max(1) as f64, detail_cnt[l][2],
            detail_sum[l][3]/detail_cnt[l][3].max(1) as f64, detail_cnt[l][3],
        );
    }
}

fn main() {
    if std::env::args().any(|a| a == "--centroids") {
        let info = VideoInfo::new(1920, 1080, ChromaSubsampling::Chroma444);
        measure_empirical_centroids(info, Scene::RealisticPhotoPan, 80.0);
        measure_empirical_centroids(info, Scene::RealisticPhotoPan, 160.0);
        measure_empirical_centroids(info, Scene::RealisticUiPan, 80.0);
        measure_empirical_centroids(info, Scene::RealisticUiPan, 160.0);
        return;
    }
    let accel = match std::env::var("PYROWAVE_ACCEL").as_deref() {
        Ok("cpu") => Acceleration::Cpu,
        Ok("vulkan") => Acceleration::Vulkan,
        _ => Acceleration::Cpu,
    };
    let info = VideoInfo::new(1920, 1080, ChromaSubsampling::Chroma444);
    let frames = 10usize;

    println!("== PyroWave Quant/Dequant Quality & Flicker Evaluation (1080p 4:4:4, {frames} frames, accel={accel:?}) ==");
    println!(
        "{:<18} {:<5} {:>6} {:>7} {:>7} {:>8} {:>7} {:>7} {:>8} {:>7} {:>7} {:>7}  q_dist(q0..q5)",
        "scene", "mode", "tgtM", "actM", "Y-PSNR", "edgeRMS", "ringRMS", "ovP99", "ovMax", "tRMSE", "tP99", "tMax"
    );

    let cases = [
        (Scene::RealisticPhotoPan, false, 80.0),
        (Scene::RealisticPhotoPan, false, 160.0),
        (Scene::RealisticPhotoPan, true, 80.0),
        (Scene::RealisticUiPan, false, 80.0),
        (Scene::RealisticUiPan, false, 160.0),
        (Scene::RealisticUiPan, true, 80.0),
        (Scene::DesktopScroll, false, 120.0),
        (Scene::SharpEdgePan, false, 160.0),
        (Scene::FineTexturePan, false, 80.0),
    ];

    for (scene, tdc, mbps) in cases {
        let m = eval_sequence(info, scene, mbps, frames, tdc, accel);
        let q_tot: usize = m.detail_q_hist.iter().sum();
        let q_str = if q_tot > 0 {
            format!(
                "q0:{:.0}% q1:{:.0}% q2:{:.0}% q3:{:.0}% q4+:{:.0}%",
                100.0 * m.detail_q_hist[0] as f64 / q_tot as f64,
                100.0 * m.detail_q_hist[1] as f64 / q_tot as f64,
                100.0 * m.detail_q_hist[2] as f64 / q_tot as f64,
                100.0 * m.detail_q_hist[3] as f64 / q_tot as f64,
                100.0 * m.detail_q_hist[4..].iter().sum::<usize>() as f64 / q_tot as f64,
            )
        } else {
            "-".to_string()
        };
        println!(
            "{:<18} {:<5} {:>6.0} {:>7.1} {:>7.2} {:>8.3} {:>7.3} {:>7.1} {:>8.1} {:>7.3} {:>7.1} {:>7.1}  {}",
            scene.name(),
            if tdc { "TDC" } else { "Intra" },
            mbps,
            m.actual_mbps,
            m.psnr_y,
            m.edge_rmse,
            m.ringing_flat_rmse,
            m.overshoot_p99,
            m.overshoot_max,
            m.temporal_rmse,
            m.temporal_p99,
            m.temporal_max,
            q_str
        );
    }
}
