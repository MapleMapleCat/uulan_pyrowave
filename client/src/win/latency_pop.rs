//! Live latency breakdown dropdown: an owned, non-activating popup under the latency
//! item in the title bar (or the fullscreen floating bar) showing the 4-stage pipeline
//! (Encode -> Transfer -> Decode -> Render) and each stage's sub-timings, refreshed every second.

use super::*;
use chrome::{fill, paint_buffered, rgb, round_fill, round_frame, text};

const LAT_CLASS: windows::core::PCWSTR = w!("uulan.lat");

/// Logical px.
const POP_W: f32 = 344.0;
const PAD_X: f32 = 14.0;
const PAD_Y: f32 = 12.0;
const RADIUS: f32 = 10.0;
const HEADER_H: f32 = 22.0;
const BAR_GAP: f32 = 7.0;
const BAR_H: f32 = 7.0;
const SEP_PAD: f32 = 9.0;
const STAGE_H: f32 = 21.0;
const SUB_H: f32 = 18.0;
const STAGE_GAP: f32 = 6.0;
const FOOT_H: f32 = 18.0;

#[derive(Clone, Copy)]
struct PopPal {
    bg: COLORREF,
    border: COLORREF,
    sep: COLORREF,
    track: COLORREF,
    text: COLORREF,
    dim: COLORREF,
    accent: COLORREF,
    c_enc: COLORREF,
    c_xfer: COLORREF,
    c_dec: COLORREF,
    c_ren: COLORREF,
}

const POP_DARK: PopPal = PopPal {
    bg: rgb(32, 32, 32),
    border: rgb(78, 78, 78),
    sep: rgb(56, 56, 56),
    track: rgb(54, 54, 54),
    text: rgb(238, 238, 238),
    dim: rgb(158, 158, 158),
    accent: rgb(96, 205, 255),
    c_enc: rgb(88, 172, 255),
    c_xfer: rgb(64, 208, 152),
    c_dec: rgb(245, 180, 68),
    c_ren: rgb(190, 138, 255),
};

const POP_LIGHT: PopPal = PopPal {
    bg: rgb(250, 250, 250),
    border: rgb(206, 206, 206),
    sep: rgb(228, 228, 228),
    track: rgb(226, 226, 226),
    text: rgb(27, 27, 27),
    dim: rgb(104, 104, 104),
    accent: rgb(0, 95, 184),
    c_enc: rgb(0, 114, 214),
    c_xfer: rgb(14, 146, 98),
    c_dec: rgb(204, 122, 0),
    c_ren: rgb(130, 74, 212),
};

#[derive(Clone, Debug)]
pub(super) struct LatencyDetail {
    pub has_host_timing: bool,
    pub total_ms: f64,
    pub encode_ms: f64,
    pub transfer_ms: f64,
    pub tx_queue_ms: f64,
    pub tx_pace_ms: f64,
    pub rtt_ms: f64,
    pub reasm_ms: f64,
    pub decode_total_ms: f64,
    pub dec_queue_ms: f64,
    pub dec_exec_ms: f64,
    pub present_ms: f64,
    pub cap_wait_ms: f64,
    pub e2e_avg_ms: f64,
    pub latency_max_ms: f64,
    pub codec_label: String,
    pub decoder_label: String,
    pub vsync: bool,
    pub fps_tag: String,
    pub mbps: f64,
    pub nacks: u64,
    pub dropped: u64,
}

#[derive(Default)]
pub(super) struct LatencyPop {
    wnd: Cell<HWND>,
    open: Cell<bool>,
    size: Cell<(i32, i32)>,
    data: RefCell<Option<LatencyDetail>>,
}

struct StageView {
    title: &'static str,
    color: COLORREF,
    value: String,
    subs: Vec<(String, String)>,
}

fn fmt_ms(v: f64) -> String {
    format!("{v:.2} ms")
}

fn fmt_stage(v: f64, denom: f64) -> String {
    if denom > 0.001 {
        let pct = (v / denom * 100.0).clamp(0.0, 100.0);
        format!("{v:.2} ms ({pct:.0}%)")
    } else {
        format!("{v:.2} ms")
    }
}

fn build_stages(d: &LatencyDetail, pal: &PopPal) -> (Vec<StageView>, Option<(String, String)>) {
    let denom = if d.has_host_timing {
        d.encode_ms + d.transfer_ms + d.decode_total_ms + d.present_ms
    } else {
        d.transfer_ms + d.decode_total_ms + d.present_ms
    };

    let enc = if d.has_host_timing {
        StageView {
            title: "编码 Encode",
            color: pal.c_enc,
            value: fmt_stage(d.encode_ms, denom),
            subs: vec![(format!("前处理与编码（{}）", d.codec_label), fmt_ms(d.encode_ms))],
        }
    } else {
        StageView {
            title: "编码 Encode",
            color: pal.c_enc,
            value: "--".into(),
            subs: vec![("被控端未上报逐帧编码耗时".into(), String::new())],
        }
    };

    let mut xfer_subs = Vec::new();
    if d.has_host_timing {
        xfer_subs.push(("主机发送排队".into(), fmt_ms(d.tx_queue_ms)));
    }
    let one_way = d.rtt_ms * 0.5;
    xfer_subs.push((
        format!("网络单程（RTT {:.1} ms）", d.rtt_ms),
        fmt_ms(one_way),
    ));
    let reasm_label = if d.has_host_timing && d.tx_pace_ms >= 0.05 {
        format!("分片重组 / 重传（平滑 {:.1} ms）", d.tx_pace_ms)
    } else {
        "分片重组 / 重传".into()
    };
    xfer_subs.push((reasm_label, fmt_ms(d.reasm_ms)));
    let xfer = StageView {
        title: "传输 Transfer",
        color: pal.c_xfer,
        value: fmt_stage(d.transfer_ms, denom),
        subs: xfer_subs,
    };

    let dec_exec_label = if d.decoder_label.is_empty() {
        "解码执行".into()
    } else {
        format!("解码执行（{}）", d.decoder_label)
    };
    let dec = StageView {
        title: "解码 Decode",
        color: pal.c_dec,
        value: fmt_stage(d.decode_total_ms, denom),
        subs: vec![
            ("解码队列等待".into(), fmt_ms(d.dec_queue_ms)),
            (dec_exec_label, fmt_ms(d.dec_exec_ms)),
        ],
    };

    let ren = StageView {
        title: "渲染 Render",
        color: pal.c_ren,
        value: fmt_stage(d.present_ms, denom),
        subs: vec![(
            format!("GPU 渲染与上屏（VSync {}）", if d.vsync { "开" } else { "关" }),
            fmt_ms(d.present_ms),
        )],
    };

    let extra_foot = if d.has_host_timing && d.cap_wait_ms > 0.001 {
        Some((
            "采集等待（不计入总延迟）".into(),
            fmt_ms(d.cap_wait_ms),
        ))
    } else if !d.has_host_timing && d.e2e_avg_ms > 0.0 {
        Some((
            "旧端时钟同步 E2E 估算".into(),
            format!("峰值 {:.1} ms", d.latency_max_ms),
        ))
    } else {
        None
    };

    (vec![enc, xfer, dec, ren], extra_foot)
}

impl Ui {
    pub(super) fn latency_pop_open(&self) -> bool {
        self.lat_pop.open.get()
    }

    pub(super) fn set_latency_detail(&self, detail: LatencyDetail) {
        *self.lat_pop.data.borrow_mut() = Some(detail);
    }

    pub(super) fn toggle_latency_pop(&self) {
        let next = !self.lat_pop.open.get();
        if next && self.lat_pop.data.borrow().is_none() {
            return;
        }
        self.lat_pop.open.set(next);
        self.invalidate_title();
        if self.fullscreen() {
            unsafe {
                let _ = InvalidateRect(self.edge, None, false);
            }
        }
        self.update_latency_pop();
    }

    pub(super) fn close_latency_pop(&self) {
        if !self.lat_pop.open.replace(false) {
            return;
        }
        self.invalidate_title();
        if self.fullscreen() {
            unsafe {
                let _ = InvalidateRect(self.edge, None, false);
            }
        }
        let w = self.lat_pop.wnd.get();
        if !w.is_invalid() {
            unsafe {
                let _ = ShowWindow(w, SW_HIDE);
            }
        }
    }

    pub(super) fn reset_latency_pop_shape(&self) {
        self.lat_pop.size.set((0, 0));
    }

    fn pop_pal(&self) -> &'static PopPal {
        if self.fullscreen() || !chrome::title_light() {
            &POP_DARK
        } else {
            &POP_LIGHT
        }
    }

    fn latency_pop_height(&self, d: &LatencyDetail) -> i32 {
        let s = self.scale();
        let px = |v: f32| (v * s).round() as i32;
        let (stages, extra_foot) = build_stages(d, self.pop_pal());
        let mut h = 2 * px(PAD_Y) + px(HEADER_H) + px(BAR_GAP) + px(BAR_H) + 2 * px(SEP_PAD) + 1;
        for (idx, st) in stages.iter().enumerate() {
            if idx > 0 {
                h += px(STAGE_GAP);
            }
            h += px(STAGE_H) + st.subs.len() as i32 * px(SUB_H);
        }
        h += 2 * px(SEP_PAD) + 1;
        let foot_rows = if extra_foot.is_some() { 2 } else { 1 };
        h += foot_rows * px(FOOT_H);
        h
    }

    pub(super) fn update_latency_pop(&self) {
        unsafe {
            let stats_on = self.req.borrow().settings.show_stats;
            if !stats_on || self.game.get() {
                self.lat_pop.open.set(false);
            }
            let show = self.lat_pop.open.get()
                && stats_on
                && !self.game.get()
                && IsWindowVisible(self.hwnd).as_bool()
                && !IsIconic(self.hwnd).as_bool();
            let detail = self.lat_pop.data.borrow().clone();
            let Some(detail) = detail.filter(|_| show) else {
                let w = self.lat_pop.wnd.get();
                if !w.is_invalid() {
                    let _ = ShowWindow(w, SW_HIDE);
                }
                return;
            };

            let anchor = if self.fullscreen() {
                if !IsWindowVisible(self.edge).as_bool() {
                    let w = self.lat_pop.wnd.get();
                    if !w.is_invalid() {
                        let _ = ShowWindow(w, SW_HIDE);
                    }
                    return;
                }
                self.edge_latency_screen_rect()
            } else {
                self.title_button_rect(Btn::Latency)
            };
            if anchor.right <= anchor.left || anchor.bottom <= anchor.top {
                let w = self.lat_pop.wnd.get();
                if !w.is_invalid() {
                    let _ = ShowWindow(w, SW_HIDE);
                }
                return;
            }

            let wnd = self.latency_pop_wnd();
            if wnd.is_invalid() {
                return;
            }
            let s = self.scale();
            let px = |v: f32| (v * s).round() as i32;
            let bw = px(POP_W);
            let bh = self.latency_pop_height(&detail);

            let mon = MonitorFromWindow(self.hwnd, MONITOR_DEFAULTTONEAREST);
            let mut mi = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            let _ = GetMonitorInfoW(mon, &mut mi);
            let bounds = if self.fullscreen() {
                mi.rcMonitor
            } else {
                mi.rcWork
            };
            let margin = px(6.0);
            let mut x = anchor.left;
            if x + bw > bounds.right - margin {
                x = bounds.right - margin - bw;
            }
            x = x.max(bounds.left + margin);
            let mut y = anchor.bottom + px(4.0);
            if y + bh > bounds.bottom - margin {
                y = (anchor.top - bh - px(4.0)).max(bounds.top + margin);
            }

            let z = if IsWindowVisible(wnd).as_bool() {
                SWP_NOZORDER
            } else {
                SET_WINDOW_POS_FLAGS(0)
            };
            let _ = SetWindowPos(
                wnd,
                HWND_TOP,
                x,
                y,
                bw,
                bh,
                SWP_NOACTIVATE | SWP_SHOWWINDOW | z,
            );
            if self.lat_pop.size.get() != (bw, bh) {
                self.lat_pop.size.set((bw, bh));
                let r = px(RADIUS);
                let rgn = CreateRoundRectRgn(0, 0, bw + 1, bh + 1, r, r);
                SetWindowRgn(wnd, rgn, true);
            }
            let _ = InvalidateRect(wnd, None, false);
        }
    }

    fn latency_pop_wnd(&self) -> HWND {
        let w = self.lat_pop.wnd.get();
        if !w.is_invalid() {
            return w;
        }
        static CLASS: OnceLock<bool> = OnceLock::new();
        unsafe {
            let Ok(hinst) = GetModuleHandleW(None).map(HINSTANCE::from) else {
                return HWND::default();
            };
            let registered = *CLASS.get_or_init(|| {
                let c = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(lat_proc),
                    hInstance: hinst,
                    hCursor: self.arrow,
                    lpszClassName: LAT_CLASS,
                    ..Default::default()
                };
                RegisterClassExW(&c) != 0
            });
            if !registered {
                return HWND::default();
            }
            let w = CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_LAYERED,
                LAT_CLASS,
                w!(""),
                WS_POPUP,
                0,
                0,
                10,
                10,
                self.hwnd,
                None,
                hinst,
                None,
            )
            .unwrap_or_default();
            if !w.is_invalid() {
                let _ = SetLayeredWindowAttributes(w, COLORREF(0), 248, LWA_ALPHA);
            }
            self.lat_pop.wnd.set(w);
            w
        }
    }

    fn paint_latency_pop(&self, hwnd: HWND) {
        let detail = self.lat_pop.data.borrow().clone();
        unsafe {
            paint_buffered(hwnd, None, |hdc, rc| {
                let pal = self.pop_pal();
                let s = self.scale();
                let px = |v: f32| (v * s).round() as i32;
                fill(hdc, &rc, pal.bg);
                round_frame(hdc, &rc, px(RADIUS), pal.bg, pal.border);

                let Some(d) = detail else { return };
                let (stages, extra_foot) = build_stages(&d, pal);

                let l = px(PAD_X);
                let r = rc.right - px(PAD_X);
                let mut y = px(PAD_Y);

                // Header
                let old_font = SelectObject(hdc, self.bold_font.get());
                let hdr_rc = RECT {
                    left: l,
                    top: y,
                    right: r,
                    bottom: y + px(HEADER_H),
                };
                text(hdc, "全链路延迟详情", &hdr_rc, pal.text, DT_LEFT);
                text(hdc, &fmt_ms(d.total_ms), &hdr_rc, pal.accent, DT_RIGHT);
                y += px(HEADER_H) + px(BAR_GAP);

                // Stacked 4-stage proportion bar
                let bar_h = px(BAR_H).max(4);
                let bar_rc = RECT {
                    left: l,
                    top: y,
                    right: r,
                    bottom: y + bar_h,
                };
                round_fill(hdc, &bar_rc, bar_h, pal.track);
                let segs = [
                    (if d.has_host_timing { d.encode_ms.max(0.0) } else { 0.0 }, pal.c_enc),
                    (d.transfer_ms.max(0.0), pal.c_xfer),
                    (d.decode_total_ms.max(0.0), pal.c_dec),
                    (d.present_ms.max(0.0), pal.c_ren),
                ];
                let sum: f64 = segs.iter().map(|(v, _)| *v).sum();
                if sum > 0.001 {
                    let bar_w = (r - l).max(1);
                    let mut sx = l;
                    let last_nonzero = segs.iter().rposition(|(v, _)| *v > 0.0);
                    for (idx, (val, col)) in segs.iter().enumerate() {
                        if *val <= 0.0 {
                            continue;
                        }
                        let next_x = if Some(idx) == last_nonzero {
                            r
                        } else {
                            let w = ((val / sum) * bar_w as f64).round() as i32;
                            (sx + w.max(2)).min(r)
                        };
                        if next_x > sx {
                            let seg_rc = RECT {
                                left: sx,
                                top: y,
                                right: next_x,
                                bottom: y + bar_h,
                            };
                            fill(hdc, &seg_rc, *col);
                            sx = next_x;
                        }
                    }
                }
                y += bar_h + px(SEP_PAD);

                // Top separator
                fill(
                    hdc,
                    &RECT {
                        left: l,
                        top: y,
                        right: r,
                        bottom: y + 1,
                    },
                    pal.sep,
                );
                y += 1 + px(SEP_PAD);

                // Stages + sub-items
                let dot_sz = px(7.0).max(5);
                let dot_gap = px(7.0);
                let sub_indent = dot_sz + dot_gap;
                for (idx, st) in stages.iter().enumerate() {
                    if idx > 0 {
                        y += px(STAGE_GAP);
                    }
                    let sh = px(STAGE_H);
                    let dot_y = y + (sh - dot_sz) / 2;
                    let dot_rc = RECT {
                        left: l,
                        top: dot_y,
                        right: l + dot_sz,
                        bottom: dot_y + dot_sz,
                    };
                    round_fill(hdc, &dot_rc, dot_sz, st.color);

                    SelectObject(hdc, self.bold_font.get());
                    let title_rc = RECT {
                        left: l + sub_indent,
                        top: y,
                        right: r,
                        bottom: y + sh,
                    };
                    text(hdc, st.title, &title_rc, pal.text, DT_LEFT);
                    text(hdc, &st.value, &title_rc, pal.text, DT_RIGHT);
                    y += sh;

                    SelectObject(hdc, self.small_font.get());
                    let sub_h = px(SUB_H);
                    for (label, val) in &st.subs {
                        let val_w = if val.is_empty() {
                            0
                        } else {
                            px(76.0)
                        };
                        let l_rc = RECT {
                            left: l + sub_indent,
                            top: y,
                            right: r - val_w,
                            bottom: y + sub_h,
                        };
                        text(hdc, label, &l_rc, pal.dim, DT_LEFT | DT_END_ELLIPSIS);
                        if !val.is_empty() {
                            let v_rc = RECT {
                                left: r - val_w,
                                top: y,
                                right: r,
                                bottom: y + sub_h,
                            };
                            text(hdc, val, &v_rc, pal.dim, DT_RIGHT);
                        }
                        y += sub_h;
                    }
                }

                // Bottom separator
                y += px(SEP_PAD);
                fill(
                    hdc,
                    &RECT {
                        left: l,
                        top: y,
                        right: r,
                        bottom: y + 1,
                    },
                    pal.sep,
                );
                y += 1 + px(SEP_PAD);

                // Footer
                SelectObject(hdc, self.small_font.get());
                let fh = px(FOOT_H);
                if let Some((fl, fr)) = extra_foot {
                    let f_rc = RECT {
                        left: l,
                        top: y,
                        right: r,
                        bottom: y + fh,
                    };
                    text(hdc, &fl, &f_rc, pal.dim, DT_LEFT | DT_END_ELLIPSIS);
                    text(hdc, &fr, &f_rc, pal.dim, DT_RIGHT);
                    y += fh;
                }
                let sum_rc = RECT {
                    left: l,
                    top: y,
                    right: r,
                    bottom: y + fh,
                };
                let left_sum = format!("{}  ·  {:.1} Mbit/s", d.fps_tag, d.mbps);
                let right_sum = format!("NACK {}  ·  丢帧 {}", d.nacks, d.dropped);
                text(hdc, &left_sum, &sum_rc, pal.dim, DT_LEFT);
                text(hdc, &right_sum, &sum_rc, pal.dim, DT_RIGHT);

                SelectObject(hdc, old_font);
            });
        }
    }
}

unsafe extern "system" fn lat_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let _cb = CbGuard::enter(7, hwnd, msg, wparam.0, lparam.0 as usize);
    let Some(ui) = ui().filter(|u| u.lat_pop.wnd.get() == hwnd) else {
        if msg == WM_PAINT {
            let mut ps = PAINTSTRUCT::default();
            BeginPaint(hwnd, &mut ps);
            let _ = EndPaint(hwnd, &ps);
            return LRESULT(0);
        }
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    };
    match msg {
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_ERASEBKGND => LRESULT(1),
        WM_PAINT => {
            ui.paint_latency_pop(hwnd);
            LRESULT(0)
        }
        WM_SETCURSOR => {
            SetCursor(ui.arrow);
            LRESULT(1)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}
