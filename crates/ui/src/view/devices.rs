//! 设备: 局域网 and 外网, each computer once in the area where it is reached now
//! (`uulan_core::devices`), and below them the form for the one that is picked.

use super::*;
use uulan_core::code::{Code, LEN};
use uulan_core::proto::DEFAULT_PORT;

/// Where to connect to, and what is saved for it.
pub(super) type Pick = ((String, u16), Option<SavedHost>);

/// A computer in one of the two areas.
struct Row {
    far: bool,
    name: String,
    sub: String,
    os: Option<u8>,
    /// 外网也能连, said of one on this network.
    door: bool,
    /// It answered the search, or needs none.
    there: bool,
    picked: bool,
    /// A session to it: where, and whether it is connected.
    session: Option<(String, u16, bool)>,
    pick: Pick,
    /// What to remove for 忘掉.
    saved: Vec<(String, u16)>,
}

impl MainView {
    /// Fills the form for a device, with what is saved for it (which may be at an older address).
    pub(super) fn pick(&mut self, target: (String, u16), saved: Option<SavedHost>, window: &mut Window, cx: &mut Context<Self>) {
        self.picked = saved.as_ref().map(|h| Picked { at: target.clone(), from: (h.addr.clone(), h.port), id: h.id.clone() });
        self.target = Some(target);
        let pw = saved.as_ref().map(|h| h.password.clone()).unwrap_or_default();
        self.password.update(cx, |i, cx| i.set_value(pw, window, cx));
        self.state.update(cx, |s, cx| {
            s.display_id = saved.as_ref().map_or(0, |h| h.display_id);
            s.remember = saved.as_ref().is_none_or(|h| !h.password.is_empty());
            s.message = None;
            cx.notify();
        });
        self.target_changed(window, cx);
    }

    /// The person chose this one: on to its password if that isn't known, with the form in sight.
    fn choose(&mut self, (target, saved): Pick, window: &mut Window, cx: &mut Context<Self>) {
        self.pick(target, saved, window, cx);
        if self.password.read(cx).value().is_empty() {
            let focus = self.password.read(cx).focus_handle(cx);
            window.focus(&focus, cx);
        }
        self.scroll.scroll_to_bottom();
    }

    /// 外网 › 设备码: spaces after every three digits, and on by itself once it is whole.
    pub(super) fn code_typed(&mut self, entered: bool, window: &mut Window, cx: &mut Context<Self>) {
        let typed = self.code.read(cx).value().to_string();
        let digits: String = typed.chars().filter(char::is_ascii_digit).take(LEN).collect();
        let only_digits = typed.chars().all(|c| c.is_ascii_digit() || " -".contains(c));
        if only_digits {
            let spaced = digits.as_bytes().chunks(3).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join(" ");
            let at_end = self.code.read(cx).cursor() == typed.len();
            if at_end && spaced != typed {
                self.code.update(cx, |i, cx| i.set_value(spaced, window, cx));
            }
        }
        // (One with its server may still be being typed.)
        let whole = entered || only_digits || typed.contains('#');
        let code = Code::parse(&typed).filter(|_| whole);
        self.wrong_code = code.is_none() && if only_digits { digits.len() == LEN || entered && !digits.is_empty() } else { entered };
        if let Some(code) = code {
            self.choose_code(code, window, cx);
        }
        cx.notify();
    }

    /// For the preview tool.
    #[cfg(feature = "preview")]
    pub fn type_code(&mut self, text: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.typing_ip = false;
        self.code.update(cx, |i, cx| i.set_value(text.to_string(), window, cx));
        self.code_typed(false, window, cx);
    }

    fn choose_code(&mut self, code: Code, window: &mut Window, cx: &mut Context<Self>) {
        let s = self.state.read(cx);
        let known = s.devices().into_iter().find(|d| d.code.as_ref().is_some_and(|c| c.same(&code)));
        let pick = match known {
            Some(d) => (d.target(&s.cfg.hosts, &s.found), d.saved.first().map(|i| s.cfg.hosts[*i].clone())),
            None => ((code.address(), DEFAULT_PORT), None),
        };
        self.choose(pick, window, cx);
    }

    pub fn type_ip(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.typing_ip = !self.typing_ip;
        if self.typing_ip {
            self.ip.update(cx, |i, cx| i.set_value("", window, cx));
            let focus = self.ip.read(cx).focus_handle(cx);
            window.focus(&focus, cx);
        }
        cx.notify();
    }

    pub(super) fn ip_typed(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some((addr, port)) = parse_target(&self.ip.read(cx).value()) else { return };
        self.typing_ip = false;
        match Code::parse(&addr) {
            Some(code) => self.choose_code(code, window, cx),
            None => {
                let saved = self.state.read(cx).cfg.host(&addr, port).cloned();
                self.choose(((addr, port), saved), window, cx);
            }
        }
    }

    /// Rebuilds the display choices for the device in the form.
    pub(super) fn target_changed(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let target = self.target.clone();
        let s = self.state.read(cx);
        let displays: Vec<DisplayInfo> =
            target.as_ref().and_then(|(a, p)| s.found_for(a, *p)).map(|f| f.displays.clone()).unwrap_or_default();
        let ids: Vec<u32> = displays.iter().map(|d| d.id).collect();
        let mut current = s.display_id;
        if !displays.is_empty() && !ids.contains(&current) {
            current = displays.iter().find(|d| d.main).map_or(0, |d| d.id);
        }
        let ids_changed = ids != self.display_ids;
        if ids_changed {
            let items: Choices = displays.iter().map(|d| display_label(d).into()).collect();
            let ix = ids.iter().position(|i| *i == current).map(IndexPath::new);
            self.display.update(cx, |sel, cx| {
                sel.set_items(items, window, cx);
                sel.set_selected_index(ix, window, cx);
            });
            self.display_ids = ids;
            self.seen_display_id = current;
        } else if current != self.seen_display_id {
            let ix = self.display_ids.iter().position(|i| *i == current).map(IndexPath::new);
            self.display.update(cx, |sel, cx| {
                sel.set_selected_index(ix, window, cx);
            });
            self.seen_display_id = current;
        }
        if current != self.state.read(cx).display_id {
            self.state.update(cx, |s, _| s.display_id = current);
        }
        // Its card is there by now: it isn't being typed any more.
        let typed = Code::parse(&self.code.read(cx).value());
        if typed.is_some_and(|t| self.state.read(cx).devices().iter().any(|d| d.code.as_ref().is_some_and(|c| c.same(&t)))) {
            self.code.update(cx, |i, cx| i.set_value("", window, cx));
        }
        cx.notify();
    }

    /// The saved device in the form now answers on another address (the router gave it a new
    /// one): the form follows it, unless a session runs there.
    pub(super) fn moved_pick(&self, s: &AppState) -> Option<Pick> {
        let p = self.picked.as_ref()?;
        let (addr, port) = &p.at;
        if s.found_for(addr, *port).is_some() || s.session_for(addr, *port).is_some() {
            return None;
        }
        let is_picked = |h: &SavedHost| if p.id.is_empty() { (h.addr.as_str(), h.port) == (p.from.0.as_str(), p.from.1) } else { h.id == p.id };
        let f = s.found.iter().find(|f| s.saved_for(f).is_some_and(is_picked))?;
        Some(((f.addr.to_string(), f.port), s.saved_for(f).cloned()))
    }

    pub(super) fn connect(&mut self, cx: &mut Context<Self>) {
        if self.state.read(cx).cfg.settings.quality == Quality::Custom
            && !self.apply_custom_mbps(cx)
        {
            return;
        }
        let Some(target) = self.target.clone() else { return };
        let pw = self.password.read(cx).value().to_string();
        let replaces = self.picked.as_ref().map(|p| p.from.clone());
        self.state.update(cx, |s, cx| {
            s.connect(target, &pw, replaces, cx);
            cx.notify();
        });
    }

    fn rows(&self, cx: &App) -> Vec<Row> {
        let s = self.state.read(cx);
        let mut rows = Vec::new();
        for d in s.devices() {
            let found = d.found.first().map(|i| &s.found[*i]);
            let saved: Vec<(String, u16)> = d.saved.iter().map(|i| (s.cfg.hosts[*i].addr.clone(), s.cfg.hosts[*i].port)).collect();
            let at = d.target(&s.cfg.hosts, &s.found);
            let mut all = saved.clone();
            all.extend(d.found.iter().map(|i| (s.found[*i].addr.to_string(), s.found[*i].port)));
            all.extend(d.code.iter().map(|c| (c.address(), DEFAULT_PORT)));
            let session = s.running.iter().find(|r| all.iter().any(|(a, p)| r.is(a, *p)));
            let there = d.far || found.is_some() || session.is_some();
            let where_ = match &d.code {
                Some(code) if d.far => code.to_string(),
                _ => target_string(&at.0, at.1),
            };
            let mut parts = vec![where_];
            if let Some(f) = found.filter(|_| !d.far) {
                // As good as the worse of the two ends.
                let ends = [f.via, f.mac_via];
                parts.extend(["Wi-Fi", "有线"].into_iter().find(|w| ends.contains(w)).map(String::from));
                parts.extend(f.displays.iter().find(|x| x.main).or(f.displays.first()).map(|x| format!("{}×{}", x.width, x.height)));
                parts.extend((f.displays.len() > 1).then(|| format!("{} 个显示器", f.displays.len())));
            }
            parts.extend(match session {
                Some(r) if !r.connected() => Some("正在连接…".to_string()),
                Some(r) if r.second_screen => Some("正在当它的副屏".to_string()),
                Some(_) => Some("正在控制".to_string()),
                None if !there && s.looked => Some("没有搜到".to_string()),
                None => None,
            });
            let name = d.name(&s.cfg.hosts, &s.found);
            rows.push(Row {
                far: d.far,
                name: if name.is_empty() { target_string(&at.0, at.1) } else { name },
                sub: parts.join("  ·  "),
                os: d.os(&s.cfg.hosts, &s.found),
                door: d.door && !d.far,
                there,
                picked: self.target.as_ref().is_some_and(|t| all.contains(t)),
                session: session.map(|r| (r.addr.clone(), r.port, r.connected())),
                pick: (at, d.saved.first().map(|i| s.cfg.hosts[*i].clone())),
                saved,
            });
        }
        // Sessions to an address or a code that was typed: not saved yet.
        let listed: Vec<(String, u16)> = rows.iter().filter_map(|r| r.session.as_ref().map(|(a, p, _)| (a.clone(), *p))).collect();
        for h in unlisted_sessions(&s.running, |a, p| listed.iter().any(|(x, y)| x == a && *y == p)) {
            let (at, connected) = ((h.addr.clone(), h.port), s.session_for(&h.addr, h.port).is_some_and(|r| r.connected()));
            rows.push(Row {
                far: Code::parse(&h.addr).is_some(),
                name: target_string(&h.addr, h.port),
                sub: if connected { "正在控制".into() } else { "正在连接…".into() },
                os: None,
                door: false,
                there: true,
                picked: self.target.as_ref() == Some(&at),
                session: Some((h.addr.clone(), h.port, connected)),
                pick: (at, Some(h)),
                saved: Vec::new(),
            });
        }
        rows
    }

    pub(super) fn devices_page(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let (far, near): (Vec<Row>, Vec<Row>) = self.rows(cx).into_iter().partition(|r| r.far);
        let s = self.state.read(cx);
        let scanning = s.scanning;
        let nobody = near.is_empty().then(|| match () {
            _ if s.local_addresses().is_empty() => "没连网络",
            _ if s.looked => "没有搜到其他电脑，对方要开着 uulan",
            _ => "正在找其他电脑…",
        });
        let name = self.target.as_ref().map(|(a, p)| {
            let row = near.iter().chain(&far).find(|r| r.picked);
            row.map_or_else(|| target_string(a, *p), |r| r.name.clone())
        });
        // By itself only while there is nothing else to do here: it takes the room of the form below.
        let nothing = far.is_empty() && self.target.is_none();
        let show_where = self.show_where || nothing;

        let head = |far: bool| h_flex().px_1().h(px(28.)).justify_between().child(area(far, &theme));
        let refresh = Button::new("refresh")
            .icon(IconName::RefreshCw)
            .label("刷新")
            .link()
            .small()
            .text_decoration_0()
            .loading(scanning)
            .on_click(cx.listener(|this, _, _, cx| this.state.update(cx, |s, _| s.refresh())));
        let type_ip = Button::new("type-ip").label("输入 IP").link().small().text_decoration_0().on_click(cx.listener(|this, _, window, cx| this.type_ip(window, cx)));
        let mut lan = list_group(&theme);
        if self.typing_ip {
            lan = lan.child(
                h_flex()
                    .p_2()
                    .gap_2()
                    .child(Input::new(&self.ip).flex_1())
                    .child(Button::new("ip-go").primary().label("下一步").on_click(cx.listener(|this, _, window, cx| this.ip_typed(window, cx))))
                    .child(Button::new("ip-cancel").ghost().label("取消").on_click(cx.listener(|this, _, window, cx| this.type_ip(window, cx)))),
            );
        }
        if let Some(text) = nobody {
            lan = lan.child(div().px_3().py_2().text_sm().text_color(theme.muted_foreground).child(text));
        }
        for (i, r) in near.into_iter().enumerate() {
            lan = lan.child(self.device_row(i, r, cx));
        }

        let where_ = Button::new("where").label("设备码在哪").link().small().text_decoration_0().on_click(cx.listener(|this, _, _, cx| {
            this.show_where = !this.show_where;
            cx.notify();
        }));
        let mut internet = list_group(&theme).child(
            v_flex()
                .p_1p5()
                .gap_1p5()
                .child(Input::new(&self.code).large().text_lg().font_weight(FontWeight::MEDIUM))
                .when(self.wrong_code, |d| d.child(div().px_1().text_sm().text_color(theme.danger).child("设备码不对，再核对一遍"))),
        );
        if show_where {
            internet = internet.child(where_the_code_is(&theme));
        }
        for (i, r) in far.into_iter().enumerate() {
            internet = internet.child(self.device_row(i, r, cx));
        }
        v_flex()
            .gap_5()
            .child(v_flex().gap_2().child(head(false).child(h_flex().gap_4().child(type_ip).child(refresh))).child(lan))
            .child(v_flex().gap_2().child(head(true).when(!nothing, |d| d.child(where_))).child(internet))
            .when_some(name, |d, name| {
                d.child(v_flex().gap_2().child(section(format!("连接 {name}"), &theme)).child(self.connect_form(cx)))
            })
            .into_any_element()
    }

    fn device_row(&self, i: usize, r: Row, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let (far, os, pick) = (r.far, os_name(r.os), r.pick);
        let text = v_flex()
            .flex_1()
            .min_w(px(0.))
            .gap_0p5()
            .child(
                h_flex()
                    .gap_2()
                    .child(
                        div()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(if r.there { theme.foreground } else { theme.muted_foreground })
                            .child(r.name),
                    )
                    .when(!os.is_empty(), |d| d.child(tag(os, &theme)))
                    .when(r.door, |d| d.child(tag("外网也能连", &theme).text_color(theme.link))),
            )
            .child(div().text_sm().text_color(theme.muted_foreground).child(r.sub));
        let forget = (r.session.is_none() && !r.saved.is_empty() && (far || !r.there)).then(|| {
            let saved = r.saved;
            Button::new((if far { "forget-far" } else { "forget" }, i)).icon(IconName::Close).ghost().xsmall().tooltip("忘掉这台电脑和它的密码").on_click(
                cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    if this.target.as_ref().is_some_and(|t| saved.contains(t)) {
                        (this.target, this.picked) = (None, None);
                    }
                    this.state.update(cx, |s, cx| {
                        saved.iter().for_each(|(a, p)| s.forget(a, *p));
                        cx.notify();
                    });
                }),
            )
        });
        list_row((if far { "far" } else { "near" }, i), r.picked, &theme)
            .child(Icon::new(IconName::Monitor).text_color(if r.there { theme.link } else { theme.muted_foreground }))
            .child(text)
            .children(r.session.map(|(a, p, c)| self.disconnect_button((if far { "far-stop" } else { "near-stop" }, i), &a, p, c, cx)))
            .children(forget)
            .on_click(cx.listener(move |this, _, window, cx| {
                this.code.update(cx, |i, cx| i.set_value("", window, cx));
                this.wrong_code = false;
                this.choose(pick.clone(), window, cx);
            }))
    }

    /// 断开 (or 取消 while connecting) on a device's row.
    fn disconnect_button(&self, id: (&'static str, usize), addr: &str, port: u16, connected: bool, cx: &mut Context<Self>) -> impl IntoElement {
        let addr = addr.to_string();
        Button::new(id)
            .label(if connected { "断开" } else { "取消" })
            .ghost()
            .xsmall()
            .on_click(cx.listener(move |this, _, _, cx| {
                cx.stop_propagation();
                this.state.update(cx, |s, cx| {
                    s.stop_session(&addr, port);
                    cx.notify();
                });
            }))
    }

    fn connect_form(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let s = self.state.read(cx);
        let theme = cx.theme().clone();
        let target = self.target.clone();
        // A session to this device runs: its password and display are what it connected with.
        // The rest are settings, for the next connection (another device can be connected meanwhile).
        let session = target.as_ref().and_then(|(a, p)| s.session_for(a, *p));
        let busy = session.is_some();
        let os = target.as_ref().and_then(|(a, p)| s.found_for(a, *p)).map(|f| f.os);
        let settings = s.cfg.settings.for_host(os);
        let hevc_ok = s.hevc;
        let native = s.native_size(target.as_ref());
        let remember = s.remember;

        let size = settings.max_resolution.estimate(native);
        let limited = native.is_some_and(|n| n != size);
        let hevc = settings.use_hevc(size, hevc_ok.unwrap_or(true));
        let chroma_444 = settings.chroma_444_with(hevc);
        let kbps = settings.bitrate_kbps(size);
        let pyrowave = settings.codec.is_pyrowave();
        let mut hints: Vec<&'static str> = Vec::new();
        if size.0 as u64 * size.1 as u64 > 2560 * 1600 && !hevc && !pyrowave {
            hints.push("4K 建议用 HEVC，编码更快。");
        }
        if hevc && hevc_ok == Some(false) {
            hints.push("这台电脑不能解码 HEVC，请改用 H.264。");
        }
        // (Region updates and PyroWave bring 4:4:4 without HEVC.)
        if settings.chroma_444 && !chroma_444 && settings.codec == CodecPref::H264 {
            hints.push("4:4:4 清晰文字需要 HEVC，选 H.264 时不生效。");
        } else if settings.chroma_444 && !chroma_444 {
            hints.push("这台电脑不能解码 HEVC，4:4:4 清晰文字不生效。");
        }
        if kbps > 150_000 {
            hints.push("码率很高，要用千兆有线网络；Wi-Fi 建议「超清」或更低。");
        }

        let fps_ix = FPS_CHOICES.iter().position(|f| *f == settings.fps);
        let fps_group = segmented(
            "fps",
            FPS_CHOICES.iter().map(|f| f.to_string()).collect(),
            fps_ix,
            false,
            &theme,
            cx.listener(|this, ix: &usize, _, cx| {
                if let Some(f) = FPS_CHOICES.get(*ix) {
                    let f = *f;
                    this.state.update(cx, |s, cx| {
                        s.cfg.settings.fps = f;
                        s.save();
                        cx.notify();
                    });
                }
            }),
        );
        let q_ix = Quality::ALL.iter().position(|q| *q == settings.quality);
        let quality_group = segmented(
            "quality",
            Quality::ALL.iter().map(|q| q.label().to_string()).collect(),
            q_ix,
            false,
            &theme,
            cx.listener(|this, ix: &usize, _, cx| {
                if let Some(q) = Quality::ALL.get(*ix) {
                    let q = *q;
                    this.state.update(cx, |s, cx| {
                        s.cfg.settings.quality = q;
                        s.save();
                        cx.notify();
                    });
                }
            }),
        );

        let action: AnyElement = match session {
            None => Button::new("connect")
                .primary()
                .w(px(112.))
                .label("连接")
                .on_click(cx.listener(|this, _, _, cx| this.connect(cx)))
                .into_any_element(),
            Some(r) => {
                let (addr, port) = (r.addr.clone(), r.port);
                Button::new("disconnect")
                    .danger()
                    .w(px(112.))
                    .label(if r.connected() { "断开" } else { "取消" })
                    .on_click(cx.listener(move |this, _, _, cx| this.state.update(cx, |s, _| s.stop_session(&addr, port))))
                    .into_any_element()
            }
        };
        let summary: AnyElement = match session {
            Some(r) if r.connected() => {
                status_item(theme.success, format!("{}（这里改的从下次连接起生效）", r.doing())).into_any_element()
            }
            Some(r) => status_item(theme.ring, format!("正在连接 {}…", r.name)).into_any_element(),
            None => div()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(match native {
                    Some(_) => format!(
                        "预计 {}×{}{} @ {} fps  ·  {}  ·  约 {:.0} Mbit/s",
                        size.0,
                        size.1,
                        if limited { "（「设置」里限制了传输分辨率）" } else { "" },
                        settings.fps,
                        match (settings.codec, hevc, chroma_444) {
                            (CodecPref::PyroWaveGpu, _, true) => "PyroWave GPU 4:4:4",
                            (CodecPref::PyroWaveGpu, _, false) => "PyroWave GPU",
                            (CodecPref::PyroWave, _, true) => "PyroWave 4:4:4",
                            (CodecPref::PyroWave, _, false) => "PyroWave",
                            (_, true, true) => "HEVC 4:4:4",
                            (_, true, false) => "HEVC",
                            (_, false, _) => "H.264",
                        },
                        kbps as f64 / 1000.0
                    ),
                    None if settings.max_resolution == Resolution::Native => format!("按对方屏幕的原尺寸 @ {} fps", settings.fps),
                    None => format!("{} @ {} fps", settings.max_resolution.label(), settings.fps),
                })
                .into_any_element(),
        };
        let status = session.and_then(|r| {
            let st = r.ctl.status.lock().unwrap().clone();
            if !st.is_empty() {
                Some(st)
            } else if r.connected() {
                Some(if cfg!(target_os = "macos") {
                    "远程窗口已打开。⌃⌥⇧Q 断开，⌃⌥⇧O 打开控制中心。".to_string()
                } else {
                    "远程窗口已打开。Ctrl+Alt+Shift+Q 断开，Ctrl+Alt+Shift+O 打开控制中心。".to_string()
                })
            } else {
                None
            }
        });
        let message = s.message.as_ref().map(|m| (m.error, m.text.clone()));
        let show_display = !self.display_ids.is_empty();
        let field_w = px(330.);
        let quality = if settings.quality == Quality::Custom { format!("{} Mbit/s", settings.custom_mbps) } else { settings.quality.label().into() };
        let codec = if settings.codec == CodecPref::Hevc { "HEVC" } else { settings.codec.label() };
        let picture = h_flex()
            .gap_1()
            .text_sm()
            .child(format!("{} fps  ·  {quality}  ·  {codec}", settings.fps))
            .child(Button::new("picture").link().small().text_decoration_0().label(if self.show_picture { "收起" } else { "更改" }).on_click(cx.listener(
                |this, _, _, cx| {
                    this.show_picture = !this.show_picture;
                    cx.notify();
                },
            )));

        group(&theme)
            .child(
                v_flex()
                    .gap_3()
                    .p_4()
                    .child(form_row(
                        "密码",
                        h_flex()
                            .gap_4()
                            .child(Input::new(&self.password).mask_toggle().disabled(busy).w(px(210.)))
                            .child(
                                Checkbox::new("remember")
                                    .label("记住密码")
                                    .checked(remember)
                                    .disabled(busy)
                                    .on_click(cx.listener(|this, c: &bool, _, cx| {
                                        let c = *c;
                                        this.state.update(cx, |s, cx| {
                                            s.remember = c;
                                            cx.notify();
                                        });
                                    })),
                            ),
                        &theme,
                    ))
                    .when(show_display, |d| d.child(form_row("显示器", Select::new(&self.display).disabled(busy).w(field_w), &theme)))
                    .child(form_row("画面", picture, &theme))
                    .when(self.show_picture, |d| {
                        d.child(form_row("帧率", fps_group, &theme))
                        .child(form_row("画质", quality_group, &theme))
                        .when(settings.quality == Quality::Custom, |d| {
                            let unit = if pyrowave {
                                "Mbit/s（PyroWave 不设上限）"
                            } else {
                                "Mbit/s（2–400）"
                            };
                            d.child(form_row(
                                "码率",
                                v_flex()
                                    .gap_1()
                                    .child(
                                        h_flex()
                                            .gap_2()
                                            .child(Input::new(&self.custom_mbps).w(px(90.)))
                                            .child(div().text_sm().text_color(theme.muted_foreground).child(unit)),
                                    )
                                    .when_some(self.custom_mbps_error, |d, err| {
                                        d.child(div().text_sm().text_color(theme.danger).child(err))
                                    }),
                                &theme,
                            ))
                        })
                        .child(form_row("编码", Select::new(&self.codec).w(field_w), &theme))
                    })
                    .children(hints.into_iter().map(|h| div().text_sm().text_color(theme.warning).child(h))),
            )
            .child(
                h_flex()
                    .px_4()
                    .py_3()
                    .gap_4()
                    .justify_between()
                    .border_t_1()
                    .border_color(theme.border)
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w(px(0.))
                            .gap_1()
                            .child(summary)
                            .children(status.map(|t| div().text_sm().text_color(theme.muted_foreground).child(t)))
                            .children(message.map(|(err, t)| {
                                div().text_sm().text_color(if err { theme.danger } else { theme.muted_foreground }).child(t)
                            })),
                    )
                    .child(div().flex_none().child(action)),
            )
    }
}

/// The other computer's 「本机」 page: where the switch and the code are.
fn where_the_code_is(theme: &Theme) -> impl IntoElement {
    let off = theme.muted_foreground.opacity(0.4);
    let at = |x: f32, y: f32| div().absolute().left(px(x)).top(px(y));
    let bar = |y: f32, w: f32| at(15., y).w(px(w)).h(px(6.)).rounded_full().bg(off);
    let digits = |y: f32, text: &'static str| {
        at(106., y).text_size(px(25.)).line_height(px(30.)).font_weight(FontWeight::SEMIBOLD).text_color(theme.link).child(text)
    };
    let picture = div()
        .relative()
        .w(px(340.))
        .h(px(196.))
        .rounded(px(12.))
        .border_1()
        .border_color(theme.border)
        .bg(theme.background)
        .child(at(75., 0.).w(px(1.)).h_full().bg(theme.border))
        .children([12., 23., 34.].map(|x| at(x, 12.).size(px(6.)).rounded_full().bg(off)))
        .children([bar(43., 42.), bar(63., 34.), bar(115., 36.)])
        .child(
            at(8., 78.)
                .w(px(60.))
                .h(px(23.))
                .rounded(px(6.))
                .bg(theme.link.opacity(0.18))
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(12.5))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.link)
                .child("本机"),
        )
        .child(at(91., 21.).w(px(232.)).h(px(152.)).rounded(px(12.)).border_2().border_color(theme.link).bg(theme.colors.list))
        .child(at(106., 32.).child(area(true, theme)))
        .child(
            at(272., 33.).w(px(36.)).h(px(20.)).rounded_full().bg(theme.primary).child(at(18., 2.).size(px(16.)).rounded_full().bg(white())),
        )
        .child(digits(82., "123 456"))
        .child(digits(113., "789 012"))
        .children(crate::qr::dots(uulan_core::code::PAGE, 3., theme.foreground).map(|d| at(231., 80.).child(d)));
    v_flex()
        .py_4()
        .gap_3()
        .items_center()
        .child(picture)
        .child(div().text_sm().text_color(theme.muted_foreground).child("在另一台电脑的「本机」页打开"))
}
