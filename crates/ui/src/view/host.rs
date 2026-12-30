//! 本机: whether others may control this computer, with what password, and the two ways to it:
//! 局域网 and 外网, side by side.

use super::*;

/// One of the two.
fn way(theme: &Theme) -> Div {
    group(theme).flex_1().min_w(px(0.)).p_4().gap_3()
}

fn small(text: impl Into<SharedString>, theme: &Theme) -> Div {
    div().text_sm().text_color(theme.muted_foreground).child(text.into())
}

impl MainView {
    /// 自定义密码: the input opens with the current password in it.
    pub fn edit_host_password(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let pw = self.state.read(cx).cfg.host.password.clone();
        self.host_pw.update(cx, |i, cx| i.set_value(pw, window, cx));
        let focus = self.host_pw.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
        self.editing_host_pw = true;
        self.host_pw_error = None;
        cx.notify();
    }

    pub(super) fn save_host_password(&mut self, cx: &mut Context<Self>) {
        let typed = self.host_pw.read(cx).value().to_string();
        match uulan_core::password::check(&typed, self.state.read(cx).cfg.host.p2p) {
            Ok(pw) => {
                let pw = pw.to_string();
                self.editing_host_pw = false;
                self.host_pw_error = None;
                self.show_host_password = true;
                self.state.update(cx, |s, cx| s.host_set_password(&pw, cx));
            }
            Err(why) => {
                self.host_pw_error = Some(why);
                cx.notify();
            }
        }
    }

    /// 外网直连 switched. On, with a password that is too easy for it: asks for a better one first.
    fn switch_p2p(&mut self, on: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.asking_p2p_pw = on && self.state.read(cx).password_is_easy();
        self.p2p_pw_error = None;
        if self.asking_p2p_pw {
            let focus = self.p2p_pw.read(cx).focus_handle(cx);
            window.focus(&focus, cx);
        } else {
            self.state.update(cx, |s, cx| s.set_host_p2p(on, cx));
        }
        cx.notify();
    }

    /// The person agreed to the better password: from now on it is this computer's.
    pub(super) fn take_p2p_password(&mut self, cx: &mut Context<Self>) {
        match uulan_core::password::check(&self.p2p_pw.read(cx).value(), true) {
            Ok(pw) => {
                let pw = pw.to_string();
                self.asking_p2p_pw = false;
                self.p2p_pw_error = None;
                self.editing_host_pw = false;
                self.show_host_password = true;
                self.state.update(cx, |s, cx| {
                    s.host_set_password(&pw, cx);
                    if !s.cfg.host.p2p {
                        s.set_host_p2p(true, cx);
                    }
                });
            }
            Err(why) => self.p2p_pw_error = Some(why),
        }
        cx.notify();
    }

    /// The person's own server for 外网直连: the input opens with the one in use.
    pub fn edit_p2p_server(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let now = self.state.read(cx).cfg.host.p2p_server.trim_start_matches("https://").to_string();
        self.p2p_server.update(cx, |i, cx| i.set_value(now, window, cx));
        let focus = self.p2p_server.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
        self.editing_p2p_server = true;
        self.p2p_server_error = None;
        cx.notify();
    }

    pub fn save_p2p_server(&mut self, cx: &mut Context<Self>) {
        match uulan_core::config::check_server(&self.p2p_server.read(cx).value()) {
            Ok(server) => {
                self.editing_p2p_server = false;
                self.p2p_server_error = None;
                // (The same again: to see whether it works by now.)
                if !server.is_empty() || server != self.state.read(cx).cfg.host.p2p_server {
                    self.state.update(cx, |s, cx| s.set_p2p_server(server, cx));
                }
            }
            Err(why) => self.p2p_server_error = Some(why),
        }
        cx.notify();
    }

    pub(super) fn host_page(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let s = self.state.read(cx);
        let theme = cx.theme().clone();
        if !s.host_supported() {
            return v_flex()
                .gap_3()
                .child(page_header("本机", "", None, &theme))
                .child(
                    div()
                        .text_color(theme.muted_foreground)
                        .child("这个系统上的 uulan 还不能被控。"),
                )
                .into_any_element();
        }
        let on = s.host_on;
        let pw = s.cfg.host.password.clone();
        let peer = s.host_peer.clone();
        let error = s.host_error.clone();
        let name = s.platform.device_name.clone();
        let perms = s.platform.host.as_ref().map(|h| h.permissions()).unwrap_or_default();
        let shown_pw = if self.show_host_password || pw.is_empty() { pw.clone() } else { "••••••".into() };

        // (On and nobody there: the switch says it.)
        let status = peer.map(|p| {
            h_flex()
                .gap_3()
                .child(status_item(
                    theme.success,
                    match &p.second_screen {
                        Some(d) => format!("{}（{}）", uulan_core::second_screen::shown_text(d), p.text.split(" · ").next().unwrap_or("")),
                        None => format!("正在被控制：{}", p.text),
                    },
                ))
                .child(
                    Button::new("host-disconnect")
                        .danger()
                        .xsmall()
                        .label(if p.second_screen.is_some() { "结束副屏" } else { "断开" })
                        .on_click(cx.listener(|this, _, _, cx| this.state.update(cx, |s, _| s.host_disconnect()))),
                )
        });
        let pw_edit = v_flex()
            .gap_1()
            .child(
                h_flex()
                    .gap_2()
                    .child(Input::new(&self.host_pw).w(px(210.)))
                    .child(
                        Button::new("pw-save")
                            .primary()
                            .small()
                            .label("保存")
                            .on_click(cx.listener(|this, _, _, cx| this.save_host_password(cx))),
                    )
                    .child(Button::new("pw-cancel").ghost().small().label("取消").on_click(cx.listener(|this, _, _, cx| {
                        this.editing_host_pw = false;
                        this.host_pw_error = None;
                        cx.notify();
                    }))),
            )
            .child(match self.host_pw_error {
                Some(why) => div().text_sm().text_color(theme.danger).child(why),
                None => div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(if self.state.read(cx).cfg.host.p2p {
                        "外网开着：至少 8 个字符，要有字母和数字"
                    } else {
                        "正在进行的连接不受影响"
                    }),
            });
        let pw_row = h_flex()
            .gap_2()
            .child(div().font_family(theme.mono_font_family.clone()).text_lg().min_w(px(90.)).child(shown_pw))
            .child(
                Button::new("pw-show")
                    .icon(if self.show_host_password { IconName::EyeOff } else { IconName::Eye })
                    .ghost()
                    .small()
                    .tooltip(if self.show_host_password { "隐藏" } else { "显示" })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.show_host_password = !this.show_host_password;
                        cx.notify();
                    })),
            )
            .child(
                Button::new("pw-copy")
                    .icon(IconName::Copy)
                    .ghost()
                    .small()
                    .tooltip("复制地址和密码")
                    .on_click(cx.listener(|this, _, _, cx| {
                        let text = this.state.read(cx).host_info_text();
                        cx.write_to_clipboard(ClipboardItem::new_string(text));
                    })),
            )
            .child(
                Button::new("pw-new")
                    .label("更换密码")
                    .link()
                    .small()
                    .text_decoration_0()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.show_host_password = true;
                        this.state.update(cx, |s, cx| s.host_new_password(cx));
                    })),
            )
            .child(
                Button::new("pw-custom")
                    .label("自定义")
                    .link()
                    .small()
                    .text_decoration_0()
                    .on_click(cx.listener(|this, _, window, cx| this.edit_host_password(window, cx))),
            );
        let pw_row = if self.editing_host_pw { pw_edit.into_any_element() } else { pw_row.into_any_element() };
        // 允许被控 is on but the system hasn't given uulan what hosting needs (macOS: Screen
        // Recording, Accessibility): the permissions come first on the page, as the thing to do.
        let needs_perm = on && perms.iter().any(|p| p.required && !p.granted);
        // Or one whose absence breaks everyday use (Windows: no system service and not run as
        // administrator): also first, in warning colours, so it can't be missed.
        let warning = (on && !needs_perm).then(|| perms.iter().filter(|p| !p.granted).find_map(|p| p.warning)).flatten();
        let perm_block = (!perms.is_empty()).then(|| {
            let mut g = group(&theme);
            if let Some(w) = warning {
                g = g.border_color(theme.warning).child(warning_banner(w.short, w.detail, &theme));
            }
            if needs_perm {
                g = g.border_color(theme.warning).child(
                    v_flex()
                        .px_4()
                        .py_3()
                        .gap_1()
                        .child(status_item(theme.warning, "还差系统权限：其他设备现在还控制不了这台电脑".into()))
                        .child(div().text_sm().text_color(theme.muted_foreground).child(if cfg!(target_os = "macos") {
                            "点「打开系统设置」，在列表里找到 uulan，把开关打开。"
                        } else {
                            "点下面的按钮允许。"
                        })),
                );
            }
            for (i, p) in perms.iter().enumerate() {
                let state: AnyElement = if p.granted {
                    div().text_sm().text_color(theme.success).child(format!("✓ {}", p.done)).into_any_element()
                } else {
                    Button::new(("perm-open", i))
                        .when(warning.is_some() && p.warning.is_some(), |b| b.primary())
                        .when(warning.is_none() || p.warning.is_none(), |b| b.outline())
                        .small()
                        .label(p.action)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if let Some(h) = this.state.read(cx).platform.host.clone() {
                                h.open_permission_settings(i);
                            }
                        }))
                        .into_any_element()
                };
                let desc = (!p.granted).then(|| SharedString::from(p.hint.to_string()));
                g = g.child(setting_row(p.name, desc, state, i == 0 && !needs_perm && warning.is_none(), &theme));
            }
            #[cfg(target_os = "macos")]
            if needs_perm {
                g = g.child(
                    h_flex()
                        .px_4()
                        .py_3()
                        .gap_6()
                        .justify_between()
                        .border_t_1()
                        .border_color(theme.border)
                        .child(div().text_sm().text_color(theme.muted_foreground).child("都打开以后："))
                        .child(
                            Button::new("perm-relaunch")
                                .primary()
                                .small()
                                .label("重新打开 uulan")
                                .on_click(cx.listener(|this, _, _, cx| this.state.update(cx, |s, cx| s.relaunch(cx)))),
                        ),
                );
            }
            v_flex()
                .gap_2()
                .child(section("系统权限", &theme))
                .child(g)
                .when(cfg!(windows) && perms.iter().any(|p| !p.granted), |c| {
                    c.child(div().text_sm().text_color(theme.muted_foreground).child(
                        "安装系统服务时 Windows 会请求管理员授权，装好后 uulan 自动重启一次。",
                    ))
                })
                .into_any_element()
        });
        let (perm_top, perm_bottom) =
            if needs_perm || warning.is_some() { (perm_block, None) } else { (None, perm_block) };
        let privacy = self.privacy_block(cx);
        let web = self.web_block(cx);
        let (lan, internet) = (self.lan_card(cx), self.internet_card(cx));
        let lines = status.is_some() || error.is_some();
        v_flex()
            .gap_5()
            .child(page_header("本机", "", None, &theme))
            .children(perm_top)
            .child(
                v_flex()
                    .gap_4()
                    .child(
                        group(&theme)
                            .child(setting_row(
                                "允许其他设备控制这台电脑",
                                None,
                                Switch::new("host-enabled").checked(on).on_click(cx.listener(|this, c: &bool, _, cx| {
                                    let c = *c;
                                    this.state.update(cx, |s, cx| s.set_host_enabled(c, cx));
                                })),
                                true,
                                &theme,
                            ))
                            .when(lines, |d| {
                                d.child(
                                    v_flex()
                                        .px_4()
                                        .pb_3()
                                        .gap_1()
                                        .text_sm()
                                        .children(status)
                                        .children(error.map(|e| div().text_color(theme.danger).child(e))),
                                )
                            })
                            .child(
                                v_flex()
                                    .px_4()
                                    .py_3()
                                    .gap_2()
                                    .border_t_1()
                                    .border_color(theme.border)
                                    .child(form_row("设备名", div().child(name), &theme))
                                    .child(form_row("密码", pw_row, &theme)),
                            ),
                    )
                    // The two ways in, side by side.
                    .child(h_flex().items_stretch().gap_4().child(lan).child(internet)),
            )
            .children(web)
            .child(privacy)
            .children(perm_bottom)
            .child(div().text_sm().text_color(theme.muted_foreground).child(if cfg!(windows) {
                "第一次开启时，Windows 防火墙可能会询问：勾选「专用网络」并允许。"
            } else {
                "对方连不上时，看看 系统设置 › 网络 › 防火墙 有没有阻止传入连接。"
            }))
            .into_any_element()
    }

    /// 局域网: where devices on this network find it.
    fn lan_card(&self, cx: &App) -> Div {
        let theme = cx.theme().clone();
        let s = self.state.read(cx);
        let port = s.cfg.host.port;
        let addrs = s.local_addresses();
        let none = addrs.is_empty();
        let rows = addrs.into_iter().map(|(a, kind)| {
            let text = if port == uulan_core::proto::DEFAULT_PORT { a } else { format!("{a}:{port}") };
            h_flex().gap_2().child(div().child(text)).when(!kind.is_empty(), |d| d.child(tag(kind, &theme)))
        });
        way(&theme)
            .child(h_flex().h(px(24.)).child(area(false, &theme)))
            .child(
                v_flex()
                    .gap_2()
                    .child(small("地址", &theme))
                    .children(rows)
                    .when(none, |d| d.child(div().text_sm().child("没连网络"))),
            )
            .child(small(format!("端口 {port}–{}", port + 2), &theme))
    }

    /// 外网: the switch, and the 设备码 by which this computer is found from anywhere.
    fn internet_card(&mut self, cx: &mut Context<Self>) -> Div {
        let theme = cx.theme().clone();
        let s = self.state.read(cx);
        let (wanted, error) = (s.cfg.host.p2p, s.host_p2p_error.clone());
        let ask = s.password_is_easy() && (wanted || self.asking_p2p_pw);
        let code = s.cfg.host.found_by().filter(|_| !ask);
        let switch = Switch::new("host-p2p").checked(wanted).on_click(cx.listener(|this, c: &bool, window, cx| this.switch_p2p(*c, window, cx)));
        let card = way(&theme)
            .when(wanted, |d| d.border_color(theme.link))
            .child(h_flex().h(px(24.)).justify_between().child(area(true, &theme)).child(switch))
            .children(error.map(|why| div().text_sm().text_color(theme.danger).child(why)));
        if ask {
            return card.border_color(theme.warning).child(self.better_password(wanted, cx));
        }
        let Some(code) = code else {
            return card.child(div().text_sm().text_color(theme.muted_foreground).child("打开后，不在同一个网络也能控制这台电脑"));
        };
        let (copied, link) = (code.to_string(), code.link());
        let picture = crate::qr::qr(&link);
        let (digits, server) = copied.split_once('@').map_or((copied.clone(), None), |(d, s)| (d.to_string(), Some(s.to_string())));
        let big = |t: &str| div().text_size(px(28.)).line_height(px(34.)).font_weight(FontWeight::SEMIBOLD).text_color(theme.link).child(t.to_string());
        let copy = Button::new("p2p-code-copy").icon(IconName::Copy).label("复制").outline().small().on_click(cx.listener(move |_, _, _, cx| {
            cx.write_to_clipboard(ClipboardItem::new_string(copied.clone()))
        }));
        let renew = Button::new("p2p-code-new")
            .icon(IconName::RefreshCw)
            .label("更换")
            .outline()
            .small()
            .tooltip("旧的设备码不能再用")
            .on_click(cx.listener(|this, _, _, cx| this.state.update(cx, |s, cx| s.new_code(cx))));
        let copy_link = Button::new("p2p-link-copy")
            .label("复制网页链接")
            .link()
            .small()
            .text_decoration_0()
            .tooltip("在别的电脑的浏览器里打开")
            .on_click(cx.listener(move |_, _, _, cx| cx.write_to_clipboard(ClipboardItem::new_string(link.clone()))));
        card.child(
            h_flex()
                .items_start()
                .gap_3()
                .child(
                    v_flex()
                        .flex_1()
                        .min_w(px(0.))
                        .gap_2()
                        .child(small("设备码", &theme))
                        .child(v_flex().child(big(&digits[..7])).child(big(&digits[8..])))
                        .children(server.map(|s| small(format!("@{s}"), &theme).truncate()))
                        .child(h_flex().gap_2().child(copy).child(renew)),
                )
                .children(picture),
        )
        .child(
            v_flex()
                .items_start()
                .gap_0p5()
                .child(small("手机扫一扫，不用安装就能控制", &theme))
                .child(copy_link),
        )
        .child(self.server_row(cx))
    }

    /// 外网 is on or was to be switched on, and the password is too easy for it.
    fn better_password(&self, wanted: bool, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        v_flex()
            .gap_2()
            .child(status_item(theme.warning, if wanted { "密码太简单，外网已暂停" } else { "从外网连接，要用更强的密码" }.into()))
            .child(Input::new(&self.p2p_pw))
            .child(
                h_flex()
                    .gap_2()
                    .child(
                        Button::new("p2p-pw-take")
                            .primary()
                            .small()
                            .label(if wanted { "换成这个密码" } else { "换成这个密码并打开" })
                            .on_click(cx.listener(|this, _, _, cx| this.take_p2p_password(cx))),
                    )
                    .when(!wanted, |d| {
                        d.child(Button::new("p2p-pw-cancel").ghost().small().label("取消").on_click(cx.listener(|this, _, _, cx| {
                            this.asking_p2p_pw = false;
                            cx.notify();
                        })))
                    }),
            )
            .child(match self.p2p_pw_error {
                Some(why) => div().text_sm().text_color(theme.danger).child(why),
                None => small("至少 8 个字符，要有字母和数字。换了以后，其他设备要重新输入密码", &theme),
            })
    }

    /// 服务器: the one that helps devices find each other, and whether it works.
    fn server_row(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let s = self.state.read(cx);
        let works = s.p2p_server_works.clone();
        let server = s.cfg.host.p2p_server.trim_start_matches("https://").to_string();
        let row = v_flex().pt_3().gap_1().border_t_1().border_color(theme.border).text_sm();
        if self.editing_p2p_server {
            return row
                .gap_2()
                .child(Input::new(&self.p2p_server))
                .child(
                    h_flex()
                        .gap_2()
                        .child(
                            Button::new("p2p-server-save")
                                .primary()
                                .small()
                                .label("保存")
                                .on_click(cx.listener(|this, _, _, cx| this.save_p2p_server(cx))),
                        )
                        .child(Button::new("p2p-server-cancel").ghost().small().label("取消").on_click(cx.listener(|this, _, _, cx| {
                            this.editing_p2p_server = false;
                            cx.notify();
                        }))),
                )
                .child(match self.p2p_server_error {
                    Some(why) => div().text_color(theme.danger).child(why),
                    None => small("域名或 IP，留空用默认的。连不上时自动用公共服务器", &theme),
                });
        }
        row.child(
            h_flex()
                .justify_between()
                .child(format!("服务器：{}", if server.is_empty() { "默认" } else { &server }))
                .child(
                    Button::new("p2p-server-edit")
                        .label("修改")
                        .link()
                        .small()
                        .text_decoration_0()
                        .on_click(cx.listener(|this, _, window, cx| this.edit_p2p_server(window, cx))),
                ),
        )
        .children(works.map(|w| {
                let lines = match w {
                    None => vec![(theme.muted_foreground, "正在检查…".to_string())],
                    Some(all) => all
                        .into_iter()
                        .map(|(at, works)| match works {
                            Ok(()) => (theme.success, format!("✓ {at} 可以用")),
                            Err(why) => (theme.danger, format!("{at}：{why}")),
                        })
                        .collect(),
                };
                v_flex().children(lines.into_iter().map(|(color, text)| div().text_color(color).child(text)))
            }))
    }

    /// 网页控制: the switch, and where to go with a browser while it is on.
    fn web_block(&mut self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let theme = cx.theme().clone();
        let s = self.state.read(cx);
        if !s.platform.host.as_ref().is_some_and(|h| h.has_web()) {
            return None;
        }
        let (wanted, port, error, host_on) = (s.cfg.host.web, s.host_web, s.host_web_error.clone(), s.host_on);
        let mut g = group(&theme).child(setting_row(
            "允许局域网里的浏览器控制这台电脑",
            None,
            Switch::new("host-web").checked(wanted).on_click(cx.listener(|this, c: &bool, _, cx| {
                let c = *c;
                this.state.update(cx, |s, cx| s.set_host_web(c, cx));
            })),
            true,
            &theme,
        ));
        if let Some(port) = port {
            let urls = s.local_addresses().into_iter().map(|(a, kind)| (format!("https://{a}:{port}"), kind)).collect::<Vec<_>>();
            let rows = urls.into_iter().enumerate().map(|(i, (url, kind))| {
                let copied = url.clone();
                h_flex()
                    .gap_2()
                    .child(div().font_family(theme.mono_font_family.clone()).text_sm().child(url))
                    .when(!kind.is_empty(), |d| d.child(tag(kind, &theme)))
                    .child(
                        Button::new(("web-copy", i))
                            .icon(IconName::Copy)
                            .ghost()
                            .xsmall()
                            .tooltip("复制网址")
                            .on_click(move |_, _, cx| cx.write_to_clipboard(ClipboardItem::new_string(copied.clone()))),
                    )
            });
            g = g.child(info_row("网址", v_flex().gap_1().children(rows), false, &theme)).child(
                div().px_4().py_3().border_t_1().border_color(theme.border).text_sm().text_color(theme.muted_foreground).child(
                    "第一次打开时浏览器会提示连接不安全（证书是这台电脑自己生成的）：点「高级」，再选继续访问。",
                ),
            );
        } else if let Some(why) = error {
            g = g.child(div().px_4().py_3().border_t_1().border_color(theme.border).text_sm().text_color(theme.danger).child(why));
        } else if wanted && !host_on {
            g = g.child(
                div()
                    .px_4()
                    .py_3()
                    .border_t_1()
                    .border_color(theme.border)
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child("先打开上面的「允许其他设备控制这台电脑」"),
            );
        }
        Some(v_flex().gap_2().child(section("网页控制", &theme)).child(g).into_any_element())
    }
}
