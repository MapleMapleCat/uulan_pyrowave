//! The main window: a title bar, a navigation panel, five pages (设备 / 副屏 / 本机 / 设置 / 关于) and a
//! status bar. Styled after Zed (One Light / One Dark, see theme.rs): quiet surfaces, thin
//! borders, settings as rows in bordered groups.

mod devices;
mod host;
mod screen;

use crate::state::*;
use crate::theme;
use gpui_kit::assets::IconName;
use gpui_kit::base::Disableable as _;
use gpui_kit::base::{h_flex, v_flex};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::select::{Select, SelectEvent, SelectState};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{ActiveTheme as _, Icon, IndexPath, Sizable as _, Theme, TitleBar};
use gpui_kit::prelude::*;
use gpui_kit::*;
use std::sync::Arc;
use uulan_core::config::{
    parse_custom_mbps, Appearance, CodecPref, Quality, Resolution, SavedHost, FPS_CHOICES,
};
use uulan_core::keymap::{KeyMap, ModKey};
use uulan_core::proto::{DisplayInfo, OS_MAC, OS_WINDOWS};

type Choices = Vec<SharedString>;

const WINDOW_SIZE: (f32, f32) = (980., 700.);
const SIDEBAR_W: f32 = 184.;
const LABEL_W: f32 = 76.;

/// Kept for the preview tool: the themes now come from theme.rs.
pub fn apply_theme(cx: &mut App) {
    theme::init(cx);
    theme::apply(Appearance::System, cx);
}

pub fn open_main_window(state: &Entity<AppState>, cx: &mut App) {
    // Already open: bring it to the front.
    #[cfg(target_os = "macos")]
    {
        // An app in the menu bar only (Accessory) gets its Dock icon back with the window.
        cx.set_activation_policy(ActivationPolicy::Regular);
        cx.activate(true);
    }
    for w in cx.windows() {
        if let Some(h) = w.downcast::<gpui_kit::base::Root>() {
            let _ = h.update(cx, |_, window, _| window.activate_window());
            return;
        }
    }
    let bounds = Bounds::centered(None, size(px(WINDOW_SIZE.0), px(WINDOW_SIZE.1)), cx);
    let mut titlebar = TitleBar::title_bar_options();
    titlebar.title = Some("uulan 远程桌面".into());
    let base = TitleBar::window_options();
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        titlebar: Some(titlebar),
        window_min_size: Some(size(px(820.), px(560.))),
        ..base
    };
    let state = state.clone();
    let opened = gpui_kit::open_window(options, cx, move |window, cx| {
        cx.new(|cx| MainView::new(state, window, cx))
    });
    if let Err(e) = opened {
        eprintln!("main window: {e:#}");
    }
}

pub struct MainView {
    state: Entity<AppState>,
    /// The device the form on 设备 is for.
    target: Option<(String, u16)>,
    /// 外网 › 设备码, and whether what is in it can't be one.
    code: Entity<InputState>,
    wrong_code: bool,
    /// 局域网 › 输入 IP: the field, and whether it is open.
    ip: Entity<InputState>,
    typing_ip: bool,
    /// 设备码在哪, and 画面 › 更改: open.
    show_where: bool,
    show_picture: bool,
    scroll: ScrollHandle,
    password: Entity<InputState>,
    custom_mbps: Entity<InputState>,
    custom_mbps_error: Option<&'static str>,
    resolution: Entity<SelectState<Choices>>,
    codec: Entity<SelectState<Choices>>,
    display: Entity<SelectState<Choices>>,
    /// Display ids behind the `display` choices.
    display_ids: Vec<u32>,
    show_host_password: bool,
    /// 自定义密码: the input, whether it is open, and why the last try was refused.
    host_pw: Entity<InputState>,
    editing_host_pw: bool,
    host_pw_error: Option<&'static str>,
    p2p_server: Entity<InputState>,
    editing_p2p_server: bool,
    p2p_server_error: Option<&'static str>,
    /// A better password, suggested on turning 外网直连 on with one that is too easy.
    p2p_pw: Entity<InputState>,
    asking_p2p_pw: bool,
    p2p_pw_error: Option<&'static str>,
    /// The privacy screen's picture as the 设置 page shows it: None until read, then Some(None)
    /// for black. And why the last pick was refused.
    privacy_img: Option<Option<Arc<Image>>>,
    privacy_img_error: Option<String>,
    privacy_img_note: Option<String>,
    /// Why the folder just picked for received files can't be used.
    save_dir_error: Option<String>,
    /// Last synced values for SelectState controls so async probe / in-session changes stay in sync.
    seen_hevc: Option<bool>,
    seen_resolution: Resolution,
    seen_codec: CodecPref,
    seen_display_id: u32,
    /// We minimized this window for a session and should bring it back when it ends.
    minimized_for_session: bool,
    /// Sessions connected when the window last stepped aside or came back.
    seen_connected: usize,
    seen_epoch: u64,
    /// The saved device the connect form was filled from, while it still is for that one.
    picked: Option<Picked>,
    /// 副屏: the computer whose password is being asked for, and the field.
    screen_pw_for: Option<(String, u16)>,
    /// 副屏: 让这台电脑当副屏 is picked, not 给这台电脑加一块屏.
    be_screen: bool,
    screen_pw: Entity<InputState>,
    _subs: Vec<Subscription>,
}

/// A saved device in the connect form.
struct Picked {
    /// `MainView::target` as it was filled.
    at: (String, u16),
    /// The saved entry: its address and port then, and its device id.
    from: (String, u16),
    id: String,
}

fn res_choices() -> Choices {
    Resolution::ALL
        .iter()
        .map(|r| SharedString::from(r.label()))
        .collect()
}

fn codec_choices() -> Vec<CodecPref> {
    CodecPref::ALL
        .iter()
        .copied()
        .filter(|c| c.supported_here())
        .collect()
}

fn codec_label(c: CodecPref, hevc: Option<bool>) -> String {
    match (c, hevc) {
        (CodecPref::Hevc, Some(false)) => "HEVC (H.265)（这台电脑不能解码）".into(),
        (CodecPref::Auto, _) => "自动（优先 HEVC）".into(),
        (CodecPref::PyroWave, _) => "PyroWave（CPU，实验；需要 Windows 被控端）".into(),
        (CodecPref::PyroWaveGpu, _) => "PyroWave（GPU，Vulkan 实验；需要 Windows 被控端）".into(),
        _ => c.label().into(),
    }
}

fn display_label(d: &DisplayInfo) -> String {
    format!(
        "{}  {}×{}{}",
        d.name,
        d.width,
        d.height,
        if d.main { "（主显示器）" } else { "" }
    )
}

fn os_name(os: Option<u8>) -> &'static str {
    match os {
        Some(OS_MAC) => "Mac",
        Some(OS_WINDOWS) => "Windows",
        _ => "",
    }
}

impl MainView {
    pub fn new(state: Entity<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let s = state.read(cx);
        let settings = s.cfg.settings.clone();
        let hevc = s.hevc;
        let seen_display_id = s.display_id;
        let seen_connected = s.running.iter().filter(|r| r.connected()).count();
        let seen_epoch = s.session_epoch;
        let res_ix = Resolution::ALL.iter().position(|r| *r == settings.max_resolution).unwrap_or(0);
        let codec_ix = codec_choices().iter().position(|c| *c == settings.codec).unwrap_or(0);
        let custom = settings.custom_mbps.to_string();

        let code = cx.new(|cx| InputState::new(window, cx).placeholder("输入 12 位设备码"));
        let ip = cx.new(|cx| InputState::new(window, cx).placeholder("例如 192.168.1.20"));
        let password = cx.new(|cx| InputState::new(window, cx).placeholder("被控端显示的密码").masked(true));
        let custom_mbps = cx.new(|cx| InputState::new(window, cx).default_value(custom));
        let host_pw = cx.new(|cx| InputState::new(window, cx).placeholder("4 到 32 个字符"));
        let p2p_server = cx.new(|cx| InputState::new(window, cx).placeholder("relay.example.com 或 1.2.3.4:8443"));
        let p2p_pw = cx.new(|cx| InputState::new(window, cx).default_value(uulan_core::password::random(true)));
        let screen_pw = cx.new(|cx| InputState::new(window, cx).placeholder("主电脑上显示的密码").masked(true));
        let resolution = cx.new(|cx| SelectState::new(res_choices(), Some(IndexPath::new(res_ix)), window, cx));
        let codec_items: Choices = codec_choices().iter().map(|c| codec_label(*c, hevc).into()).collect();
        let codec = cx.new(|cx| SelectState::new(codec_items, Some(IndexPath::new(codec_ix)), window, cx));
        let display = cx.new(|cx| SelectState::new(Choices::new(), None, window, cx));

        {
            // Without "留在托盘", closing the main window quits (stopping the host too).
            let state = state.clone();
            window.on_window_should_close(cx, move |_, cx| {
                if !state.read(cx).cfg.ui.close_to_tray {
                    state.update(cx, |s, cx| s.quit(cx));
                }
                true
            });
        }
        let mut subs = Vec::new();
        subs.push(cx.observe_in(&state, window, |this, _, window, cx| {
            this.on_state(window, cx)
        }));
        // The system switched light / dark.
        subs.push(cx.observe_window_appearance(window, |this, _, cx| {
            let a = this.state.read(cx).cfg.ui.appearance;
            if a == Appearance::System {
                theme::apply(a, cx);
            }
        }));
        subs.push(cx.subscribe_in(&code, window, |this, _, ev: &InputEvent, window, cx| match ev {
            InputEvent::Change => this.code_typed(false, window, cx),
            InputEvent::PressEnter { .. } => this.code_typed(true, window, cx),
            _ => {}
        }));
        subs.push(cx.subscribe_in(&ip, window, |this, _, ev: &InputEvent, window, cx| {
            if let InputEvent::PressEnter { .. } = ev {
                this.ip_typed(window, cx);
            }
        }));
        subs.push(cx.subscribe_in(&password, window, |this, _, ev: &InputEvent, _, cx| {
            if let InputEvent::PressEnter { .. } = ev {
                this.connect(cx);
            }
        }));
        subs.push(cx.subscribe_in(&screen_pw, window, |this, _, ev: &InputEvent, _, cx| {
            if let InputEvent::PressEnter { .. } = ev {
                this.start_with_password(cx);
            }
        }));
        subs.push(cx.subscribe_in(&p2p_pw, window, |this, _, ev: &InputEvent, _, cx| match ev {
            InputEvent::PressEnter { .. } => this.take_p2p_password(cx),
            InputEvent::Change if this.p2p_pw_error.is_some() => {
                this.p2p_pw_error = None;
                cx.notify();
            }
            _ => {}
        }));
        subs.push(cx.subscribe_in(&p2p_server, window, |this, _, ev: &InputEvent, _, cx| match ev {
            InputEvent::PressEnter { .. } => this.save_p2p_server(cx),
            InputEvent::Change if this.p2p_server_error.is_some() => {
                this.p2p_server_error = None;
                cx.notify();
            }
            _ => {}
        }));
        subs.push(cx.subscribe_in(&host_pw, window, |this, _, ev: &InputEvent, _, cx| match ev {
            InputEvent::PressEnter { .. } => this.save_host_password(cx),
            InputEvent::Change if this.host_pw_error.is_some() => {
                this.host_pw_error = None;
                cx.notify();
            }
            _ => {}
        }));
        subs.push(cx.subscribe_in(&custom_mbps, window, |this, _, ev: &InputEvent, _, cx| {
            if let InputEvent::Change = ev {
                this.apply_custom_mbps(cx);
            }
        }));
        subs.push(cx.subscribe_in(&resolution, window, |this, select, ev: &SelectEvent<Choices>, _, cx| {
            let SelectEvent::Confirm(Some(_)) = ev else { return };
            let ix = select.read(cx).selected_index(cx).map(|i| i.row);
            if let Some(&r) = ix.and_then(|i| Resolution::ALL.get(i)) {
                this.seen_resolution = r;
                this.state.update(cx, |s, cx| {
                    s.cfg.settings.max_resolution = r;
                    s.save();
                    cx.notify();
                });
            }
        }));
        subs.push(cx.subscribe_in(&codec, window, |this, select, ev: &SelectEvent<Choices>, _, cx| {
            let SelectEvent::Confirm(Some(_)) = ev else { return };
            let ix = select.read(cx).selected_index(cx).map(|i| i.row);
            if let Some(c) = ix.and_then(|i| codec_choices().get(i).copied()) {
                this.seen_codec = c;
                this.state.update(cx, |s, cx| {
                    s.cfg.settings.codec = c;
                    s.save();
                    cx.notify();
                });
                if this.state.read(cx).cfg.settings.quality == Quality::Custom {
                    this.apply_custom_mbps(cx);
                } else {
                    this.custom_mbps_error = None;
                }
            }
        }));
        subs.push(cx.subscribe_in(&display, window, |this, select, ev: &SelectEvent<Choices>, _, cx| {
            let SelectEvent::Confirm(Some(_)) = ev else { return };
            let ix = select.read(cx).selected_index(cx).map(|i| i.row);
            if let Some(id) = ix.and_then(|i| this.display_ids.get(i).copied()) {
                this.seen_display_id = id;
                this.state.update(cx, |s, cx| {
                    s.display_id = id;
                    cx.notify();
                });
            }
        }));

        let mut v = MainView {
            state,
            target: None,
            code,
            wrong_code: false,
            ip,
            typing_ip: false,
            show_where: false,
            show_picture: false,
            scroll: ScrollHandle::new(),
            password,
            custom_mbps,
            custom_mbps_error: None,
            resolution,
            codec,
            display,
            display_ids: Vec::new(),
            show_host_password: false,
            host_pw,
            p2p_server,
            editing_p2p_server: false,
            p2p_server_error: None,
            p2p_pw,
            asking_p2p_pw: false,
            p2p_pw_error: None,
            editing_host_pw: false,
            privacy_img: None,
            privacy_img_error: None,
            privacy_img_note: None,
            save_dir_error: None,
            seen_hevc: hevc,
            seen_resolution: settings.max_resolution,
            seen_codec: settings.codec,
            seen_display_id,
            host_pw_error: None,
            minimized_for_session: false,
            seen_connected,
            seen_epoch,
            picked: None,
            screen_pw_for: None,
            be_screen: false,
            screen_pw,
            _subs: subs,
        };
        // Preselect the most recent device.
        if let Some(h) = v.state.read(cx).cfg.hosts.first().cloned() {
            v.pick((h.addr.clone(), h.port), Some(h), window, cx);
        }
        v
    }

    fn on_state(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let s = self.state.read(cx);
        // One host on the LAN (possibly over several networks) and nothing picked yet: that one.
        let auto = if s.running.is_empty() && self.target.is_none() && !s.found.is_empty() {
            let f0 = &s.found[0];
            s.found
                .iter()
                .all(|f| f.name == f0.name && f.port == f0.port)
                .then(|| ((f0.addr.to_string(), f0.port), s.saved_for(f0).cloned()))
        } else {
            None
        }
        .or_else(|| self.moved_pick(s));
        let epoch = s.session_epoch;
        let connected_n = s.running.iter().filter(|r| r.connected()).count();
        let connected = connected_n > 0;
        let hide = s.cfg.ui.hide_during_session;
        let hevc = s.hevc;
        let res = s.cfg.settings.max_resolution;
        let codec_pref = s.cfg.settings.codec;
        if let Some((target, saved)) = auto {
            self.pick(target, saved, window, cx);
        } else {
            self.target_changed(window, cx);
        }
        if hevc != self.seen_hevc {
            self.seen_hevc = hevc;
            self.seen_codec = codec_pref;
            let items: Choices = codec_choices()
                .iter()
                .map(|c| codec_label(*c, hevc).into())
                .collect();
            let ix = codec_choices()
                .iter()
                .position(|c| *c == codec_pref)
                .map(IndexPath::new);
            self.codec.update(cx, |sel, cx| {
                sel.set_items(items, window, cx);
                sel.set_selected_index(ix, window, cx);
            });
        } else if codec_pref != self.seen_codec {
            self.seen_codec = codec_pref;
            let ix = codec_choices()
                .iter()
                .position(|c| *c == codec_pref)
                .map(IndexPath::new);
            self.codec
                .update(cx, |sel, cx| sel.set_selected_index(ix, window, cx));
        }
        if res != self.seen_resolution {
            self.seen_resolution = res;
            let ix = Resolution::ALL
                .iter()
                .position(|r| *r == res)
                .map(IndexPath::new);
            self.resolution
                .update(cx, |sel, cx| sel.set_selected_index(ix, window, cx));
        }
        if epoch != self.seen_epoch {
            self.seen_epoch = epoch;
            // Reload the preview in case the user changed the privacy picture from the session menu.
            self.privacy_img = None;
            if !connected {
                self.privacy_img_note = None;
            }
            // Steps aside for each device that connects (it may have been brought back to connect
            // another), and comes back when the last session ends.
            if hide && connected_n > self.seen_connected {
                self.minimized_for_session = true;
                window.minimize_window();
            } else if !connected && self.minimized_for_session {
                self.minimized_for_session = false;
                window.activate_window();
            }
            self.seen_connected = connected_n;
        }
        cx.notify();
    }

    pub(super) fn apply_custom_mbps(&mut self, cx: &mut Context<Self>) -> bool {
        let raw = self.custom_mbps.read(cx).value().to_string();
        let pyrowave = self.state.read(cx).cfg.settings.codec.is_pyrowave();
        match parse_custom_mbps(&raw, pyrowave) {
            Ok(v) => {
                self.custom_mbps_error = None;
                self.state.update(cx, |s, cx| {
                    s.cfg.settings.custom_mbps = v;
                    s.save();
                    cx.notify();
                });
                true
            }
            Err(err) => {
                self.custom_mbps_error = Some(err);
                cx.notify();
                false
            }
        }
    }
    // ---------------------------------------------------------------- layout

    fn set_appearance(&mut self, a: Appearance, cx: &mut Context<Self>) {
        self.state.update(cx, |s, cx| {
            s.cfg.ui.appearance = a;
            s.save();
            cx.notify();
        });
        theme::apply(a, cx);
    }

    fn title_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let s = self.state.read(cx);
        let a = s.cfg.ui.appearance;
        let (icon, next) = match a {
            Appearance::System => (IconName::SunMoon, Appearance::Light),
            Appearance::Light => (IconName::Sun, Appearance::Dark),
            Appearance::Dark => (IconName::Moon, Appearance::System),
        };
        TitleBar::new().child(
            h_flex()
                .w_full()
                .h_full()
                .justify_between()
                .pr_2()
                .child(
                    h_flex()
                        .gap_1p5()
                        .text_sm()
                        .child(div().font_weight(FontWeight::SEMIBOLD).child("uulan"))
                        .child(div().text_color(theme.muted_foreground).child("/"))
                        .child(
                            div()
                                .text_color(theme.muted_foreground)
                                .child(page_name(s.page)),
                        ),
                )
                .child(
                    // The title bar's middle is the window's drag area; on Windows GPUI reports it
                    // as the caption, so a press there enters the system's move loop, which eats
                    // the release and the button never gets its click. Occluding the drag area
                    // here makes the button ordinary client area.
                    div().occlude().child(
                        Button::new("appearance")
                            .icon(icon)
                            .ghost()
                            .xsmall()
                            .tooltip(format!("外观：{}（点击换成{}）", a.label(), next.label()))
                            .on_click(cx.listener(move |this, _, _, cx| this.set_appearance(next, cx))),
                    ),
                ),
        )
    }

    fn sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let page = self.state.read(cx).page;
        let host_warning = self.state.read(cx).host_warning().is_some();
        let update = self.state.read(cx).update_offer().is_some();
        let theme = cx.theme().clone();
        let nav = |id: &'static str, icon: IconName, p: Page, cx: &mut Context<Self>| {
            let selected = page == p;
            h_flex()
                .id(id)
                .h(px(30.))
                .px_2()
                .gap_2()
                .rounded(px(5.))
                .cursor_pointer()
                .text_color(if selected {
                    theme.foreground
                } else {
                    theme.muted_foreground
                })
                .when(selected, |d| d.bg(theme.sidebar_accent))
                .when(!selected, |d| {
                    d.hover(|d| d.bg(theme.accent).text_color(theme.foreground))
                })
                .child(Icon::new(icon).small())
                .child(page_name(p))
                .when(p == Page::Host && host_warning, |d| {
                    d.child(div().flex_1()).child(
                        Icon::new(IconName::TriangleAlert)
                            .small()
                            .text_color(theme.warning),
                    )
                })
                .when(p == Page::About && update, |d| {
                    d.child(div().flex_1()).child(dot(theme.primary))
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.state.update(cx, |s, cx| {
                        s.page = p;
                        if p == Page::Settings {
                            s.refresh_autostart();
                        }
                        cx.notify();
                    });
                }))
        };
        v_flex()
            .w(px(SIDEBAR_W))
            .h_full()
            .flex_none()
            .bg(theme.sidebar)
            .border_r_1()
            .border_color(theme.sidebar_border)
            .p_2()
            .gap_0p5()
            .child(nav("nav-devices", IconName::Monitor, Page::Devices, cx))
            .child(nav("nav-screen", IconName::MonitorSmartphone, Page::Screen, cx))
            .child(nav("nav-host", IconName::ScreenShare, Page::Host, cx))
            .child(nav("nav-settings", IconName::Settings, Page::Settings, cx))
            .child(nav("nav-about", IconName::Info, Page::About, cx))
    }

    fn status_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let s = self.state.read(cx);
        let host = if !s.host_supported() {
            None
        } else if let Some(p) = &s.host_peer {
            Some((
                theme.success,
                match &p.second_screen {
                    Some(d) => uulan_core::second_screen::shown_text(d),
                    None => format!("被控中 · {}", p.text.split(" · ").next().unwrap_or(&p.text)),
                },
            ))
        } else if s.host_on {
            Some((theme.success, "允许被控 · 等待连接".to_string()))
        } else {
            Some((
                theme.muted_foreground.opacity(0.6),
                "未开启被控".to_string(),
            ))
        };
        // Clickable: it leads to 本机, where the warning says what to do.
        let warning = s.host_warning().map(|w| {
            h_flex()
                .id("status-warning")
                .gap_1p5()
                .cursor_pointer()
                .text_color(theme.warning)
                .child(Icon::new(IconName::TriangleAlert).xsmall())
                .child(w.short)
                .on_click(cx.listener(|this, _, _, cx| {
                    this.state.update(cx, |s, cx| {
                        s.page = Page::Host;
                        cx.notify();
                    })
                }))
        });
        let connected: Vec<&Running> = s.running.iter().filter(|r| r.connected()).collect();
        let connecting = s.running.len() - connected.len();
        let session = match (connected.as_slice(), connecting) {
            ([], 0) => None,
            ([r], 0) => Some((theme.success, r.doing())),
            (c, 0) => Some((theme.success, format!("正在连着 {} 台设备", c.len()))),
            ([], 1) => Some((theme.ring, format!("正在连接 {}…", s.running[0].name))),
            ([], n) => Some((theme.ring, format!("正在连接 {n} 台设备…"))),
            (c, n) => Some((theme.success, format!("正在连着 {} 台设备，{n} 台连接中", c.len()))),
        };
        h_flex()
            .h(px(26.))
            .flex_none()
            .px_3()
            .gap_4()
            .bg(theme.status_bar)
            .border_t_1()
            .border_color(theme.status_bar_border)
            .text_size(px(12.))
            .text_color(theme.muted_foreground)
            .children(host.map(|(c, t)| status_item(c, t)))
            .children(warning)
            .children(session.map(|(c, t)| status_item(c, t)))
            .child(div().flex_1())
            .child(format!("v{}", app_version()))
    }

    /// 选择图片…: the picture sent to the host when this viewer turns on the privacy screen.
    fn pick_privacy_image(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("用作隐私屏".into()),
        });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = rx.await else {
                return;
            };
            let Some(p) = paths.into_iter().next() else {
                return;
            };
            // Shrinking a large picture takes a moment: off the UI thread.
            let r = cx
                .background_executor()
                .spawn(async move { crate::picture::set_privacy_image_file(&p) })
                .await;
            let _ = this.update(cx, |this, cx| {
                match r {
                    Ok(()) => {
                        this.privacy_img_error = None;
                        let s = this.state.read(cx);
                        s.notify_privacy_image_changed();
                        this.privacy_img_note =
                            (!s.running.is_empty()).then(|| "图片已保存；正在进行的会话里会马上换上。".into());
                    }
                    Err(e) => {
                        this.privacy_img_error = Some(e);
                        this.privacy_img_note = None;
                    }
                }
                this.privacy_img = None;
                cx.notify();
            });
        })
        .detach();
    }

    fn clear_privacy_image(&mut self, cx: &mut Context<Self>) {
        match uulan_core::config::set_privacy_image(None) {
            Ok(()) => {
                self.privacy_img_error = None;
                let s = self.state.read(cx);
                s.notify_privacy_image_changed();
                self.privacy_img_note =
                    (!s.running.is_empty()).then(|| "已恢复默认黑屏；正在进行的会话里会马上换上。".into());
            }
            Err(e) => {
                self.privacy_img_error = Some(e);
                self.privacy_img_note = None;
            }
        }
        self.privacy_img = None;
        cx.notify();
    }

    /// 隐私屏图片 on the 设置 page: what this viewer sends to the host when turning on the privacy screen.
    fn privacy_image_row(
        &mut self,
        first: bool,
        theme: &Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let pic = self.privacy_img.get_or_insert_with(privacy_preview).clone();
        let preview = div()
            .w(px(128.))
            .h(px(72.))
            .rounded(px(4.))
            .overflow_hidden()
            .border_1()
            .border_color(theme.border)
            .bg(black())
            .flex()
            .items_center()
            .justify_center()
            .map(|d| match pic.clone() {
                Some(img) => d.child(img_el(img).size_full().object_fit(ObjectFit::Cover)),
                None => d.child(
                    div()
                        .text_size(px(11.))
                        .text_color(white().opacity(0.6))
                        .child("黑屏"),
                ),
            });
        let buttons = h_flex()
            .gap_1()
            .child(
                Button::new("privacy-pick")
                    .outline()
                    .small()
                    .label(if pic.is_some() {
                        "更换图片…"
                    } else {
                        "选择图片…"
                    })
                    .on_click(cx.listener(|this, _, _, cx| this.pick_privacy_image(cx))),
            )
            .when(pic.is_some(), |d| {
                d.child(
                    Button::new("privacy-clear")
                        .ghost()
                        .small()
                        .label("恢复黑屏")
                        .on_click(cx.listener(|this, _, _, cx| this.clear_privacy_image(cx))),
                )
            });
        setting_row(
            "隐私屏图片",
            Some(
                match (&self.privacy_img_error, &self.privacy_img_note) {
                    (Some(e), _) => e.clone(),
                    (None, Some(n)) => n.clone(),
                    (None, None) => {
                        "开启隐私屏时显示在对方的屏幕上".into()
                    }
                }
                .into(),
            ),
            h_flex().gap_3().child(preview).child(buttons),
            first,
            theme,
        )
        .into_any_element()
    }

    fn pick_save_dir(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("放在这里".into()),
        });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = rx.await else { return };
            let Some(dir) = paths.into_iter().next() else { return };
            // May wait for a sleeping drive or for the person (macOS asks about some folders).
            let (d, r) = cx
                .background_executor()
                .spawn(async move {
                    let r = uulan_core::files::check_save_dir(&dir);
                    (dir, r)
                })
                .await;
            let _ = this.update(cx, |this, cx| match (r, d.to_str()) {
                (Ok(()), Some(path)) => this.set_save_dir(path.to_string(), cx),
                (Ok(()), None) => {
                    this.save_dir_error = Some("这个文件夹的名字里有不能识别的字符，请换一个".into());
                    cx.notify();
                }
                (Err(e), _) => {
                    this.save_dir_error = Some(format!("不能往 {} 里放文件：{e}", d.display()));
                    cx.notify();
                }
            });
        })
        .detach();
    }

    /// Empty: Downloads.
    fn set_save_dir(&mut self, dir: String, cx: &mut Context<Self>) {
        self.save_dir_error = None;
        self.state.update(cx, |s, cx| {
            s.cfg.save_dir = dir;
            s.save();
            cx.notify();
        });
        cx.notify();
    }

    fn save_dir_row(&self, theme: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let dir = self.state.read(cx).cfg.save_dir.clone();
        let chosen = !dir.is_empty();
        let desc = match &self.save_dir_error {
            Some(e) => e.clone(),
            None if chosen => format!("{dir}（这个文件夹用不了时，比如移动硬盘没插，改放「下载」）"),
            None => "「下载」文件夹".into(),
        };
        let buttons = h_flex()
            .gap_1()
            .child(
                Button::new("save-dir-pick")
                    .outline()
                    .small()
                    .label("更改…")
                    .on_click(cx.listener(|this, _, _, cx| this.pick_save_dir(cx))),
            )
            .when(chosen, |d| {
                d.child(
                    Button::new("save-dir-clear")
                        .ghost()
                        .small()
                        .label("恢复默认")
                        .on_click(cx.listener(|this, _, _, cx| this.set_save_dir(String::new(), cx))),
                )
            });
        setting_row("保存位置", Some(desc.into()), buttons, true, theme).into_any_element()
    }

    /// 隐私屏 on the 本机 page: the key that takes it away at this computer.
    fn privacy_block(&self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let hotkey = if cfg!(target_os = "macos") { "⌃⌥P" } else { "Ctrl+Alt+P" };
        v_flex()
            .gap_2()
            .child(section_with_hint("隐私屏", "对方在控制时可以让这台电脑的屏幕变黑或显示图片", &theme))
            .child(group(&theme).child(setting_row(
                "在这台电脑上关掉",
                Some("在这台电脑的键盘上按，屏幕马上恢复，对方会收到提示".into()),
                div().font_family(theme.mono_font_family.clone()).text_sm().child(hotkey),
                true,
                &theme,
            )))
            .into_any_element()
    }

    fn settings_page(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let s = self.state.read(cx);
        let theme = cx.theme().clone();
        let st = s.cfg.settings.clone();
        let ui = s.cfg.ui.clone();
        // Changed while sessions run: for the next connection (each session keeps its own).
        let (autostart_on, autostart_busy, autostart_error) = (s.autostart, s.autostart_busy, s.autostart_error.clone());
        type Set = fn(&mut uulan_core::config::Config, bool);
        let toggle = |id: &'static str,
                      label: &'static str,
                      tip: &'static str,
                      value: bool,
                      set: Set,
                      first: bool,
                      cx: &mut Context<Self>| {
            setting_row(
                label,
                Some(tip.into()),
                Switch::new(id).checked(value).small().on_click(cx.listener(move |this, c: &bool, _, cx| {
                    let c = *c;
                    this.state.update(cx, |s, cx| {
                        set(&mut s.cfg, c);
                        s.save();
                        cx.notify();
                    });
                })),
                first,
                &theme,
            )
        };
        let appearance_ix = Appearance::ALL.iter().position(|a| *a == ui.appearance);
        let appearance = segmented(
            "appearance-choice",
            Appearance::ALL
                .iter()
                .map(|a| a.label().to_string())
                .collect(),
            appearance_ix,
            false,
            &theme,
            cx.listener(|this, ix: &usize, _, cx| {
                if let Some(a) = Appearance::ALL.get(*ix) {
                    this.set_appearance(*a, cx);
                }
            }),
        );
        let chroma_pyrowave = st.codec.is_pyrowave();
        let chroma_no_hevc = !chroma_pyrowave && s.hevc == Some(false);
        let chroma_h264 = st.codec == CodecPref::H264;
        let chroma_regions_only = st.composes_regions() && (chroma_no_hevc || chroma_h264);
        let chroma_disabled = !chroma_pyrowave && !chroma_regions_only && (chroma_no_hevc || chroma_h264);
        let chroma_tip = if chroma_pyrowave {
            "PyroWave 使用全分辨率 4:4:4 小波编解码，小字和代码边缘更锐利"
        } else if chroma_regions_only {
            "控制 Mac 时可用；控制 Windows 需要 HEVC"
        } else if chroma_no_hevc {
            "这台电脑不能解码 HEVC，用不了"
        } else if chroma_h264 {
            "需要 HEVC 或 PyroWave，「设备」页现在选的是 H.264"
        } else {
            "小字和彩色文字更清楚，要双方显卡支持"
        };
        let key_map = self.key_map_rows(st.keys(), &theme, cx);
        let fullscreen_tip = if cfg!(target_os = "macos") {
            "连接后直接全屏（⌃⌥⇧F 切换）"
        } else {
            "连接后直接全屏（Ctrl+Alt+Shift+F 切换）"
        };
        let toolbar_tip = if cfg!(target_os = "macos") {
            "点一下打开控制中心，可以拖到任意一边（⌃⌥⇧T）"
        } else {
            "点一下打开控制中心，可以拖到任意一边（Ctrl+Alt+Shift+T）"
        };
        let privacy_img = self.privacy_image_row(false, &theme, cx);
        let save_dir = self.save_dir_row(&theme, cx);
        let autostart = autostart_on.map(|on| {
            let tip = match &autostart_error {
                Some(e) => e.clone(),
                None if cfg!(target_os = "macos") => "登录后在菜单栏里启动，不打开主窗口".to_string(),
                None => "登录后在托盘里启动，不打开主窗口；改动时 Windows 可能请求管理员授权".to_string(),
            };
            setting_row(
                "开机启动",
                Some(tip.into()),
                Switch::new("autostart").checked(on).small().disabled(autostart_busy).on_click(cx.listener(
                    |this, c: &bool, _, cx| {
                        let c = *c;
                        this.state.update(cx, |s, cx| s.set_autostart(c, cx));
                    },
                )),
                false,
                &theme,
            )
        });
        v_flex()
            .gap_5()
            .child(page_header("设置", "", None, &theme))
            .child(
                v_flex().gap_2().child(section("外观", &theme)).child(group(&theme).child(setting_row(
                    "主题",
                    None,
                    appearance,
                    true,
                    &theme,
                ))),
            )
            .child(
                v_flex().gap_2().child(section_with_hint("远程会话", "从下次连接起生效；正在进行的会话在它的控制中心里改", &theme)).child(
                    group(&theme)
                        .child(toggle("audio", "声音", "播放对方电脑的声音", st.audio, |c, v| c.settings.audio = v, true, cx))
                        .child(toggle("clipboard", "剪贴板同步", "两边复制的文字和文件自动同步", st.clipboard, |c, v| c.settings.clipboard = v, false, cx))
                        .child(setting_row(
                            "4:4:4 清晰文字（办公/代码）",
                            Some(chroma_tip.into()),
                            Switch::new("chroma_444")
                                .checked(st.chroma_444 && !chroma_no_hevc && !chroma_h264)
                                .small()
                                .disabled(chroma_disabled)
                                .on_click(cx.listener(|this, c: &bool, _, cx| {
                                    let c = *c;
                                    this.state.update(cx, |s, cx| {
                                        s.cfg.settings.chroma_444 = c;
                                        s.save();
                                        cx.notify();
                                    });
                                })),
                            false,
                            &theme,
                        ))
                        .child(toggle("fullscreen", "全屏启动", fullscreen_tip, st.fullscreen, |c, v| c.settings.fullscreen = v, false, cx))
                        .when(cfg!(windows), |g| {
                            g.child(toggle(
                                "vsync",
                                "垂直同步",
                                "画面不撕裂，但多 0–1 帧延迟",
                                st.vsync,
                                |c, v| c.settings.vsync = v,
                                false,
                                cx,
                            ))
                        })
                        .child(toggle(
                            "cursor",
                            "光标画进视频",
                            "显示对方画面里的鼠标指针；关着时用本机的，手感更快",
                            st.cursor_in_video,
                            |c, v| c.settings.cursor_in_video = v,
                            false,
                            cx,
                        ))
                        .child(setting_row(
                            "传输分辨率上限",
                            Some("对方编码 4K 太慢、帧率上不去时再限制".into()),
                            Select::new(&self.resolution).w(px(210.)),
                            false,
                            &theme,
                        ))
                        .child(toggle(
                            "stats",
                            "显示统计",
                            "帧率、码率、延迟等，在标题栏；全屏时在右下角",
                            st.show_stats,
                            |c, v| c.settings.show_stats = v,
                            false,
                            cx,
                        ))
                        .child(toggle("toolbar", "全屏时显示悬浮按钮", toolbar_tip, st.show_toolbar, |c, v| c.settings.show_toolbar = v, false, cx))
                        .child(privacy_img),
                ),
            )
            .child(key_map)
            .child(
                v_flex()
                    .gap_2()
                    .child(section_with_hint("收到的文件", "控制和被控时都放在这里", &theme))
                    .child(group(&theme).child(save_dir)),
            )
            .child(
                v_flex().gap_2().child(section("程序", &theme)).child(
                    group(&theme)
                        .child(toggle(
                            "tray",
                            "关闭窗口时留在托盘",
                            "关掉主窗口后仍可被控",
                            ui.close_to_tray,
                            |c, v| c.ui.close_to_tray = v,
                            true,
                            cx,
                        ))
                        .child(toggle(
                            "hide",
                            "会话开始后最小化主窗口",
                            "断开后自动回来",
                            ui.hide_during_session,
                            |c, v| c.ui.hide_during_session = v,
                            false,
                            cx,
                        ))
                        .children(autostart),
                ),
            )
            .into_any_element()
    }

    /// 按键映射: what each modifier key here is on a computer of the other kind, one to one.
    fn key_map_rows(&self, keys: KeyMap, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let (here, there, hint) = if cfg!(target_os = "macos") {
            (OS_MAC, OS_WINDOWS, "控制 Windows 时，这台 Mac 的修饰键对应对方的哪个键")
        } else {
            (OS_WINDOWS, OS_MAC, "控制 Mac 时，这台电脑的修饰键对应对方的哪个键")
        };
        let mut rows = group(theme);
        for (i, key) in ModKey::ALL.into_iter().enumerate() {
            let choice = segmented(
                ["key-ctrl", "key-alt", "key-win"][i],
                ModKey::ALL.iter().map(|k| k.name(there).to_string()).collect(),
                ModKey::ALL.iter().position(|k| *k == keys.get(key)),
                false,
                theme,
                cx.listener(move |this, ix: &usize, _, cx| {
                    let Some(to) = ModKey::ALL.get(*ix).copied() else { return };
                    this.set_key_map(cx, |keys| keys.set(key, to));
                }),
            );
            let tip = match (key, keys == KeyMap::default()) {
                (ModKey::Ctrl, true) if cfg!(windows) => Some("Ctrl+C/V/Z 就是对方的 ⌘C/V/Z".into()),
                (ModKey::Win, true) if cfg!(target_os = "macos") => Some("⌘C/V/Z 就是对方的 Ctrl+C/V/Z".into()),
                _ => None,
            };
            rows = rows.child(setting_row(format!("{} 键", key.name(here)), tip, choice, i == 0, theme));
        }
        let reset = Button::new("reset-keys")
            .label("还原默认按键")
            .small()
            .disabled(keys == KeyMap::default())
            .on_click(cx.listener(|this, _, _, cx| this.set_key_map(cx, |keys| *keys = KeyMap::default())));
        rows = rows.child(setting_row(
            "一一对应",
            Some("改了一个键，原来占用它的键会自动换过来".into()),
            reset,
            false,
            theme,
        ));
        v_flex().gap_2().child(section_with_hint("按键映射", hint, theme)).child(rows)
    }

    fn set_key_map(&mut self, cx: &mut Context<Self>, change: impl FnOnce(&mut KeyMap)) {
        self.state.update(cx, |s, cx| {
            let mut keys = s.cfg.settings.keys();
            change(&mut keys);
            s.cfg.settings.set_keys(keys);
            s.save();
            cx.notify();
        });
    }

    fn about_page(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let dir = uulan_core::config::data_dir()
            .map(|d| d.display().to_string())
            .unwrap_or_default();
        let keys = [
            ('F', "全屏 / 退出全屏"),
            ('G', "游戏模式（锁定鼠标）"),
            ('O', "打开控制中心"),
            ('D', "切换下一个屏幕"),
            ('T', "显示 / 隐藏全屏悬浮按钮"),
            ('S', "显示统计"),
            ('M', "最小化"),
            ('Q', "断开"),
        ];
        let mut shortcuts = group(&theme);
        for (i, (k, d)) in keys.iter().enumerate() {
            // Mac writes a shortcut as one key cap (⌃⌥⇧F), Windows as one per key.
            let caps: Vec<String> = if cfg!(target_os = "macos") {
                vec![format!("⌃⌥⇧{k}")]
            } else {
                ["Ctrl", "Alt", "Shift", &k.to_string()]
                    .map(String::from)
                    .to_vec()
            };
            let combo = h_flex()
                .gap_1()
                .children(caps.into_iter().map(|c| kbd(c, &theme)));
            shortcuts = shortcuts.child(
                h_flex()
                    .px_4()
                    .py_2()
                    .justify_between()
                    .when(i > 0, |d| d.border_t_1().border_color(theme.border))
                    .child(div().text_sm().child(*d))
                    .child(combo),
            );
        }
        v_flex()
            .gap_5()
            .child(page_header("关于", "", None, &theme))
            .child(
                group(&theme).child(
                    v_flex()
                        .px_4()
                        .py_3()
                        .gap_0p5()
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(format!("uulan {}", app_version())),
                        )
                        .child(
                            div()
                                .text_sm()
                                .text_color(theme.muted_foreground)
                                .child(format!(
                                    "协议 v{}  ·  {}",
                                    uulan_core::proto::VERSION,
                                    if cfg!(target_os = "macos") {
                                        "macOS"
                                    } else {
                                        "Windows"
                                    }
                                )),
                        ),
                ),
            )
            .child(
                v_flex()
                    .gap_2()
                    .child(section("更新", &theme))
                    .child(group(&theme).child(self.update_row(cx))),
            )
            .child(
                v_flex()
                    .gap_2()
                    .child(section("远程窗口快捷键", &theme))
                    .child(shortcuts),
            )
            .child(
                v_flex().gap_2().child(section("配置和日志", &theme)).child(
                    group(&theme)
                        .child(
                            h_flex()
                                .px_4()
                                .py_2()
                                .gap_2()
                                .justify_between()
                                .child(
                                    div()
                                        .text_sm()
                                        .font_family(theme.mono_font_family.clone())
                                        .child(dir.clone()),
                                )
                                .child(
                                    Button::new("copy-dir")
                                        .icon(IconName::Copy)
                                        .ghost()
                                        .xsmall()
                                        .tooltip("复制路径")
                                        .on_click(move |_, _, cx| {
                                            cx.write_to_clipboard(ClipboardItem::new_string(
                                                dir.clone(),
                                            ))
                                        }),
                                ),
                        )
                        .child(self.log_export_row(cx)),
                ),
            )
            .into_any_element()
    }

    /// 关于 → 配置和日志: everything for a bug report in one zip, shown in Explorer / Finder.
    fn log_export_row(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let export = self.state.read(cx).log_export.clone();
        let running = matches!(export, LogExport::Running);
        let hint = if cfg!(target_os = "macos") {
            "遇到问题时发给开发者：日志和系统信息的 zip，放在「下载」文件夹，里面没有密码"
        } else {
            "遇到问题时发给开发者：日志和系统、显卡信息的 zip，放在桌面，里面没有密码"
        };
        let result = match export {
            LogExport::Done(p) => Some((false, format!("已保存：{}", p.display()), Some(p))),
            LogExport::Failed(e) => Some((true, format!("导出失败：{e}"), None)),
            LogExport::Idle | LogExport::Running => None,
        };
        v_flex()
            .px_4()
            .py_3()
            .gap_2()
            .border_t_1()
            .border_color(theme.border)
            .child(
                h_flex()
                    .gap_6()
                    .justify_between()
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w(px(0.))
                            .gap_0p5()
                            .child(div().child("导出日志"))
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(theme.muted_foreground)
                                    .child(hint),
                            ),
                    )
                    .child(
                        Button::new("export-logs")
                            .icon(IconName::FileText)
                            .label(if running {
                                "正在导出"
                            } else {
                                "导出日志"
                            })
                            .small()
                            .loading(running)
                            .disabled(running)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.state.update(cx, |s, cx| {
                                    s.export_logs();
                                    cx.notify();
                                })
                            })),
                    ),
            )
            .when_some(result, |d, (err, text, path)| {
                d.child(
                    h_flex()
                        .gap_2()
                        .child(
                            div()
                                .flex_1()
                                .min_w(px(0.))
                                .text_sm()
                                .text_color(if err { theme.danger } else { theme.success })
                                .child(text),
                        )
                        .when_some(path, |d, p| {
                            d.child(
                                Button::new("reveal-logs")
                                    .icon(IconName::FolderOpen)
                                    .label(if cfg!(target_os = "macos") {
                                        "在访达中显示"
                                    } else {
                                        "在文件夹中显示"
                                    })
                                    .ghost()
                                    .xsmall()
                                    .on_click(move |_, _, cx| cx.reveal_path(&p)),
                            )
                        }),
                )
            })
    }
}

fn install_button_label(stage: &crate::update::InstallStage, can_install: bool) -> &'static str {
    if !can_install {
        return "前往下载";
    }
    match stage {
        crate::update::InstallStage::Downloading => "正在下载…",
        crate::update::InstallStage::Verifying => "正在校验…",
        crate::update::InstallStage::Launching => "正在启动安装…",
        crate::update::InstallStage::Launched(_) => "重新启动安装",
        crate::update::InstallStage::Idle | crate::update::InstallStage::Error(_) => "立即更新",
    }
}

impl MainView {
    /// On top of every page while a newer version is offered (not skipped, not closed).
    fn update_banner(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let (u, stage) = {
            let s = self.state.read(cx);
            (s.update_banner()?.clone(), s.update.install.clone())
        };
        let theme = cx.theme().clone();
        let can_install = crate::update::can_auto_install(&u);
        let busy = stage.is_busy();
        let title = if u.nightly {
            format!("有新的测试版（{}）", u.version)
        } else {
            format!("uulan 有新版本 {}", u.version)
        };
        let mut detail = format!("当前是 {}", app_version());
        if !u.date.is_empty() {
            detail += &format!("，新版 {} 发布", u.date);
        }
        if can_install {
            detail += "。设置和连接过的电脑都会保留。";
        } else {
            detail += &format!("。到 GitHub 下载 {} 安装，设置和连接过的电脑都会保留。", crate::update::asset(&u));
        }
        let feedback = match &stage {
            crate::update::InstallStage::Launched(msg) => Some((msg.clone(), theme.success)),
            crate::update::InstallStage::Error(e) => Some((e.clone(), theme.danger)),
            _ => None,
        };
        let banner = h_flex()
            .items_start()
            .gap_3()
            .px_4()
            .py_3()
            .rounded(px(7.))
            .border_1()
            .border_color(theme.primary.opacity(0.3))
            .bg(theme.primary.opacity(0.07))
            .child(
                div()
                    .pt(px(2.))
                    .child(Icon::new(IconName::ArrowUp).text_color(theme.primary)),
            )
            .child(
                v_flex()
                    .flex_1()
                    .min_w(px(0.))
                    .gap_1()
                    .child(div().font_weight(FontWeight::SEMIBOLD).child(title))
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme.muted_foreground)
                            .child(detail),
                    )
                    .when_some(feedback, |d, (text, color)| {
                        d.child(div().text_sm().text_color(color).child(text))
                    })
                    .child(
                        h_flex()
                            .pt_1()
                            .gap_2()
                            .child(
                                Button::new("update-install")
                                    .primary()
                                    .small()
                                    .icon(if can_install {
                                        IconName::ArrowUp
                                    } else {
                                        IconName::ExternalLink
                                    })
                                    .label(install_button_label(&stage, can_install))
                                    .loading(busy)
                                    .disabled(busy)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.state.update(cx, |s, cx| {
                                            if can_install {
                                                s.install_update(cx);
                                            } else {
                                                s.open_update(cx);
                                            }
                                        })
                                    })),
                            )
                            .when(can_install, |d| {
                                d.child(
                                    Button::new("update-open")
                                        .ghost()
                                        .small()
                                        .icon(IconName::ExternalLink)
                                        .label("发布页")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.state.update(cx, |s, cx| s.open_update(cx))
                                        })),
                                )
                            })
                            .child(
                                Button::new("update-skip")
                                    .ghost()
                                    .small()
                                    .label("跳过这个版本")
                                    .disabled(busy)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.state.update(cx, |s, cx| s.skip_update(cx))
                                    })),
                            ),
                    ),
            )
            .child(
                Button::new("update-later")
                    .icon(IconName::Close)
                    .ghost()
                    .xsmall()
                    .tooltip("稍后再说")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.state.update(cx, |s, cx| s.dismiss_update(cx))
                    })),
            );
        Some(banner.into_any_element())
    }

    /// 关于 → 更新: the latest check's answer, checking by hand, and the one-click update button.
    fn update_row(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let s = self.state.read(cx);
        let st = s.update.clone();
        let skipped = st
            .found
            .as_ref()
            .is_some_and(|u| u.version == s.cfg.ui.skipped_update);
        let can_install = st
            .found
            .as_ref()
            .is_some_and(crate::update::can_auto_install);
        let busy = st.install.is_busy();
        let (status, color) = if st.checking {
            ("正在检查…".to_string(), theme.muted_foreground)
        } else if let Some(u) = &st.found {
            let date = if u.date.is_empty() {
                String::new()
            } else {
                format!("（{} 发布）", u.date)
            };
            (
                format!(
                    "有新版本 {}{date}{}",
                    u.label(),
                    if skipped { "，已跳过" } else { "" }
                ),
                theme.primary,
            )
        } else if let Some(e) = &st.error {
            (format!("检查失败：{e}"), theme.danger)
        } else if st.checked_at.is_some() {
            ("已是最新版本".to_string(), theme.success)
        } else {
            ("还没检查过".to_string(), theme.muted_foreground)
        };
        let check_err = (st.found.is_some()).then(|| st.error.clone()).flatten();
        let feedback = match &st.install {
            crate::update::InstallStage::Launched(msg) => Some((msg.clone(), theme.success)),
            crate::update::InstallStage::Error(e) => Some((e.clone(), theme.danger)),
            _ => None,
        };
        let notes = st
            .found
            .as_ref()
            .map(|u| u.notes.clone())
            .unwrap_or_default();
        let found = st.found.is_some();
        let checking = st.checking;
        let stage = st.install;
        v_flex().px_4().py_3().gap_2().child(
            h_flex()
                .gap_6()
                .justify_between()
                .child(
                    v_flex()
                        .flex_1()
                        .min_w(px(0.))
                        .gap_0p5()
                        .child(div().text_color(color).child(status))
                        .when_some(check_err, |d, e| {
                            d.child(div().text_sm().text_color(theme.danger).child(format!("最近检查失败：{e}")))
                        })
                        .children(notes.into_iter().map(|n| div().text_sm().child(format!("· {n}"))))
                        .when_some(feedback, |d, (text, color)| {
                            d.child(div().text_sm().text_color(color).child(text))
                        })
                        .child(
                            div()
                                .text_sm()
                                .text_color(theme.muted_foreground)
                                .child("每 6 小时在后台到 GitHub 查一次，不发送本机的任何信息"),
                        ),
                )
                .child(
                    h_flex()
                        .gap_2()
                        .flex_none()
                        .when(found, |d| {
                            d.child(
                                Button::new("about-update-install")
                                    .primary()
                                    .small()
                                    .icon(if can_install { IconName::ArrowUp } else { IconName::ExternalLink })
                                    .label(install_button_label(&stage, can_install))
                                    .loading(busy)
                                    .disabled(busy)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.state.update(cx, |s, cx| {
                                            if can_install {
                                                s.install_update(cx);
                                            } else {
                                                s.open_update(cx);
                                            }
                                        })
                                    })),
                            )
                            .when(can_install, |d| {
                                d.child(
                                    Button::new("about-update-open")
                                        .ghost()
                                        .small()
                                        .icon(IconName::ExternalLink)
                                        .label("发布页")
                                        .on_click(cx.listener(|this, _, _, cx| this.state.update(cx, |s, cx| s.open_update(cx)))),
                                )
                            })
                        })
                        .child(
                            Button::new("check-updates")
                                .icon(IconName::RefreshCw)
                                .label(if checking { "正在检查" } else { "检查更新" })
                                .small()
                                .when(found, |b| b.ghost())
                                .loading(checking)
                                .disabled(checking || busy)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.state.update(cx, |s, cx| {
                                        s.check_updates();
                                        cx.notify();
                                    })
                                })),
                        ),
                ),
        )
    }
}

impl Render for MainView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let _ = window;
        let page = self.state.read(cx).page;
        let content = match page {
            Page::Devices => self.devices_page(cx),
            Page::Screen => self.screen_page(cx),
            Page::Host => self.host_page(cx),
            Page::Settings => self.settings_page(cx),
            Page::About => self.about_page(cx),
        };
        // (On 关于 the 更新 row says the same.)
        let banner = if page == Page::About { None } else { self.update_banner(cx) };
        let theme = cx.theme().clone();
        v_flex()
            .size_full()
            .bg(theme.background)
            .text_color(theme.foreground)
            .child(self.title_bar(cx))
            .child(
                h_flex()
                    .flex_1()
                    .min_h(px(0.))
                    .w_full()
                    .child(self.sidebar(cx))
                    .child(
                        div()
                            .id("content")
                            .flex_1()
                            .h_full()
                            .track_scroll(&self.scroll)
                            .overflow_y_scroll()
                            .child(
                                v_flex()
                                    .w_full()
                                    .max_w(px(720.))
                                    .mx_auto()
                                    .px_6()
                                    .pt_5()
                                    .pb_8()
                                    .gap_5()
                                    .children(banner)
                                    .child(content),
                            ),
                    ),
            )
            .child(self.status_bar(cx))
    }
}

// ---------------------------------------------------------------- small pieces

fn page_name(p: Page) -> &'static str {
    match p {
        Page::Devices => "设备",
        Page::Screen => "副屏",
        Page::Host => "本机",
        Page::Settings => "设置",
        Page::About => "关于",
    }
}

/// Segmented choice (a track with the picked option raised), like Zed's toggle groups.
fn segmented(
    id: &'static str,
    items: Vec<String>,
    picked: Option<usize>,
    disabled: bool,
    theme: &Theme,
    on_pick: impl Fn(&usize, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let on_pick = std::rc::Rc::new(on_pick);
    let chip = if theme.is_dark() {
        theme.secondary_active
    } else {
        theme.popover
    };
    h_flex()
        .p(px(2.))
        .gap(px(2.))
        .rounded(px(6.))
        .border_1()
        .border_color(theme.border)
        .bg(theme.muted)
        .when(disabled, |d| d.opacity(0.55))
        .children(items.into_iter().enumerate().map(|(i, label)| {
            let sel = picked == Some(i);
            let f = on_pick.clone();
            div()
                .id((id, i))
                .h(px(24.))
                .px_2p5()
                .flex()
                .items_center()
                .rounded(px(4.))
                .text_sm()
                .map(|d| {
                    if sel {
                        d.bg(chip).text_color(theme.foreground).shadow_xs()
                    } else {
                        d.text_color(theme.muted_foreground)
                    }
                })
                .when(!sel && !disabled, |d| {
                    d.cursor_pointer()
                        .hover(|d| d.text_color(theme.foreground))
                        .on_click(move |_, window, cx| f(&i, window, cx))
                })
                .child(label)
        }))
}

fn page_header(
    title: &'static str,
    desc: &'static str,
    action: Option<AnyElement>,
    theme: &Theme,
) -> impl IntoElement {
    h_flex()
        .justify_between()
        .items_end()
        .child(
            v_flex()
                .gap_0p5()
                .child(div().text_lg().font_weight(FontWeight::SEMIBOLD).child(title))
                .when(!desc.is_empty(), |d| d.child(div().text_sm().text_color(theme.muted_foreground).child(desc))),
        )
        .children(action)
}

/// The privacy screen's picture for the 设置 page, read from the data folder (None: black).
fn privacy_preview() -> Option<Arc<Image>> {
    let bytes = std::fs::read(uulan_core::config::privacy_image_path()?).ok()?;
    let format = match uulan_core::config::picture_kind(&bytes)? {
        "png" => ImageFormat::Png,
        "jpeg" => ImageFormat::Jpeg,
        "bmp" => ImageFormat::Bmp,
        "gif" => ImageFormat::Gif,
        _ => ImageFormat::Tiff,
    };
    Some(Arc::new(Image::from_bytes(format, bytes)))
}

fn img_el(i: Arc<Image>) -> Img {
    img(ImageSource::Image(i))
}

fn section(t: impl Into<SharedString>, theme: &Theme) -> impl IntoElement {
    div().px_1().text_sm().font_weight(FontWeight::MEDIUM).text_color(theme.muted_foreground).child(t.into())
}

/// 局域网 or 外网: the head of its area, on 设备 and on 本机.
fn area(far: bool, theme: &Theme) -> Div {
    h_flex()
        .gap_2()
        .child(Icon::new(if far { IconName::Globe } else { IconName::Wifi }).text_color(theme.link))
        .child(div().text_base().font_weight(FontWeight::SEMIBOLD).child(if far { "外网" } else { "局域网" }))
}

fn section_with_hint(t: &'static str, hint: &'static str, theme: &Theme) -> impl IntoElement {
    h_flex()
        .px_1()
        .gap_2()
        .items_baseline()
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.muted_foreground)
                .child(t),
        )
        .child(
            div()
                .text_size(px(12.))
                .text_color(theme.muted_foreground.opacity(0.75))
                .child(hint),
        )
}

/// A bordered box of rows (settings, form).
fn group(theme: &Theme) -> Div {
    v_flex()
        .rounded(px(8.))
        .border_1()
        .border_color(theme.border)
        .bg(theme.colors.list)
}

/// A group for a list: rows get their own rounded highlight.
fn list_group(theme: &Theme) -> Div {
    group(theme).p_1().gap_px()
}

fn list_row(id: impl Into<ElementId>, selected: bool, theme: &Theme) -> Stateful<Div> {
    h_flex()
        .id(id.into())
        .gap_3()
        .px_3()
        .py_2()
        .rounded(px(6.))
        .cursor_pointer()
        .map(|d| {
            if selected {
                d.bg(theme.list_active)
            } else {
                d.hover(|d| d.bg(theme.list_hover))
            }
        })
}

/// Title (and description) on the left, a control on the right; a divider above unless first.
fn setting_row(
    title: impl Into<SharedString>,
    desc: Option<SharedString>,
    control: impl IntoElement,
    first: bool,
    theme: &Theme,
) -> impl IntoElement {
    h_flex()
        .px_4()
        .py_3()
        .gap_6()
        .justify_between()
        .when(!first, |d| d.border_t_1().border_color(theme.border))
        .child(
            v_flex()
                .flex_1()
                .min_w(px(0.))
                .gap_0p5()
                .child(div().child(title.into()))
                .children(
                    desc.map(|t| div().text_sm().text_color(theme.muted_foreground).child(t)),
                ),
        )
        .child(div().flex_none().child(control))
}

/// Label on the left (fixed width), value next to it; a divider above unless first.
fn info_row(
    label: &'static str,
    value: impl IntoElement,
    first: bool,
    theme: &Theme,
) -> impl IntoElement {
    h_flex()
        .px_4()
        .py_2p5()
        .gap_4()
        .when(!first, |d| d.border_t_1().border_color(theme.border))
        .child(
            div()
                .w(px(LABEL_W))
                .flex_none()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(label),
        )
        .child(value)
}

fn form_row(label: &'static str, field: impl IntoElement, theme: &Theme) -> impl IntoElement {
    h_flex()
        .gap_4()
        .items_center()
        .child(
            div()
                .w(px(LABEL_W))
                .flex_none()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(label),
        )
        .child(field)
}

fn dot(c: Hsla) -> impl IntoElement {
    div().size(px(7.)).flex_none().rounded_full().bg(c)
}

/// The head of a group whose setting is missing and matters (Permission::warning).
fn warning_banner(title: &'static str, detail: &'static str, theme: &Theme) -> impl IntoElement {
    h_flex()
        .items_start()
        .gap_3()
        .px_4()
        .py_3()
        .rounded_t(px(7.))
        .bg(theme.warning.opacity(0.12))
        .child(
            div()
                .pt(px(2.))
                .child(Icon::new(IconName::TriangleAlert).text_color(theme.warning)),
        )
        .child(
            v_flex()
                .flex_1()
                .min_w(px(0.))
                .gap_1()
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.warning)
                        .child(title),
                )
                .child(div().text_sm().text_color(theme.foreground).child(detail)),
        )
}

fn status_item(c: Hsla, text: String) -> impl IntoElement {
    h_flex().gap_1p5().child(dot(c)).child(text)
}

fn tag(text: &'static str, theme: &Theme) -> Div {
    div()
        .px_1p5()
        .rounded(px(4.))
        .text_size(px(11.))
        .bg(theme.muted)
        .border_1()
        .border_color(theme.border)
        .text_color(theme.muted_foreground)
        .child(text)
}

fn kbd(text: String, theme: &Theme) -> impl IntoElement {
    div()
        .min_w(px(20.))
        .h(px(20.))
        .px_1p5()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(4.))
        .border_1()
        .border_color(theme.border)
        .bg(theme.muted)
        .text_size(px(12.))
        .text_color(theme.muted_foreground)
        .child(text)
}

fn card_text(
    title: String,
    sub: String,
    os: &'static str,
    online: bool,
    theme: &Theme,
) -> impl IntoElement {
    v_flex()
        .flex_1()
        .min_w(px(0.))
        .gap_0p5()
        .child(
            h_flex()
                .gap_2()
                .child(
                    div()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(if online {
                            theme.foreground
                        } else {
                            theme.muted_foreground
                        })
                        .child(title),
                )
                .when(!os.is_empty(), |d| d.child(tag(os, theme))),
        )
        .child(
            div()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(sub),
        )
}

fn format_app_version(pkg: &str, nightly_sha: Option<&str>) -> String {
    match nightly_sha.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sha) => format!("{pkg}-nightly ({sha})"),
        None => pkg.to_string(),
    }
}

/// This build's version: "0.4.0", or "0.4.0-nightly (abc1234)" from CI's nightly builds.
pub(crate) fn app_version() -> String {
    format_app_version(env!("CARGO_PKG_VERSION"), option_env!("UULAN_NIGHTLY_SHA"))
}

#[cfg(test)]
mod tests {
    use super::format_app_version;

    #[test]
    fn app_version_formats_release_and_nightly() {
        assert_eq!(format_app_version("0.4.0", None), "0.4.0");
        assert_eq!(format_app_version("0.4.0", Some("")), "0.4.0");
        assert_eq!(format_app_version("0.4.0", Some("  ")), "0.4.0");
        assert_eq!(
            format_app_version("0.4.0", Some("c103bfa")),
            "0.4.0-nightly (c103bfa)"
        );
    }
}
