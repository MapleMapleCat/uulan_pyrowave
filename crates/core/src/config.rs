//! Persistent settings, quality presets and remembered devices.

use crate::code::Code;
use crate::discovery::Found;
use crate::keymap::KeyMap;
use crate::net::Params;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Hardware H.264 encoders and decoders stop at 4096 pixels a side (HEVC: 8192).
pub const H264_MAX_SIDE: u32 = 4096;

/// 传输分辨率上限: the most the host may send. Normally its screen as it is (`Native`: no limit); a
/// lower one is for a GPU that can't keep up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Resolution {
    Native,
    R2160,
    R1944,
    R1800,
    R1440,
    R1080,
    R720,
}

impl Resolution {
    pub const ALL: [Resolution; 7] = [
        Resolution::Native,
        Resolution::R2160,
        Resolution::R1944,
        Resolution::R1800,
        Resolution::R1440,
        Resolution::R1080,
        Resolution::R720,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Resolution::Native => "Native",
            Resolution::R2160 => "R2160",
            Resolution::R1944 => "R1944",
            Resolution::R1800 => "R1800",
            Resolution::R1440 => "R1440",
            Resolution::R1080 => "R1080",
            Resolution::R720 => "R720",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Resolution::Native => "不限制",
            Resolution::R2160 => "最高 4K（3840×2160）",
            Resolution::R1944 => "最高 1944p（3456×1944）",
            Resolution::R1800 => "最高 1800p（3200×1800）",
            Resolution::R1440 => "最高 2K（2560×1440）",
            Resolution::R1080 => "最高 1080p（1920×1080）",
            Resolution::R720 => "最高 720p（1280×720）",
        }
    }

    /// What we ask the host for (0x0 = native). The host keeps its aspect ratio and
    /// never upscales, so on a 16:10 Mac "4K" means "as close to 4K as the panel allows".
    pub fn request(self) -> (u16, u16) {
        match self {
            Resolution::Native => (0, 0),
            Resolution::R2160 => (3840, 2160),
            Resolution::R1944 => (3456, 1944),
            Resolution::R1800 => (3200, 1800),
            Resolution::R1440 => (2560, 1440),
            Resolution::R1080 => (1920, 1080),
            Resolution::R720 => (1280, 720),
        }
    }

    /// Best guess of the stream size before connecting (for the bitrate estimate).
    pub fn estimate(self, native: Option<(u32, u32)>) -> (u32, u32) {
        let (nw, nh) = native.unwrap_or((2560, 1440));
        let (rw, rh) = self.request();
        if rw == 0 {
            return (nw, nh);
        }
        let s = (rw as f64 / nw as f64).min(rh as f64 / nh as f64).min(1.0);
        (
            (nw as f64 * s).round() as u32,
            (nh as f64 * s).round() as u32,
        )
    }
}

/// 画质: how hard the picture is compressed, i.e. the bitrate. Never its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quality {
    Smooth,
    High,
    Ultra,
    Original,
    Custom,
}

impl Quality {
    pub const ALL: [Quality; 5] = [
        Quality::Smooth,
        Quality::High,
        Quality::Ultra,
        Quality::Original,
        Quality::Custom,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Quality::Smooth => "Smooth",
            Quality::High => "High",
            Quality::Ultra => "Ultra",
            Quality::Original => "Original",
            Quality::Custom => "Custom",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Quality::Smooth => "流畅",
            Quality::High => "高清",
            Quality::Ultra => "超清",
            Quality::Original => "原画",
            Quality::Custom => "自定义",
        }
    }

    /// Bits per pixel per frame for inter-frame codecs (H.264/HEVC). Screen content compresses well;
    /// "原画" is visually lossless.
    fn bpp(self) -> f64 {
        match self {
            Quality::Smooth => 0.04,
            Quality::High => 0.08,
            Quality::Ultra => 0.15,
            Quality::Original | Quality::Custom => 0.30,
        }
    }

    /// Bits per pixel per frame for PyroWave (100% intra-frame wavelet codec, no temporal prediction).
    fn pyrowave_bpp(self) -> f64 {
        match self {
            Quality::Smooth => 0.15,
            Quality::High => 0.30,
            Quality::Ultra => 0.50,
            Quality::Original | Quality::Custom => 0.80,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CodecPref {
    Auto,
    H264,
    Hevc,
    #[serde(alias = "Pyrowave")]
    PyroWave,
    PyroWaveGpu,
}

impl CodecPref {
    pub const ALL: [CodecPref; 5] = [
        CodecPref::Auto,
        CodecPref::H264,
        CodecPref::Hevc,
        CodecPref::PyroWave,
        CodecPref::PyroWaveGpu,
    ];

    pub fn id(self) -> &'static str {
        match self {
            CodecPref::Auto => "Auto",
            CodecPref::H264 => "H264",
            CodecPref::Hevc => "Hevc",
            CodecPref::PyroWave => "PyroWave",
            CodecPref::PyroWaveGpu => "PyroWaveGpu",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CodecPref::Auto => "自动",
            CodecPref::H264 => "H.264",
            CodecPref::Hevc => "HEVC (H.265)",
            CodecPref::PyroWave => "PyroWave（CPU，实验）",
            CodecPref::PyroWaveGpu => "PyroWave（GPU，实验）",
        }
    }

    pub fn is_pyrowave(self) -> bool {
        matches!(self, CodecPref::PyroWave | CodecPref::PyroWaveGpu)
    }

    /// PyroWave is only wired through the Windows host/viewer today.
    pub fn supported_here(self) -> bool {
        !self.is_pyrowave() || cfg!(windows)
    }
}

/// A screen edge (the fullscreen floating button's).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EdgeSide {
    #[default]
    Top,
    Left,
    Right,
    Bottom,
}

impl EdgeSide {
    /// The name in `ui_json` and the Mac viewer's events.
    pub fn id(self) -> &'static str {
        match self {
            EdgeSide::Top => "top",
            EdgeSide::Left => "left",
            EdgeSide::Right => "right",
            EdgeSide::Bottom => "bottom",
        }
    }

    pub fn from_id(id: &str) -> Option<EdgeSide> {
        [EdgeSide::Top, EdgeSide::Left, EdgeSide::Right, EdgeSide::Bottom].into_iter().find(|s| s.id() == id)
    }
}

pub const FPS_CHOICES: [u16; 5] = [30, 60, 90, 120, 144];

/// This viewer composes region updates (client/src/win/regions.rs, ViewerRegions.swift).
pub const COMPOSES_REGIONS: bool = cfg!(any(windows, target_os = "macos", target_arch = "wasm32"));

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Saved under a new name: `resolution` was a choice with 2K as the default, and a saved one
    /// doesn't say whether it was picked.
    pub max_resolution: Resolution,
    pub fps: u16,
    pub quality: Quality,
    pub custom_mbps: u32,
    pub codec: CodecPref,
    pub chroma_444: bool,
    /// Region updates (局部更新): a desktop viewer of a Mac host gets only the changed parts of the
    /// screen, whatever the codec, also in 4:4:4. (Configs saved before they were on by default
    /// have them off as `hevc_regions`.)
    pub regions: bool,
    pub audio: bool,
    pub clipboard: bool,
    pub cursor_in_video: bool,
    /// What was a switch before `key_map`: kept in step with it, for older versions and the phones.
    pub swap_ctrl_cmd: bool,
    /// 按键映射 (None: never changed, as `swap_ctrl_cmd` says). See [`Settings::keys`].
    pub key_map: Option<KeyMap>,
    pub fullscreen: bool,
    pub vsync: bool,
    pub show_stats: bool,
    /// Fullscreen: the floating button.
    pub show_toolbar: bool,
    /// The screen edge the floating button sits at.
    pub edge_side: EdgeSide,
    /// Where along that edge (0 = left / top, 1 = right / bottom).
    pub edge_pos: f32,
    /// This device as a second screen: how big things are on it, and whether its own mouse,
    /// keyboard and touches work the main computer too.
    pub second_screen_text: crate::second_screen::TextSize,
    pub second_screen_input: bool,
    /// Windows: where the session window was when it closed, per host, newest first.
    pub window_places: Vec<crate::placement::WindowPlace>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            max_resolution: Resolution::Native,
            fps: 120,
            quality: Quality::Ultra,
            custom_mbps: 80,
            codec: CodecPref::Auto,
            chroma_444: false,
            regions: true,
            audio: true,
            clipboard: true,
            cursor_in_video: false,
            swap_ctrl_cmd: true,
            key_map: None,
            fullscreen: false,
            vsync: false,
            show_stats: true,
            show_toolbar: true,
            edge_side: EdgeSide::Top,
            edge_pos: 0.5,
            second_screen_text: Default::default(),
            second_screen_input: false,
            window_places: Vec::new(),
        }
    }
}

/// Parses and validates a custom bitrate input in Mbit/s.
///
/// For PyroWave, no artificial min/max cap is imposed: any valid positive integer that fits
/// the protocol's `u32` kbps field (`1..=4_294_967` Mbit/s) is accepted.
/// For H.264/HEVC, valid positive integers are clamped to `2..=400` Mbit/s.
pub fn parse_custom_mbps(raw: &str, pyrowave: bool) -> Result<u32, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("请输入码率");
    }
    if !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err("请输入合法数字");
    }
    let v = trimmed.parse::<u32>().map_err(|_| "码率数值超出范围")?;
    if v == 0 {
        return Err("码率必须大于 0");
    }
    if pyrowave {
        if v.checked_mul(1000).is_none() {
            return Err("码率数值超出范围");
        }
        Ok(v)
    } else {
        Ok(v.clamp(2, 400))
    }
}

impl Settings {
    /// The modifier keys as they reach a host with the other system.
    pub fn keys(&self) -> KeyMap {
        self.key_map.filter(KeyMap::is_one_to_one).unwrap_or(KeyMap::from_swap(self.swap_ctrl_cmd))
    }

    pub fn set_keys(&mut self, keys: KeyMap) {
        self.swap_ctrl_cmd = keys == KeyMap::default();
        self.key_map = Some(keys);
    }

    /// What a session changed (from `before`, its settings when it started, to `after`) applied
    /// to these: with several sessions open, one that ends keeps what the others and the main
    /// window changed meanwhile. Window places are kept per host.
    pub fn apply_changes(&mut self, before: &Settings, after: &Settings) {
        use serde_json::{to_value, Value};
        let (Ok(Value::Object(b)), Ok(Value::Object(a)), Ok(Value::Object(mut mine))) =
            (to_value(before), to_value(after), to_value(&*self))
        else {
            return;
        };
        for (k, v) in a {
            if k != "window_places" && b.get(&k) != Some(&v) {
                mine.insert(k, v);
            }
        }
        let places = std::mem::take(&mut self.window_places);
        if let Ok(s) = serde_json::from_value::<Settings>(Value::Object(mine)) {
            *self = s;
        }
        self.window_places = places;
        for p in after.window_places.iter().rev().filter(|p| !before.window_places.contains(p)) {
            crate::placement::remember(&mut self.window_places, p.clone());
        }
    }

    pub fn bitrate_kbps(&self, size: (u32, u32)) -> u32 {
        if self.quality == Quality::Custom {
            if self.codec.is_pyrowave() {
                return self.custom_mbps.max(1).saturating_mul(1000);
            }
            return self.custom_mbps.clamp(2, 400) * 1000;
        }
        let px = size.0 as f64 * size.1 as f64 * self.fps as f64;
        if self.codec.is_pyrowave() {
            let bpp = self.quality.pyrowave_bpp();
            return (px * bpp / 1000.0).round().clamp(1.0, u32::MAX as f64) as u32;
        }
        ((px * self.quality.bpp() / 1000.0) as u32).clamp(3_000, 400_000)
    }

    /// A quality's name and what it takes on a screen of `native` size: "超清（约 149 Mbit/s）".
    pub fn quality_label(&self, quality: Quality, native: Option<(u32, u32)>) -> String {
        let name = quality.label();
        let size = match (quality, native) {
            (Quality::Custom, _) => (0, 0), // doesn't go by the size
            (_, None) => return name.into(),
            (_, n) => self.max_resolution.estimate(n),
        };
        let kbps = Settings { quality, ..self.clone() }.bitrate_kbps(size);
        format!("{name}（{}{:.0} Mbit/s）", if quality == Quality::Custom { "" } else { "约 " }, kbps as f64 / 1000.0)
    }

    /// Whether it takes HEVC whatever the host's encoder is like: anything above ~4 MP (4K; Apple's
    /// H.264 encoder needs ~23 ms per 4K frame, HEVC ~10 ms), 4:4:4 (hardware decodes it in HEVC
    /// only) and region updates (about half as many bits). Below that see [`Self::prefer_hevc`].
    pub fn use_hevc(&self, size: (u32, u32), hevc_available: bool) -> bool {
        match self.codec {
            CodecPref::H264 | CodecPref::PyroWave | CodecPref::PyroWaveGpu => false,
            CodecPref::Hevc => true,
            CodecPref::Auto => {
                hevc_available && (self.chroma_444 || self.composes_regions() || size.0 as u64 * size.1 as u64 > 2560 * 1600)
            }
        }
    }

    /// "Automatic" where this computer decodes HEVC: the host is asked for it at any size, unless its
    /// GPU is faster with H.264 (`proto::CODEC_PREFER_HEVC`). It looks better at the same bitrate,
    /// and a Mac encodes it faster too (M4: 5 ms against 8.5 at 1080p, 7 against 9.3 at 1440p).
    pub fn prefer_hevc(&self, hevc_available: bool) -> bool {
        self.codec == CodecPref::Auto && hevc_available
    }

    /// Region updates asked for: the desktop viewers compose them (Windows, Mac; not the phones).
    /// PyroWave uses its own wavelet pipeline instead of H.264/HEVC region updates.
    pub fn composes_regions(&self) -> bool {
        self.regions && COMPOSES_REGIONS && !self.codec.is_pyrowave()
    }

    /// Whether to ask for 4:4:4 in this codec: region updates and PyroWave bring it in any, plain video in HEVC only.
    pub fn chroma_444_with(&self, hevc: bool) -> bool {
        self.chroma_444 && (hevc || self.codec.is_pyrowave() || self.composes_regions())
    }

    /// These settings as a host running `os` takes them (None: not known): only a Mac sends region
    /// updates, a Windows host none (its viewer needn't insist on HEVC for them).
    pub fn for_host(&self, os: Option<u8>) -> Settings {
        let mut s = self.clone();
        s.regions &= os != Some(crate::proto::OS_WINDOWS);
        s
    }

    pub fn to_params(&self, password: &str, display_id: u32, native: Option<(u32, u32)>, hevc_available: bool) -> Params {
        let (w, h) = self.max_resolution.request();
        let size = self.max_resolution.estimate(native);
        // A screen of unknown size may be 4K: the codec that does both.
        let hevc = self.use_hevc(self.max_resolution.estimate(native.or(Some((3840, 2160)))), hevc_available);
        let pyrowave = self.codec.is_pyrowave();
        Params {
            width: w,
            height: h,
            fps: self.fps,
            bitrate_kbps: self.bitrate_kbps(size),
            hevc,
            prefer_hevc: self.prefer_hevc(hevc_available),
            pyrowave,
            pyrowave_gpu: self.codec == CodecPref::PyroWaveGpu,
            chroma_444: self.chroma_444_with(hevc),
            cursor_in_video: self.cursor_in_video,
            audio: self.audio,
            clipboard: self.clipboard,
            display_id,
            password: password.to_string(),
            keys: self.keys(),
            viewport: None,
            screen: None,
            regions: self.composes_regions(),
            sharp_pointer: false,
            resume_privacy: false,
            second_screen: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedHost {
    /// Where it was last seen: follows the device when its router gives it another address.
    pub addr: String,
    pub port: u16,
    pub name: String,
    pub password: String,
    pub display_id: u32,
    pub last_used: u64,
    /// OS_MAC / OS_WINDOWS as last reported by the host; None if never seen.
    pub os: Option<u8>,
    /// The host's device id (`device::id()`): what the device is known by. "": saved before
    /// hosts had one, or from a host older than it.
    pub id: String,
}

/// This computer as a host ("允许被控").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HostConfig {
    pub enabled: bool,
    pub password: String,
    pub port: u16,
    /// "允许网页控制": a browser can be the viewer too (crates/web).
    pub web: bool,
    /// 本机 › 外网: others reach this one from other networks (crates/p2p).
    pub p2p: bool,
    /// Where those devices find it besides iroh's servers: https://…, one of the person's own or a
    /// name whose TXT records tell where that is (`check_server`); or "".
    pub p2p_server: String,
    /// By what they find it, without the server (`Code`). "": none made yet.
    pub p2p_code: String,
}

impl HostConfig {
    /// 设备码, once there is one.
    pub fn code(&self) -> Option<Code> {
        Some(Code::parse(&self.p2p_code)?.met_at(self.p2p_server.clone()))
    }

    /// For `set_p2p`: None while it is off.
    pub fn found_by(&self) -> Option<Code> {
        self.code().filter(|_| self.p2p)
    }
}

impl Default for HostConfig {
    fn default() -> Self {
        HostConfig { enabled: false, password: String::new(), port: crate::proto::DEFAULT_PORT, web: false, p2p: false, p2p_server: String::new(), p2p_code: String::new() }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    /// Closing the main window keeps uulan running in the tray / menu bar.
    pub close_to_tray: bool,
    /// Hide the main window while a remote session is open.
    pub hide_during_session: bool,
    /// Light / dark: the main window and the session window's title bar.
    pub appearance: Appearance,
    /// 检查更新时「跳过这个版本」跳过的版本（update::Update::version）：不再为它提示。
    pub skipped_update: String,
}

impl Default for UiConfig {
    fn default() -> Self {
        UiConfig {
            close_to_tray: true,
            hide_during_session: true,
            appearance: Appearance::System,
            skipped_update: String::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Appearance {
    /// Follows the system's light / dark setting, also when it changes.
    #[default]
    System,
    Light,
    Dark,
}

/// The appearance the app currently uses (set by the main window; read by the Windows session
/// window, which runs in the same process).
static CURRENT_APPEARANCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl Appearance {
    pub const ALL: [Appearance; 3] = [Appearance::System, Appearance::Light, Appearance::Dark];

    pub fn set_current(self) {
        CURRENT_APPEARANCE.store(self as u8, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn current() -> Appearance {
        match CURRENT_APPEARANCE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => Appearance::Light,
            2 => Appearance::Dark,
            _ => Appearance::System,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Appearance::System => "System",
            Appearance::Light => "Light",
            Appearance::Dark => "Dark",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Appearance::System => "跟随系统",
            Appearance::Light => "浅色",
            Appearance::Dark => "深色",
        }
    }
}

/// config.json, the same format on every platform.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Viewer defaults (also changed from the in-session menu).
    pub settings: Settings,
    /// Recently used hosts, newest first.
    pub hosts: Vec<SavedHost>,
    pub host: HostConfig,
    pub ui: UiConfig,
    /// Where files received on this computer go, as viewer and as host (an absolute path);
    /// empty: the Downloads folder. Read at the start of each batch (files::chosen_dir).
    pub save_dir: String,
}

static CONFIG_DIR: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();

/// Overrides the directory where `config.json` is stored (for mobile sandboxes).
/// Desktop platforms never call this, keeping `data_dir()` unchanged.
pub fn set_config_dir(dir: PathBuf) {
    *CONFIG_DIR.get_or_init(|| Mutex::new(None)).lock().unwrap() = Some(dir);
}

/// The privacy screen's picture, in the viewer's data_dir(): sent to the host when the privacy
/// screen is turned on (none: black).
pub const PRIVACY_IMAGE: &str = "privacy-image";

/// Larger files aren't taken as the privacy screen's picture.
pub const PRIVACY_IMAGE_MAX: u64 = 64 << 20;

/// Kinds of picture both hosts show (Windows' WIC, macOS' NSImage), told by their first bytes.
pub fn picture_kind(head: &[u8]) -> Option<&'static str> {
    match head {
        [0x89, b'P', b'N', b'G', ..] => Some("png"),
        [0xFF, 0xD8, 0xFF, ..] => Some("jpeg"),
        [b'B', b'M', ..] => Some("bmp"),
        [b'G', b'I', b'F', b'8', ..] => Some("gif"),
        [b'I', b'I', 0x2A, 0, ..] | [b'M', b'M', 0, 0x2A, ..] => Some("tiff"),
        _ => None,
    }
}

pub fn privacy_image_path() -> Option<PathBuf> {
    Some(data_dir()?.join(PRIVACY_IMAGE))
}

/// A browser has no data folder: the page keeps the picture and hands it over.
#[cfg(target_arch = "wasm32")]
static PRIVACY_PICTURE: Mutex<Option<Vec<u8>>> = Mutex::new(None);

pub fn has_privacy_image() -> bool {
    #[cfg(target_arch = "wasm32")]
    return PRIVACY_PICTURE.lock().unwrap().is_some();
    #[cfg(not(target_arch = "wasm32"))]
    privacy_image_path().is_some_and(|p| p.is_file())
}

/// Reads the viewer's privacy-screen picture bytes (None if unset, unreadable, oversized, or
/// unsupported).
pub fn privacy_image_bytes() -> Option<Vec<u8>> {
    #[cfg(target_arch = "wasm32")]
    return PRIVACY_PICTURE.lock().unwrap().clone();
    #[cfg(not(target_arch = "wasm32"))]
    read_privacy_image()
}

#[cfg(not(target_arch = "wasm32"))]
fn read_privacy_image() -> Option<Vec<u8>> {
    let p = privacy_image_path()?;
    let meta = std::fs::metadata(&p).ok()?;
    if meta.len() == 0 || meta.len() > PRIVACY_IMAGE_MAX {
        return None;
    }
    let bytes = std::fs::read(&p).ok()?;
    if bytes.len() as u64 > PRIVACY_IMAGE_MAX || picture_kind(&bytes).is_none() {
        return None;
    }
    Some(bytes)
}

pub(crate) fn write_atomic(dst: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = dst.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = dst.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let tmp = dst.with_file_name(format!(".{name}.{}.{seq}.tmp", std::process::id()));
    let mut open = std::fs::File::options();
    open.write(true).create(true).truncate(true);
    // (Passwords are in there.)
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut open, 0o600);
    std::io::Write::write_all(&mut open.open(&tmp)?, bytes)?;
    if let Err(e) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Saves `bytes` as the viewer's privacy-screen picture (or removes it when None).
pub fn set_privacy_image_bytes(bytes: Option<&[u8]>) -> Result<(), String> {
    if let Some(bytes) = bytes {
        if bytes.len() as u64 > PRIVACY_IMAGE_MAX {
            return Err("图片太大了（超过 64 MB）".into());
        }
        if picture_kind(bytes).is_none() {
            return Err("这不是能用的图片：请选 PNG、JPEG、BMP、GIF 或 TIFF".into());
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        *PRIVACY_PICTURE.lock().unwrap() = bytes.map(<[u8]>::to_vec);
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    save_privacy_image(bytes)
}

#[cfg(not(target_arch = "wasm32"))]
fn save_privacy_image(bytes: Option<&[u8]>) -> Result<(), String> {
    let dst = privacy_image_path().ok_or("找不到 uulan 的数据文件夹")?;
    let Some(bytes) = bytes else {
        return match std::fs::remove_file(&dst) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(format!("删不掉 {}：{e}", dst.display()))
            }
            _ => Ok(()),
        };
    };
    write_atomic(&dst, bytes).map_err(|e| format!("存不了图片到 {}：{e}", dst.display()))
}

/// Uses the picture at `src` for the privacy screen (a copy, so moving the original doesn't
/// matter), or black again with None. The error is for the user.
pub fn set_privacy_image(src: Option<&std::path::Path>) -> Result<(), String> {
    let Some(src) = src else {
        return set_privacy_image_bytes(None);
    };
    let meta = std::fs::metadata(src).map_err(|e| format!("读不了 {}：{e}", src.display()))?;
    if meta.len() > PRIVACY_IMAGE_MAX {
        return Err("图片太大了（超过 64 MB）".into());
    }
    let bytes = std::fs::read(src).map_err(|e| format!("读不了 {}：{e}", src.display()))?;
    set_privacy_image_bytes(Some(&bytes))
}

/// Windows: %APPDATA%\uulan; macOS: ~/Library/Application Support/uulan; else ~/.config/uulan.
pub fn data_dir() -> Option<PathBuf> {
    if let Some(dir) = CONFIG_DIR.get().and_then(|m| m.lock().unwrap().clone()) {
        return Some(dir);
    }
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
    } else {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config"))
    }?;
    Some(base.join("uulan"))
}

fn path() -> Option<PathBuf> {
    Some(data_dir()?.join("config.json"))
}

/// The address of the person's own server for 外网直连 as they typed it, https:// or not. Ok: what to
/// keep ("": none, only iroh's are used); Err: what to tell them.
pub fn check_server(typed: &str) -> Result<String, &'static str> {
    let t = typed.trim().trim_end_matches('/').to_ascii_lowercase();
    if t.is_empty() {
        return Ok(t);
    }
    let at = match t.split_once("://") {
        None => &t[..],
        Some(("https", at)) => at,
        Some(_) => return Err("地址要以 https:// 开头"),
    };
    let (name, port) = at.split_once(':').map_or((at, "443"), |(n, p)| (n, p));
    let label = |l: &str| !l.is_empty() && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
    if !name.contains('.') || !name.split('.').all(label) || !port.parse::<u16>().is_ok_and(|p| p > 0) {
        return Err("地址不对，应该像 relay.example.com 或 1.2.3.4:8443 这样");
    }
    Ok(format!("https://{at}"))
}

/// 设备码 for the command-line host: this computer's, met at `server`.
#[cfg(not(target_arch = "wasm32"))]
pub fn own_code(server: String) -> Code {
    let mut c = Config::load();
    if c.host.code().is_none() {
        c.host.p2p_code = Code::random().address();
        c.save();
    }
    c.host.code().expect("just made").met_at(server)
}

static CONFIG_LOCK: Mutex<()> = Mutex::new(());

impl Config {
    /// Whether a config file was ever saved here (false on a fresh install: time to migrate).
    pub fn exists() -> bool {
        path().is_some_and(|p| p.exists())
    }

    pub fn load() -> Config {
        Self::load_unlocked()
    }

    fn load_unlocked() -> Config {
        path()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let _g = CONFIG_LOCK.lock().unwrap();
        self.save_unlocked();
    }

    fn save_unlocked(&self) {
        let gone = |h: &&SavedHost| !self.hosts.iter().any(|x| x.addr == h.addr && x.port == h.port);
        crate::known::forget(&Self::load_unlocked().hosts.iter().filter(gone).map(|h| (h.addr.clone(), h.port)).collect::<Vec<_>>());
        if let Some(p) = path() {
            if let Ok(b) = serde_json::to_vec_pretty(self) {
                // Write-then-rename: a crash mid-write must not wipe saved hosts and passwords.
                let _ = write_atomic(&p, &b);
            }
        }
    }

    /// Loads `config.json`, applies `f`, and writes it back under a process-wide lock so
    /// concurrent session threads don't lose each other's updates.
    pub fn update(f: impl FnOnce(&mut Config)) {
        let _g = CONFIG_LOCK.lock().unwrap();
        let mut cfg = Self::load_unlocked();
        f(&mut cfg);
        cfg.save_unlocked();
    }

    pub fn host(&self, addr: &str, port: u16) -> Option<&SavedHost> {
        self.hosts.iter().find(|h| h.addr == addr && h.port == port)
    }

    /// Which saved device a discovered host is (an index into `hosts`): the one with its device
    /// id; else the one at its address that isn't known as another device; else one saved before
    /// hosts had ids, with its name, whose address nobody answers on any more, when no other
    /// device found here has that name (`found`: everything discovered with it).
    pub fn saved_for(&self, f: &Found, found: &[Found]) -> Option<usize> {
        if !f.id.is_empty() {
            if let Some(i) = self.hosts.iter().position(|h| h.id == f.id && h.port == f.port) {
                return Some(i);
            }
        }
        let addr = f.addr.to_string();
        let here = |h: &SavedHost| h.addr == addr && h.port == f.port && (h.id.is_empty() || f.id.is_empty() || h.id == f.id);
        if let Some(i) = self.hosts.iter().position(here) {
            return Some(i);
        }
        if f.name.is_empty() {
            return None;
        }
        // Several devices of that name here ("Mac mini"): can't tell which one was saved.
        let mut named = found.iter().filter(|x| x.name == f.name && x.port == f.port);
        if named.any(|x| if f.id.is_empty() || x.id.is_empty() { x.addr != f.addr } else { x.id != f.id }) {
            return None;
        }
        self.hosts.iter().position(|h| {
            h.id.is_empty()
                && h.name == f.name
                && h.port == f.port
                && h.os.is_none_or(|os| os == f.os)
                && !found.iter().any(|x| x.addr.to_string() == h.addr && x.port == h.port)
        })
    }

    /// Saved devices follow what discovery found: to the new address a device answers on (when
    /// it no longer answers on the saved one), and an entry at a device's address learns its id.
    /// True when anything changed (to be saved).
    pub fn follow(&mut self, found: &[Found]) -> bool {
        let mut changed = false;
        for f in found.iter().filter(|f| !f.id.is_empty()) {
            let addr = f.addr.to_string();
            if let Some(i) = self.hosts.iter().position(|h| h.id == f.id && h.port == f.port) {
                let old = self.hosts[i].addr.clone();
                let still_there = found.iter().any(|x| x.id == f.id && x.port == f.port && x.addr.to_string() == old);
                if !still_there && old != addr {
                    self.move_places((&old, f.port), (&addr, f.port));
                    self.hosts[i].addr = addr;
                    changed = true;
                }
            } else if let Some(h) = self
                .hosts
                .iter_mut()
                .find(|h| h.id.is_empty() && h.addr == addr && h.port == f.port && (h.name.is_empty() || h.name == f.name))
            {
                h.id = f.id.clone();
                changed = true;
            }
        }
        changed
    }

    /// Keeps `h` as the newest saved device, in place of what was saved for it before: the same
    /// device id, an entry at its address that isn't known as another device, and `replaces`
    /// (the entry its password came from, at an older address; unless known as another device).
    pub fn remember(&mut self, h: SavedHost, replaces: Option<(&str, u16)>) {
        let same = |x: &SavedHost| {
            let unknown = x.id.is_empty() || h.id.is_empty() || x.id == h.id;
            (!h.id.is_empty() && x.id == h.id && x.port == h.port)
                || (x.addr == h.addr && x.port == h.port && unknown)
                || (replaces == Some((x.addr.as_str(), x.port)) && (x.id.is_empty() || x.id == h.id))
        };
        let moved: Vec<String> = self.hosts.iter().filter(|x| same(x) && x.port == h.port && x.addr != h.addr).map(|x| x.addr.clone()).collect();
        for old in moved {
            self.move_places((&old, h.port), (&h.addr, h.port));
        }
        self.hosts.retain(|x| !same(x));
        self.hosts.insert(0, h);
        self.hosts.truncate(20);
    }

    /// A device's remembered session window places go with it to its new address.
    fn move_places(&mut self, from: (&str, u16), to: (&str, u16)) {
        let (from, to) = (crate::placement::host_key(from.0, from.1), crate::placement::host_key(to.0, to.1));
        let places = &mut self.settings.window_places;
        if places.iter().any(|p| p.host == to) {
            return;
        }
        for p in places.iter_mut().filter(|p| p.host == from) {
            p.host = to.clone();
        }
    }
}

pub fn unix_now() -> u64 {
    #[cfg(target_arch = "wasm32")]
    return crate::wasm::unix_ms() / 1000;
    #[cfg(not(target_arch = "wasm32"))]
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_servers_address_as_typed() {
        for ok in ["relay.example.com", " https://Relay.Example.com/ "] {
            assert_eq!(check_server(ok).as_deref(), Ok("https://relay.example.com"));
        }
        assert_eq!(check_server("192.0.2.1:8443").as_deref(), Ok("https://192.0.2.1:8443"));
        assert_eq!(check_server("  ").as_deref(), Ok(""));
        for bad in ["http://relay.example.com", "relay", "relay..com", "a.b:0", "a.b:x", "a.b/path", "a b.c", "u@a.b", "https://"] {
            assert!(check_server(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn key_map_follows_the_old_switch_until_changed() {
        use crate::keymap::ModKey;
        // A config saved before 按键映射.
        let old = |swap: &str| serde_json::from_str::<Settings>(&format!(r#"{{"swap_ctrl_cmd":{swap}}}"#)).unwrap();
        assert_eq!(old("true").keys(), KeyMap::default());
        assert_eq!(old("false").keys(), KeyMap::DIRECT);
        assert_eq!((old("true").edge_side, old("true").edge_pos), (EdgeSide::Top, 0.5));
        let mut s = old("true");
        let mut keys = s.keys();
        keys.set(ModKey::Alt, ModKey::Win);
        s.set_keys(keys);
        // Saved, read again, and carried over from a session to the main window's settings.
        let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!((back.keys(), back.swap_ctrl_cmd), (keys, false));
        let mut main = Settings { fps: 60, ..old("true") };
        main.apply_changes(&old("true"), &s);
        assert_eq!((main.keys(), main.fps), (keys, 60));
        // Edited by hand into something two keys share: not used.
        s.key_map = Some(KeyMap { alt: ModKey::Win, ..KeyMap::default() });
        assert_eq!(s.keys(), KeyMap::DIRECT);
    }

    fn found(addr: &str, name: &str, id: &str) -> Found {
        Found {
            addr: addr.parse().unwrap(),
            port: 47800,
            version: crate::proto::VERSION,
            name: name.into(),
            displays: Vec::new(),
            via: "",
            mac_via: "",
            os: crate::proto::OS_MAC,
            caps: 0,
            id: id.into(),
        }
    }

    fn saved(addr: &str, name: &str, id: &str, password: &str) -> SavedHost {
        SavedHost { addr: addr.into(), port: 47800, name: name.into(), password: password.into(), os: Some(0), id: id.into(), ..Default::default() }
    }

    fn place(host: &str) -> crate::placement::WindowPlace {
        crate::placement::WindowPlace { host: host.into(), monitor: "m".into(), ..Default::default() }
    }

    #[test]
    fn a_device_saved_before_ids_is_found_at_its_new_address() {
        // Saved by an older version at the address DHCP has since given away.
        let mut cfg = Config { hosts: vec![saved("10.0.0.16", "Mac mini", "", "123456")], ..Default::default() };
        cfg.settings.window_places = vec![place("10.0.0.16:47800")];
        let now = vec![found("10.0.0.3", "Mac mini", "ab")];
        assert_eq!(cfg.saved_for(&now[0], &now), Some(0));
        // Nothing to learn from discovery alone: it may still be another Mac of that name.
        assert!(!cfg.follow(&now));
        // Connected with the password saved for it: one entry, at the new address, with its id.
        let h = SavedHost { addr: "10.0.0.3".into(), id: "ab".into(), ..cfg.hosts[0].clone() };
        cfg.remember(h, Some(("10.0.0.16", 47800)));
        assert_eq!(cfg.hosts.len(), 1);
        assert_eq!((cfg.hosts[0].addr.as_str(), cfg.hosts[0].id.as_str(), cfg.hosts[0].password.as_str()), ("10.0.0.3", "ab", "123456"));
        assert_eq!(cfg.settings.window_places[0].host, "10.0.0.3:47800");
        // Not when two devices here have that name.
        let mut cfg = Config { hosts: vec![saved("10.0.0.16", "Mac mini", "", "123456")], ..Default::default() };
        let two = vec![found("10.0.0.3", "Mac mini", "ab"), found("10.0.0.4", "Mac mini", "cd")];
        assert_eq!(cfg.saved_for(&two[0], &two), None);
        // Nor while its own address still answers.
        cfg.hosts.push(saved("10.0.0.5", "Mac mini", "", ""));
        let both = vec![found("10.0.0.3", "Mac mini", "ab"), found("10.0.0.16", "Mac mini", "")];
        assert_eq!(cfg.saved_for(&both[1], &both), Some(0));
        assert_eq!(cfg.saved_for(&both[0], &both), None);
    }

    #[test]
    fn a_saved_device_follows_its_new_address() {
        let mut cfg = Config { hosts: vec![saved("10.0.0.16", "Mac mini", "ab", "123456")], ..Default::default() };
        cfg.settings.window_places = vec![place("10.0.0.16:47800")];
        let now = vec![found("10.0.0.3", "Mac mini", "ab")];
        assert_eq!(cfg.saved_for(&now[0], &now), Some(0));
        assert!(cfg.follow(&now));
        assert_eq!(cfg.hosts[0].addr, "10.0.0.3");
        assert_eq!(cfg.settings.window_places[0].host, "10.0.0.3:47800");
        assert!(!cfg.follow(&now));
        // Answering on two networks: it stays where it was saved.
        let two = vec![found("192.168.1.22", "Mac mini", "ab"), found("10.0.0.3", "Mac mini", "ab")];
        assert!(!cfg.follow(&two));
        assert_eq!(cfg.hosts[0].addr, "10.0.0.3");
        // An entry at a device's address learns its id.
        let mut cfg = Config { hosts: vec![saved("10.0.0.3", "Mac mini", "", "123456")], ..Default::default() };
        assert!(cfg.follow(&now));
        assert_eq!(cfg.hosts[0].id, "ab");
    }

    #[test]
    fn another_device_at_a_saved_address_is_not_the_saved_one() {
        // DHCP gave the Mac's old address to the PC.
        let mut cfg = Config { hosts: vec![saved("10.0.0.3", "Mac mini", "ab", "123456")], ..Default::default() };
        let now = vec![found("10.0.0.3", "ZR-ROG", "cd")];
        assert_eq!(cfg.saved_for(&now[0], &now), None);
        assert!(!cfg.follow(&now));
        cfg.remember(saved("10.0.0.3", "ZR-ROG", "cd", "pc"), None);
        assert_eq!(cfg.hosts.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(), ["cd", "ab"]);
        // A host older than ids is still known by its address.
        let old = vec![found("10.0.0.9", "Old", "")];
        cfg.hosts.push(saved("10.0.0.9", "Old", "", "x"));
        assert_eq!(cfg.saved_for(&old[0], &old), Some(2));
        cfg.remember(saved("10.0.0.9", "Old", "", "y"), None);
        assert_eq!((cfg.hosts.len(), cfg.hosts[0].password.as_str()), (3, "y"));
    }

    #[test]
    fn a_session_that_ends_keeps_what_others_changed() {
        use crate::placement::WindowPlace;
        let place = |host: &str, left: i32| WindowPlace { host: host.into(), rect: crate::placement::Rect::new(left, 0, 800, 600), ..Default::default() };
        let mut now = Settings { window_places: vec![place("b:47800", 0)], ..Settings::default() };
        let before = Settings::default();
        // Meanwhile the main window turned audio off and another session went to 60 fps.
        now.audio = false;
        now.fps = 60;
        // This session turned on the stats and the toolbar off, and remembers its window.
        let after = Settings { show_stats: !before.show_stats, show_toolbar: false, window_places: vec![place("a:47800", 10)], ..before.clone() };
        now.apply_changes(&before, &after);
        assert!(!now.audio && now.fps == 60);
        assert_eq!((now.show_stats, now.show_toolbar), (!before.show_stats, false));
        assert_eq!(now.window_places.iter().map(|p| p.host.as_str()).collect::<Vec<_>>(), ["a:47800", "b:47800"]);
        // Nothing changed: nothing applied.
        let same = now.clone();
        now.apply_changes(&before, &before);
        assert_eq!(serde_json::to_value(&now).unwrap(), serde_json::to_value(&same).unwrap());
    }

    #[test]
    fn saved_mid_session_changes_do_not_revert_newer_changes_on_close() {
        let initial = Settings { fps: 60, audio: true, ..Settings::default() };
        let mut disk = initial.clone();
        // Session A and B both start from initial settings.
        let mut a_base = initial.clone();
        let mut b_base = initial.clone();
        // Session A changes fps to 120 and saves it right away (advancing a_base).
        let a_now = Settings { fps: 120, ..a_base.clone() };
        disk.apply_changes(&a_base, &a_now);
        a_base.apply_changes(&a_base.clone(), &a_now);
        // Session B later changes fps to 30 and saves it right away (advancing b_base).
        let b_now = Settings { fps: 30, ..b_base.clone() };
        disk.apply_changes(&b_base, &b_now);
        b_base.apply_changes(&b_base.clone(), &b_now);
        // B closes first, then A closes: A must not revert fps from 30 back to 120.
        disk.apply_changes(&b_base, &b_now);
        disk.apply_changes(&a_base, &a_now);
        assert_eq!(disk.fps, 30);
    }

    #[test]
    fn chroma_444_prefers_hevc_when_available() {
        let mut s = Settings { regions: false, ..Settings::default() };
        assert!(!s.chroma_444);
        // 1080p Auto without 4:4:4: HEVC if the host is good at it.
        assert!(!s.use_hevc((1920, 1080), true));
        let p = s.to_params("", 0, Some((1920, 1080)), true);
        assert_eq!((p.hevc, p.prefer_hevc), (false, true));
        assert!(!s.to_params("", 0, Some((1920, 1080)), false).prefer_hevc);
        // Enabling 4:4:4 with Auto + hevc_available selects HEVC even below 4K.
        s.chroma_444 = true;
        assert!(s.use_hevc((1920, 1080), true));
        // Without HEVC hardware support, Auto falls back to H.264.
        assert!(!s.use_hevc((1920, 1080), false));
        // Explicit H.264 preference stays H.264 and disables 4:4:4.
        s.codec = CodecPref::H264;
        assert!(!s.use_hevc((3840, 2160), true));
        let p_h264 = s.to_params("123456", 0, Some((1920, 1080)), true);
        assert!(!p_h264.hevc && !p_h264.prefer_hevc && !p_h264.chroma_444);
        // Without HEVC hardware support, Auto disables 4:4:4 too.
        s.codec = CodecPref::Auto;
        let p_no_hevc = s.to_params("123456", 0, Some((1920, 1080)), false);
        assert!(!p_no_hevc.hevc && !p_no_hevc.chroma_444);
        // to_params forwards chroma_444 when HEVC is used.
        let p = s.to_params("123456", 0, Some((1920, 1080)), true);
        assert!(p.chroma_444 && p.hevc);
        // PyroWave (CPU and GPU) forwards chroma_444 even without HEVC hardware support.
        s.codec = CodecPref::PyroWave;
        let p_pw = s.to_params("123456", 0, Some((1920, 1080)), false);
        assert!(p_pw.pyrowave && !p_pw.pyrowave_gpu && !p_pw.hevc && p_pw.chroma_444 && !p_pw.regions);
        s.codec = CodecPref::PyroWaveGpu;
        let p_pw_gpu = s.to_params("123456", 0, Some((1920, 1080)), false);
        assert!(p_pw_gpu.pyrowave && p_pw_gpu.pyrowave_gpu && !p_pw_gpu.hevc && p_pw_gpu.chroma_444 && !p_pw_gpu.regions);
        // Region updates bring it whatever the codec: chosen, or all this computer decodes.
        s.regions = true;
        for (codec, hevc_available, hevc) in
            [(CodecPref::Auto, true, true), (CodecPref::Auto, false, false), (CodecPref::H264, true, false), (CodecPref::Hevc, true, true)]
        {
            s.codec = codec;
            let p = s.to_params("", 0, Some((1920, 1080)), hevc_available);
            assert_eq!((p.hevc, p.regions), (hevc, COMPOSES_REGIONS), "{codec:?}");
            assert_eq!(p.chroma_444, hevc || COMPOSES_REGIONS, "{codec:?}");
        }
    }

    #[test]
    fn region_updates_are_on_by_default_toward_a_mac() {
        // Saved before under the old name, off: on now.
        let cfg: Config = serde_json::from_str(r#"{"settings":{"hevc_regions":false}}"#).unwrap();
        assert!(cfg.settings.regions);
        let cfg: Config = serde_json::from_str(r#"{"settings":{"regions":false}}"#).unwrap();
        assert!(!cfg.settings.regions);
        let s = Settings::default();
        for os in [None, Some(crate::proto::OS_MAC)] {
            assert_eq!(s.for_host(os).composes_regions(), COMPOSES_REGIONS);
            assert_eq!(s.for_host(os).use_hevc((1920, 1080), true), COMPOSES_REGIONS);
        }
        // A Windows host sends none: a small screen doesn't need HEVC.
        let windows = s.for_host(Some(crate::proto::OS_WINDOWS));
        assert!(!windows.composes_regions() && !windows.use_hevc((1920, 1080), true));
        assert!(windows.use_hevc((3840, 2160), true));
    }

    #[test]
    fn old_settings_json_defaults_chroma_444_false() {
        let cfg: Config = serde_json::from_str(r#"{"settings":{"fps":60}}"#).unwrap();
        assert_eq!(cfg.settings.fps, 60);
        assert!(!cfg.settings.chroma_444);
    }

    #[test]
    fn the_host_screen_is_sent_as_it_is() {
        // Saved before, 2K (the old default) or picked: no limit now.
        let cfg: Config = serde_json::from_str(r#"{"settings":{"resolution":"R1440"}}"#).unwrap();
        assert_eq!(cfg.settings.max_resolution, Resolution::Native);
        let cfg: Config = serde_json::from_str(r#"{"settings":{"max_resolution":"R1080"}}"#).unwrap();
        assert_eq!(cfg.settings.max_resolution, Resolution::R1080);
        // The quality is the bitrate, whatever it is the size stays.
        let mut kbps = Vec::new();
        for quality in [Quality::Smooth, Quality::High, Quality::Ultra, Quality::Original, Quality::Custom] {
            let p = Settings { quality, ..Settings::default() }.to_params("", 0, Some((3840, 2160)), true);
            assert_eq!((p.width, p.height, p.hevc), (0, 0, true));
            kbps.push(p.bitrate_kbps / 1000);
        }
        assert_eq!(kbps, [39, 79, 149, 298, 80]);
        // A screen of unknown size may be 4K; a limit says it isn't.
        let windows = |max_resolution| Settings { max_resolution, ..Settings::default() }.for_host(Some(crate::proto::OS_WINDOWS));
        assert!(windows(Resolution::Native).to_params("", 0, None, true).hevc);
        assert!(!windows(Resolution::R1440).to_params("", 0, None, true).hevc);
    }

    #[test]
    fn quality_labels_say_the_bitrate() {
        let mut s = Settings::default();
        let uhd = Some((3840, 2160));
        assert_eq!(s.quality_label(Quality::Ultra, uhd), "超清（约 149 Mbit/s）");
        assert_eq!(s.quality_label(Quality::Ultra, None), "超清");
        assert_eq!(s.quality_label(Quality::Custom, None), "自定义（80 Mbit/s）");
        s.fps = 60;
        s.max_resolution = Resolution::R1440;
        assert_eq!(s.quality_label(Quality::Ultra, uhd), "超清（约 33 Mbit/s）");
    }

    #[test]
    fn enum_ids_match_serde_names() {
        for r in Resolution::ALL {
            let v: Resolution =
                serde_json::from_value(serde_json::Value::String(r.id().into())).unwrap();
            assert_eq!(v, r);
        }
        for q in Quality::ALL {
            let v: Quality =
                serde_json::from_value(serde_json::Value::String(q.id().into())).unwrap();
            assert_eq!(v, q);
        }
        for c in CodecPref::ALL {
            let v: CodecPref =
                serde_json::from_value(serde_json::Value::String(c.id().into())).unwrap();
            assert_eq!(v, c);
        }
        for a in Appearance::ALL {
            let v: Appearance =
                serde_json::from_value(serde_json::Value::String(a.id().into())).unwrap();
            assert_eq!(v, a);
        }
    }

    #[test]
    fn pyrowave_presets_scale_for_intra_coding() {
        let mut s = Settings {
            fps: 60,
            quality: Quality::Ultra,
            codec: CodecPref::Hevc,
            ..Default::default()
        };
        let hevc_kbps = s.bitrate_kbps((1920, 1080));
        s.codec = CodecPref::PyroWaveGpu;
        let pyro_kbps = s.bitrate_kbps((1920, 1080));
        assert!(pyro_kbps > hevc_kbps * 2, "pyro={pyro_kbps} hevc={hevc_kbps}");
        // PyroWave presets and custom bitrates have no artificial 2..=400 Mbit/s bounds.
        s.fps = 120;
        s.quality = Quality::Original;
        assert!(s.bitrate_kbps((3840, 2160)) > 400_000);
        s.quality = Quality::Custom;
        s.custom_mbps = 1;
        assert_eq!(s.bitrate_kbps((1920, 1080)), 1_000);
        s.custom_mbps = 1500;
        assert_eq!(s.bitrate_kbps((1920, 1080)), 1_500_000);
        // Non-PyroWave codecs keep their 2..=400 Mbit/s custom clamp.
        s.codec = CodecPref::Hevc;
        assert_eq!(s.bitrate_kbps((1920, 1080)), 400_000);
        // Input validation checks numeric validity only for PyroWave.
        assert_eq!(parse_custom_mbps("1", true), Ok(1));
        assert_eq!(parse_custom_mbps("2500", true), Ok(2500));
        assert!(parse_custom_mbps("", true).is_err());
        assert!(parse_custom_mbps("0", true).is_err());
        assert!(parse_custom_mbps("-5", true).is_err());
        assert!(parse_custom_mbps("abc", true).is_err());
        assert!(parse_custom_mbps("9999999999", true).is_err());
    }

    #[test]
    fn legacy_pyrowave_codec_alias_loads() {
        let json = r#"{
            "settings": { "codec": "Pyrowave", "fps": 60, "resolution": "R1080" },
            "hosts": [{ "addr": "127.0.0.1", "port": 41734, "name": "JX23", "password": "pw", "display_id": 1, "last_used": 1, "os": 1 }]
        }"#;
        let cfg: Config = serde_json::from_str(json).expect("legacy Pyrowave config must load");
        assert_eq!(cfg.settings.codec, CodecPref::PyroWave);
        assert_eq!(cfg.settings.fps, 60);
        assert_eq!(cfg.settings.max_resolution, Resolution::Native);
        assert_eq!(cfg.host("127.0.0.1", 41734).unwrap().password, "pw");
    }
}
