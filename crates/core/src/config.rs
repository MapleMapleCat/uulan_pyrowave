//! Persistent settings, quality presets and remembered devices.

use crate::net::Params;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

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
            Resolution::Native => "原生分辨率",
            Resolution::R2160 => "4K  3840×2160",
            Resolution::R1944 => "1944p  3456×1944",
            Resolution::R1800 => "1800p  3200×1800",
            Resolution::R1440 => "2K  2560×1440",
            Resolution::R1080 => "1080p  1920×1080",
            Resolution::R720 => "720p  1280×720",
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

pub const FPS_CHOICES: [u16; 5] = [30, 60, 90, 120, 144];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub resolution: Resolution,
    pub fps: u16,
    pub quality: Quality,
    pub custom_mbps: u32,
    pub codec: CodecPref,
    pub chroma_444: bool,
    pub audio: bool,
    pub clipboard: bool,
    pub cursor_in_video: bool,
    pub swap_ctrl_cmd: bool,
    pub fullscreen: bool,
    pub vsync: bool,
    pub show_stats: bool,
    /// Fullscreen: the edge tab / toolbar on the top edge.
    pub show_toolbar: bool,
    /// Fullscreen edge tab position along the top edge (0 = left, 1 = right).
    pub edge_pos: f32,
    /// Windows: where the session window was when it closed, per host, newest first.
    pub window_places: Vec<crate::placement::WindowPlace>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            resolution: Resolution::R1440,
            fps: 120,
            quality: Quality::Ultra,
            custom_mbps: 80,
            codec: CodecPref::Auto,
            chroma_444: false,
            audio: true,
            clipboard: true,
            cursor_in_video: false,
            swap_ctrl_cmd: true,
            fullscreen: false,
            vsync: false,
            show_stats: true,
            show_toolbar: true,
            edge_pos: 0.5,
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

    /// HEVC for anything above ~4 MP (4K) or when 4:4:4 mode is enabled: Apple's H.264 encoder
    /// needs ~23 ms per 4K frame, HEVC ~10 ms, and hardware 4:4:4 decoding uses HEVC. H.264
    /// otherwise: lowest latency and decodes everywhere.
    pub fn use_hevc(&self, size: (u32, u32), hevc_available: bool) -> bool {
        match self.codec {
            CodecPref::H264 | CodecPref::PyroWave | CodecPref::PyroWaveGpu => false,
            CodecPref::Hevc => true,
            CodecPref::Auto => {
                hevc_available && (self.chroma_444 || size.0 as u64 * size.1 as u64 > 2560 * 1600)
            }
        }
    }

    pub fn to_params(
        &self,
        password: &str,
        display_id: u32,
        native: Option<(u32, u32)>,
        hevc_available: bool,
    ) -> Params {
        let (w, h) = self.resolution.request();
        let size = self.resolution.estimate(native);
        let hevc = self.use_hevc(size, hevc_available);
        let pyrowave = self.codec.is_pyrowave();
        Params {
            width: w,
            height: h,
            fps: self.fps,
            bitrate_kbps: self.bitrate_kbps(size),
            hevc,
            pyrowave,
            pyrowave_gpu: self.codec == CodecPref::PyroWaveGpu,
            chroma_444: self.chroma_444 && (hevc || pyrowave),
            cursor_in_video: self.cursor_in_video,
            audio: self.audio,
            clipboard: self.clipboard,
            display_id,
            password: password.to_string(),
            swap_ctrl_cmd: self.swap_ctrl_cmd,
            viewport: None,
            screen: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedHost {
    pub addr: String,
    pub port: u16,
    pub name: String,
    pub password: String,
    pub display_id: u32,
    pub last_used: u64,
    /// OS_MAC / OS_WINDOWS as last reported by the host; None if never seen.
    pub os: Option<u8>,
}

/// This computer as a host ("允许被控").
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct HostConfig {
    pub enabled: bool,
    pub password: String,
    pub port: u16,
}

impl Default for HostConfig {
    fn default() -> Self {
        HostConfig {
            enabled: false,
            password: String::new(),
            port: crate::proto::DEFAULT_PORT,
        }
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

pub fn has_privacy_image() -> bool {
    privacy_image_path().is_some_and(|p| p.is_file())
}

/// Reads the viewer's privacy-screen picture bytes (None if unset, unreadable, oversized, or
/// unsupported).
pub fn privacy_image_bytes() -> Option<Vec<u8>> {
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

fn write_atomic(dst: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = dst.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = dst.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let tmp = dst.with_file_name(format!(".{name}.{}.{seq}.tmp", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    if let Err(e) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Saves `bytes` as the viewer's privacy-screen picture (or removes it when None).
pub fn set_privacy_image_bytes(bytes: Option<&[u8]>) -> Result<(), String> {
    let dst = privacy_image_path().ok_or("找不到 uulan 的数据文件夹")?;
    let Some(bytes) = bytes else {
        return match std::fs::remove_file(&dst) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(format!("删不掉 {}：{e}", dst.display()))
            }
            _ => Ok(()),
        };
    };
    if bytes.len() as u64 > PRIVACY_IMAGE_MAX {
        return Err("图片太大了（超过 64 MB）".into());
    }
    if picture_kind(bytes).is_none() {
        return Err("这不是能用的图片：请选 PNG、JPEG、BMP、GIF 或 TIFF".into());
    }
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

/// A password the person chose for this host: 4 to 32 characters, without spaces at either end
/// (dropped) or control characters. Ok: what to keep; Err: what to tell them.
pub fn check_password(typed: &str) -> Result<&str, &'static str> {
    let pw = typed.trim();
    match pw.chars().count() {
        0 => Err("密码不能为空"),
        n if n < 4 => Err("密码至少要 4 个字符"),
        n if n > 32 => Err("密码最多 32 个字符"),
        _ if pw.chars().any(char::is_control) => Err("密码里不能有换行、制表符这类字符"),
        _ => Ok(pw),
    }
}

/// A random 6-digit password for a new host.
pub fn new_password() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
    );
    format!("{:06}", h.finish() % 1_000_000)
}

impl Config {
    /// Whether a config file was ever saved here (false on a fresh install: time to migrate).
    pub fn exists() -> bool {
        path().is_some_and(|p| p.exists())
    }

    pub fn load() -> Config {
        path()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Some(p) = path() {
            if let Ok(b) = serde_json::to_vec_pretty(self) {
                // Write-then-rename: a crash mid-write must not wipe saved hosts and passwords.
                let _ = write_atomic(&p, &b);
            }
        }
    }

    pub fn host(&self, addr: &str, port: u16) -> Option<&SavedHost> {
        self.hosts.iter().find(|h| h.addr == addr && h.port == port)
    }

    pub fn remember(&mut self, h: SavedHost) {
        self.hosts
            .retain(|x| !(x.addr == h.addr && x.port == h.port));
        self.hosts.insert(0, h);
        self.hosts.truncate(20);
    }
}

pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chosen_passwords() {
        assert_eq!(check_password("  我的密码 1  "), Ok("我的密码 1"));
        assert_eq!(check_password("abcd"), Ok("abcd"));
        assert_eq!(check_password("   "), Err("密码不能为空"));
        assert_eq!(check_password("abc"), Err("密码至少要 4 个字符"));
        assert!(check_password(&"x".repeat(32)).is_ok());
        assert_eq!(check_password(&"x".repeat(33)), Err("密码最多 32 个字符"));
        assert!(check_password("ab\tcd").is_err());
        assert!(check_password(&new_password()).is_ok());
    }

    #[test]
    fn chroma_444_prefers_hevc_when_available() {
        let mut s = Settings::default();
        assert!(!s.chroma_444);
        // 1080p Auto without 4:4:4 uses H.264.
        assert!(!s.use_hevc((1920, 1080), true));
        // Enabling 4:4:4 with Auto + hevc_available selects HEVC even below 4K.
        s.chroma_444 = true;
        assert!(s.use_hevc((1920, 1080), true));
        // Without HEVC hardware support, Auto falls back to H.264.
        assert!(!s.use_hevc((1920, 1080), false));
        // Explicit H.264 preference stays H.264 and disables 4:4:4.
        s.codec = CodecPref::H264;
        assert!(!s.use_hevc((3840, 2160), true));
        let p_h264 = s.to_params("123456", 0, Some((1920, 1080)), true);
        assert!(!p_h264.hevc && !p_h264.chroma_444);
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
        assert!(p_pw.pyrowave && !p_pw.pyrowave_gpu && !p_pw.hevc && p_pw.chroma_444);
        s.codec = CodecPref::PyroWaveGpu;
        let p_pw_gpu = s.to_params("123456", 0, Some((1920, 1080)), false);
        assert!(p_pw_gpu.pyrowave && p_pw_gpu.pyrowave_gpu && !p_pw_gpu.hevc && p_pw_gpu.chroma_444);
    }

    #[test]
    fn old_settings_json_defaults_chroma_444_false() {
        let cfg: Config = serde_json::from_str(r#"{"settings":{"fps":60}}"#).unwrap();
        assert_eq!(cfg.settings.fps, 60);
        assert!(!cfg.settings.chroma_444);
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
        assert_eq!(cfg.settings.resolution, Resolution::R1080);
        assert_eq!(cfg.host("127.0.0.1", 41734).unwrap().password, "pw");
    }
}
