import Foundation
import SwiftUI
import UIKit
import UulanAppleCore

// MARK: - Mobile Control Preferences

enum TouchInputMode: String, CaseIterable, Codable, Identifiable {
    case directTouch
    case trackpad

    var id: String { rawValue }

    var label: String {
        switch self {
        case .directTouch: return "屏幕触控"
        case .trackpad: return "鼠标指针"
        }
    }

    var description: String {
        switch self {
        case .directTouch: return "点哪里就是哪里：轻点左键，长按右键，按住拖动，双指滑动滚动"
        case .trackpad: return "屏幕当触控板：单指移动指针，轻点左键，双指轻点右键，长按后拖动，双指滑动滚动"
        }
    }
}

/// 自动隐藏工具栏: when the session's quick rail folds into a small tab on the edge.
enum ToolbarHiding: String, CaseIterable, Codable, Identifiable {
    case never
    case inGameMode
    case always

    var id: String { rawValue }

    var label: String {
        switch self {
        case .never: return "始终显示"
        case .inGameMode: return "游戏模式时隐藏"
        case .always: return "一直收起"
        }
    }
}

enum AppAppearance: String, CaseIterable, Codable, Identifiable {
    case system = "System"
    case light = "Light"
    case dark = "Dark"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .system: return "跟随系统"
        case .light: return "浅色"
        case .dark: return "深色"
        }
    }

    var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }
}

struct MobileControlPrefs: Equatable, Codable {
    var defaultInputMode: TouchInputMode = .trackpad
    var pointerSensitivity: Double = 1.0
    var naturalScroll: Bool = true
    var hapticFeedback: Bool = true
    var keepScreenAwake: Bool = true
    var showTouchCursor: Bool = true
    /// 显示鼠标按键: the left / right / middle buttons and the wheel over the picture (鼠标指针 only).
    var showMouseButtons: Bool = true
    var toolbarHiding: ToolbarHiding = .never
    /// The keyboard's page used last: it opens there.
    var keyboardTab: KeyboardTab = .ime

    private static let storageKey = "uulan.mobile.controlPrefs"
    /// Versions before the four-button rail kept "folded" here.
    private static let oldCollapsedKey = "quickRailCollapsed"

    init() {}

    /// A preference an older version didn't save keeps its default (and the others their values).
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = MobileControlPrefs()
        defaultInputMode = (try? c.decode(TouchInputMode.self, forKey: .defaultInputMode)) ?? d.defaultInputMode
        pointerSensitivity = (try? c.decode(Double.self, forKey: .pointerSensitivity)) ?? d.pointerSensitivity
        naturalScroll = (try? c.decode(Bool.self, forKey: .naturalScroll)) ?? d.naturalScroll
        hapticFeedback = (try? c.decode(Bool.self, forKey: .hapticFeedback)) ?? d.hapticFeedback
        keepScreenAwake = (try? c.decode(Bool.self, forKey: .keepScreenAwake)) ?? d.keepScreenAwake
        showTouchCursor = (try? c.decode(Bool.self, forKey: .showTouchCursor)) ?? d.showTouchCursor
        showMouseButtons = (try? c.decode(Bool.self, forKey: .showMouseButtons)) ?? d.showMouseButtons
        toolbarHiding = (try? c.decode(ToolbarHiding.self, forKey: .toolbarHiding)) ?? d.toolbarHiding
        keyboardTab = (try? c.decode(KeyboardTab.self, forKey: .keyboardTab)) ?? d.keyboardTab
    }

    static func load() -> MobileControlPrefs {
        let defaults = UserDefaults.standard
        var prefs = defaults.data(forKey: storageKey)
            .flatMap { try? JSONDecoder().decode(MobileControlPrefs.self, from: $0) } ?? MobileControlPrefs()
        if defaults.object(forKey: oldCollapsedKey) != nil {
            if defaults.bool(forKey: oldCollapsedKey) { prefs.toolbarHiding = .always }
            defaults.removeObject(forKey: oldCollapsedKey)
            prefs.save()
        }
        return prefs
    }

    func save() {
        if let data = try? JSONEncoder().encode(self) {
            UserDefaults.standard.set(data, forKey: Self.storageKey)
        }
    }
}

// MARK: - Connection Preset

/// The same as on Android (ConnectionPreset.ALL).
enum ConnectionPreset: CaseIterable, Identifiable {
    case balanced
    case best60
    case lowData
    case gaming144
    case crispText

    var id: Self { self }

    var title: String {
        switch self {
        case .balanced: return "超清 120fps"
        case .best60: return "原画 60fps"
        case .lowData: return "省流 60fps"
        case .gaming144: return "原画 144fps"
        case .crispText: return hevc444Supported() ? "4:4:4 清晰文字" : "原画 90fps"
        }
    }

    private var values: (fps: Int, quality: UulanQuality, codec: UulanCodecPref, chroma444: Bool) {
        switch self {
        case .balanced: return (120, .ultra, .auto, false)
        case .best60: return (60, .original, hevcDecodeSupported() ? .hevc : .auto, false)
        case .lowData: return (60, .smooth, .auto, false)
        case .gaming144: return (144, .original, .auto, false)
        case .crispText: return (90, .original, .auto, hevc444Supported())
        }
    }

    func apply(to settings: inout UulanConnectionSettings) {
        (settings.fps, settings.quality, settings.codec, settings.chroma444) = values
    }

    func matches(_ s: UulanConnectionSettings) -> Bool {
        values == (s.fps, s.quality, s.codec, s.chroma444)
    }
}

// MARK: - Second Screen (副屏)

/// How this device is a computer's second screen: chosen before connecting, changed while it is one.
struct SecondScreenUse: Equatable {
    /// Held upright; the monitor on the computer has this shape.
    var portrait: Bool
    /// SecondScreenLabels.textSizes' id.
    var text: String
    /// Touches, the mouse and the keyboard here work the computer.
    var input: Bool
}

/// What was used last: kept on this device only.
struct SecondScreenMemory: Equatable {
    /// Computers ("addr:port") this device was last a second screen of: offered first there.
    var screenOf: Set<String>
    var portrait: Bool?

    private static let ofKey = "uulan.mobile.screenOf"
    private static let portraitKey = "uulan.mobile.screenPortrait"

    static func load() -> SecondScreenMemory {
        let d = UserDefaults.standard
        return SecondScreenMemory(
            screenOf: Set(d.stringArray(forKey: ofKey) ?? []),
            portrait: d.object(forKey: portraitKey) as? Bool
        )
    }

    func save() {
        UserDefaults.standard.set(screenOf.sorted(), forKey: Self.ofKey)
        if let portrait { UserDefaults.standard.set(portrait, forKey: Self.portraitKey) }
    }
}

// MARK: - App State

@MainActor
final class AppState: ObservableObject {
    @Published var config: UulanMobileConfig {
        didSet { if config.hosts != oldValue.hosts { arrange() } }
    }
    @Published var mobilePrefs: MobileControlPrefs {
        didSet { mobilePrefs.save() }
    }
    @Published private(set) var secondScreens = SecondScreenMemory.load() {
        didSet { secondScreens.save() }
    }
    /// 设备页's computers, each once, in 局域网 or 外网.
    @Published private(set) var devices: [KnownDevice] = []
    /// A search has come back: only then can one be missing.
    @Published private(set) var looked = false
    /// On Wi-Fi (or a cable).
    @Published private(set) var onLan = true
    @Published var isDiscovering = false
    @Published var isConnecting = false
    @Published var connectError: String?
    @Published var activeSession: SessionViewModel?
    /// 检查更新（自己是 ObservableObject：看它的界面直接观察它）。
    let updates = UpdateChecker()

    private var connectionEpoch: UInt64 = 0
    private var saveConfigWork: DispatchWorkItem?
    /// What the last search came back with.
    private var found: (hosts: [DiscoveredHost], raw: String) = ([], "[]")
    private var network: NetworkWatch?

    init() {
        MobileBridge.initialize()
        var loaded = MobileBridge.loadConfig()
        var changed = false
        if !hevcDecodeSupported() && loaded.settings.codec == UulanCodecPref.hevc.rawValue {
            loaded.settings.codec = UulanCodecPref.auto.rawValue
            changed = true
        }
        if (!hevc444Supported() || loaded.settings.codec == UulanCodecPref.h264.rawValue) && loaded.settings.chroma444 {
            loaded.settings.chroma444 = false
            changed = true
        }
        if changed {
            MobileBridge.saveConfig(loaded)
        }
        self.config = loaded
        self.mobilePrefs = MobileControlPrefs.load()
        // Landscape: sessions are watched sideways.
        let px = UIScreen.main.nativeBounds.size
        ViewerSession.localScreen = (
            Int(max(px.width, px.height)), Int(min(px.width, px.height)), Int(UIScreen.main.nativeScale * 100)
        )
        arrange()
        network = NetworkWatch { [weak self] onLan in
            MainActor.assumeIsolated {
                self?.onLan = onLan
                if self?.activeSession == nil { self?.refreshDiscovery() }
            }
        }
    }

    var connectionSettings: UulanConnectionSettings {
        get { config.settings.connectionSettings }
        set {
            var sanitized = newValue
            if !hevcDecodeSupported() && sanitized.codec == .hevc {
                sanitized.codec = .auto
            }
            if !hevc444Supported() || sanitized.codec == .h264 {
                sanitized.chroma444 = false
            }
            config.settings.apply(sanitized)
            saveConfigDebounced()
        }
    }

    var appearance: AppAppearance {
        get { AppAppearance(rawValue: config.ui.appearance) ?? .system }
        set {
            config.ui.appearance = newValue.rawValue
            MobileBridge.saveConfig(config)
        }
    }

    var showStats: Bool {
        get { config.settings.showStats }
        set {
            config.settings.showStats = newValue
            MobileBridge.saveConfig(config)
        }
    }

    func saveConfig() {
        saveConfigWork?.cancel()
        let snapshot = config
        DispatchQueue.global(qos: .utility).async {
            MobileBridge.saveConfig(snapshot)
        }
    }

    func saveConfigDebounced() {
        saveConfigWork?.cancel()
        let snapshot = config
        let work = DispatchWorkItem {
            MobileBridge.saveConfig(snapshot)
        }
        saveConfigWork = work
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.15, execute: work)
    }

    func refreshDiscovery() {
        guard !isDiscovering else { return }
        isDiscovering = true
        let saved = config.hosts
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let found = MobileBridge.discover(port: 47800, saved: saved, timeoutMs: 800)
            DispatchQueue.main.async {
                guard let self else { return }
                self.found = found
                self.looked = true
                self.arrange()
                self.isDiscovering = false
            }
        }
    }

    /// Sorts the computers into their areas again: something was found, or is kept or forgotten.
    private func arrange() {
        let (devices, moved) = MobileBridge.devices(hosts: config.hosts, found: found, looked: looked)
        self.devices = devices
        if let moved, moved != config.hosts {
            config.hosts = moved
            saveConfig()
        }
    }

    /// The computer at an address or 设备码 that was typed: a known one, or a new one. nil: it is neither.
    func device(at typed: String) -> KnownDevice? {
        guard let at = Self.parseAddress(typed) else { return nil }
        let code = MobileBridge.deviceCode(typed) ?? ""
        return devices.first { d in
            d.addr == at.host && d.port == at.port || !code.isEmpty && d.code == code
                || d.saved.contains { $0.addr == at.host && $0.port == at.port }
        } ?? KnownDevice(far: !code.isEmpty, addr: at.host, port: at.port, code: code)
    }

    /// Parses "192.168.1.20", "192.168.1.20:47800" or a 设备码 into (host, port).
    static func parseAddress(_ raw: String, defaultPort: UInt16 = 47800) -> (host: String, port: UInt16)? {
        if let code = MobileBridge.deviceCode(raw) {
            return code.isEmpty ? nil : (code.replacingOccurrences(of: " ", with: ""), defaultPort)
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        // IPv6 [addr]:port
        if trimmed.hasPrefix("["), let closeIdx = trimmed.firstIndex(of: "]") {
            let host = String(trimmed[trimmed.index(after: trimmed.startIndex)..<closeIdx])
            let rest = trimmed[trimmed.index(after: closeIdx)...]
            if rest.hasPrefix(":"), let p = UInt16(rest.dropFirst()), p > 0 {
                return (host, p)
            }
            return host.isEmpty ? nil : (host, defaultPort)
        }
        let colons = trimmed.filter { $0 == ":" }.count
        if colons == 1, let idx = trimmed.lastIndex(of: ":") {
            let host = String(trimmed[..<idx]).trimmingCharacters(in: .whitespaces)
            let portStr = String(trimmed[trimmed.index(after: idx)...]).trimmingCharacters(in: .whitespaces)
            if let p = UInt16(portStr), p > 0, !host.isEmpty {
                return (host, p)
            }
            return nil
        }
        return (trimmed, defaultPort)
    }

    func savedHost(addr: String, port: UInt16) -> SavedHostEntry? {
        config.hosts.first { $0.addr == addr && $0.port == port }
    }

    /// How this device was a second screen last time.
    var usualSecondScreen: SecondScreenUse {
        SecondScreenUse(
            portrait: OwnScreen.turnsWithDevice ? OwnScreen.isPortrait : secondScreens.portrait ?? false,
            text: config.settings.secondScreenText,
            input: config.settings.secondScreenInput
        )
    }

    /// Whether it was last a second screen of that computer (and not its remote control).
    func wasScreen(of device: KnownDevice) -> Bool {
        ([device.id] + device.saved.map(\.id)).contains { secondScreens.screenOf.contains($0) }
    }

    private func keep(_ use: SecondScreenUse) {
        secondScreens.portrait = use.portrait
        config.settings.secondScreenText = use.text
        config.settings.secondScreenInput = use.input
        saveConfig()
    }

    func forget(_ device: KnownDevice) {
        let gone = Set(device.saved.map(\.id))
        config.hosts.removeAll { gone.contains($0.id) }
        saveConfig()
    }

    func connect(
        rawAddress: String,
        password: String,
        displayId: UInt32 = 0,
        nativeSize: (width: Int, height: Int)? = nil,
        rememberPassword: Bool = true,
        overrideSettings: UulanConnectionSettings? = nil,
        secondScreen: SecondScreenUse? = nil
    ) {
        guard let parsed = Self.parseAddress(rawAddress) else {
            connectError = "地址或设备码不对"
            return
        }
        guard !password.isEmpty else {
            connectError = "请输入连接密码"
            return
        }
        connectError = nil
        isConnecting = true
        connectionEpoch &+= 1
        let epoch = connectionEpoch

        var settings = overrideSettings ?? connectionSettings
        if !hevcDecodeSupported() && settings.codec == .hevc {
            settings.codec = .auto
        }
        if !hevc444Supported() || settings.codec == .h264 {
            settings.chroma444 = false
        }
        let resolvedNative: (width: Int, height: Int)? = nativeSize ?? {
            guard let host = found.hosts.first(where: { $0.addr == parsed.host && $0.port == parsed.port }) else {
                return nil
            }
            let disp = host.displays.first(where: { $0.id == displayId })
                ?? host.displays.first(where: { $0.main })
                ?? host.displays.first
            return disp.map { ($0.width, $0.height) }
        }()
        let controlParams = settings.toViewerParams(
            host: parsed.host,
            port: parsed.port,
            password: password,
            displayId: displayId,
            nativeSize: resolvedNative,
            viewport: ScreenOrientation.sessionPixels
        )
        let knownOS = found.hosts.first { $0.addr == parsed.host && $0.port == parsed.port }?.os
            ?? savedHost(addr: parsed.host, port: parsed.port)?.os
        let screen = secondScreen.map { OwnScreen.size(portrait: $0.portrait) }
        let deviceName = UIDevice.current.name

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                var params = controlParams
                if let secondScreen, let screen {
                    let os = knownOS ?? MobileBridge.hostOS(addr: parsed.host, port: parsed.port) ?? P.osMac
                    guard let p = MobileBridge.secondScreenParams(
                        settings: settings, text: secondScreen.text, host: parsed.host, port: parsed.port,
                        password: password, hostOS: os, screen: screen, deviceName: deviceName
                    ) else { throw ViewerError("参数无效") }
                    params = p
                }
                let session = try ViewerSession.connect(params)
                DispatchQueue.main.async {
                    guard let self, self.connectionEpoch == epoch else {
                        session.close()
                        return
                    }
                    self.isConnecting = false
                    let entry = SavedHostEntry(
                        addr: parsed.host,
                        port: parsed.port,
                        name: session.info.hostName.isEmpty ? parsed.host : session.info.hostName,
                        password: rememberPassword ? password : "",
                        // A second screen's display is gone afterwards: the one watched before stays.
                        displayId: secondScreen == nil ? session.info.displayId : displayId,
                        lastUsed: UInt64(Date().timeIntervalSince1970),
                        os: session.info.hostOS,
                        deviceId: session.info.hostId.isEmpty ? nil : session.info.hostId
                    )
                    self.rememberHost(entry)
                    if let secondScreen {
                        self.secondScreens.screenOf.insert(entry.id)
                        self.keep(secondScreen)
                    } else {
                        self.secondScreens.screenOf.remove(entry.id)
                    }
                    let vm = SessionViewModel(
                        session: session,
                        initialSettings: settings,
                        mobilePrefs: self.mobilePrefs,
                        showStats: self.config.settings.showStats,
                        secondScreen: secondScreen,
                        onSecondScreenChanged: { [weak self] in self?.keep($0) },
                        onSettingsChanged: { [weak self] updated, showStats in
                            guard let self else { return }
                            self.config.settings.apply(updated)
                            self.config.settings.showStats = showStats
                            self.saveConfig()
                        },
                        onMobilePrefsChanged: { [weak self] prefs in
                            self?.mobilePrefs = prefs
                        },
                        onClosed: { [weak self] reason in
                            guard let self else { return }
                            self.activeSession = nil
                            if let reason, !reason.isEmpty {
                                self.connectError = reason
                            }
                        }
                    )
                    ScreenOrientation.startSession(upright: session.info.height > session.info.width)
                    self.activeSession = vm
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self, self.connectionEpoch == epoch else { return }
                    self.isConnecting = false
                    self.connectError = "\(error)"
                }
            }
        }
    }

    func cancelConnecting() {
        connectionEpoch &+= 1
        isConnecting = false
    }

    private func rememberHost(_ host: SavedHostEntry) {
        // (By its own id, wherever it was before.)
        var hosts = config.hosts.filter {
            $0.id != host.id && !($0.deviceId != nil && $0.deviceId == host.deviceId && $0.port == host.port)
        }
        hosts.insert(host, at: 0)
        config.hosts = Array(hosts.prefix(20))
        saveConfig()
    }
}
