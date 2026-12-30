import SwiftUI
import UulanAppleCore

struct DevicesView: View {
    @ObservedObject var appState: AppState

    @State private var target: KnownDevice?
    @State private var showWhere = false
    @State private var typingIP = false
    @State private var typedIP = ""

    var body: some View {
        List {
            UpdateBannerSection(updates: appState.updates)
            lanSection
            internetSection
            presetsSection
        }
        .navigationTitle("设备")
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button {
                    appState.refreshDiscovery()
                } label: {
                    if appState.isDiscovering {
                        ProgressView()
                    } else {
                        Image(systemName: "arrow.clockwise")
                    }
                }
                .disabled(appState.isDiscovering)
                .accessibilityLabel("重新搜索")
            }
        }
        .refreshable {
            appState.refreshDiscovery()
        }
        .sheet(item: $target) { device in
            ConnectSheet(appState: appState, device: device)
        }
        .alert("输入 IP", isPresented: $typingIP) {
            TextField("例如 192.168.1.20", text: $typedIP)
                .keyboardType(.numbersAndPunctuation)
                .autocorrectionDisabled()
                .textInputAutocapitalization(.never)
            Button("取消", role: .cancel) {}
            Button("下一步") { target = appState.device(at: typedIP) }
        }
    }

    private var lanSection: some View {
        let here = appState.devices.filter { !$0.far && (appState.onLan || $0.found != nil) }
        return Section {
            ForEach(here) { row($0) }
            if here.isEmpty {
                Text(!appState.looked ? "正在找…" : appState.onLan ? "没有搜到电脑，对方要开着 uulan" : "没连 Wi-Fi")
                    .foregroundStyle(.secondary)
            }
        } header: {
            AreaHeader(icon: "wifi", name: "局域网", action: "输入 IP") {
                typedIP = ""
                typingIP = true
            }
        }
    }

    private var internetSection: some View {
        let away = appState.devices.filter(\.far)
        return Section {
            CodeField { target = appState.device(at: $0) }
            if away.isEmpty || showWhere {
                WhereTheCodeIs()
            }
            ForEach(away) { row($0) }
        } header: {
            AreaHeader(icon: "globe", name: "外网", action: away.isEmpty ? nil : "设备码在哪") {
                withAnimation { showWhere.toggle() }
            }
        }
    }

    private func row(_ device: KnownDevice) -> some View {
        let missing = !device.far && device.found == nil && appState.looked
        var place: String?
        if missing {
            place = "没有搜到"
        } else if !device.far {
            let display = device.found.flatMap { h in h.displays.first(where: \.main) ?? h.displays.first }
            place = display.map { "\($0.width)×\($0.height)" }
        } else {
            place = device.code.isEmpty ? device.found.map { _ in device.endpoint } : device.code
        }
        return DeviceRow(
            title: device.title,
            sub: [device.osLabel, place ?? ""].filter { !$0.isEmpty }.joined(separator: " · "),
            tag: device.door && !device.far ? "外网也能连" : nil,
            go: appState.wasScreen(of: device) ? "当副屏" : "连接",
            faint: missing
        ) { target = device }
    }

    private var presetsSection: some View {
        Section("连接预设") {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(ConnectionPreset.allCases) { preset in
                        let selected = preset.matches(appState.connectionSettings)
                        Button(preset.title) {
                            var next = appState.connectionSettings
                            preset.apply(to: &next)
                            appState.connectionSettings = next
                        }
                        .buttonStyle(.plain)
                        .font(.subheadline.weight(selected ? .semibold : .regular))
                        .foregroundStyle(selected ? .white : .primary)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(selected ? Color.accentColor : Color(.tertiarySystemFill), in: Capsule())
                        .accessibilityAddTraits(selected ? .isSelected : [])
                    }
                }
                .padding(.horizontal, 14)
            }
            .listRowInsets(EdgeInsets(top: 12, leading: 0, bottom: 12, trailing: 0))
        }
    }
}

/// The computer that was picked: what to do with it, and its password.
private struct ConnectSheet: View {
    @ObservedObject var appState: AppState
    let device: KnownDevice
    @Environment(\.dismiss) private var dismiss

    @State private var password: String
    @State private var showPassword = false
    @State private var rememberPassword = true
    @State private var displayId: UInt32
    @State private var asScreen: Bool

    private var displays: [DiscoveredDisplay] { device.found?.displays ?? [] }

    init(appState: AppState, device: KnownDevice) {
        self.appState = appState
        self.device = device
        let saved = device.saved.first
        let displays = device.found?.displays ?? []
        let display = displays.first { $0.id == saved?.displayId } ?? displays.first(where: \.main) ?? displays.first
        _password = State(initialValue: saved?.password ?? "")
        _displayId = State(initialValue: display?.id ?? saved?.displayId ?? 0)
        _asScreen = State(initialValue: device.found?.noSecondScreen == nil && appState.wasScreen(of: device))
    }

    private var place: String {
        let far = device.code.isEmpty && device.found != nil ? device.endpoint : device.code
        let at = device.far ? far : device.endpoint
        return [device.far ? "外网" : "局域网", at == device.title ? "" : at].filter { !$0.isEmpty }.joined(separator: " · ")
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    UseChoice(asScreen: $asScreen, unavailable: device.found?.noSecondScreen)
                        .listRowInsets(EdgeInsets())
                        .listRowBackground(Color.clear)
                } header: {
                    Label(place, systemImage: device.far ? "globe" : "wifi")
                        .font(.subheadline.monospacedDigit())
                        .textCase(nil)
                        .frame(maxWidth: .infinity)
                        .padding(.bottom, 6)
                }

                Section {
                    if displays.count > 1 && !asScreen {
                        Picker("显示器", selection: $displayId) {
                            ForEach(displays) { d in
                                Text("\(d.name.isEmpty ? "显示器 \(d.id)" : d.name) · \(d.width)×\(d.height)").tag(d.id)
                            }
                        }
                    }
                    HStack {
                        Group {
                            if showPassword {
                                TextField("密码", text: $password)
                            } else {
                                SecureField("密码", text: $password)
                            }
                        }
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                        .submitLabel(.go)
                        .onSubmit(connect)
                        Button {
                            showPassword.toggle()
                        } label: {
                            Image(systemName: showPassword ? "eye.slash" : "eye").foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(showPassword ? "隐藏密码" : "显示密码")
                    }
                    Toggle("记住密码", isOn: $rememberPassword)
                }

                if !device.saved.isEmpty {
                    Section {
                        Button("忘掉这台电脑", role: .destructive) {
                            dismiss()
                            appState.forget(device)
                        }
                        .frame(maxWidth: .infinity)
                    }
                }
            }
            .navigationTitle(device.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(asScreen ? "开始当副屏" : "连接", action: connect)
                        .disabled(password.isEmpty)
                }
            }
        }
        .presentationDetents([.medium, .large])
    }

    private func connect() {
        guard !password.isEmpty else { return }
        dismiss()
        appState.connect(
            rawAddress: device.endpoint,
            password: password,
            displayId: displayId,
            nativeSize: displays.first { $0.id == displayId }.map { ($0.width, $0.height) },
            rememberPassword: rememberPassword,
            secondScreen: asScreen ? appState.usualSecondScreen : nil
        )
    }
}

/// 有新版本时设备页顶上的提示。
private struct UpdateBannerSection: View {
    @ObservedObject var updates: UpdateChecker
    @Environment(\.openURL) private var openURL

    var body: some View {
        if let update = updates.banner {
            Section {
                VStack(alignment: .leading, spacing: 10) {
                    Label(
                        update.nightly ? "有新的测试版（\(update.version)）" : "uulan 有新版本 \(update.version)",
                        systemImage: "arrow.down.circle.fill"
                    )
                    .font(.headline)
                    .foregroundStyle(Color.accentColor)
                    Text(detail(update))
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 10) {
                        Button("前往下载") {
                            if let url = URL(string: update.url) { openURL(url) }
                        }
                        .buttonStyle(.borderedProminent)
                        Button("稍后") { updates.dismiss() }
                            .buttonStyle(.bordered)
                        Spacer(minLength: 0)
                        Button("跳过这个版本") { updates.skip() }
                            .buttonStyle(.borderless)
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 4)
            }
        }
    }

    private func detail(_ u: AppUpdate) -> String {
        var s = "当前是 \(AppVersion.forUpdateCheck)"
        if !u.date.isEmpty { s += "，新版 \(u.date) 发布" }
        return s + "。" + UpdateText.howTo(u)
    }
}
