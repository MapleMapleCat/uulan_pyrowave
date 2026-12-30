import SwiftUI
import UulanAppleCore

struct AboutView: View {
    @ObservedObject var updates: UpdateChecker
    @Environment(\.openURL) private var openURL

    var body: some View {
        List {
            Section("uulan") {
                LabeledContent("版本", value: "\(AppVersion.display) · 协议 v\(P.version)")
                LabeledContent("文件保存位置", value: "「文件」App › 我的设备 › uulan › Downloads")
            }

            Section {
                Button {
                    updates.check(force: true)
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(updates.checking ? "正在检查更新…" : "检查更新")
                                .foregroundStyle(.primary)
                            Text(updateStatus)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if updates.checking {
                            ProgressView()
                        }
                    }
                }
                .disabled(updates.checking)

                if let found = updates.found, let url = URL(string: found.url) {
                    Button {
                        openURL(url)
                    } label: {
                        VStack(alignment: .leading, spacing: 3) {
                            Label("前往下载 \(found.label)", systemImage: "arrow.down.circle")
                            Text((found.notes.map { "· \($0)" } + [UpdateText.howTo(found)]).joined(separator: "\n"))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            } header: {
                Text("更新")
            } footer: {
                Text("最多 12 小时到 GitHub 查一次，不发送本机的任何信息")
            }

            Section("手势") {
                gestures(.trackpad, "单指拖动：移动指针\n轻点：左键\n双指轻点：右键\n三指轻点：中键\n长按后拖动：按住左键拖\n双指滑动：滚动，放大后是平移画面\n双指捏合：缩放画面")
                gestures(.directTouch, "轻点：左键\n长按：右键\n单指拖动：按住左键拖，放大后是平移画面\n双指滑动：滚动\n双指捏合：缩放画面")
            }

            Section("这台设备的解码") {
                LabeledContent("H.264", value: "支持")
                LabeledContent("HEVC", value: hevcDecodeSupported() ? "支持" : "不支持")
                LabeledContent("HEVC 4:4:4", value: hevc444Supported() ? "支持" : "不支持")
            }
        }
        .navigationTitle("关于")
    }

    private func gestures(_ mode: TouchInputMode, _ what: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(mode.label)
                .font(.subheadline.weight(.medium))
            Text(what)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(.vertical, 2)
    }

    private var updateStatus: String {
        if updates.checking { return "正在连接 GitHub…" }
        if let found = updates.found {
            var s = "有新版本 \(found.label)"
            if !found.date.isEmpty { s += "（\(found.date) 发布）" }
            if found.version == updates.skipped { s += "，已跳过" }
            return s
        }
        if let error = updates.error { return "检查失败：\(error)" }
        if let at = updates.checkedAt {
            return "已是最新版本（\(at.formatted(.dateTime.month().day().hour().minute())) 检查）"
        }
        return "还没检查过，轻触检查"
    }
}

/// 更新提示里「怎么装」那句：IPA 没签名，要用装这一版时的工具重新签名安装。
enum UpdateText {
    static func howTo(_ u: AppUpdate) -> String {
        "到 GitHub 发布页下载 \(u.asset)，用装这一版时的工具（AltStore、SideStore、Sideloadly 或 TrollStore）安装，"
            + "签名用同一个 Apple ID 就会直接覆盖升级，设置和连过的电脑都会保留。"
    }
}
