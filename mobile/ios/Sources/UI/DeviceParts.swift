import SwiftUI
import UIKit

/// 局域网 / 外网: what each of the two areas of 设备页 begins with.
struct AreaHeader: View {
    let icon: String
    let name: String
    var action: String?
    var onAction: () -> Void = {}

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: icon)
                .foregroundStyle(Color.accentColor)
                .accessibilityHidden(true)
            Text(name)
                .foregroundStyle(Color.primary)
                .accessibilityAddTraits(.isHeader)
            Spacer()
            if let action {
                Button(action, action: onAction)
                    .font(.subheadline)
                    .frame(minHeight: 36)
            }
        }
        .font(.title3.weight(.semibold))
        .textCase(nil)
        .listRowInsets(EdgeInsets(top: 0, leading: 4, bottom: 6, trailing: 4))
    }
}

/// A computer: all of it is the button.
struct DeviceRow: View {
    let title: String
    let sub: String
    let tag: String?
    let go: String
    let faint: Bool
    let onTap: () -> Void

    var body: some View {
        Button(action: onTap) {
            HStack(spacing: 14) {
                Image(systemName: "display")
                    .font(.title3)
                    .foregroundStyle(faint ? Color.secondary : .accentColor)
                    .frame(width: 28)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 7) {
                        Text(title)
                            .font(.body.weight(.medium))
                            .foregroundStyle(faint ? Color.secondary : .primary)
                        if let tag {
                            Text(tag)
                                .font(.caption2)
                                .foregroundStyle(Color.accentColor)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(Color.accentColor.opacity(0.14), in: Capsule())
                                .fixedSize()
                        }
                    }
                    if !sub.isEmpty {
                        Text(sub)
                            .font(.subheadline.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
                .lineLimit(1)
                Spacer(minLength: 0)
                Text(go)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(Color.accentColor)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
                    .background(Color.accentColor.opacity(0.14), in: Capsule())
                    .fixedSize()
            }
            .padding(.vertical, 5)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

/// Where a 设备码 is typed. It goes on by itself after the last digit, or when one was pasted, also with
/// its server or as the page's link.
struct CodeField: View {
    let onCode: (String) -> Void

    @State private var digits = ""
    @State private var wrong = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            DigitsInThrees(digits: $digits, placeholder: "输入 12 位设备码") { typed in
                wrong = false
                if typed.count >= 12 { take(typed) }
            }
            .padding(.horizontal, 14)
            .frame(minHeight: 50)
            .background(Color(.tertiarySystemFill), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            if wrong {
                Text("设备码不对，再核对一遍")
                    .font(.footnote)
                    .foregroundStyle(.red)
                    .padding(.leading, 4)
            }
        }
        .listRowInsets(EdgeInsets(top: 12, leading: 12, bottom: 12, trailing: 12))
        .listRowSeparator(.hidden, edges: .top)
    }

    private func take(_ text: String) {
        let code = MobileBridge.deviceCode(text) ?? ""
        wrong = code.isEmpty
        guard !code.isEmpty else { return }
        digits = ""
        UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
        onCode(code)
    }
}

/// 123 456 789 012, while only the digits are kept. (SwiftUI's own field loses some if its text is
/// changed while one types fast.)
private struct DigitsInThrees: UIViewRepresentable {
    @Binding var digits: String
    let placeholder: String
    /// The digits, or what was pasted if it isn't only those.
    let onChange: (String) -> Void

    func makeUIView(context: Context) -> UITextField {
        let field = UITextField()
        let size = UIFont.preferredFont(forTextStyle: .title3).pointSize
        field.font = UIFontMetrics(forTextStyle: .title3).scaledFont(for: .monospacedDigitSystemFont(ofSize: size, weight: .medium))
        field.adjustsFontForContentSizeCategory = true
        field.placeholder = placeholder
        field.keyboardType = .numberPad
        field.delegate = context.coordinator
        field.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        return field
    }

    func updateUIView(_ field: UITextField, context: Context) {
        context.coordinator.parent = self
        let text = Self.inThrees(digits)
        if field.text != text { field.text = text }
    }

    func makeCoordinator() -> Coordinator { Coordinator(parent: self) }

    static func inThrees(_ digits: String) -> String {
        digits.enumerated().map { i, c in i > 0 && i % 3 == 0 ? " \(c)" : "\(c)" }.joined()
    }

    final class Coordinator: NSObject, UITextFieldDelegate {
        var parent: DigitsInThrees

        init(parent: DigitsInThrees) { self.parent = parent }

        func textField(_ field: UITextField, shouldChangeCharactersIn range: NSRange, replacementString new: String) -> Bool {
            func plain(_ s: String) -> String { s.filter { !$0.isWhitespace && $0 != "-" } }
            let old = (field.text ?? "") as NSString
            var range = range
            if new.isEmpty && range.length == 1 && range.location > 0 && old.substring(with: range) == " " {
                range = NSRange(location: range.location - 1, length: 2)  // the digit before the space
            }
            let before = plain(old.substring(to: range.location)) + plain(new)
            let all = before + plain(old.substring(from: range.upperBound))
            guard all.allSatisfy({ $0.isASCII && $0.isNumber }) else {
                parent.onChange(new.trimmingCharacters(in: .whitespacesAndNewlines))
                return false
            }
            let digits = String(all.prefix(12))
            field.text = DigitsInThrees.inThrees(digits)
            let at = min(before.count, 12)
            if let caret = field.position(from: field.beginningOfDocument, offset: at == 0 ? 0 : at + (at - 1) / 3) {
                field.selectedTextRange = field.textRange(from: caret, to: caret)
            }
            parent.digits = digits
            parent.onChange(digits)
            return false
        }
    }
}

/// The other computer's 「本机」 page: where the switch and the code are.
struct WhereTheCodeIs: View {
    var body: some View {
        VStack(spacing: 10) {
            Canvas(rendersAsynchronously: false) { context, size in
                Self.draw(in: context, scale: size.width / 340)
            }
            .aspectRatio(340.0 / 196, contentMode: .fit)
            .frame(maxWidth: 420)
            .accessibilityElement()
            .accessibilityLabel("另一台电脑上 uulan 的「本机」页：打开「外网」，下面就是设备码")
            Text("在另一台电脑的「本机」页打开")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.bottom, 6)
        .listRowSeparator(.hidden, edges: .top)
    }

    private static func draw(in context: GraphicsContext, scale k: CGFloat) {
        var context = context
        context.scaleBy(x: k, y: k)
        let tint = GraphicsContext.Shading.color(.accentColor)
        let line = GraphicsContext.Shading.color(Color(.separator))
        let quiet = GraphicsContext.Shading.color(Color(.systemGray3))
        func box(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ r: CGFloat) -> Path {
            Path(roundedRect: CGRect(x: x, y: y, width: w, height: h), cornerRadius: r, style: .continuous)
        }
        func bar(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat) {
            context.fill(box(x - 3, y - 3, w + 6, 6, 3), with: quiet)
        }
        func say(_ text: String, _ x: CGFloat, _ y: CGFloat, _ px: CGFloat, _ color: Color, anchor: UnitPoint = .leading) {
            context.draw(Text(text).font(.system(size: px, weight: .semibold).monospacedDigit()).foregroundColor(color), at: CGPoint(x: x, y: y), anchor: anchor)
        }
        context.fill(box(1, 1, 338, 194, 12), with: .color(Color(.systemGroupedBackground)))
        context.stroke(box(1, 1, 338, 194, 12), with: line, lineWidth: 1.5)
        context.stroke(Path { $0.move(to: CGPoint(x: 76, y: 1)); $0.addLine(to: CGPoint(x: 76, y: 195)) }, with: line, lineWidth: 1.5)
        for x in [15, 26, 37] as [CGFloat] {
            context.fill(Path(ellipseIn: CGRect(x: x - 3.2, y: 11.8, width: 6.4, height: 6.4)), with: quiet)
        }
        bar(18, 46, 36)
        bar(18, 66, 28)
        context.fill(box(9, 79, 59, 23, 6), with: .color(.accentColor.opacity(0.18)))
        say("本机", 38.5, 90.5, 12.5, .accentColor, anchor: .center)
        bar(18, 118, 30)
        context.fill(box(92, 22, 232, 152, 12), with: .color(Color(.secondarySystemGroupedBackground)))
        context.stroke(box(92, 22, 232, 152, 12), with: tint, lineWidth: 1.8)
        context.stroke(Path(ellipseIn: CGRect(x: 107, y: 36, width: 14, height: 14)), with: tint, lineWidth: 1.8)
        context.stroke(Path(ellipseIn: CGRect(x: 111, y: 36, width: 6, height: 14)), with: tint, lineWidth: 1.8)
        context.stroke(Path { $0.move(to: CGPoint(x: 107, y: 43)); $0.addLine(to: CGPoint(x: 121, y: 43)) }, with: tint, lineWidth: 1.8)
        say("外网", 128, 43, 15, .primary)
        context.fill(box(274, 33, 36, 20, 10), with: tint)
        context.fill(Path(ellipseIn: CGRect(x: 292.4, y: 35.4, width: 15.2, height: 15.2)), with: .color(.white))
        say("123 456", 107, 95, 24, .accentColor)
        say("789 012", 107, 126, 24, .accentColor)
        let one = 80 / CGFloat(squares.count)
        var dots = Path()
        for (y, row) in squares.enumerated() {
            for (x, c) in row.enumerated() where c == "#" {
                dots.addRect(CGRect(x: 229 + CGFloat(x) * one, y: 76 + CGFloat(y) * one, width: one, height: one))
            }
        }
        context.fill(dots, with: .color(.primary))
    }
}

/// The page's QR code (uu.grok.eat).
private let squares = [
    "#######.##......#.#######",
    "#.....#.......#.#.#.....#",
    "#.###.#.#..####...#.###.#",
    "#.###.#.##.#.###..#.###.#",
    "#.###.#.####...##.#.###.#",
    "#.....#..#..###.#.#.....#",
    "#######.#.#.#.#.#.#######",
    ".........#.#..###........",
    "####..#.#......###..###.#",
    ".........#...#...#.#...#.",
    "##..###.#....#..#..##....",
    "###.##.##..#######...##..",
    "#.#.#.#.##.#......###.###",
    ".#.##..##.##.########...#",
    ".##...#..##.#.#..##.#.##.",
    "#..#.#.##.#.##..#..##...#",
    "..##..#.#.##...##########",
    "........###.##..#...#.#.#",
    "#######...###...#.#.#.###",
    "#.....#...#.#..##...#..#.",
    "#.###.#..#####..######.#.",
    "#.###.#.#.#.#######.#####",
    "#.###.#.#.####...##.#.##.",
    "#.....#.##.....#.#..#.#..",
    "#######.##..#.#..#.######",
]
