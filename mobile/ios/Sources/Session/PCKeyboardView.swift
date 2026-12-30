import SwiftUI
import UulanAppleCore

/// 电脑键盘: a computer's keyboard on this screen, in the shape for a wide or a narrow one
/// (crates/core/src/pc_keyboard.rs).
struct PCKeyboard: Decodable {
    struct Key: Decodable, Hashable {
        let code: UInt16
        let label: String
        /// What it types with Shift, where that is another sign.
        let shift: String?
        /// In keys of the ordinary width.
        let width: CGFloat
        let modifier: Bool
        /// It types something: drawn lighter than the keys that do something.
        let types: Bool
        let repeats: Bool
    }

    struct Block: Decodable, Equatable {
        let units: CGFloat
        let rows: [[Key]]
    }

    let strip: [Key]
    let wide: Block
    let tall: Block
}

/// The keys of 电脑键盘. UIKit, for the fingers: each works the key it is on, also while another one is
/// on the picture (Ctrl held, and a click).
struct PCKeyboardView: UIViewRepresentable {
    let viewModel: SessionViewModel
    let block: PCKeyboard.Block
    /// The modifiers that are down.
    let held: Set<UInt16>

    func makeUIView(context: Context) -> PCKeyboardUIView { PCKeyboardUIView(viewModel: viewModel) }
    func updateUIView(_ view: PCKeyboardUIView, context: Context) { view.show(block, held: held) }
    static func dismantleUIView(_ view: PCKeyboardUIView, coordinator: ()) { view.letGo() }
}

final class PCKeyboardUIView: UIView {
    /// As a computer repeats a key that is held down.
    private static let repeatAfter: TimeInterval = 0.4
    private static let repeatEvery: TimeInterval = 0.04
    /// Keys get no wider than this on a tablet.
    private static let widestKey: CGFloat = 64

    private weak var viewModel: SessionViewModel?
    private var block: PCKeyboard.Block?
    private var held: Set<UInt16> = []
    private var caps: [PCKeyCap] = []
    private var fingers: [UITouch: PCKeyCap] = [:]
    /// The key pressed last, while it is held down.
    private var repeating: (key: PCKeyboard.Key, timer: Timer)?
    private let haptic = UIImpactFeedbackGenerator(style: .light)

    init(viewModel: SessionViewModel) {
        self.viewModel = viewModel
        super.init(frame: .zero)
        isMultipleTouchEnabled = true
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    func show(_ block: PCKeyboard.Block, held: Set<UInt16>) {
        if self.block != block {
            letGo()
            caps.forEach { $0.removeFromSuperview() }
            self.block = block
            caps = block.rows.joined().map { key in
                let cap = PCKeyCap(key: key)
                // For VoiceOver; a finger's touches are handled below.
                cap.onActivate = { [weak self] in
                    self?.press(key)
                    self?.lift(key, cancelled: false)
                }
                addSubview(cap)
                return cap
            }
            setNeedsLayout()
        }
        self.held = held
        let shifted = held.contains(UulanScancode.lShift) || held.contains(UulanScancode.rShift)
        for cap in caps { cap.show(shifted: shifted, held: held.contains(cap.key.code)) }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        guard let block, !block.rows.isEmpty else { return }
        let unit = min(bounds.width / block.units, Self.widestKey)
        let start = (bounds.width - unit * block.units) / 2
        let height = bounds.height / CGFloat(block.rows.count)
        var all = caps.makeIterator()
        for (y, row) in block.rows.enumerated() {
            var x = start
            for key in row {
                all.next()?.frame = CGRect(x: x, y: CGFloat(y) * height, width: key.width * unit, height: height)
                x += key.width * unit
            }
        }
    }

    // MARK: Keys

    private func press(_ key: PCKeyboard.Key) {
        guard let viewModel else { return }
        if viewModel.mobilePrefs.hapticFeedback {
            haptic.impactOccurred()
            haptic.prepare()
        }
        if key.modifier { return viewModel.modifierDown(key.code) }
        viewModel.keyDown(key.code)
        stopRepeating()
        guard key.repeats else { return }
        let timer = Timer(fire: Date() + Self.repeatAfter, interval: Self.repeatEvery, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.viewModel?.keyAgain(key.code) }
        }
        RunLoop.main.add(timer, forMode: .common)
        repeating = (key, timer)
    }

    private func lift(_ key: PCKeyboard.Key, cancelled: Bool) {
        if repeating?.key == key { stopRepeating() }
        if key.modifier {
            viewModel?.modifierUp(key.code, cancelled: cancelled)
        } else {
            viewModel?.keyUp(key.code)
        }
    }

    private func stopRepeating() {
        repeating?.timer.invalidate()
        repeating = nil
    }

    // MARK: Fingers

    /// The key at `p`: its part of the gaps around it is its own too, so that no touch falls between two.
    private func cap(at p: CGPoint) -> PCKeyCap? { caps.first { $0.frame.contains(p) } }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        let new = touches.compactMap { touch in cap(at: touch.location(in: self)).map { (touch, $0) } }
        // Pressed in the same moment, Ctrl is for the other key.
        for (touch, cap) in new.sorted(by: { $0.1.key.modifier && !$1.1.key.modifier }) {
            guard !fingers.values.contains(cap) else { continue }
            fingers[touch] = cap
            cap.isDown = true
            press(cap.key)
        }
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {}
    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) { gone(touches, cancelled: false) }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) { gone(touches, cancelled: true) }

    private func gone(_ touches: Set<UITouch>, cancelled: Bool) {
        for touch in touches {
            guard let cap = fingers.removeValue(forKey: touch) else { continue }
            cap.isDown = false
            lift(cap.key, cancelled: cancelled)
        }
    }

    /// Lifts every key: the keyboard goes away.
    func letGo() {
        gone(Set(fingers.keys), cancelled: true)
        stopRepeating()
    }

    override func willMove(toWindow newWindow: UIWindow?) {
        super.willMove(toWindow: newWindow)
        if newWindow == nil { letGo() }
    }
}

/// One key, with its part of the gaps around it.
private final class PCKeyCap: UIView {
    let key: PCKeyboard.Key
    var onActivate: (() -> Void)?
    var isDown = false { didSet { colour() } }

    private var held = false
    private let ground = UIView()
    private let main = UILabel()
    /// What it types with Shift (or, with Shift, without), in the corner.
    private let other = UILabel()

    init(key: PCKeyboard.Key) {
        self.key = key
        super.init(frame: .zero)
        isUserInteractionEnabled = false
        ground.layer.cornerRadius = 7
        ground.layer.cornerCurve = .continuous
        main.font = .systemFont(ofSize: key.label.count == 1 ? 17 : 12.5, weight: .medium)
        main.textColor = .white
        main.textAlignment = .center
        main.adjustsFontSizeToFitWidth = true
        main.minimumScaleFactor = 0.6
        other.font = .systemFont(ofSize: 10.5)
        other.textColor = UIColor(white: 1, alpha: 0.58)
        other.textAlignment = .center
        for v in [ground, main, other] { addSubview(v) }
        isAccessibilityElement = true
        accessibilityLabel = key.label
        show(shifted: false, held: false)
        colour()
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    func show(shifted: Bool, held: Bool) {
        main.text = shifted ? key.shift ?? key.label : key.label
        other.text = key.shift == nil ? nil : (shifted ? key.label : key.shift)
        accessibilityTraits = held ? [.keyboardKey, .selected] : .keyboardKey
        if self.held != held {
            self.held = held
            colour()
        }
    }

    private func colour() {
        ground.backgroundColor = held ? UIColor(PanelStyle.accent)
            : UIColor(white: 1, alpha: isDown ? 0.5 : key.types ? 0.18 : 0.09)
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        ground.frame = bounds.insetBy(dx: 2.5, dy: 2.5)
        main.frame = ground.frame.insetBy(dx: 2, dy: 0)
        other.frame = CGRect(x: ground.frame.maxX - 14, y: ground.frame.minY + 1.5, width: 13, height: 13)
    }

    override func accessibilityActivate() -> Bool {
        onActivate?()
        return onActivate != nil
    }
}
