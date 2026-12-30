import Foundation

/// The keys of a phone's keyboard bar. A modifier that is only tapped stays down until the next key;
/// tapped once more it goes up, which is that key pressed alone. One held under a finger (电脑键盘) is
/// down for as long as that, whatever is pressed meanwhile, as on a real keyboard.
/// (As the Android app's HeldModifiers.kt.)
public struct HeldModifiers {
    /// What to send to the host, in this order.
    public typealias Sent = [(code: UInt16, down: Bool)]

    /// The modifiers that are down over there.
    public private(set) var held: Set<UInt16> = []

    private struct Finger {
        let at: TimeInterval
        let wasHeld: Bool
        var used = false
    }

    /// The modifiers under a finger now.
    private var fingers: [UInt16: Finger] = [:]
    /// Those tapped earlier that a key has gone with: they go up with it, or before the next one.
    private var spent: Set<UInt16> = []

    /// A modifier held longer than this was held, not tapped.
    private static let tapTime: TimeInterval = 0.3

    public init() {}

    public mutating func modifierDown(_ code: UInt16, at now: TimeInterval) -> Sent {
        guard fingers[code] == nil else { return [] }
        let wasHeld = held.contains(code)
        fingers[code] = Finger(at: now, wasHeld: wasHeld)
        guard !wasHeld else { return [] }
        held.insert(code)
        return [(code, true)]
    }

    /// `cancelled`: the system took the finger away; it was no tap.
    public mutating func modifierUp(_ code: UInt16, at now: TimeInterval, cancelled: Bool = false) -> Sent {
        guard let finger = fingers.removeValue(forKey: code) else { return [] }
        let tapped = !cancelled && !finger.used && now - finger.at < Self.tapTime
        if tapped && !finger.wasHeld { return [] }
        return lift([code])
    }

    public mutating func keyDown(_ code: UInt16) -> Sent {
        let before = lift(spent)
        for k in fingers.keys { fingers[k]?.used = true }
        spent.formUnion(held.subtracting(fingers.keys))
        return before + [(code, true)]
    }

    public mutating func keyUp(_ code: UInt16) -> Sent {
        [(code, false)] + lift(spent)
    }

    /// All that no finger is on.
    public mutating func release() -> Sent { lift(held) }

    private mutating func lift(_ codes: Set<UInt16>) -> Sent {
        let up = codes.intersection(held).subtracting(fingers.keys)
        spent.subtract(codes)
        held.subtract(up)
        return up.sorted().map { ($0, false) }
    }
}
