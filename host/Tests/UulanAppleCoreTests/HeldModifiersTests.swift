import XCTest
@testable import UulanAppleCore

final class HeldModifiersTests: XCTestCase {
    private var keys = HeldModifiers()
    private var time: TimeInterval = 0
    private var log: [String] = []

    private static let c: UInt16 = 0x2E, v: UInt16 = 0x2F
    private static let ctrl = UulanScancode.lCtrl, shift = UulanScancode.lShift, win = UulanScancode.lWin
    private static let names: [UInt16: String] = [c: "c", v: "v", ctrl: "ctrl", shift: "shift", win: "win"]

    private func send(_ keys: HeldModifiers.Sent) {
        log += keys.map { ($0.down ? "+" : "-") + Self.names[$0.code]! }
    }
    private func sent() -> String {
        defer { log = [] }
        return log.joined(separator: " ")
    }
    private func down(_ code: UInt16) { send(keys.modifierDown(code, at: time)) }
    private func up(_ code: UInt16, cancelled: Bool = false) { send(keys.modifierUp(code, at: time, cancelled: cancelled)) }
    private func tap(_ code: UInt16) { down(code); up(code) }
    private func press(_ code: UInt16) { send(keys.keyDown(code)); send(keys.keyUp(code)) }

    func testATappedModifierGoesWithTheNextKeyOnly() {
        tap(Self.ctrl)
        XCTAssertEqual(keys.held, [Self.ctrl])
        press(Self.c)
        press(Self.c)
        XCTAssertEqual(sent(), "+ctrl +c -c -ctrl +c -c")
    }

    func testTappedTwiceItIsPressedAlone() {
        tap(Self.win)
        tap(Self.win)
        XCTAssertEqual(sent(), "+win -win")
        XCTAssertTrue(keys.held.isEmpty)
    }

    func testAModifierUnderAFingerStaysForEveryKey() {
        down(Self.ctrl)
        press(Self.c)
        press(Self.v)
        XCTAssertEqual(sent(), "+ctrl +c -c +v -v")
        // However short that was: it was no tap.
        up(Self.ctrl)
        XCTAssertEqual(sent(), "-ctrl")
    }

    func testHeldForAWhileOrCancelledItDoesNotStay() {
        down(Self.ctrl)
        time += 1
        up(Self.ctrl)
        down(Self.ctrl)
        up(Self.ctrl, cancelled: true)
        XCTAssertEqual(sent(), "+ctrl -ctrl +ctrl -ctrl")
    }

    func testATappedAndAHeldModifierTogether() {
        down(Self.ctrl)
        tap(Self.shift)
        press(Self.c)
        press(Self.v)
        up(Self.ctrl)
        XCTAssertEqual(sent(), "+ctrl +shift +c -c -shift +v -v -ctrl")
    }

    /// Typing fast, the next key is down before the last one is up.
    func testShiftIsForOneKeyWhenKeysOverlap() {
        tap(Self.shift)
        send(keys.keyDown(Self.c))
        send(keys.keyDown(Self.v))
        send(keys.keyUp(Self.c))
        send(keys.keyUp(Self.v))
        XCTAssertEqual(sent(), "+shift +c -shift +v -c -v")
    }

    /// A modifier tapped while the last key is still down is for the next one.
    func testAKeyComingUpLeavesALaterModifierAlone() {
        send(keys.keyDown(Self.c))
        tap(Self.ctrl)
        send(keys.keyUp(Self.c))
        press(Self.v)
        XCTAssertEqual(sent(), "+c +ctrl -c +v -v -ctrl")
    }

    func testClosingLiftsAllButWhatAFingerIsOn() {
        tap(Self.shift)
        down(Self.ctrl)
        send(keys.release())
        XCTAssertEqual(sent(), "+shift +ctrl -shift")
        up(Self.ctrl, cancelled: true)
        XCTAssertEqual(sent(), "-ctrl")
    }
}
