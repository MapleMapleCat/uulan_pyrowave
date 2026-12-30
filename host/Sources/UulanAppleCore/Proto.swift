import Foundation

/// The wire constants Swift needs. The protocol itself is in Rust (crates/core/src/proto.rs);
/// keep these the same as there.
public enum P {
    public static let version: UInt16 = 2

    /// Scroll flags: continuous (trackpad, touch); and coasting on after the fingers.
    public static let scrollPrecise: UInt8 = 1 << 0
    public static let scrollCoasting: UInt8 = 1 << 1
    public static let cursorShape: UInt8 = 0x07
    public static let cursorSet: UInt8 = 0x08
    /// Client -> host: u8 1 = privacy screen on, 0 = off. Host -> client: u8 privacyOff / On /
    /// Unsupported after every change.
    public static let privacy: UInt8 = 0x20
    public static let privacyOff: UInt8 = 0
    public static let privacyOn: UInt8 = 1
    public static let privacyUnsupported: UInt8 = 2
    /// Host -> viewer: the displays are dark (熄屏).
    public static let privacyDisplaysOff: UInt8 = 3
    /// Viewer -> host modes: 0 off, 1 black cover, 2 displays dark (older hosts take 2 as off).
    public static let privacyModeOff: UInt8 = 0
    public static let privacyModeCover: UInt8 = 1
    public static let privacyModeDisplaysOff: UInt8 = 2

    /// ViewerInfo.caps: what the host can do (crates/core/src/proto.rs CAP_*).
    public static let capPrivacyCover: UInt32 = 1 << 0
    public static let capDisplaysOff: UInt32 = 1 << 1
    public static let capSuperScreen: UInt32 = 1 << 2
    public static let capPrivacyImage: UInt32 = 1 << 3
    public static let capFilePull: UInt32 = 1 << 6
    /// Host -> client right before the host ends a session because of a problem on its side:
    /// u8 flags (1: reconnecting may help), then UTF-8 text for the user.
    public static let hostError: UInt8 = 0x24

    // Hello flags (client -> host) / granted flags (HelloAck)
    public static let flagCursorInVideo: UInt8 = 1 << 0
    /// Files copied on either side paste on the other (needs flagClipboard; PROTOCOL.md).
    public static let flagFileClip: UInt8 = 1 << 4
    /// Bidirectional virtual file clipboard (C->H as well as H->C; needs flagFileClip).
    public static let flagFileClipBidir: UInt8 = 1 << 6

    /// HelloAck / discovery trailer: the host's OS.
    public static let osMac: UInt8 = 0
    public static let osWindows: UInt8 = 1

    public static let audioRate = 48_000
    /// Most frames of sound in a packet (5.3 ms): a small-MTU path takes it, and it is half of what
    /// Core Audio hands over at a time.
    public static let audioChunkFrames = 256
}

public struct Writer {
    public var bytes: [UInt8] = []

    public init(capacity: Int = 64) { bytes.reserveCapacity(capacity) }

    public mutating func u8(_ v: UInt8) { bytes.append(v) }
    public mutating func u16(_ v: UInt16) {
        bytes.append(UInt8(truncatingIfNeeded: v))
        bytes.append(UInt8(truncatingIfNeeded: v >> 8))
    }
    public mutating func i16(_ v: Int16) { u16(UInt16(bitPattern: v)) }
    public mutating func u32(_ v: UInt32) {
        for i in 0..<4 { bytes.append(UInt8(truncatingIfNeeded: v >> (8 * UInt32(i)))) }
    }
    public mutating func u64(_ v: UInt64) {
        for i in 0..<8 { bytes.append(UInt8(truncatingIfNeeded: v >> (8 * UInt64(i)))) }
    }
    public mutating func raw<S: Sequence>(_ b: S) where S.Element == UInt8 { bytes.append(contentsOf: b) }

    /// u8 length + UTF-8 (truncated to 255 bytes on a character boundary).
    public mutating func str8(_ s: String) {
        var utf8 = Array(s.utf8)
        if utf8.count > 255 {
            utf8 = Array(utf8[0..<255])
            while let last = utf8.last, last & 0xC0 == 0x80 { utf8.removeLast() }
            if let last = utf8.last, last & 0x80 != 0 { utf8.removeLast() }
        }
        u8(UInt8(utf8.count)); raw(utf8)
    }
}

public enum Clock {
    private static let timebase: mach_timebase_info_data_t = {
        var tb = mach_timebase_info_data_t()
        mach_timebase_info(&tb)
        return tb
    }()

    /// Monotonic microseconds (same base as mach_absolute_time).
    public static func nowUs() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1000 }

    public static func machToUs(_ t: UInt64) -> UInt64 {
        // ticks * numer / denom = ns. No overflow for years of uptime.
        t &* UInt64(timebase.numer) / UInt64(timebase.denom) / 1000
    }
}

private let logTime: DateFormatter = {
    let f = DateFormatter()
    f.locale = Locale(identifier: "en_US_POSIX")
    f.dateFormat = "MM-dd HH:mm:ss.SSS"
    return f
}()

/// With the time before it, as crates/core/src/logfile.rs writes it.
public func log(_ s: String) {
    print("\(logTime.string(from: Date())) \(s)")
}

/// Compact per-stage duration sampler (microseconds) yielding count, avg, p95, max.
public struct StageSummary {
    public let count: Int
    public let sumUs: UInt64
    public let avgUs: UInt64
    public let p95Us: UInt64
    public let maxUs: UInt64

    public init(count: Int, sumUs: UInt64, avgUs: UInt64, p95Us: UInt64, maxUs: UInt64) {
        self.count = count
        self.sumUs = sumUs
        self.avgUs = avgUs
        self.p95Us = p95Us
        self.maxUs = maxUs
    }
}

public struct StageSampler {
    private var samples: [UInt64] = []
    private var count = 0
    private var sumUs: UInt64 = 0
    private var maxUs: UInt64 = 0
    private let cap: Int

    public init(capacity: Int = 512) {
        self.cap = capacity
        samples.reserveCapacity(min(capacity, 128))
    }

    public mutating func record(_ us: UInt64) {
        count += 1
        sumUs &+= us
        if us > maxUs { maxUs = us }
        if samples.count < cap {
            samples.append(us)
        } else {
            // Simple stride overwrite to keep bounded memory without allocation.
            samples[count % cap] = us
        }
    }

    public mutating func take() -> StageSummary {
        defer {
            samples.removeAll(keepingCapacity: true)
            count = 0
            sumUs = 0
            maxUs = 0
        }
        guard count > 0 else {
            return StageSummary(count: 0, sumUs: 0, avgUs: 0, p95Us: 0, maxUs: 0)
        }
        let avg = sumUs / UInt64(count)
        let p95: UInt64
        if samples.isEmpty {
            p95 = avg
        } else {
            samples.sort()
            let idx = min(samples.count - 1, max(0, (samples.count * 95 + 99) / 100 - 1))
            p95 = samples[idx]
        }
        return StageSummary(count: count, sumUs: sumUs, avgUs: avg, p95Us: p95, maxUs: maxUs)
    }
}
