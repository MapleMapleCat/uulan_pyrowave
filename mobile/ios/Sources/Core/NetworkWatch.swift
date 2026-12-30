import Network
import UulanMobileFFI
import UIKit

/// Tells the core (外网直连) when the phone changes networks or wakes up: it isn't let see that itself.
final class NetworkWatch {
    /// The way that the system takes, through a VPN if there is one.
    private let taken = NWPathMonitor()
    /// What a VPN itself goes by: the first that is there, as the system chooses.
    private let real = [.wiredEthernet, .wifi, .cellular].map { NWPathMonitor(requiredInterfaceType: $0) }
    private var told: [NWPath] = []
    private var wake: NSObjectProtocol?
    private let changed: (_ onLan: Bool) -> Void

    /// `changed`: at first, and whenever the network is another one.
    init(changed: @escaping (_ onLan: Bool) -> Void) {
        self.changed = changed
        for monitor in [taken] + real {
            monitor.pathUpdateHandler = { [weak self] _ in self?.look() }
            monitor.start(queue: .main)
        }
        wake = NotificationCenter.default.addObserver(
            forName: UIApplication.willEnterForegroundNotification, object: nil, queue: .main
        ) { [weak self] _ in self?.tell() }
    }

    deinit {
        taken.cancel()
        real.forEach { $0.cancel() }
        if let wake { NotificationCenter.default.removeObserver(wake) }
    }

    private func look() {
        let now = [taken.currentPath] + real.map(\.currentPath)
        guard now != told else { return }
        told = now
        tell()
        #if targetEnvironment(simulator)
        changed(true)  // It sees nothing but the VPN, if the Mac has one.
        #else
        changed(real.dropLast().contains { $0.currentPath.status == .satisfied })
        #endif
    }

    private func tell() {
        var card = 0
        if taken.currentPath.usesInterfaceType(.other), let below = real.map(\.currentPath).first(where: { $0.status == .satisfied }) {
            card = below.availableInterfaces.first { $0.type != .other }?.index ?? 0
        }
        uulan_mobile_network_changed(UInt32(card))
    }
}
