//! Windows UDP Send Segment Offload (USO) and Receive Segment Coalescing Offload (URO).
//!
//! Both are wire-transparent: on the network, packets remain standard individual UDP datagrams
//! (compatible with macOS/iOS/Android peers and older Windows versions). On Windows 10 2004+ (USO)
//! and Windows 11 / Server 2022+ (URO), coalescing dozens of 1400 B video fragments into a single
//! `WSASendMsg` / `WSARecvMsg` call cuts Winsock syscall overhead by ~15–30× at high bitrates.

/// Maximum coalesced receive size requested from Windows URO (must be <= u16::MAX).
/// 44 × 1400 B = 61,600 B fits comfortably inside a 64 KB buffer.
pub const URO_MAX_COALESCED_BYTES: u32 = 44 * 1400;

#[cfg(windows)]
mod imp {
    use super::URO_MAX_COALESCED_BYTES;
    use std::io;
    use std::mem::{size_of, zeroed};
    use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket};
    use std::os::windows::io::AsRawSocket;
    use windows::core::{GUID, PSTR};
    use windows::Win32::Networking::WinSock::{
        getsockopt, setsockopt, WSAGetLastError, WSAIoctl, WSASendMsg, AF_INET, AF_INET6, CMSGHDR,
        IN6_ADDR, IN_ADDR, IN_ADDR_0, IPPROTO_UDP, LPFN_WSARECVMSG, SIO_GET_EXTENSION_FUNCTION_POINTER,
        SOCKADDR, SOCKADDR_IN, SOCKADDR_IN6, SOCKADDR_STORAGE, SOCKET, SOCKET_ERROR,
        UDP_COALESCED_INFO, UDP_RECV_MAX_COALESCED_SIZE, UDP_SEND_MSG_SIZE, WSABUF,
        WSAEWOULDBLOCK, WSAEMSGSIZE, WSAID_WSARECVMSG, WSAMSG,
    };

    #[inline]
    const fn cmsg_align(len: usize) -> usize {
        let a = size_of::<usize>();
        (len + a - 1) & !(a - 1)
    }

    const CMSG_HDR_LEN: usize = cmsg_align(size_of::<CMSGHDR>());
    const CMSG_U32_LEN: usize = CMSG_HDR_LEN + size_of::<u32>();
    const CMSG_U32_SPACE: usize = CMSG_HDR_LEN + cmsg_align(size_of::<u32>());

    fn to_sockaddr_in(addr: SocketAddrV4) -> SOCKADDR_IN {
        SOCKADDR_IN {
            sin_family: AF_INET,
            sin_port: addr.port().to_be(),
            sin_addr: IN_ADDR {
                S_un: IN_ADDR_0 {
                    S_addr: u32::from_ne_bytes(addr.ip().octets()),
                },
            },
            sin_zero: [0; 8],
        }
    }

    unsafe fn from_sockaddr_storage(st: &SOCKADDR_STORAGE) -> Option<SocketAddr> {
        if st.ss_family == AF_INET {
            let sin = &*(st as *const SOCKADDR_STORAGE as *const SOCKADDR_IN);
            let ip = Ipv4Addr::from(sin.sin_addr.S_un.S_addr.to_ne_bytes());
            let port = u16::from_be(sin.sin_port);
            Some(SocketAddr::V4(SocketAddrV4::new(ip, port)))
        } else if st.ss_family == AF_INET6 {
            let sin6 = &*(st as *const SOCKADDR_STORAGE as *const SOCKADDR_IN6);
            let in6: IN6_ADDR = sin6.sin6_addr;
            let ip = Ipv6Addr::from(in6.u.Byte);
            let port = u16::from_be(sin6.sin6_port);
            Some(SocketAddr::V6(SocketAddrV6::new(
                ip,
                port,
                sin6.sin6_flowinfo,
                sin6.Anonymous.sin6_scope_id,
            )))
        } else {
            None
        }
    }

    /// Sender-side UDP Send Segment Offload (USO).
    pub struct UdpUso {
        supported: bool,
    }

    impl UdpUso {
        /// Probes whether this socket's Windows kernel stack supports `UDP_SEND_MSG_SIZE`.
        pub fn probe(sock: &UdpSocket) -> Self {
            let raw = SOCKET(sock.as_raw_socket() as usize);
            let mut val: u32 = 0;
            let mut len = size_of::<u32>() as i32;
            let ok = unsafe {
                getsockopt(
                    raw,
                    IPPROTO_UDP.0,
                    UDP_SEND_MSG_SIZE,
                    PSTR(&mut val as *mut u32 as *mut u8),
                    &mut len,
                ) == 0
            };
            Self { supported: ok }
        }

        pub fn is_supported(&self) -> bool {
            self.supported
        }

        /// Sends a contiguous buffer containing 2+ UDP payloads where every segment except
        /// possibly the last is exactly `seg_size` bytes long (and the last is `<= seg_size`).
        ///
        /// On a non-transient error (e.g. a virtual NIC driver rejecting USO), disables USO
        /// permanently for this sender and returns the error so the caller can fall back to
        /// per-datagram `send_to` without dropping any segment.
        pub fn send_batch(
            &mut self,
            sock: &UdpSocket,
            to: SocketAddr,
            buf: &[u8],
            seg_size: u16,
        ) -> io::Result<()> {
            if !self.supported || seg_size == 0 || buf.len() <= seg_size as usize {
                return Err(io::Error::from(io::ErrorKind::Unsupported));
            }
            let SocketAddr::V4(v4) = to else {
                return Err(io::Error::from(io::ErrorKind::Unsupported));
            };
            let mut sin = to_sockaddr_in(v4);
            let mut data_buf = WSABUF {
                len: buf.len() as u32,
                buf: PSTR(buf.as_ptr() as *mut u8),
            };
            let mut ctrl = [0usize; 4]; // 32 bytes >= CMSG_U32_SPACE (24 on x64)
            debug_assert!(size_of_val(&ctrl) >= CMSG_U32_SPACE);
            unsafe {
                let cptr = ctrl.as_mut_ptr() as *mut u8;
                *(cptr as *mut CMSGHDR) = CMSGHDR {
                    cmsg_len: CMSG_U32_LEN,
                    cmsg_level: IPPROTO_UDP.0,
                    cmsg_type: UDP_SEND_MSG_SIZE,
                };
                *(cptr.add(CMSG_HDR_LEN) as *mut u32) = seg_size as u32;
            }
            let msg = WSAMSG {
                name: &mut sin as *mut SOCKADDR_IN as *mut SOCKADDR,
                namelen: size_of::<SOCKADDR_IN>() as i32,
                lpBuffers: &mut data_buf,
                dwBufferCount: 1,
                Control: WSABUF {
                    len: CMSG_U32_SPACE as u32,
                    buf: PSTR(ctrl.as_mut_ptr() as *mut u8),
                },
                dwFlags: 0,
            };
            let raw = SOCKET(sock.as_raw_socket() as usize);
            let mut sent: u32 = 0;
            let rc = unsafe { WSASendMsg(raw, &msg, 0, Some(&mut sent), None, None) };
            if rc == 0 {
                return Ok(());
            }
            let err = unsafe { WSAGetLastError() };
            if err == WSAEWOULDBLOCK {
                return Err(io::Error::from(io::ErrorKind::WouldBlock));
            }
            if err == WSAEMSGSIZE {
                // Path MTU shrunk below `seg_size`: let PMTUD fall back without disabling USO.
                return Err(io::Error::from_raw_os_error(err.0));
            }
            self.supported = false;
            Err(io::Error::from_raw_os_error(err.0))
        }
    }

    /// Receiver-side UDP Receive Segment Coalescing Offload (URO).
    pub struct UdpUro {
        recv_msg: LPFN_WSARECVMSG,
        enabled: bool,
        buf: Vec<u8>,
        ctrl: [usize; 16], // 128 bytes aligned control buffer
    }

    impl UdpUro {
        /// Attempts to enable `UDP_RECV_MAX_COALESCED_SIZE` and load `WSARecvMsg` on `sock`.
        /// Falls back transparently to standard single-datagram `recv_from` if unsupported.
        pub fn new(sock: &UdpSocket) -> Self {
            let raw = SOCKET(sock.as_raw_socket() as usize);
            let mut fn_ptr: LPFN_WSARECVMSG = None;
            let mut out_bytes: u32 = 0;
            let guid = WSAID_WSARECVMSG;
            let ioctl_ok = unsafe {
                WSAIoctl(
                    raw,
                    SIO_GET_EXTENSION_FUNCTION_POINTER,
                    Some(&guid as *const GUID as *const core::ffi::c_void),
                    size_of::<GUID>() as u32,
                    Some(&mut fn_ptr as *mut LPFN_WSARECVMSG as *mut core::ffi::c_void),
                    size_of::<LPFN_WSARECVMSG>() as u32,
                    &mut out_bytes,
                    None,
                    None,
                ) == 0
            };
            let mut enabled = false;
            if ioctl_ok && fn_ptr.is_some() {
                let max_bytes = URO_MAX_COALESCED_BYTES;
                let bytes = max_bytes.to_ne_bytes();
                let rc = unsafe {
                    setsockopt(
                        raw,
                        IPPROTO_UDP.0,
                        UDP_RECV_MAX_COALESCED_SIZE,
                        Some(&bytes),
                    )
                };
                if rc == 0 {
                    enabled = true;
                }
            }
            let buf_cap = if enabled { 65_536 } else { 20_480 };
            Self {
                recv_msg: fn_ptr,
                enabled,
                buf: vec![0u8; buf_cap],
                ctrl: [0usize; 16],
            }
        }

        pub fn is_enabled(&self) -> bool {
            self.enabled
        }

        /// Receives one datagram or a URO-coalesced batch of datagrams, invoking `on_pkt` once
        /// per individual UDP payload. Returns the number of datagrams delivered.
        pub fn recv_batch<F>(&mut self, sock: &UdpSocket, mut on_pkt: F) -> io::Result<usize>
        where
            F: FnMut(SocketAddr, &mut [u8]),
        {
            if !self.enabled {
                let (n, from) = sock.recv_from(&mut self.buf)?;
                on_pkt(from, &mut self.buf[..n]);
                return Ok(1);
            }
            let Some(wsarecvmsg) = self.recv_msg else {
                let (n, from) = sock.recv_from(&mut self.buf)?;
                on_pkt(from, &mut self.buf[..n]);
                return Ok(1);
            };
            let raw = SOCKET(sock.as_raw_socket() as usize);
            let mut storage: SOCKADDR_STORAGE = unsafe { zeroed() };
            let mut data_buf = WSABUF {
                len: self.buf.len() as u32,
                buf: PSTR(self.buf.as_mut_ptr()),
            };
            let mut msg = WSAMSG {
                name: &mut storage as *mut SOCKADDR_STORAGE as *mut SOCKADDR,
                namelen: size_of::<SOCKADDR_STORAGE>() as i32,
                lpBuffers: &mut data_buf,
                dwBufferCount: 1,
                Control: WSABUF {
                    len: size_of_val(&self.ctrl) as u32,
                    buf: PSTR(self.ctrl.as_mut_ptr() as *mut u8),
                },
                dwFlags: 0,
            };
            let mut recvd: u32 = 0;
            let rc = unsafe { wsarecvmsg(raw, &mut msg, &mut recvd, std::ptr::null_mut(), None) };
            if rc == SOCKET_ERROR {
                let err = unsafe { WSAGetLastError() };
                return Err(io::Error::from_raw_os_error(err.0));
            }
            let total = recvd as usize;
            let Some(from) = (unsafe { from_sockaddr_storage(&storage) }) else {
                return Ok(0);
            };

            // Parse UDP_COALESCED_INFO control message if Windows coalesced multiple datagrams.
            let mut seg_size: Option<usize> = None;
            let ctrl_len = (msg.Control.len as usize).min(size_of_val(&self.ctrl));
            let cbase = self.ctrl.as_ptr() as *const u8;
            let mut off = 0usize;
            while off + size_of::<CMSGHDR>() <= ctrl_len {
                let hdr = unsafe { *(cbase.add(off) as *const CMSGHDR) };
                if hdr.cmsg_len < size_of::<CMSGHDR>() || off + hdr.cmsg_len > ctrl_len {
                    break;
                }
                if hdr.cmsg_level == IPPROTO_UDP.0
                    && hdr.cmsg_type == UDP_COALESCED_INFO as i32
                    && hdr.cmsg_len >= CMSG_U32_LEN
                {
                    let v = unsafe { *(cbase.add(off + CMSG_HDR_LEN) as *const u32) } as usize;
                    if v > 0 {
                        seg_size = Some(v);
                    }
                    break;
                }
                let step = cmsg_align(hdr.cmsg_len);
                if step == 0 {
                    break;
                }
                off += step;
            }

            if let Some(seg) = seg_size.filter(|&s| s < total) {
                let mut count = 0usize;
                for chunk in self.buf[..total].chunks_mut(seg) {
                    on_pkt(from, chunk);
                    count += 1;
                }
                Ok(count)
            } else {
                on_pkt(from, &mut self.buf[..total]);
                Ok(1)
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use std::io;
    use std::net::{SocketAddr, UdpSocket};

    pub struct UdpUso;

    impl UdpUso {
        pub fn probe(_sock: &UdpSocket) -> Self {
            Self
        }
        pub fn is_supported(&self) -> bool {
            false
        }
        pub fn send_batch(
            &mut self,
            _sock: &UdpSocket,
            _to: SocketAddr,
            _buf: &[u8],
            _seg_size: u16,
        ) -> io::Result<()> {
            Err(io::Error::from(io::ErrorKind::Unsupported))
        }
    }

    pub struct UdpUro {
        buf: Vec<u8>,
    }

    impl UdpUro {
        pub fn new(_sock: &UdpSocket) -> Self {
            Self {
                buf: vec![0u8; 20_480],
            }
        }
        pub fn is_enabled(&self) -> bool {
            false
        }
        pub fn recv_batch<F>(&mut self, sock: &UdpSocket, mut on_pkt: F) -> io::Result<usize>
        where
            F: FnMut(SocketAddr, &mut [u8]),
        {
            let (n, from) = sock.recv_from(&mut self.buf)?;
            on_pkt(from, &mut self.buf[..n]);
            Ok(1)
        }
    }
}

pub use imp::{UdpUro, UdpUso};

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::UdpSocket;
    use std::time::Duration;

    #[test]
    fn uso_batch_round_trips_individual_datagrams_over_loopback() {
        let rx_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        rx_sock
            .set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        let rx_addr = rx_sock.local_addr().unwrap();

        let tx_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let mut uso = UdpUso::probe(&tx_sock);
        let mut uro = UdpUro::new(&rx_sock);
        eprintln!(
            "udp_offload test: uso_supported={} uro_enabled={}",
            uso.is_supported(),
            uro.is_enabled()
        );

        let seg = 1400usize;
        let full_segs = 10usize;
        let tail = 321usize;
        let mut batch = vec![0u8; full_segs * seg + tail];
        for i in 0..full_segs {
            batch[i * seg] = i as u8;
            batch[i * seg + 1] = 0xAA;
            batch[(i + 1) * seg - 1] = (i as u8).wrapping_mul(7);
        }
        batch[full_segs * seg] = 0xFF;
        batch[full_segs * seg + tail - 1] = 0x55;

        if uso.is_supported() {
            uso.send_batch(&tx_sock, rx_addr, &batch, seg as u16)
                .expect("USO send_batch failed on loopback");
        } else {
            for chunk in batch.chunks(seg) {
                tx_sock.send_to(chunk, rx_addr).unwrap();
            }
        }

        let mut got: Vec<Vec<u8>> = Vec::new();
        while got.len() < full_segs + 1 {
            uro.recv_batch(&rx_sock, |_from, pkt| got.push(pkt.to_vec()))
                .expect("recv_batch failed");
        }

        assert_eq!(got.len(), full_segs + 1);
        for i in 0..full_segs {
            assert_eq!(got[i].len(), seg);
            assert_eq!(got[i][0], i as u8);
            assert_eq!(got[i][1], 0xAA);
            assert_eq!(got[i][seg - 1], (i as u8).wrapping_mul(7));
        }
        assert_eq!(got[full_segs].len(), tail);
        assert_eq!(got[full_segs][0], 0xFF);
        assert_eq!(got[full_segs][tail - 1], 0x55);
    }
}
