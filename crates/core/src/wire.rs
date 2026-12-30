//! The two ends of a control or file connection, encrypted once `secure` has keys for it.

use crate::net::frame_msg;
use crate::secure::{Opener, Sealer, TAG};
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};

/// The sending end of a control or file connection.
pub struct MsgOut {
    sock: TcpStream,
    seal: Option<Sealer>,
}

impl MsgOut {
    pub fn new(sock: TcpStream, seal: Option<Sealer>) -> MsgOut {
        MsgOut { sock, seal }
    }

    /// Nothing but encrypted messages from here on.
    pub fn seal_with(&mut self, seal: Sealer) {
        self.seal = Some(seal);
    }

    pub fn send(&mut self, ty: u8, payload: &[u8]) -> io::Result<()> {
        self.send_frame(frame_msg(ty, payload))
    }

    /// A message made with `frame_msg`.
    pub fn send_frame(&mut self, frame: Vec<u8>) -> io::Result<()> {
        let frame = match &self.seal {
            Some(s) => s.message(frame),
            None => frame,
        };
        self.sock.write_all(&frame)
    }

    pub fn shutdown(&self, how: Shutdown) {
        let _ = self.sock.shutdown(how);
    }

    pub fn peer_addr(&self) -> io::Result<SocketAddr> {
        self.sock.peer_addr()
    }

    pub fn sock(&self) -> &TcpStream {
        &self.sock
    }
}

/// What a message that doesn't open is: `InvalidData` with this text.
pub const NOT_SEALED: &str = "not sealed with this session's key";

/// The receiving end.
pub struct MsgIn {
    sock: TcpStream,
    open: Option<Opener>,
}

impl MsgIn {
    pub fn new(sock: TcpStream, open: Option<Opener>) -> MsgIn {
        MsgIn { sock, open }
    }

    /// Nothing but encrypted messages from here on.
    pub fn open_with(&mut self, open: Opener) {
        self.open = Some(open);
    }

    pub fn recv(&mut self) -> io::Result<(u8, Vec<u8>)> {
        self.recv_or(|_| false)
    }

    /// `recv`; `plain`: whether a message that isn't encrypted is fine all the same.
    pub fn recv_or(&mut self, plain: impl Fn(&[u8]) -> bool) -> io::Result<(u8, Vec<u8>)> {
        let bad = |why| io::Error::new(io::ErrorKind::InvalidData, why);
        let mut len = [0u8; 4];
        self.sock.read_exact(&mut len)?;
        let len = u32::from_le_bytes(len) as usize;
        if len == 0 || len > (1 << 20) + TAG {
            return Err(bad("bad message length"));
        }
        let mut body = vec![0u8; len];
        self.sock.read_exact(&mut body)?;
        if let Some(o) = &mut self.open {
            let clear = plain(&body).then(|| body.clone());
            body = o.message(body).or(clear).filter(|b| !b.is_empty()).ok_or_else(|| bad(NOT_SEALED))?;
        }
        let ty = body[0];
        body.remove(0);
        Ok((ty, body))
    }

    pub fn shutdown(&self, how: Shutdown) {
        let _ = self.sock.shutdown(how);
    }

    pub fn sock(&self) -> &TcpStream {
        &self.sock
    }
}
