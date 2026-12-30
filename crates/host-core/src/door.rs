//! 外网直连, the host's side: viewers from other networks come in through a door (crates/p2p), each of
//! their connections as one from this computer, to be treated as from the open internet.

use crate::server::{Behind, Server, Through};
use crate::{log, udp::Udp};
use anyhow::{Context, Result};
use std::any::Any;
use std::net::SocketAddr;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, Weak};
use uulan_core::code::Code;
use uulan_core::known::DoorAt;

#[derive(Default)]
pub(crate) struct Doorway(Mutex<Option<(uulan_p2p::Door, Code)>>);

impl Doorway {
    /// Where viewers find the door, while it is open.
    pub fn at(&self) -> DoorAt {
        let (id, relay) = self.0.lock().unwrap().as_ref().map(|(d, _)| d.address()).unwrap_or_default();
        DoorAt { id, relay }
    }
}

struct Inside {
    server: Weak<Server>,
    udp: Weak<Udp>,
    port: u16,
}

impl uulan_p2p::Inside for Inside {
    fn ports(&self) -> (u16, u16) {
        (self.port, self.udp.upgrade().map_or(0, |u| u.port))
    }

    fn enters(&self, local: SocketAddr, at: SocketAddr, outside: Arc<AtomicBool>) -> Box<dyn Any + Send> {
        Box::new(self.server.upgrade().map(|s| s.tunnel_through(local, Behind { at, how: Through::Door, outside })))
    }

    fn log(&self, line: &str) {
        log(line);
    }
}

impl Server {
    /// 本机 › 外网: opens the door or closes it (None). `code`: 设备码, by which viewers find it.
    pub fn set_p2p(self: &Arc<Self>, code: Option<&Code>) -> Result<()> {
        let mut g = self.doorway.0.lock().unwrap();
        if g.as_ref().map(|(_, now)| now) == code {
            return Ok(());
        }
        if g.take().is_some() {
            log("p2p: off");
        }
        if let Some(code) = code {
            let inside = Inside { server: Arc::downgrade(self), udp: Arc::downgrade(&self.udp), port: self.port() };
            let door = uulan_p2p::Door::open(code.key(), &code.server, Arc::new(inside)).context("没能打开外网直连")?;
            *g = Some((door, code.clone()));
            let own = if code.server.is_empty() { String::new() } else { format!(" and {}", code.server) };
            log(format!("p2p: on, met at iroh's servers{own}"));
        }
        Ok(())
    }
}
