//! The host's telemetry log: one JSON object per line (session start / end, every 500 ms
//! interval with the host's and the viewer's numbers, rate, pace and size changes), buffered
//! (16 KiB or 2 s). The newest 8 to 16 MiB are kept (`logfile`), each an hour of a session; what gets
//! exported is that much at most. The self-test reads it for latency.

use crate::session::reason_name;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use uulan_core::logfile::LogFile;

const FLUSH_AT: usize = 16 * 1024;
const MAX_FILE: u64 = 8 * 1024 * 1024;

pub struct TelemetryLog {
    path: PathBuf,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    buf: Vec<u8>,
    /// Made with the first lines.
    file: Option<LogFile>,
}

impl TelemetryLog {
    /// Writes to `path` (its folder is made), flushing every 2 s on a thread of its own.
    pub fn open(path: PathBuf) -> Arc<TelemetryLog> {
        let log = Arc::new(TelemetryLog { path, inner: Mutex::new(Inner::default()) });
        let weak: Weak<TelemetryLog> = Arc::downgrade(&log);
        let _ = std::thread::Builder::new().name("host-telemetry-log".into()).spawn(move || loop {
            std::thread::sleep(Duration::from_secs(2));
            match weak.upgrade() {
                Some(l) => l.flush(),
                None => return,
            }
        });
        log
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// One event: `fields` plus "event" and "ts_ms" (wall clock).
    pub fn event(&self, event: &str, fields: Value) {
        let mut o = match fields {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        o.insert("event".into(), event.into());
        o.entry("ts_ms").or_insert_with(|| json!(wall_ms()));
        let Ok(line) = serde_json::to_vec(&Value::Object(o)) else { return };
        let mut g = self.inner.lock().unwrap();
        g.buf.extend_from_slice(&line);
        g.buf.push(b'\n');
        if g.buf.len() >= FLUSH_AT {
            self.flush_locked(&mut g);
        }
    }

    pub fn flush(&self) {
        let mut g = self.inner.lock().unwrap();
        self.flush_locked(&mut g);
    }

    fn flush_locked(&self, g: &mut Inner) {
        if g.buf.is_empty() {
            return;
        }
        let file = g.file.get_or_insert_with(|| {
            // (Older versions kept up to 40 MiB more in these.)
            for i in 1..=2 {
                let _ = std::fs::remove_file(self.path.with_extension(format!("jsonl.{i}")));
            }
            LogFile::open(&self.path, MAX_FILE)
        });
        file.write(&std::mem::take(&mut g.buf));
    }
}

impl Drop for TelemetryLog {
    fn drop(&mut self) {
        self.flush();
    }
}

pub fn wall_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// A rate change, as the log has it.
pub fn rate_change(c: &crate::adapt::RateChange) -> Value {
    json!({
        "reason": reason_name(c.reason),
        "reason_code": c.reason,
        "old_fps": c.old_fps,
        "old_kbps": c.old_kbps,
        "new_fps": c.new_fps,
        "new_kbps": c.new_kbps,
        "net_cap_kbps": c.net_cap_kbps,
        "revision": c.revision,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_lines() {
        let dir = std::env::temp_dir().join(format!("uulan-tlog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("t.jsonl");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("t.jsonl.2"), "of an older version").unwrap();
        {
            let l = TelemetryLog::open(path.clone());
            l.event("session_start", json!({ "width": 1920 }));
            l.event("interval", json!({ "host": { "encode_avg_us": 3000 } }));
            l.flush();
            let text = std::fs::read_to_string(&path).unwrap();
            let lines: Vec<Value> = text.lines().map(|s| serde_json::from_str(s).unwrap()).collect();
            assert_eq!(lines.len(), 2);
            assert_eq!(lines[0]["event"], "session_start");
            assert_eq!(lines[1]["host"]["encode_avg_us"], 3000);
            assert!(lines[1]["ts_ms"].as_i64().unwrap() > 0);
        }
        // The next run goes on there.
        TelemetryLog::open(path.clone()).event("session_end", json!({}));
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 3);
        assert!(!dir.join("t.jsonl.2").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
