//! Log files that stay small. Each goes on where the last run stopped; when it is full it becomes
//! `….old.log`, in place of the one before. So the newest lines are always there, also those from
//! before a restart, and there are never more than two files' worth. What nobody has written to for two
//! weeks goes.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Of one with text: some 20 000 lines, days of use.
pub const TEXT: u64 = 2 << 20;
const TWO_WEEKS: Duration = Duration::from_secs(14 * 24 * 3600);

pub struct LogFile {
    path: PathBuf,
    max: u64,
    file: Option<File>,
    size: u64,
}

impl LogFile {
    /// Its folder is made. `max`: bytes; there is as much again in the older one.
    pub fn open(path: &Path, max: u64) -> LogFile {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        for p in [path, &older(path)] {
            if is_past(p) {
                let _ = std::fs::remove_file(p);
            }
        }
        let mut f = LogFile { path: path.into(), max, file: None, size: 0 };
        f.append();
        f
    }

    fn append(&mut self) {
        self.file = OpenOptions::new().create(true).append(true).open(&self.path).ok();
        self.size = self.file.as_ref().and_then(|f| f.metadata().ok()).map_or(0, |m| m.len());
    }

    /// Whole lines: they aren't torn apart between the two files.
    pub fn write(&mut self, lines: &[u8]) {
        if self.size > 0 && self.size + lines.len() as u64 > self.max {
            self.file = None;
            roll(&self.path);
        }
        if self.file.is_none() {
            self.append();
        }
        match self.file.as_mut().map(|f| f.write_all(lines)) {
            Some(Ok(())) => self.size += lines.len() as u64,
            // (Tried again with the next one.)
            _ => self.file = None,
        }
    }

    /// With the time before it.
    pub fn line(&mut self, text: &str) {
        self.write(format!("{} {text}\n", now()).as_bytes());
    }
}

/// host.log → host.old.log
pub fn older(p: &Path) -> PathBuf {
    let ext = p.extension().map_or("log".into(), |e| e.to_string_lossy().into_owned());
    p.with_extension(format!("old.{ext}"))
}

fn roll(p: &Path) {
    // (Windows doesn't let a file take another one's place that somebody has open.)
    if std::fs::rename(p, older(p)).is_err() {
        let _ = std::fs::remove_file(p);
    }
}

fn is_past(p: &Path) -> bool {
    let last = std::fs::metadata(p).and_then(|m| m.modified());
    last.is_ok_and(|t| t.elapsed().is_ok_and(|e| e > TWO_WEEKS))
}

/// What this program and the system's libraries in it print goes to `path` from now on, with the same
/// limits.
#[cfg(unix)]
pub fn take_output(path: &Path, max: u64) {
    use std::os::fd::AsRawFd;
    // (Both of them, at once: nothing in between gets lost.)
    let take = |f: &File| {
        for out in [1, 2] {
            unsafe { libc::dup2(f.as_raw_fd(), out) };
        }
    };
    let mut log = LogFile::open(path, max);
    let Some(f) = &log.file else { return };
    take(f);
    let _ = std::thread::Builder::new().name("log".into()).spawn(move || loop {
        let size = log.file.as_ref().and_then(|f| f.metadata().ok()).map_or(0, |m| m.len());
        if size > max {
            roll(&log.path);
            log.append();
            if let Some(f) = &log.file {
                take(f);
            }
        }
        std::thread::sleep(Duration::from_secs(20));
    });
}

/// 12-28 21:06:33.123, as the clock on the wall has it.
pub fn now() -> String {
    let [month, day, h, m, s, ms] = local();
    format!("{month:02}-{day:02} {h:02}:{m:02}:{s:02}.{ms:03}")
}

#[cfg(unix)]
fn local() -> [u32; 6] {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = t.as_secs() as libc::time_t;
    let mut l: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&secs, &mut l) };
    [l.tm_mon as u32 + 1, l.tm_mday as u32, l.tm_hour as u32, l.tm_min as u32, l.tm_sec as u32, t.subsec_millis()]
}

#[cfg(windows)]
fn local() -> [u32; 6] {
    let t = unsafe { windows::Win32::System::SystemInformation::GetLocalTime() };
    [t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, t.wMilliseconds].map(u32::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("uulan-logfile-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn never_more_than_two_files_full() {
        let d = dir("full");
        let p = d.join("host.log");
        let mut f = LogFile::open(&p, 100);
        for i in 0..1000 {
            f.write(format!("line {i:03}\n").as_bytes());
        }
        // After a restart it goes on.
        drop(f);
        LogFile::open(&p, 100).write(b"the last\n");
        let (new, old) = (std::fs::read_to_string(&p).unwrap(), std::fs::read_to_string(d.join("host.old.log")).unwrap());
        assert!(new.len() <= 100 && old.len() <= 100 && std::fs::read_dir(&d).unwrap().count() == 2);
        // The newest ones, each whole, none missing.
        let all = old + &new;
        assert!(all.ends_with("line 999\nthe last\n"), "{all}");
        let n: Vec<u32> = all.lines().filter_map(|l| l.strip_prefix("line ")?.parse().ok()).collect();
        assert!(n.len() >= 11 && n.windows(2).all(|w| w[1] == w[0] + 1), "{all}");
        // One that is longer than all there is to be.
        let mut f = LogFile::open(&p, 100);
        f.write(&[b'x'; 300]);
        f.write(b"after\n");
        assert_eq!(std::fs::read(&p).unwrap(), b"after\n");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn old_ones_go() {
        let d = dir("old");
        std::fs::create_dir_all(&d).unwrap();
        let (new, old) = (d.join("a.jsonl"), d.join("a.old.jsonl"));
        for (p, days) in [(&new, 13), (&old, 15)] {
            std::fs::write(p, "x\n").unwrap();
            let when = std::time::SystemTime::now() - Duration::from_secs(days * 24 * 3600);
            File::options().write(true).open(p).unwrap().set_modified(when).unwrap();
        }
        LogFile::open(&new, 100).line("now");
        assert!(!old.exists());
        let text = std::fs::read_to_string(&new).unwrap();
        let (_, line) = text.split_once('\n').unwrap();
        assert!(line.len() == "12-28 21:06:33.123 now\n".len() && line.ends_with(" now\n"), "{line}");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
