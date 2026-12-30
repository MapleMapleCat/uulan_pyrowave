//! 电脑键盘: a computer's keyboard drawn on a phone's screen. Where its keys are is written once here
//! and drawn by the Android and iOS apps and the web page.
//!
//! Two shapes: `wide` is a 75 % keyboard (the main block, the arrows, a column of Home … End) for a
//! screen held sideways and for tablets; `tall` has the same keys ten to a row, as wide as a phone's own.
//! What is missing from both (Esc, F1–F12, …) is `strip`, a single row beside the tabs.

use crate::keymap::*;
use crate::proto::OS_WINDOWS;
use serde_json::{json, Value};

const HOME: u16 = 0xE047;
const UP: u16 = 0xE048;
const PAGE_UP: u16 = 0xE049;
const LEFT: u16 = 0xE04B;
const RIGHT: u16 = 0xE04D;
const END: u16 = 0xE04F;
const DOWN: u16 = 0xE050;
const PAGE_DOWN: u16 = 0xE051;
const INSERT: u16 = 0xE052;
const DELETE: u16 = 0xE053;
const PRINT_SCREEN: u16 = 0xE037;
const MENU: u16 = 0xE05D;
const PAUSE: u16 = 0xE11D;

/// How many keys of the ordinary width a row is wide.
pub const WIDE_UNITS: f32 = 16.0;
pub const TALL_UNITS: f32 = 10.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Key {
    pub code: u16,
    pub label: &'static str,
    /// What it types with Shift, where that is another sign (not for letters).
    pub shift: Option<&'static str>,
    /// In ordinary keys.
    pub width: f32,
}

impl Key {
    /// It types something: drawn lighter than the keys that do something.
    fn types(&self) -> bool {
        self.code == SPACE || self.shift.is_some() || matches!(self.label.as_bytes(), [b'A'..=b'Z'])
    }

    /// Held down it goes on typing, as on a real keyboard.
    fn repeats(&self) -> bool {
        self.types() || matches!(self.code, BACKSPACE | TAB | ENTER | DELETE | LEFT | RIGHT | UP | DOWN | PAGE_UP | PAGE_DOWN)
    }

    fn json(&self) -> Value {
        json!({
            "code": self.code, "label": self.label, "shift": self.shift, "width": self.width,
            "modifier": is_modifier(self.code), "types": self.types(), "repeats": self.repeats(),
        })
    }
}

fn key(label: &'static str, code: u16, width: f32) -> Key {
    Key { code, label, shift: None, width }
}

/// Keys of the ordinary width next to each other, by what they type without Shift.
fn typed(chars: &str) -> Vec<Key> {
    const SIGNS: &[(char, &str, &str)] = &[
        ('`', "`", "~"), ('1', "1", "!"), ('2', "2", "@"), ('3', "3", "#"), ('4', "4", "$"), ('5', "5", "%"),
        ('6', "6", "^"), ('7', "7", "&"), ('8', "8", "*"), ('9', "9", "("), ('0', "0", ")"), ('-', "-", "_"),
        ('=', "=", "+"), ('[', "[", "{"), (']', "]", "}"), ('\\', "\\", "|"), (';', ";", ":"), ('\'', "'", "\""),
        (',', ",", "<"), ('.', ".", ">"), ('/', "/", "?"),
    ];
    const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    chars
        .chars()
        .map(|c| {
            let code = for_char(c).expect("a key of a US keyboard").0;
            match SIGNS.iter().find(|s| s.0 == c) {
                Some(&(_, label, shift)) => Key { code, label, shift: Some(shift), width: 1.0 },
                None => {
                    let at = (c as u8 - b'a') as usize;
                    key(&LETTERS[at..=at], code, 1.0)
                }
            }
        })
        .collect()
}

fn row(parts: impl IntoIterator<Item = Vec<Key>>) -> Vec<Key> {
    parts.into_iter().flatten().collect()
}

/// The modifiers left of the space bar, as they lie on that computer's own keyboard.
fn modifiers(host_os: u8) -> [(&'static str, u16); 3] {
    if host_os == OS_WINDOWS {
        [("Ctrl", CTRL), ("Win", WIN), ("Alt", ALT)]
    } else {
        [("⌃", CTRL), ("⌥", ALT), ("⌘", WIN)]
    }
}

fn shift_name(host_os: u8) -> &'static str {
    if host_os == OS_WINDOWS { "Shift" } else { "⇧" }
}

pub fn wide(host_os: u8) -> Vec<Vec<Key>> {
    let shift = shift_name(host_os);
    // Right of the space bar: what is useful there on either.
    let right = if host_os == OS_WINDOWS {
        [("Menu", MENU), ("Ins", INSERT)]
    } else {
        [("⌘", WIN_RIGHT), ("⌥", ALT_RIGHT)]
    };
    vec![
        row([typed("`1234567890-="), vec![key("⌫", BACKSPACE, 2.0), key("Home", HOME, 1.0)]]),
        row([
            vec![key("Tab", TAB, 1.5)],
            typed("qwertyuiop[]"),
            typed("\\").into_iter().map(|k| Key { width: 1.5, ..k }).collect(),
            vec![key("PgUp", PAGE_UP, 1.0)],
        ]),
        row([
            vec![key("Caps", CAPS_LOCK, 1.75)],
            typed("asdfghjkl;'"),
            vec![key("Enter", ENTER, 2.25), key("PgDn", PAGE_DOWN, 1.0)],
        ]),
        row([
            vec![key(shift, SHIFT, 2.25)],
            typed("zxcvbnm,./"),
            vec![key(shift, SHIFT_RIGHT, 1.75), key("↑", UP, 1.0), key("End", END, 1.0)],
        ]),
        row([
            modifiers(host_os).map(|(l, c)| key(l, c, 1.25)).to_vec(),
            vec![key("Space", SPACE, 6.25)],
            right.map(|(l, c)| key(l, c, 1.0)).to_vec(),
            vec![key("Del", DELETE, 1.0), key("←", LEFT, 1.0), key("↓", DOWN, 1.0), key("→", RIGHT, 1.0)],
        ]),
    ]
}

pub fn tall(host_os: u8) -> Vec<Vec<Key>> {
    vec![
        typed("1234567890"),
        typed("qwertyuiop"),
        // (A real one has ; there too.)
        typed("asdfghjkl;"),
        row([vec![key(shift_name(host_os), SHIFT, 1.5)], typed("zxcvbnm"), vec![key("⌫", BACKSPACE, 1.5)]]),
        typed("`-=[]\\',./"),
        row([
            modifiers(host_os).map(|(l, c)| key(l, c, 1.25)).to_vec(),
            vec![key("Space", SPACE, 2.75), key("Enter", ENTER, 1.5), key("↑", UP, 1.0), key("Del", DELETE, 1.0)],
        ]),
        vec![
            key("Tab", TAB, 1.5), key("Caps", CAPS_LOCK, 1.5), key("Home", HOME, 1.0), key("End", END, 1.0),
            key("PgUp", PAGE_UP, 1.0), key("PgDn", PAGE_DOWN, 1.0), key("←", LEFT, 1.0), key("↓", DOWN, 1.0),
            key("→", RIGHT, 1.0),
        ],
    ]
}

pub fn strip() -> Vec<Key> {
    vec![
        key("Esc", ESC, 1.0),
        key("F1", 0x3B, 1.0), key("F2", 0x3C, 1.0), key("F3", 0x3D, 1.0), key("F4", 0x3E, 1.0), key("F5", 0x3F, 1.0),
        key("F6", 0x40, 1.0), key("F7", 0x41, 1.0), key("F8", 0x42, 1.0), key("F9", 0x43, 1.0), key("F10", 0x44, 1.0),
        key("F11", 0x57, 1.0), key("F12", 0x58, 1.0),
        key("PrtSc", PRINT_SCREEN, 1.0), key("Ins", INSERT, 1.0), key("ScrLk", SCROLL_LOCK, 1.0), key("Pause", PAUSE, 1.0),
    ]
}

/// {strip: [key], wide: {units, rows: [[key]]}, tall: the same}; a key: {code, label, shift (or null),
/// width, modifier, types, repeats}.
pub fn json(host_os: u8) -> Value {
    let keys = |row: &Vec<Key>| row.iter().map(Key::json).collect::<Vec<_>>();
    let block = |units: f32, rows: Vec<Vec<Key>>| json!({ "units": units, "rows": rows.iter().map(keys).collect::<Vec<_>>() });
    json!({ "strip": keys(&strip()), "wide": block(WIDE_UNITS, wide(host_os)), "tall": block(TALL_UNITS, tall(host_os)) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::OS_MAC;
    use std::collections::HashSet;

    fn blocks() -> impl Iterator<Item = (u8, f32, Vec<Vec<Key>>)> {
        [OS_MAC, OS_WINDOWS].into_iter().flat_map(|os| [(os, WIDE_UNITS, wide(os)), (os, TALL_UNITS, tall(os))])
    }

    /// Where a key begins in its row, and which row that is.
    fn place(rows: &[Vec<Key>], code: u16) -> (usize, f32) {
        rows.iter()
            .enumerate()
            .find_map(|(y, row)| Some((y, row[..row.iter().position(|k| k.code == code)?].iter().map(|k| k.width).sum())))
            .unwrap()
    }

    #[test]
    fn rows_are_all_as_wide() {
        for (os, units, rows) in blocks() {
            for row in &rows {
                assert_eq!(row.iter().map(|k| k.width).sum::<f32>(), units, "{os} {row:?}");
            }
        }
    }

    #[test]
    fn every_key_is_there_once() {
        for (os, _, rows) in blocks() {
            let codes: Vec<u16> = rows.iter().flatten().map(|k| k.code).collect();
            assert_eq!(codes.iter().collect::<HashSet<_>>().len(), codes.len(), "{os}");
            for c in ' '..='~' {
                assert!(codes.contains(&for_char(c).unwrap().0), "{os} {c:?}");
            }
            for sc in [BACKSPACE, TAB, ENTER, CAPS_LOCK, CTRL, SHIFT, ALT, WIN, HOME, END, PAGE_UP, PAGE_DOWN, UP, DOWN, LEFT, RIGHT, DELETE] {
                assert!(codes.contains(&sc), "{os} {sc:#x}");
            }
        }
    }

    /// What is written on a key is what it types.
    #[test]
    fn labels_say_what_is_typed() {
        for key in blocks().flat_map(|b| b.2).flatten().filter(|k| k.types() && k.code != SPACE) {
            let plain = key.label.to_lowercase().chars().next().unwrap();
            assert_eq!(for_char(plain), Some((key.code, false)), "{key:?}");
            let with_shift = key.shift.unwrap_or(key.label).chars().next().unwrap();
            assert_eq!(for_char(with_shift), Some((key.code, true)), "{key:?}");
        }
    }

    #[test]
    fn arrows_lie_as_on_a_keyboard() {
        for (os, _, rows) in blocks() {
            let (up, down) = (place(&rows, UP), place(&rows, DOWN));
            assert_eq!(up, (down.0 - 1, down.1), "{os}");
            assert_eq!(place(&rows, LEFT), (down.0, down.1 - 1.0), "{os}");
            assert_eq!(place(&rows, RIGHT), (down.0, down.1 + 1.0), "{os}");
        }
    }

    #[test]
    fn a_mac_can_be_sent_all_of_them() {
        for key in strip().into_iter().chain(blocks().filter(|b| b.0 == OS_MAC).flat_map(|b| b.2).flatten()) {
            assert!(to_mac(key.code).is_some(), "{key:?}");
        }
    }

    #[test]
    fn as_the_viewers_read_it() {
        let v = json(OS_WINDOWS);
        assert_eq!(v["wide"]["rows"][0][1], json!({ "code": 2, "label": "1", "shift": "!", "width": 1.0, "modifier": false, "types": true, "repeats": true }));
        assert_eq!(v["tall"]["rows"][5][1], json!({ "code": WIN, "label": "Win", "shift": null, "width": 1.25, "modifier": true, "types": false, "repeats": false }));
        assert_eq!(json(OS_MAC)["wide"]["rows"][4][2]["label"], "⌘");
        assert_eq!(v["strip"][0]["label"], "Esc");
        assert_eq!(v["strip"][0]["repeats"], false);
    }
}
