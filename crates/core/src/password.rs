//! The password others need to control this computer: what is taken for one, and which ones somebody
//! would soon find by trying. (How often one may try: guess.rs of the host.)

const TOO_COMMON: &str = "这个密码太常见，容易被猜中";

/// What passwords are often made of, besides rows of keys, years and dates.
const COMMON: &[&str] = &[
    "password", "passw0rd", "p@ssw0rd", "p@ssword", "passwd", "pass", "pwd", "admin", "administrator", "root", "user", "guest", "test",
    "login", "welcome", "letmein", "iloveyou", "love", "hello", "master", "secret", "dragon", "monkey", "computer", "windows", "macmini",
    "macbook", "iphone", "apple", "xiaomi", "huawei", "uulan", "remote", "abc", "woaini", "wo", "ai", "ni", "aini", "wang", "zhang", "chen",
    "yang", "zhao", "huang", "zhou", "liu", "li", "mima", "nihao", "baobao", "1314", "520", "521", "147", "258", "369", "5201314",
];

/// Rows of keys, also from right to left.
const ROWS: &[&str] = &["1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm", "1qaz2wsx3edc4rfv", "qazwsxedcrfv", "1q2w3e4r5t6y", "q1w2e3r4t5y6"];

/// What the person chose, without spaces at either end. Ok: what to keep; Err: what to tell them.
/// `far`: for a computer that others reach from anywhere (外网直连), where anybody may try. In one's own
/// network any will do.
pub fn check(typed: &str, far: bool) -> Result<&str, &'static str> {
    let pw = typed.trim();
    let digits = pw.chars().filter(char::is_ascii_digit).count();
    let letters = pw.chars().filter(|c| c.is_alphabetic()).count();
    match pw.chars().count() {
        0 => Err("密码不能为空"),
        n if n > 32 => Err("密码最多 32 个字符"),
        _ if pw.chars().any(char::is_control) => Err("密码里不能有换行、制表符这类字符"),
        n if n < 4 && !far => Err("密码至少要 4 个字符"),
        _ if !far => Ok(pw),
        n if n < 8 => Err("密码至少要 8 个字符"),
        // (Several words are fine without.)
        n if letters == 0 || (letters == n && digits == 0 && n < 12) => Err("密码要同时有字母和数字"),
        _ if parts(pw) < 5 => Err(TOO_COMMON),
        _ => Ok(pw),
    }
}

/// A new one: six digits, or `far` (see `check`) letters and digits, none of which look alike.
#[cfg(not(target_arch = "wasm32"))]
pub fn random(far: bool) -> String {
    const OF: &[u8] = b"23456789abcdefghjkmnpqrstuvwxyz";
    let n = u64::from_le_bytes(crate::secure::random());
    if !far {
        return format!("{:06}", n % 1_000_000);
    }
    let pw: String = (0..8).map(|i| OF[(n / (OF.len() as u64).pow(i)) as usize % OF.len()] as char).collect();
    // (Letters only, say.)
    if check(&pw, far).is_ok() { pw } else { random(far) }
}

/// How many things there are to guess in it: a letter is one, and so is a common word, a year, a
/// date, a row of keys or several of the same.
fn parts(pw: &str) -> usize {
    let all: Vec<char> = pw.to_lowercase().chars().collect();
    // One thing said twice is still one.
    let once = (1..all.len()).find(|n| all[*n..] == all[..all.len() - n]).unwrap_or(all.len());
    let (mut rest, mut n) = (&all[..once], 0);
    while !rest.is_empty() {
        rest = &rest[part(rest)..];
        n += 1;
    }
    n
}

/// How long the thing is that `s` begins with.
fn part(s: &[char]) -> usize {
    let begins = |w: &str| w.chars().count() <= s.len() && w.chars().zip(s).all(|(a, b)| a == *b);
    let word = COMMON.iter().filter(|w| begins(w)).map(|w| w.len()).max().unwrap_or(1);
    let row = ROWS.iter().map(|r| along(s, r.chars()).max(along(s, r.chars().rev()))).max().unwrap_or(1);
    // aaa, abc, 321.
    let step = |i: usize| s[i] as i64 - s[i - 1] as i64;
    let run = 1 + (1..s.len()).take_while(|i| step(*i) == step(1) && step(1).abs() <= 1).count();
    let long = |n: usize| if n >= 3 { n } else { 1 };
    word.max(long(row)).max(long(run)).max(date(s))
}

/// How far `s` goes along a row of keys, wherever it begins there.
fn along(s: &[char], row: impl Iterator<Item = char>) -> usize {
    row.skip_while(|c| *c != s[0]).zip(s).take_while(|(a, b)| a == *b).count()
}

/// A year or a day at the start of `s`: 1990, 19900321, 900321.
fn date(s: &[char]) -> usize {
    let number = |at: std::ops::Range<usize>| s.get(at)?.iter().try_fold(0, |n, c| Some(n * 10 + c.to_digit(10)?));
    let day = |at: usize| number(at..at + 2).is_some_and(|m| (1..=12).contains(&m)) && number(at + 2..at + 4).is_some_and(|d| (1..=31).contains(&d));
    match number(0..4) {
        Some(1930..=2039) if day(4) => 8,
        Some(1930..=2039) => 4,
        Some(_) if day(2) => 6,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chosen_passwords() {
        // As it always was.
        assert_eq!(check("  我的密码 1  ", false), Ok("我的密码 1"));
        for ok in ["1234", "abcd", "482913"] {
            assert_eq!(check(ok, false), Ok(ok));
        }
        assert_eq!(check("abc", false), Err("密码至少要 4 个字符"));
        for far in [false, true] {
            assert_eq!(check("   ", far), Err("密码不能为空"));
            assert_eq!(check(&"k7m4qx2p9".repeat(4), far), Err("密码最多 32 个字符"));
            assert_eq!(check("k7m4\tqx2p", far), Err("密码里不能有换行、制表符这类字符"));
        }
    }

    #[test]
    fn passwords_for_anywhere() {
        for ok in ["  k7m4qx2p ", "我的电脑密码 42", "correct horse battery", "liming-8317", "Tr0ub4dor&3"] {
            assert_eq!(check(ok, true), Ok(ok.trim()), "{ok}");
        }
        for (bad, why) in [
            ("1234", "密码至少要 8 个字符"),
            ("482913", "密码至少要 8 个字符"),
            ("83174926", "密码要同时有字母和数字"),
            ("13800138000", "密码要同时有字母和数字"),
            ("zhangwei", "密码要同时有字母和数字"),
        ] {
            assert_eq!(check(bad, true), Err(why), "{bad}");
        }
        for common in [
            "a1234567", "abc12345", "Password1", "P@ssw0rd2024", "qwer1234", "1qaz2wsx", "qq123456", "woaini1314", "zhang19900321", "asd123456",
            "aaaa1111", "ab12ab12", "k7k7k7k7", "admin888", "iloveyou520", "uulan2026", "a900321b", "aaaaaaaaaaaaaaaa", "qwertyuiopasdfghjkl",
        ] {
            assert_eq!(check(common, true), Err(TOO_COMMON), "{common}");
        }
    }

    #[test]
    fn made_ones() {
        let some: std::collections::HashSet<_> = (0..200).map(|_| random(true)).collect();
        assert_eq!(some.len(), 200);
        assert!(some.iter().all(|pw| pw.len() == 8 && check(pw, true).is_ok()));
        let six = random(false);
        assert!(six.len() == 6 && six.bytes().all(|b| b.is_ascii_digit()) && check(&six, false).is_ok());
    }
}
