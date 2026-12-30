//! QR codes.

use gpui_kit::prelude::*;
use gpui_kit::*;
use qrcode::{Color, EcLevel, QrCode};

/// A dot's side, and how many of them stay white around the code.
const DOT: f32 = 4.;
const AROUND: f32 = 4.;

/// To be scanned: black on white whatever the theme, or phones wouldn't read it.
pub fn qr(text: &str) -> Option<impl IntoElement> {
    Some(div().flex_none().p(px(AROUND * DOT)).rounded_md().bg(white()).child(draw(text, EcLevel::M, DOT, black())?))
}

/// To be looked at only.
pub fn dots(text: &str, dot: f32, color: Hsla) -> Option<impl IntoElement> {
    draw(text, EcLevel::L, dot, color)
}

fn draw(text: &str, level: EcLevel, dot: f32, color: Hsla) -> Option<impl IntoElement> {
    let code = QrCode::with_error_correction_level(text, level).ok()?;
    let (n, dots) = (code.width(), code.into_colors());
    let paint = move |at: Bounds<Pixels>, _: (), window: &mut Window, _: &mut App| {
        for (y, row) in dots.chunks(n).enumerate() {
            // Each run of dark dots in one piece, or there are lines between them on some screens.
            let mut x = 0;
            for run in row.chunk_by(|a, b| a == b) {
                if run[0] == Color::Dark {
                    let from = at.origin + point(px(x as f32 * dot), px(y as f32 * dot));
                    window.paint_quad(fill(Bounds::new(from, size(px(run.len() as f32 * dot), px(dot))), color));
                }
                x += run.len();
            }
        }
    };
    Some(div().flex_none().size(px(n as f32 * dot)).child(canvas(|_, _, _| (), paint).size_full()))
}
