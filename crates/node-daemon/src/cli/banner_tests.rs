use super::*;
use std::time::Duration;

#[test]
fn frames_are_uniform_height_stack_allocated_and_fast() {
    assert_eq!(FRAMES.len(), 11);
    for (idx, frame) in FRAMES.iter().enumerate() {
        let lines: Vec<&str> = frame.lines().collect();
        assert_eq!(
            lines.len(),
            FRAME_HEIGHT,
            "frame {idx} expected {FRAME_HEIGHT} lines, got {}",
            lines.len()
        );
    }
    let total_ms = DEFAULT_FRAME_DELAY.as_millis() * (FRAMES.len() as u128 - 1);
    assert!(
        (500..=900).contains(&total_ms),
        "expected ~750ms intro duration, got {total_ms}ms"
    );
}

#[test]
fn should_animate_honors_tty_no_color_dumb_term_and_zero_delay() {
    assert!(should_animate(
        true,
        false,
        false,
        Duration::from_millis(65)
    ));
    assert!(!should_animate(
        false,
        false,
        false,
        Duration::from_millis(65)
    ));
    assert!(!should_animate(
        true,
        true,
        false,
        Duration::from_millis(65)
    ));
    assert!(!should_animate(
        true,
        false,
        true,
        Duration::from_millis(65)
    ));
    assert!(!should_animate(true, false, false, Duration::ZERO));
}

#[test]
fn static_banner_omits_cursor_hide_and_rewrite_escapes() {
    let mut out = Vec::new();
    let opts = BannerOptions {
        animate: false,
        frame_delay: Duration::ZERO,
    };
    render_intro(&mut out, opts).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(!text.contains("\x1b[?25l"));
    assert!(!text.contains("\x1b[8A"));
    assert!(text.contains("HARMONY SOVEREIGN"));
    assert!(text.contains("HOME / OFFICE MESH"));
}

#[test]
fn animated_banner_hides_and_restores_cursor_and_rewrites_frames() {
    let mut out = Vec::new();
    let opts = BannerOptions {
        animate: true,
        frame_delay: Duration::from_nanos(1),
    };
    render_intro(&mut out, opts).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.starts_with("\x1b[?25l"));
    assert!(text.ends_with("\x1b[?25h"));
    assert!(text.contains("\x1b[8A"));
    assert!(text.contains("HARMONY SOVEREIGN"));
    assert!(text.contains("0..14"));
    assert!(text.contains("14..28"));
}
