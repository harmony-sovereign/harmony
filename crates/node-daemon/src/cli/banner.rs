//! Lightweight ANSI intro animation and static fallback banner for `harmony`.
//!
//! Uses only stack-allocated `&'static str` frames, `std::io::Write`, and minimal
//! ANSI cursor escapes so startup finishes in ~750ms with zero external TUI crates
//! and zero per-frame heap allocations.

use std::io::{IsTerminal, Write};
use std::time::Duration;

/// Number of lines in each animation frame.
pub const FRAME_HEIGHT: usize = 8;

/// Default per-frame delay (~750ms across 10 transitions).
pub const DEFAULT_FRAME_DELAY: Duration = Duration::from_millis(75);

/// Stack-allocated 8-line frames depicting the local network perimeter and tensor-slice pulse.
pub const FRAMES: [&str; 11] = [
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] .. .           [GATEWAY]           . .. [NODE-1] |\n",
        "|     [  ..  ]                :                [  ..  ]      |\n",
        "|                                                            |\n",
        "|     Peer-to-Peer Tensor Pipeline · Initializing Mesh       |\n",
        "|                                                            |\n",
        "|                                                            |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] --->           [GATEWAY]                [NODE-1] |\n",
        "|     [0..14]                 :                [14..28]      |\n",
        "|                                                            |\n",
        "|     Peer-to-Peer Tensor Pipeline · Probing QUIC mTLS       |\n",
        "|                                                            |\n",
        "|                                                            |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] ────>          [GATEWAY]                [NODE-1] |\n",
        "|     [0..14] ◈               :                [14..28]      |\n",
        "|                                                            |\n",
        "|     Peer-to-Peer Tensor Pipeline · Probing QUIC mTLS       |\n",
        "|                                                            |\n",
        "|                                                            |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] ━━━━━━▶        [GATEWAY]                [NODE-1] |\n",
        "|     [0..14]   ◈             :                [14..28]      |\n",
        "|                                                            |\n",
        "|     Peer-to-Peer Tensor Pipeline · TurboQuant KV Ready     |\n",
        "|                                                            |\n",
        "|                                                            |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] ━━━━━━━━▶      [GATEWAY] ──▶            [NODE-1] |\n",
        "|     [0..14]     ◈           :     ◈          [14..28]      |\n",
        "|                                                            |\n",
        "|     Peer-to-Peer Tensor Pipeline · TurboQuant KV Ready     |\n",
        "|                                                            |\n",
        "|                                                            |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] ━━━━━━━━━━▶    [GATEWAY] ━━━━▶          [NODE-1] |\n",
        "|     [0..14]                 ◈       ◈        [14..28]      |\n",
        "|                                                            |\n",
        "|     Peer-to-Peer Tensor Pipeline · Speculative Draft Sync  |\n",
        "|                                                            |\n",
        "|                                                            |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] ━━━━━━━━━━▶    [GATEWAY] ━━━━━━▶        [NODE-1] |\n",
        "|     [0..14]           ◈     :         ◈      [14..28]      |\n",
        "|                                                            |\n",
        "|     Peer-to-Peer Tensor Pipeline · Speculative Draft Sync  |\n",
        "|                                                            |\n",
        "|                                                            |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] ━━━━━━━━━━▶    [GATEWAY] ━━━━━━━━▶      [NODE-1] |\n",
        "|     [0..14] ◈─────────◈─────:─────────◈──────[14..28]      |\n",
        "|                                                            |\n",
        "|     Peer-to-Peer Tensor Pipeline · Mesh Synchronized       |\n",
        "|                                                            |\n",
        "|                                                            |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] ━━━━━━━━━━▶    [GATEWAY] ━━━━━━━━━━▶    [NODE-1] |\n",
        "|     [0..14] ◈               :               ◈[14..28]      |\n",
        "|                    ╔═══════════════════╗                   |\n",
        "|                    ║ HARMONY SOVEREIGN ║                   |\n",
        "|                    ╚═══════════════════╝                   |\n",
        "|     Zero-Config Decentralized Inference & Knowledge        |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] ━━━━━━━━━━▶    [GATEWAY] ━━━━━━━━━━▶    [NODE-1] |\n",
        "|     [0..14] ◈         [0..14]◈[14..28]      ◈[14..28]      |\n",
        "|                    ╔═══════════════════╗                   |\n",
        "|                    ║ HARMONY SOVEREIGN ║                   |\n",
        "|                    ╚═══════════════════╝                   |\n",
        "|     Zero-Config Decentralized Inference & Knowledge        |\n",
        "+------------------------------------------------------------+\n",
    ),
    concat!(
        "+----------------- [ HOME / OFFICE MESH ] -----------------+\n",
        "|  [NODE-0] ━━━━━━━━━━▶    [GATEWAY] ━━━━━━━━━━▶    [NODE-1] |\n",
        "|     [0..14]           [0..14] ◈ [14..28]     [14..28]      |\n",
        "|                    ╔═══════════════════╗                   |\n",
        "|                    ║ HARMONY SOVEREIGN ║                   |\n",
        "|                    ╚═══════════════════╝                   |\n",
        "|     Zero-Config Decentralized Inference & Federated RAG    |\n",
        "+------------------------------------------------------------+\n",
    ),
];

/// Options governing intro banner animation vs. static fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BannerOptions {
    pub animate: bool,
    pub frame_delay: Duration,
}

impl BannerOptions {
    /// Detect terminal capabilities, `NO_COLOR`, `TERM=dumb`, and Windows VT processing.
    pub fn detect() -> Self {
        let is_tty = std::io::stdout().is_terminal();
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        let dumb_term = std::env::var("TERM")
            .ok()
            .is_some_and(|t| t.eq_ignore_ascii_case("dumb"));
        let vt_ok = if is_tty && !no_color && !dumb_term {
            enable_windows_vt()
        } else {
            false
        };
        let frame_delay = DEFAULT_FRAME_DELAY;
        Self {
            animate: vt_ok && should_animate(is_tty, no_color, dumb_term, frame_delay),
            frame_delay,
        }
    }
}

/// Pure predicate deciding whether multi-frame ANSI animation should run.
pub fn should_animate(
    is_tty: bool,
    no_color: bool,
    dumb_term: bool,
    frame_delay: Duration,
) -> bool {
    is_tty && !no_color && !dumb_term && !frame_delay.is_zero()
}

/// Enable Windows console virtual terminal processing safely, returning `false`
/// if stdout does not support ANSI escapes (triggering static fallback).
#[cfg(windows)]
pub fn enable_windows_vt() -> bool {
    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn GetConsoleMode(h_console_handle: isize, lp_mode: *mut u32) -> i32;
        fn SetConsoleMode(h_console_handle: isize, dw_mode: u32) -> i32;
    }

    // SAFETY: Standard Win32 console handle query and mode bitmask update on stdout.
    unsafe {
        let handle = GetStdHandle(STD_OUTPUT_HANDLE);
        if handle == 0 || handle == -1 {
            return false;
        }
        let mut mode: u32 = 0;
        if GetConsoleMode(handle, &mut mode) == 0 {
            return false;
        }
        if (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 {
            return true;
        }
        SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
    }
}

/// Non-Windows consoles support ANSI escapes directly when attached to a non-dumb TTY.
#[cfg(not(windows))]
pub fn enable_windows_vt() -> bool {
    true
}

struct CursorGuard<'a, W: Write> {
    writer: &'a mut W,
    active: bool,
}

impl<W: Write> Drop for CursorGuard<'_, W> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.writer.write_all(b"\x1b[?25h");
            let _ = self.writer.flush();
        }
    }
}

fn write_frame_in_place<W: Write>(writer: &mut W, frame: &str) -> std::io::Result<()> {
    for line in frame.lines() {
        writer.write_all(b"\x1b[2K")?;
        writer.write_all(line.as_bytes())?;
        writer.write_all(b"\n")?;
    }
    Ok(())
}

/// Render the intro banner to `writer` (either multi-frame ANSI animation or clean static frame).
pub fn render_intro<W: Write>(writer: &mut W, opts: BannerOptions) -> std::io::Result<()> {
    if !opts.animate || opts.frame_delay.is_zero() {
        if let Some(final_frame) = FRAMES.last() {
            writer.write_all(final_frame.as_bytes())?;
            writer.flush()?;
        }
        return Ok(());
    }

    writer.write_all(b"\x1b[?25l")?;
    let mut guard = CursorGuard {
        writer,
        active: true,
    };

    for (idx, frame) in FRAMES.iter().enumerate() {
        if idx > 0 {
            guard.writer.write_all(b"\x1b[8A")?;
        }
        write_frame_in_place(guard.writer, frame)?;
        guard.writer.flush()?;
        if idx + 1 < FRAMES.len() {
            std::thread::sleep(opts.frame_delay);
        }
    }

    guard.writer.write_all(b"\x1b[?25h")?;
    guard.writer.flush()?;
    guard.active = false;
    Ok(())
}

#[cfg(test)]
#[path = "banner_tests.rs"]
mod tests;
