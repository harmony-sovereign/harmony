//! Centered, hardware-aware 14-frame ANSI startup animation and static fallback
//! for `harmony` (`~1.4s` playback across 14 frames at `100ms` per frame).
//!
//! Uses only stack-allocated `&'static str` frames, `std::io::Write`, RAII cursor
//! restoration (`\x1b[?25h`), and OS terminal-width detection with `80`-column fallback.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Fixed inner canvas width (1 left border + 65 interior columns + 1 right border).
pub const CANVAS_WIDTH: usize = 67;
/// Number of lines per animation frame.
pub const HARMONY_FRAME_HEIGHT: usize = 10;
/// Total frames in the unison convergence animation.
pub const HARMONY_FRAME_COUNT: usize = 14;
/// Default per-frame delay (~1.3s across 13 transitions / ~1.4s total).
pub const DEFAULT_HARMONY_FRAME_DELAY: Duration = Duration::from_millis(100);
/// Default terminal width when OS/TTY column probing is unavailable.
pub const DEFAULT_TERMINAL_COLS: usize = 80;

/// 14-frame animation showing peripheral nodes (`[LAPTOP]`, `[DESKTOP]`, `[MINI-PC]`,
/// `[GPU-NODE]`) pulsing and converging layer slices (`[0..14]`, `[14..28]`) over
/// QUIC mTLS links (`━━◈━━`) into a unified `HARMONY SOVEREIGN` core.
pub const HARMONY_FRAMES: [&str; HARMONY_FRAME_COUNT] = [
    // F00: Peripheral nodes online, scanning mesh
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ·                                         · [DESKTOP] │\n",
        "│  [0..14]                                             [14..28]   │\n",
        "│                                                                 │\n",
        "│                              [ · ]                              │\n",
        "│                                                                 │\n",
        "│  [0..14]                                             [14..28]   │\n",
        "│ [MINI-PC] ·                                         · [GPU-NODE]│\n",
        "│       Scanning Local Hardware & Sovereign Mesh Peers...         │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F01: Initial pulse wave leaves each node
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━>                  ·                  <━━ [DESKTOP] │\n",
        "│  [0..14] ━━>                   ·                   <━━ [14..28] │\n",
        "│                                                                 │\n",
        "│                              [ + ]                              │\n",
        "│                                                                 │\n",
        "│  [0..14] ━━>                   ·                   <━━ [14..28] │\n",
        "│ [MINI-PC] ━━>                  ·                  <━━ [GPU-NODE]│\n",
        "│       4 Heterogeneous Nodes · Probing QUIC mTLS 1.3 Mesh        │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F02: QUIC mTLS link markers (`━━◈━━`) ignite
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━◈━━>               ·               <━━◈━━ [DESKTOP] │\n",
        "│    [0..14] ━━◈━━               ·               ━━◈━━ [14..28]   │\n",
        "│                                                                 │\n",
        "│                             [ <+> ]                             │\n",
        "│                                                                 │\n",
        "│    [0..14] ━━◈━━               ·               ━━◈━━ [14..28]   │\n",
        "│ [MINI-PC] ━━◈━━>               ·               <━━◈━━ [GPU-NODE]│\n",
        "│       4 Heterogeneous Nodes · Negotiating QUIC mTLS 1.3         │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F03: Pulses advance inward, chamber forms
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━◈━━━>            ·            <━━━◈━━━━ [DESKTOP] │\n",
        "│      [0..14] ━━◈━━             ·             ━━◈━━ [14..28]     │\n",
        "│                         ┌─────────────┐                         │\n",
        "│                         │    < + >    │                         │\n",
        "│                         └─────────────┘                         │\n",
        "│      [0..14] ━━◈━━             ·             ━━◈━━ [14..28]     │\n",
        "│ [MINI-PC] ━━━━◈━━━>            ·            <━━━◈━━━━ [GPU-NODE]│\n",
        "│       Negotiating Pinned Peer Identities & Layer Plan...        │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F04: Constant-time shared key verification
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━◈━━━━>         ·         <━━━━◈━━━━━━ [DESKTOP] │\n",
        "│         [0..14] ━━◈━━          ·          ━━◈━━ [14..28]        │\n",
        "│                      ┌───────────────────┐                      │\n",
        "│                      │   VERIFYING KEY   │                      │\n",
        "│                      └───────────────────┘                      │\n",
        "│         [0..14] ━━◈━━          ·          ━━◈━━ [14..28]        │\n",
        "│ [MINI-PC] ━━━━━━◈━━━━>         ·         <━━━━◈━━━━━━ [GPU-NODE]│\n",
        "│      Verifying 256-Bit Shared Cluster Key (Constant-Time)       │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F05: Converging toward center nexus
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━━━◈━━━━━>      ·      <━━━━━◈━━━━━━━━ [DESKTOP] │\n",
        "│            [0..14] ━━◈━━       ·       ━━◈━━ [14..28]           │\n",
        "│                      ┌───────────────────┐                      │\n",
        "│                      │  ALIGNING SLICES  │                      │\n",
        "│                      └───────────────────┘                      │\n",
        "│            [0..14] ━━◈━━       ·       ━━◈━━ [14..28]           │\n",
        "│ [MINI-PC] ━━━━━━━━◈━━━━━>      ·      <━━━━━◈━━━━━━━━ [GPU-NODE]│\n",
        "│       Aligning Tensor Slices & TurboQuant KV Cache Pools        │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F06: Unison arrival at center axis
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━━━━━◈━━━━━━━>  *  <━━━━━━━◈━━━━━━━━━━ [DESKTOP] │\n",
        "│               [0..14] ━━◈━━    │    ━━◈━━ [14..28]              │\n",
        "│                     ┌──────────┴──────────┐                     │\n",
        "│                     │   SLICING  LAYERS   │                     │\n",
        "│                     └──────────┬──────────┘                     │\n",
        "│               [0..14] ━━◈━━    │    ━━◈━━ [14..28]              │\n",
        "│ [MINI-PC] ━━━━━━━━━━◈━━━━━━━>  *  <━━━━━━━◈━━━━━━━━━━ [GPU-NODE]│\n",
        "│       Aligning Tensor Slices & TurboQuant KV Cache Pools        │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F07: Four-way junction locks into sovereign core
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━━━━━◈━━━━━━━━━━┬━━━━━━━━━━◈━━━━━━━━━━ [DESKTOP] │\n",
        "│                 [0..14] ━━◈━━  │  ━━◈━━ [14..28]                │\n",
        "│                     ╔══════════╩══════════╗                     │\n",
        "│                     ║   SYNCING  UNISON   ║                     │\n",
        "│                     ╚══════════╦══════════╝                     │\n",
        "│                 [0..14] ━━◈━━  │  ━━◈━━ [14..28]                │\n",
        "│ [MINI-PC] ━━━━━━━━━━◈━━━━━━━━━━┴━━━━━━━━━━◈━━━━━━━━━━ [GPU-NODE]│\n",
        "│        Nodes Converging in Unison · Forming Mesh Core...        │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F08: Double-line power surge into HARMONY SOVEREIGN
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━◈━━━━━━━━━━━━━━╦━━━━━━━━━━━━━━◈━━━━━━ [DESKTOP] │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│                     ╔══════════╩══════════╗                     │\n",
        "│               ═════>║  HARMONY SOVEREIGN  ║<═════               │\n",
        "│                     ╚══════════╦══════════╝                     │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│ [MINI-PC] ━━━━━━◈━━━━━━━━━━━━━━╩━━━━━━━━━━━━━━◈━━━━━━ [GPU-NODE]│\n",
        "│        Nodes Converging in Unison · Forming Mesh Core...        │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F09: Core resonance flash
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━◈━━━━━━━━━━━━━━╦━━━━━━━━━━━━━━◈━━━━━━ [DESKTOP] │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│                     ╔══════════╩══════════╗                     │\n",
        "│            *═══════>║  HARMONY SOVEREIGN  ║<═══════*            │\n",
        "│                     ╚══════════╦══════════╝                     │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│ [MINI-PC] ━━━━━━◈━━━━━━━━━━━━━━╩━━━━━━━━━━━━━━◈━━━━━━ [GPU-NODE]│\n",
        "│         Nodes Converging in Unison · Core Lock Engaged!         │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F10: Slices dock into HARMONY SOVEREIGN
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━◈━━━━━━━━━━━━━━╦━━━━━━━━━━━━━━◈━━━━━━ [DESKTOP] │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│                     ╔══════════╩══════════╗                     │\n",
        "│            [0..14]  ║  HARMONY SOVEREIGN  ║  [14..28]           │\n",
        "│                     ╚══════════╦══════════╝                     │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│ [MINI-PC] ━━━━━━◈━━━━━━━━━━━━━━╩━━━━━━━━━━━━━━◈━━━━━━ [GPU-NODE]│\n",
        "│      DISCO Speculative Pipeline & Hybrid RAG Synchronized       │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F11: Settling pulse wave
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━◈━━━━━━━━━━━━━━╦━━━━━━━━━━━━━━◈━━━━━━ [DESKTOP] │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│                     ╔══════════╩══════════╗                     │\n",
        "│                 ═══>║  HARMONY SOVEREIGN  ║<═══                 │\n",
        "│                     ╚══════════╦══════════╝                     │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│ [MINI-PC] ━━━━━━◈━━━━━━━━━━━━━━╩━━━━━━━━━━━━━━◈━━━━━━ [GPU-NODE]│\n",
        "│      DISCO Speculative Pipeline & Hybrid RAG Synchronized       │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F12: Final lock-in settling
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━◈━━━━━━━━━━━━━━╦━━━━━━━━━━━━━━◈━━━━━━ [DESKTOP] │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│                     ╔══════════╩══════════╗                     │\n",
        "│                   ═>║  HARMONY SOVEREIGN  ║<═                   │\n",
        "│                     ╚══════════╦══════════╝                     │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│ [MINI-PC] ━━━━━━◈━━━━━━━━━━━━━━╩━━━━━━━━━━━━━━◈━━━━━━ [GPU-NODE]│\n",
        "│      Nodes Unified · QUIC mTLS Mesh · Federated Local RAG       │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
    // F13: Final locked unison frame & static fallback
    concat!(
        "┌──────────────────────[ HARMONY SOVEREIGN ]──────────────────────┐\n",
        "│  [LAPTOP] ━━━━━━◈━━━━━━━━━━━━━━╦━━━━━━━━━━━━━━◈━━━━━━ [DESKTOP] │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│                     ╔══════════╩══════════╗                     │\n",
        "│                     ║  HARMONY SOVEREIGN  ║                     │\n",
        "│                     ╚══════════╦══════════╝                     │\n",
        "│    [0..14] ━━◈━━               ║               ━━◈━━ [14..28]   │\n",
        "│ [MINI-PC] ━━━━━━◈━━━━━━━━━━━━━━╩━━━━━━━━━━━━━━◈━━━━━━ [GPU-NODE]│\n",
        "│      Nodes Unified · QUIC mTLS Mesh · Federated Local RAG       │\n",
        "└─────────────────────────────────────────────────────────────────┘\n",
    ),
];

/// Configuration options for the centered Harmony startup animation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HarmonyAnimOptions {
    pub animate: bool,
    pub frame_delay: Duration,
    pub terminal_cols: usize,
}

impl HarmonyAnimOptions {
    /// Detect TTY capabilities, `--no-anim`, `NO_COLOR`, `TERM=dumb`, Windows VT
    /// support, and live terminal width (falling back to 80 columns).
    pub fn detect(no_anim: bool) -> Self {
        let is_tty = std::io::stdout().is_terminal();
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        let dumb_term = std::env::var("TERM")
            .ok()
            .is_some_and(|t| t.eq_ignore_ascii_case("dumb"));
        let vt_ok = if !no_anim && is_tty && !no_color && !dumb_term {
            enable_windows_vt()
        } else {
            false
        };
        let frame_delay = DEFAULT_HARMONY_FRAME_DELAY;
        Self {
            animate: vt_ok
                && should_animate_harmony(no_anim, is_tty, no_color, dumb_term, frame_delay),
            frame_delay,
            terminal_cols: detect_terminal_columns(),
        }
    }
}

/// Pure predicate deciding whether the multi-frame ANSI animation should play.
pub fn should_animate_harmony(
    no_anim: bool,
    is_tty: bool,
    no_color: bool,
    dumb_term: bool,
    frame_delay: Duration,
) -> bool {
    !no_anim && is_tty && !no_color && !dumb_term && !frame_delay.is_zero()
}

/// Detect the active terminal width in columns, honoring `COLUMNS` when valid,
/// querying OS console/ioctl dimensions, and defaulting to `80`.
pub fn detect_terminal_columns() -> usize {
    if let Some(cols) = std::env::var("COLUMNS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&c| c > 0)
    {
        return cols;
    }
    os_terminal_columns().unwrap_or(DEFAULT_TERMINAL_COLS)
}

#[cfg(windows)]
fn os_terminal_columns() -> Option<usize> {
    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;

    #[repr(C)]
    #[derive(Default)]
    struct Coord {
        x: i16,
        y: i16,
    }

    #[repr(C)]
    #[derive(Default)]
    struct SmallRect {
        left: i16,
        top: i16,
        right: i16,
        bottom: i16,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ConsoleScreenBufferInfo {
        size: Coord,
        cursor_position: Coord,
        attributes: u16,
        window: SmallRect,
        maximum_window_size: Coord,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn GetConsoleScreenBufferInfo(
            h_console_output: isize,
            lp_console_screen_buffer_info: *mut ConsoleScreenBufferInfo,
        ) -> i32;
    }

    // SAFETY: Standard Win32 console handle + buffer info query for stdout.
    unsafe {
        let handle = GetStdHandle(STD_OUTPUT_HANDLE);
        if handle == 0 || handle == -1 {
            return None;
        }
        let mut info = ConsoleScreenBufferInfo::default();
        if GetConsoleScreenBufferInfo(handle, &mut info) == 0 {
            return None;
        }
        let cols = (info.window.right - info.window.left + 1).max(0) as usize;
        (cols > 0).then_some(cols)
    }
}

#[cfg(unix)]
fn os_terminal_columns() -> Option<usize> {
    // SAFETY: `ioctl(STDOUT_FILENO, TIOCGWINSZ, &mut ws)` populates `winsize` on TTYs.
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) == 0 && ws.ws_col > 0 {
            Some(usize::from(ws.ws_col))
        } else {
            None
        }
    }
}

#[cfg(not(any(windows, unix)))]
fn os_terminal_columns() -> Option<usize> {
    None
}

/// Enable Windows console virtual terminal processing safely, returning `false`
/// if stdout does not support ANSI escapes.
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

/// Compute terminal display column width of `line`, stripping any ANSI CSI escapes.
pub fn display_columns(line: &str) -> usize {
    let mut cols = 0usize;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            let _ = chars.next();
            for c in chars.by_ref() {
                if ('\x40'..='\x7e').contains(&c) {
                    break;
                }
            }
            continue;
        }
        if ch == '\r' || ch == '\n' || ch.is_control() {
            continue;
        }
        cols += 1;
    }
    cols
}

/// Left-pad `line` with spaces so it sits horizontally centered inside `terminal_cols`.
pub fn center_frame_line(line: &str, terminal_cols: usize) -> String {
    let line_cols = display_columns(line);
    let left_pad = terminal_cols.saturating_sub(line_cols) / 2;
    if left_pad == 0 {
        line.to_string()
    } else {
        format!("{}{}", " ".repeat(left_pad), line)
    }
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

fn write_centered_static_frame<W: Write>(
    writer: &mut W,
    frame: &str,
    terminal_cols: usize,
) -> std::io::Result<()> {
    for line in frame.lines() {
        let centered = center_frame_line(line, terminal_cols);
        writer.write_all(centered.as_bytes())?;
        writer.write_all(b"\n")?;
    }
    Ok(())
}

fn write_centered_frame_in_place<W: Write>(
    writer: &mut W,
    frame: &str,
    terminal_cols: usize,
) -> std::io::Result<()> {
    for line in frame.lines() {
        let centered = center_frame_line(line, terminal_cols);
        writer.write_all(b"\x1b[2K")?;
        writer.write_all(centered.as_bytes())?;
        writer.write_all(b"\n")?;
    }
    Ok(())
}

/// Render the centered 14-frame Harmony startup animation (or single-frame static fallback).
///
/// Pass an optional `cancelled` flag (e.g., flipped by Ctrl-C); if set mid-playback,
/// the RAII guard still restores the terminal cursor before returning.
pub fn render_harmony_animation_with_cancel<W: Write>(
    writer: &mut W,
    opts: HarmonyAnimOptions,
    cancelled: Option<&AtomicBool>,
) -> std::io::Result<()> {
    if !opts.animate || opts.frame_delay.is_zero() {
        if let Some(final_frame) = HARMONY_FRAMES.last() {
            write_centered_static_frame(writer, final_frame, opts.terminal_cols)?;
            writer.flush()?;
        }
        return Ok(());
    }

    writer.write_all(b"\x1b[?25l")?;
    let mut guard = CursorGuard {
        writer,
        active: true,
    };

    for (idx, frame) in HARMONY_FRAMES.iter().enumerate() {
        if cancelled.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        if idx > 0 {
            guard.writer.write_all(b"\x1b[10A")?;
        }
        write_centered_frame_in_place(guard.writer, frame, opts.terminal_cols)?;
        guard.writer.flush()?;
        if idx + 1 < HARMONY_FRAMES.len() {
            std::thread::sleep(opts.frame_delay);
        }
    }

    guard.writer.write_all(b"\x1b[?25h")?;
    guard.writer.flush()?;
    guard.active = false;
    Ok(())
}

/// Render the centered 14-frame Harmony startup animation (or single-frame static fallback).
pub fn render_harmony_animation<W: Write>(
    writer: &mut W,
    opts: HarmonyAnimOptions,
) -> std::io::Result<()> {
    render_harmony_animation_with_cancel(writer, opts, None)
}
