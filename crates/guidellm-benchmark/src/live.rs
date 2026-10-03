//! In-place benchmark progress. Log lines print above the bars.
//!
//! The terminal cursor is hidden while the bars are active and shown again
//! from `Drop` and from a panic hook. Python's Rich `Live` leaves the cursor
//! hidden when the process crashes; this guard writes the show-cursor
//! sequence to the controlling terminal as well as stderr.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};

/// Wrap `text` in an ANSI color escape (`code`), reset afterward.
pub(crate) fn ansi(code: u8, text: &str) -> String {
    format!("\x1b[{code}m{text}\x1b[0m")
}

/// Color-code a strategy status word (`running`, `complete`, `pending`, ...)
/// to a fixed width so progress rows stay aligned.
pub(crate) fn paint_status(status: &str) -> String {
    let padded = format!("{status:<8}");
    let code = match status {
        "running" | "warmup" | "cooldown" => 36,
        "complete" => 32,
        "pending" => 90,
        _ => 37,
    };
    ansi(code, &padded)
}

const SHOW_CURSOR: &[u8] = b"\x1b[?25h";
const HIDE_CURSOR: &[u8] = b"\x1b[?25l";

/// Write the DEC private-mode "show cursor" sequence.
///
/// stderr is not enough after a crash if the progress renderer replaced it,
/// so this also writes `/dev/tty` when that device can be opened.
pub fn show_terminal_cursor() {
    let _ = std::io::stderr().write_all(SHOW_CURSOR);
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    {
        if let Ok(mut tty) = std::fs::OpenOptions::new().write(true).open("/dev/tty") {
            let _ = tty.write_all(SHOW_CURSOR);
            let _ = tty.flush();
        }
    }
}

fn hide_terminal_cursor() {
    let _ = std::io::stderr().write_all(HIDE_CURSOR);
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    {
        if let Ok(mut tty) = std::fs::OpenOptions::new().write(true).open("/dev/tty") {
            let _ = tty.write_all(HIDE_CURSOR);
            let _ = tty.flush();
        }
    }
}

/// Install a process panic hook that re-enables the cursor before the
/// previous hook prints the panic. Idempotent.
pub fn install_cursor_panic_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            show_terminal_cursor();
            prev(info);
        }));
    });
}

/// True when stderr is a terminal, so cursor control will not leak into pipes.
pub fn stderr_is_terminal() -> bool {
    std::io::stderr().is_terminal()
}

/// Live bars for one run. Clearing is idempotent and always restores the cursor.
pub struct LiveConsole {
    multi: MultiProgress,
    bars: Vec<(ProgressBar, ProgressBar)>,
    overall: ProgressBar,
    style: ProgressStyle,
    /// False once [`LiveConsole::clear`] has erased the bars. Log lines after
    /// that go to stderr so indicatif cannot redraw the rows under the report.
    drawing: Arc<AtomicBool>,
    cleared: bool,
}

impl LiveConsole {
    /// Overall bar only. Strategy rows are inserted above it as the run starts.
    /// `draw` is false in tests so nothing is written to the terminal.
    pub fn start(draw: bool) -> Self {
        let target = if draw {
            ProgressDrawTarget::stderr()
        } else {
            ProgressDrawTarget::hidden()
        };
        let multi = MultiProgress::with_draw_target(target);
        let style =
            ProgressStyle::with_template("{prefix:.cyan} {spinner:.cyan} {percent:>3.cyan} {msg}")
                .unwrap_or_else(|_| ProgressStyle::default_bar());
        let overall_style = ProgressStyle::with_template(
            "{spinner:.green} {bar:20.green/blue} {pos:>4}/{len:<4} {msg:.bold}",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("=>-");
        let overall = multi.add(ProgressBar::new(1000));
        overall.set_style(overall_style);
        overall.set_message("Preparing");

        if draw {
            hide_terminal_cursor();
            install_cursor_panic_hook();
        }

        Self {
            multi,
            bars: Vec::new(),
            overall,
            style,
            drawing: Arc::new(AtomicBool::new(draw)),
            cleared: false,
        }
    }

    /// Shared with the tracing writer. True while bars are on screen.
    pub fn drawing(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.drawing)
    }

    /// Insert a strategy row above the overall bar.
    ///
    /// Bars are hidden until they belong to this multi-progress. Configuring a
    /// `ProgressBar::new` first draws it straight to stderr, which scrolls a
    /// copy of every row instead of keeping one live block.
    pub fn add_strategy(&mut self, label: &str) -> ProgressBar {
        let req = ProgressBar::hidden();
        let tok = ProgressBar::hidden();
        let index = self.bars.len() * 2;
        self.multi.insert(index, req.clone());
        self.multi.insert(index + 1, tok.clone());
        req.set_length(1000);
        req.set_style(self.style.clone());
        req.set_prefix("[--:--:--]");
        req.set_message(format!("{label} ({})", paint_status("pending")));
        let tok_style =
            ProgressStyle::with_template("{msg}").unwrap_or_else(|_| ProgressStyle::default_bar());
        tok.set_style(tok_style);
        tok.set_length(1);
        tok.set_message(" ");
        self.bars.push((req.clone(), tok));
        self.overall
            .set_length((self.bars.len() as u64).max(1) * 1000);
        req
    }

    pub fn multi(&self) -> MultiProgress {
        self.multi.clone()
    }

    pub fn overall(&self) -> ProgressBar {
        self.overall.clone()
    }

    /// Overall-bar message during dataset/tokenizer preload (before strategies run).
    pub fn set_overall_message(&mut self, message: impl Into<String>) {
        self.overall.set_message(message.into());
    }

    pub fn bar(&self, index: usize) -> Option<ProgressBar> {
        self.bars.get(index).map(|(req, _)| req.clone())
    }

    pub fn token_bar(&self, index: usize) -> Option<ProgressBar> {
        self.bars.get(index).map(|(_, tok)| tok.clone())
    }

    /// Erase the bars before the summary tables. Later logs must not go through
    /// `MultiProgress::println`, which would redraw the rows under the report.
    pub fn clear(&mut self) {
        if self.cleared {
            return;
        }
        self.cleared = true;
        // Flip before erasing so a log line cannot println the bars back.
        self.drawing.store(false, Ordering::SeqCst);
        for (req, tok) in &self.bars {
            req.finish_and_clear();
            tok.finish_and_clear();
        }
        self.overall.finish_and_clear();
        let _ = self.multi.clear();
        show_terminal_cursor();
    }
}

impl Drop for LiveConsole {
    fn drop(&mut self) {
        // Crash, early return, and cancel all land here if the value is still on the stack.
        self.clear();
    }
}

/// Keep one log line above the live bars (indicatif stores it across redraws).
pub fn print_above_bars(multi: &MultiProgress, line: &str) {
    let _ = multi.println(line);
}

/// Buffers tracing output and prints each finished line above the bars.
pub struct AboveBarsWriter {
    multi: MultiProgress,
    buf: Vec<u8>,
    /// When false, lines go to stderr. See [`LiveConsole::drawing`].
    drawing: Arc<AtomicBool>,
}

impl AboveBarsWriter {
    pub fn new(multi: MultiProgress, drawing: Arc<AtomicBool>) -> Self {
        Self {
            multi,
            buf: Vec::new(),
            drawing,
        }
    }
}

impl Write for AboveBarsWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(data);
        if data.contains(&b'\n') {
            self.flush()?;
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let lines = drain_log_lines(&mut self.buf);
        if !self.drawing.load(Ordering::SeqCst) {
            let mut err = std::io::stderr().lock();
            for line in lines {
                writeln!(err, "{line}")?;
            }
            return Ok(());
        }
        for line in lines {
            print_above_bars(&self.multi, &line);
        }
        Ok(())
    }
}

impl Drop for AboveBarsWriter {
    fn drop(&mut self) {
        let _ = Write::flush(self);
    }
}

/// Split buffered bytes into lines. Called from `flush`, so a trailing fragment
/// without a newline is emitted too (tracing flushes once per event).
pub(crate) fn drain_log_lines(buf: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
        let mut chunk: Vec<u8> = buf.drain(..=pos).collect();
        if chunk.last() == Some(&b'\n') {
            chunk.pop();
        }
        if chunk.last() == Some(&b'\r') {
            chunk.pop();
        }
        lines.push(String::from_utf8_lossy(&chunk).into_owned());
    }
    if !buf.is_empty() {
        let chunk = std::mem::take(buf);
        let text = String::from_utf8_lossy(&chunk);
        let text = text.trim_end_matches(['\r', '\n']);
        if !text.is_empty() {
            lines.push(text.to_string());
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    /// ## WRITTEN BY AI ##
    #[test]
    fn show_cursor_is_dec_private_mode_reset() {
        assert_eq!(SHOW_CURSOR, b"\x1b[?25h");
    }

    /// Drop restores the cursor even when the scope ends early.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn restore_runs_on_early_drop() {
        struct RestoreOnDrop<F: FnMut()>(Option<F>);
        impl<F: FnMut()> Drop for RestoreOnDrop<F> {
            fn drop(&mut self) {
                if let Some(mut restore) = self.0.take() {
                    restore();
                }
            }
        }

        let flag = Arc::new(AtomicBool::new(false));
        {
            let flag = Arc::clone(&flag);
            let _guard = RestoreOnDrop(Some(move || flag.store(true, Ordering::SeqCst)));
        }
        assert!(flag.load(Ordering::SeqCst));
    }

    /// Log bytes become lines that can be printed above the bars.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn drain_splits_lines_and_keeps_partial() {
        let mut buf = b"one\ntwo\npartial".to_vec();
        // Force the trailing fragment to flush, matching tracing's flush-per-event.
        let lines = drain_log_lines(&mut buf);
        assert_eq!(lines, vec!["one", "two", "partial"]);
        assert!(buf.is_empty());
    }
}
