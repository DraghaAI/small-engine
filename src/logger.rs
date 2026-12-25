//! Logging configuration for DraghaEngine.
//!
//! Port of `dragha_engine/logger.py`. Implements `[LEVEL MM-DD HH:MM:SS file:line] message`
//! formatting, multi-line alignment, optional ANSI color, and `init_logger`.

use std::fmt::Write as _;
use std::io::Write as _;

/// Log line template matching Python `FORMAT`.
pub const FORMAT: &str = "[{level} {time} {file}:{line}] {message}";
/// Wall-clock timestamp format matching Python `DATE_FORMAT`.
pub const DATE_FORMAT: &str = "%m-%d %H:%M:%S";

/// Log levels matching Python `logging`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Detailed debug diagnostics (`10`).
    Debug = 10,
    /// Standard informational messages (`20`).
    Info = 20,
    /// Non-fatal warnings (`30`).
    Warning = 30,
    /// Recoverable errors (`40`).
    Error = 40,
    /// Fatal / critical errors (`50`).
    Critical = 50,
}

impl Level {
    /// Uppercase level label (`"DEBUG"`, `"INFO"`, `"WARNING"`, `"ERROR"`, `"CRITICAL"`).
    pub const fn name(self) -> &'static str {
        match self {
            Level::Debug => "DEBUG",
            Level::Info => "INFO",
            Level::Warning => "WARNING",
            Level::Error => "ERROR",
            Level::Critical => "CRITICAL",
        }
    }

    const fn color(self) -> &'static str {
        match self {
            Level::Debug => "\x1b[36m",      // cyan
            Level::Info => "\x1b[32m",       // green
            Level::Warning => "\x1b[33m",    // yellow
            Level::Error => "\x1b[31m",      // red
            Level::Critical => "\x1b[1;31m", // bold red
        }
    }
}

const COLOR_RESET: &str = "\x1b[0m";

/// `NewLineFormatter`: align multi-line messages under the prefix using a single buffer.
pub fn format_record(
    level: Level,
    time: &str,
    file: &str,
    line: u32,
    message: &str,
    use_color: bool,
) -> String {
    let level_name = level.name();
    // Estimate prefix length: `[` + level + ` ` + time + ` ` + file + `:` + line(~5) + `] `
    let prefix_est = level_name.len() + time.len() + file.len() + 12;
    let color_len = if use_color {
        level.color().len() + COLOR_RESET.len()
    } else {
        0
    };
    let mut out = String::with_capacity(color_len + prefix_est + message.len() + 16);
    if use_color {
        out.push_str(level.color());
    }

    if let Some(first_nl) = message.find('\n') {
        let mut lines = message.split('\n');
        if let Some(first) = lines.next() {
            let _ = write!(out, "[{level_name} {time} {file}:{line}] {first}");
        }
        let _ = first_nl;
        for part in lines {
            let _ = write!(out, "\n[{level_name} {time} {file}:{line}] {part}");
        }
    } else {
        let _ = write!(out, "[{level_name} {time} {file}:{line}] {message}");
    }

    if use_color {
        out.push_str(COLOR_RESET);
    }
    out
}

fn current_time_string(high_precision: bool) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() as i64;
    let micros = now.subsec_micros();
    let (_year, month, day, hour, min, sec) = epoch_to_civil(secs);
    let mut out = String::with_capacity(if high_precision { 21 } else { 14 });
    if high_precision {
        let _ = write!(
            out,
            "{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}.{micros:06}"
        );
    } else {
        let _ = write!(out, "{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}");
    }
    out
}

/// Days-from-epoch to civil date (Howard Hinnant's algorithm), UTC.
fn epoch_to_civil(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let hour = (rem / 3600) as u32;
    let min = ((rem % 3600) / 60) as u32;
    let sec = (rem % 60) as u32;
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d, hour, min, sec)
}

/// A named logger writing formatted lines to standard output.
#[derive(Clone, Debug)]
pub struct Logger {
    /// Logger name (e.g. module path).
    pub name: String,
    /// Minimum severity threshold emitted by this logger.
    pub level: Level,
    /// Include microsecond precision in timestamps.
    pub high_precision: bool,
    /// Wrap log records in ANSI color codes.
    pub use_color: bool,
}

impl Logger {
    /// Emit a log record at `level` if `level >= self.level`.
    pub fn log(&self, level: Level, file: &str, line: u32, message: &str) {
        if level < self.level {
            return;
        }
        let time = current_time_string(self.high_precision);
        let rendered = format_record(level, &time, file, line, message, self.use_color);
        let stdout = std::io::stdout();
        let mut lock = stdout.lock();
        let _ = writeln!(lock, "{rendered}");
        let _ = lock.flush();
    }

    /// Emit a `DEBUG` log record.
    pub fn debug(&self, file: &str, line: u32, msg: &str) {
        self.log(Level::Debug, file, line, msg);
    }

    /// Emit an `INFO` log record.
    pub fn info(&self, file: &str, line: u32, msg: &str) {
        self.log(Level::Info, file, line, msg);
    }

    /// Emit a `WARNING` log record.
    pub fn warning(&self, file: &str, line: u32, msg: &str) {
        self.log(Level::Warning, file, line, msg);
    }

    /// Emit an `ERROR` log record.
    pub fn error(&self, file: &str, line: u32, msg: &str) {
        self.log(Level::Error, file, line, msg);
    }
}

/// `init_logger(name)`: construct a named [`Logger`] writing to stdout.
pub fn init_logger(name: &str) -> Logger {
    Logger {
        name: name.to_string(),
        level: Level::Debug,
        high_precision: false,
        use_color: false,
    }
}

/// `_print_error_line`: write a timestamped `[ERROR ...]` line to stderr.
pub fn print_error_line(message: &str) {
    let now = current_time_string(true);
    let stderr = std::io::stderr();
    let mut lock = stderr.lock();
    let _ = writeln!(lock, "[ERROR {now}] {message}");
    let _ = lock.flush();
}

/// `print_crash_header`: emit the process PID crash header to stderr.
pub fn print_crash_header() {
    let pid = std::process::id();
    print_error_line(&format!(
        "Uncaught exception in process MainProcess thread main (pid {pid}):"
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiline_alignment() {
        let out = format_record(Level::Info, "01-01 00:00:00", "f.rs", 3, "a\nb", false);
        assert_eq!(
            out,
            "[INFO 01-01 00:00:00 f.rs:3] a\n[INFO 01-01 00:00:00 f.rs:3] b"
        );
    }

    #[test]
    fn color_wraps() {
        let out = format_record(Level::Error, "t", "f", 1, "x", true);
        assert!(out.starts_with("\x1b[31m"));
        assert!(out.ends_with("\x1b[0m"));
    }
}
