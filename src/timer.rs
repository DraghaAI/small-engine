//! Timing utilities. Port of `dragha_engine/timer.py`.
//!
//! `BaseTimer` aggregation (`times`, `latest_times`, `max_time`, `called`,
//! `add_time`, `clean`, `clear`, `clear_latest`) is fully ported. `CPUTimer`
//! records wall-clock sections. FIXME(gpu): the `CUDAGraphTimer`/`CUDATimer` variants
//! require CUDA event handles from `dragha_engine._C.graph_timer`; those GPU-only
//! pieces are not part of this CPU port.

use std::collections::HashMap;
use std::time::Instant;

/// Aggregated timing stats keyed by section name.
#[derive(Default, Debug)]
pub struct BaseTimer {
    /// Cumulative elapsed seconds per section name.
    pub times: HashMap<String, f64>,
    /// Most recent elapsed seconds per section name.
    pub latest_times: HashMap<String, f64>,
    /// Maximum single-call elapsed seconds per section name.
    pub max_time: HashMap<String, f64>,
    /// Invocation count per section name.
    pub called: HashMap<String, u64>,
}

impl BaseTimer {
    /// Construct an empty [`BaseTimer`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a sample `t` (seconds) under `name` with zero heap allocations on steady-state keys.
    pub fn add_time(&mut self, name: &str, t: f64) {
        if let Some(total) = self.times.get_mut(name) {
            *total += t;
        } else {
            self.times.insert(name.to_string(), t);
        }

        if let Some(count) = self.called.get_mut(name) {
            *count += 1;
        } else {
            self.called.insert(name.to_string(), 1);
        }

        if let Some(latest) = self.latest_times.get_mut(name) {
            *latest = t;
        } else {
            self.latest_times.insert(name.to_string(), t);
        }

        if let Some(max) = self.max_time.get_mut(name) {
            if t > *max {
                *max = t;
            }
        } else {
            self.max_time.insert(name.to_string(), t);
        }
    }

    /// Remove all recorded metrics for `name`.
    pub fn clean(&mut self, name: &str) {
        self.times.remove(name);
        self.latest_times.remove(name);
        self.max_time.remove(name);
        self.called.remove(name);
    }

    /// Reset all recorded metrics across all keys.
    pub fn clear(&mut self) {
        self.times.clear();
        self.called.clear();
        self.latest_times.clear();
        self.max_time.clear();
    }

    /// Clear only `latest_times` (preserving cumulative totals and call counts).
    pub fn clear_latest(&mut self) {
        self.latest_times.clear();
    }
}

/// CPU timer recording elapsed wall-clock seconds.
#[derive(Debug)]
pub struct CPUTimer {
    /// Underlying timing accumulator.
    pub base: BaseTimer,
}

impl CPUTimer {
    /// Construct a new [`CPUTimer`].
    pub fn new() -> Self {
        CPUTimer {
            base: BaseTimer::new(),
        }
    }

    /// Record a timed section. `enable=false` skips timing (mirrors `record(enable=...)`).
    pub fn record<F, R>(&mut self, name: &str, enable: bool, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        if !enable {
            return f();
        }
        let t0 = Instant::now();
        let out = f();
        let elapsed = t0.elapsed().as_secs_f64();
        self.base.add_time(name, elapsed);
        out
    }
}

impl Default for CPUTimer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregation() {
        let mut t = BaseTimer::new();
        t.add_time("x", 1.0);
        t.add_time("x", 2.0);
        assert_eq!(t.times["x"], 3.0);
        assert_eq!(t.latest_times["x"], 2.0);
        assert_eq!(t.max_time["x"], 2.0);
        assert_eq!(t.called["x"], 2);
        t.clear_latest();
        assert!(t.latest_times.is_empty());
        t.add_time("x", 0.5);
        assert_eq!(t.latest_times["x"], 0.5);
        assert_eq!(t.max_time["x"], 2.0);
        t.clean("x");
        assert!(t.times.is_empty() && t.called.is_empty());
    }

    #[test]
    fn cpu_record() {
        let mut t = CPUTimer::new();
        let r = t.record("work", true, || 42);
        assert_eq!(r, 42);
        assert_eq!(t.base.called["work"], 1);
    }
}
