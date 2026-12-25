//! LLMEngine type. Keep in sync with `csrc/engine/scheduler.hpp` `EngineType`
//! and `dragha_engine/engine/engine_type.py`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum EngineType {
    /// process prompts & completions
    Normal = 0,
    /// only process prompts
    Prompt = 1,
    /// only process completions
    Completion = 2,
}

impl EngineType {
    pub fn from_i32(v: i32) -> EngineType {
        match v {
            1 => EngineType::Prompt,
            2 => EngineType::Completion,
            _ => EngineType::Normal,
        }
    }
    pub fn value(self) -> i32 {
        self as i32
    }
    /// `default_zero_overhead_scheduling`.
    pub fn default_zero_overhead_scheduling(self) -> bool {
        matches!(self, EngineType::Normal | EngineType::Completion)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn values() {
        assert_eq!(EngineType::Normal.value(), 0);
        assert_eq!(EngineType::Prompt.value(), 1);
        assert_eq!(EngineType::Completion.value(), 2);
        assert!(EngineType::Normal.default_zero_overhead_scheduling());
        assert!(!EngineType::Prompt.default_zero_overhead_scheduling());
        assert!(EngineType::Completion.default_zero_overhead_scheduling());
    }
}
